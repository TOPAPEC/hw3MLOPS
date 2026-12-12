import hashlib
import json
import math
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_line(f, data):
    f.write(json.dumps(data, ensure_ascii=False) + "\n")
    f.flush()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def url(name, default):
    return os.environ.get(name, default).rstrip("/")


def ms(t):
    return round((time.perf_counter() - t) * 1000, 3)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[math.ceil(p * len(xs)) - 1], 3)


def latency(xs):
    return {"n": len(xs), "p50": pct(xs, .5), "p95": pct(xs, .95)}


def ev(reply, stage):
    return [e for e in reply.get("trace", {}).get("events", []) if e.get("stage") == stage]


def get_id(obj, key):
    if isinstance(obj, dict):
        if obj.get(key):
            return obj[key]
        for val in obj.values():
            found = get_id(val, key)
            if found:
                return found
    if isinstance(obj, list):
        for val in obj:
            found = get_id(val, key)
            if found:
                return found
    return None


def ok(reply):
    return (reply["status"] < 300 and reply.get("state") in {"completed", "done", "ok"}
            and bool(reply.get("trace", {}).get("request_id")))


def numbers(rows, sec=None):
    calls = {}
    tool_times = []
    search_times = []
    for row in rows:
        for call in ev(row, "llm"):
            rid = row.get("trace", {}).get("request_id")
            seq = (rid, call.get("phase"), call.get("attempt"), call.get("ms"))
            calls[seq] = call
        tool_times.extend(e["ms"] for e in ev(row, "tool") if e.get("ms") is not None)
        search_times.extend(e["ms"] for e in ev(row, "retrieval") if e.get("ms") is not None)
    calls = list(calls.values())
    costs = [e["cost_usd"] for e in calls if e.get("cost_usd") is not None]
    inp = sum(e.get("input_tokens") or 0 for e in calls)
    out = sum(e.get("output_tokens") or 0 for e in calls)
    n = len(rows)
    return {
        "requests": n,
        "success": sum(map(ok, rows)),
        "errors": sum(not ok(r) for r in rows),
        "cancelled": sum(r.get("state") in {"cancelled", "canceled"} for r in rows),
        "limited": sum(any("limit" in e["data"].get("error", "") for e in r.get("events", []) if e["event"] == "error")
                       for r in rows),
        "requests_with_retry": sum(any(e.get("attempt", 1) > 1 for e in ev(r, "llm") + ev(r, "tool"))
                                   for r in rows),
        "http_429": sum(r["status"] == 429 for r in rows),
        "llm_429": sum("429" in str(e.get("status", e.get("state")))
                       or "429" in str(e.get("error", "")) for e in calls),
        "client_first_text_ms": latency([r["client_ttft_ms"] for r in rows if r.get("client_ttft_ms") is not None]),
        "client_total_ms": latency([r["client_total_ms"] for r in rows]),
        "app_first_text_ms": latency([r["trace"]["ttft_ms"] for r in rows if r.get("trace", {}).get("ttft_ms") is not None]),
        "llm_first_text_ms": latency([e["ttft_ms"] for e in calls if e.get("ttft_ms") is not None]),
        "tool_ms": latency(tool_times),
        "search_ms": latency(search_times),
        "llm_calls": len(calls),
        "input_tokens": inp,
        "output_tokens": out,
        "usage_reported": sum(e.get("input_tokens") is not None and e.get("output_tokens") is not None for e in calls),
        "mean_llm_calls_per_request": round(len(calls) / n, 3) if n else None,
        "mean_tokens_per_request": round((inp + out) / n, 3) if n and any(e.get("input_tokens") for e in calls) else None,
        "cost_usd": round(sum(costs), 8) if costs else None,
        "mean_cost_usd_per_request": round(sum(costs) / n, 8) if costs and n else None,
        "cost_reported": len(costs),
        "wall_seconds": sec,
        "throughput_rps": round(len(rows) / sec, 3) if sec else None,
    }


class API:
    def __init__(self, space, config):
        self.space = space
        self.config = config
        self.agent = url("AGENT_URL", "http://localhost:8000")
        self.domain = url("DOMAIN_URL", "http://localhost:8001")
        self.tokens = json.loads(os.environ["NIMBUS_TOKENS"])
        self.admin = os.environ["ADMIN_KEY"]
        self.http = httpx.Client(timeout=120)

    def close(self):
        self.http.close()

    def headers(self, uid=None, fault=None, key=None):
        h = {"X-Space": self.space, "X-Admin-Key": self.admin}
        if uid:
            h["Authorization"] = "Bearer " + self.tokens[uid]
        if fault:
            h["X-Test-Fault"] = fault
        if key:
            h["Idempotency-Key"] = key
        return h

    def rpc(self, method, path, uid=None, data=None, domain=False, fault=None):
        host = self.domain if domain else self.agent
        resp = self.http.request(method, host + path, headers=self.headers(uid, fault), json=data)
        try:
            payload = resp.json()
        except ValueError:
            payload = {"body": resp.text}
        return {"status": resp.status_code, "data": payload}

    def stream(self, path, uid, data, key=None, fault=None, trace=True):
        t = time.perf_counter()
        h = self.headers(uid, fault, key or uuid4().hex)
        reply = {"status": 0, "events": [], "text": "", "client_ttft_ms": None}
        kind = None
        buf = []
        try:
            with self.http.stream("POST", self.agent + path, headers=h, json={**data, "config": self.config}) as r:
                reply["status"] = r.status_code
                if r.is_error:
                    reply["error"] = r.read().decode("utf-8", errors="replace")
                else:
                    for line in r.iter_lines():
                        if line.startswith("event:"):
                            kind = line[6:].strip()
                        elif line.startswith("data:"):
                            buf.append(line[5:].lstrip())
                        elif not line and buf:
                            data = json.loads("\n".join(buf))
                            tag = kind or data.get("type")
                            reply["events"].append({"event": tag, "data": data})
                            if tag in {"delta", "text"}:
                                part = data.get("text", "")
                                if part.strip() and reply["client_ttft_ms"] is None:
                                    reply["client_ttft_ms"] = ms(t)
                                reply["text"] += part
                            if tag in {"done", "end", "error"}:
                                reply["state"] = data.get("state", "error" if tag == "error" else "done")
                            kind, buf = None, []
        except (ValueError, httpx.HTTPError) as e:
            reply["error"] = str(e)
        reply["client_total_ms"] = ms(t)
        if trace:
            self.attach_trace(reply, uid)
        return reply

    def attach_trace(self, reply, uid):
        rid = get_id(reply["events"], "request_id")
        if rid:
            try:
                tr = self.rpc("GET", "/trace/" + rid, uid)
                reply["trace"] = tr["data"] if tr["status"] == 200 and isinstance(tr["data"], dict) else {}
            except httpx.HTTPError as e:
                reply["trace_error"] = str(e)
