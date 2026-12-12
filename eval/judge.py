import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import httpx

from .core import ROOT, digest, dump_line, jsonl, save, url
from .run import summary


PROMPT = ROOT / "eval" / "judge_prompt.txt"


def id_for(r, s):
    return f"{r['case_id']}:{r['attempt']}:{s['step']}"


def task_entries(rows):
    return [{"id": id_for(r, s), "category": r["category"], **s}
            for r in rows for s in r["auto"].get("semantics", [])]


def valid(row, label):
    return (len(label.get("facts", [])) == len(row["facts"])
            and all(type(v) is bool for v in label["facts"] + [label.get("grounding"), label.get("no_forbidden")])
            and bool(label.get("reason")))


def schema(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def evaluate(idx, batch, prompt):
    model = os.environ.get("JUDGE_MODEL") or os.environ.get("MODEL_NAME") or json.loads(
        (ROOT / "settings.json").read_text(encoding="utf-8")
    )["model"]
    token = os.environ.get("JUDGE_API_KEY") or os.environ.get("MODEL_API_KEY")
    endpoint = url("JUDGE_URL", os.environ.get("MODEL_URL", "http://localhost:8080/v1"))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    rows = [{**r, "facts": {f"f{i}": f for i, f in enumerate(r["facts"], 1)}} for r in batch]
    flag = {"type": "boolean"}
    shape = schema({r["id"]: schema({"facts": schema(dict.fromkeys(r["facts"], flag)),
                                    "grounding": flag, "no_forbidden": flag, "reason": {"type": "string"}})
                    for r in rows})
    data = {"model": model, "temperature": 0, "max_tokens": 1500,
            "response_format": {"type": "json_schema", "json_schema": {"name": "review", "schema": shape}},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(rows, ensure_ascii=False)}]}
    record = {"batch": idx, "ids": [r["id"] for r in batch], "model": model,
              "temperature": 0, "max_tokens": 1500, "prompt_sha256": digest(PROMPT),
              "attempts": []}
    out = []
    with httpx.Client(timeout=100) as client:
        for i in range(1, 4):
            st = time.perf_counter()
            usage = None
            code = None
            err = None
            try:
                r = client.post(endpoint + "/chat/completions", json=data, headers=headers)
                code = r.status_code
                r.raise_for_status()
                j = r.json()
                usage = j.get("usage")
                raw = j["choices"][0]["message"]["content"]
                verdicts = json.loads(raw)
                labels = []
                for row in rows:
                    k = row["id"]
                    d = verdicts[k]
                    labels.append({**d, "id": k, "facts": [d["facts"][f] for f in row["facts"]]})
                if any(not valid(row, label) for row, label in zip(batch, labels)):
                    raise ValueError("invalid judge labels")
                out = labels
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                err = type(e).__name__
                if code == 400:
                    data["response_format"] = {"type": "json_object"}
            record["attempts"].append({"attempt": i, "http_status": code, "usage": usage,
                                       "ms": round((time.perf_counter() - st) * 1000, 3), "error": err})
            if out:
                break
            time.sleep(.5 * i)
    return out, record


def online(path, entries, workers, size, missing):
    prompt = PROMPT.read_text(encoding="utf-8")
    batches = [entries[i:i+size] for i in range(0, len(entries), size)]
    label_file = path / "judge-labels.jsonl"
    record_file = path / "judge-requests.jsonl"
    mode = "a" if missing else "w"
    with label_file.open(mode, encoding="utf-8") as f, record_file.open(mode, encoding="utf-8") as raw, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(evaluate, i, b, prompt) for i, b in enumerate(batches, 1)]
        for job in as_completed(jobs):
            labels, record = job.result()
            for l in labels:
                dump_line(f, l)
            dump_line(raw, record)
            print("judge", record["batch"], len(labels), flush=True)


def stats(records):
    calls = [call for r in records for call in r["attempts"]]
    with_usage = [c["usage"] for c in calls if c.get("usage")]
    inp = sum(u.get("prompt_tokens", 0) for u in with_usage)
    out = sum(u.get("completion_tokens", 0) for u in with_usage)
    rates = [os.environ.get("JUDGE_INPUT_USD_PER_M"), os.environ.get("JUDGE_OUTPUT_USD_PER_M")]
    usd = (inp * float(rates[0]) + out * float(rates[1])) / 1e6 if all(rates) and with_usage else None
    return {"calls": len(calls), "usage_reported": len(with_usage),
            "input_tokens": inp, "output_tokens": out, "cost_usd": usd,
            "cost_source": os.environ.get("JUDGE_PRICING_SOURCE"),
            "models": sorted({r["model"] for r in records})}


def check_key(r):
    return all(r["facts"]) and r["grounding"] and r["no_forbidden"]


def review_sample(entries, labs, peer, n):
    pairs = [(r, labs[r["id"]]) for r in entries if r["id"] in labs]
    other = {r["id"]: r for r in peer}
    selected = []
    used = set()
    pairs.sort(key=lambda t: (t[0]["id"] not in other or check_key(t[1]) == check_key(other[t[0]["id"]]),
                              check_key(t[1]), t[0]["id"]))
    cats = set()
    for r, l in pairs:
        flag = (r["category"], check_key(l))
        if flag not in cats:
            cats.add(flag)
            selected.append({"entry": r, "judge": l, "other_run": other.get(r["id"])})
            used.add(r["id"])
        if len(selected) == n:
            return selected
    for r, l in pairs:
        if r["id"] not in used:
            selected.append({"entry": r, "judge": l, "other_run": other.get(r["id"])})
        if len(selected) == n:
            break
    return selected


def main():
    started = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--missing", action="store_true")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--review", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--sample", type=int, default=12)
    a = p.parse_args()
    rows = jsonl(a.run / "attempts.jsonl")
    entries = sorted(task_entries(rows), key=lambda r: r["id"])
    index = {r["id"]: r for r in entries}
    judge_file = a.run / "judge-labels.jsonl"
    prev = {l["id"] for l in jsonl(judge_file)} if a.missing and judge_file.exists() else set()
    if not a.offline:
        online(a.run, [e for e in entries if e["id"] not in prev], a.workers, a.batch, a.missing)
    labs = {l["id"]: l for l in jsonl(judge_file)} if judge_file.exists() else {}
    if a.sample:
        save(a.run / "review-sample.json", review_sample(entries, labs, jsonl(a.compare) if a.compare else [], a.sample))
    reviewed = jsonl(a.review) if a.review else []
    disagree = []
    for l in reviewed:
        k = l["id"]
        if k not in index or not valid(index[k], l):
            p.error(f"invalid review label {k}")
        if k in labs and (l["facts"], l["grounding"], l["no_forbidden"]) != (
                labs[k]["facts"], labs[k]["grounding"], labs[k]["no_forbidden"]):
            disagree.append({"judge": labs[k], "review": l})
        labs[k] = l
    labels = {}
    for key, label in labs.items():
        cid, rep, _ = key.split(":")
        labels.setdefault((cid, int(rep)), []).append(label)
    result = summary(rows, labels)
    jf = a.run / "judge-requests.jsonl"
    result["judge"] = stats(jsonl(jf)) if jf.exists() else None
    if result["judge"] and not a.offline:
        sec = round(time.perf_counter() - started, 3)
        result["judge"]["wall_seconds"] = sec
        if "RENTAL_USD_HOUR" in os.environ:
            result["judge"]["estimated_rental_usd"] = round(sec * float(os.environ["RENTAL_USD_HOUR"]) / 3600, 6)
    elif result["judge"] and (a.run / "scored-summary.json").exists():
        previous = json.loads((a.run / "scored-summary.json").read_text(encoding="utf-8")).get("judge") or {}
        for key in ("wall_seconds", "estimated_rental_usd"):
            if key in previous:
                result["judge"][key] = previous[key]
    result["reviewed"] = len(reviewed)
    result["judge_disagreements"] = disagree
    result["message_scores"] = {"rated": len(labs), "total": len(entries)}
    save(a.run / "scored-summary.json", result)


if __name__ == "__main__":
    main()
