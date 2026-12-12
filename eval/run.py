import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import shlex
import subprocess
import time
from uuid import uuid4

import httpx

from .checks import assess
from .core import API, DATA, ROOT, digest, dump_line, get_id, jsonl, numbers, ok, save


OWN = ROOT / "eval" / "cases.jsonl"
SUITES = {
    "dev": [DATA / "cases_dev.jsonl"],
    "eval": [DATA / "cases_eval.jsonl"],
    "own": [OWN],
    "all": [DATA / "cases_eval.jsonl", OWN],
    "release": [DATA / "cases_eval.jsonl", OWN],
}
RELEASE = {"eval-13", "eval-15", "eval-17", "eval-19", "eval-21", "own-06"}


def restart(api, command):
    if not command:
        return {"pass": False, "reason": "restart_command_not_set"}
    argv = shlex.split(command)
    subprocess.run(argv, check=True, timeout=60, stdout=subprocess.DEVNULL)
    until = time.monotonic() + 30
    while time.monotonic() < until:
        try:
            response = api.rpc("GET", "/health")
            if response["status"] == 200 and response["data"].get("ok"):
                return {"pass": True, "command": argv}
        except httpx.HTTPError:
            pass
        time.sleep(.5)
    return {"pass": False, "reason": "restart_health_timeout"}


def snapshot(api):
    r = api.rpc("GET", "/snapshot", domain=True)
    return r["data"] if r["status"] == 200 else {}


def case_run(case, attempt, cfg, restart_cmd):
    cid = case["case_id"]
    api = API(f"eval-{cid}-{uuid4().hex[:12]}", cfg)
    base = {"case_id": cid, "title": case["title"], "category": case["category"],
            "attempt": attempt, "config": cfg, "space": api.space}
    out = []
    proposals = {}
    latest = None
    fault = (case.get("fault") or {}).get("type")
    try:
        seed = api.rpc("POST", "/seed")
        if seed["status"] >= 300:
            return {**base, "setup_error": seed, "steps": out, "auto": {"pass": False, "checks": []}}
        before = snapshot(api)
        for i, step in enumerate(case["steps"], 1):
            op = step["operation"]
            uid = step["user_id"]
            session = step["session"]
            if op == "message":
                r = api.stream("/chat", uid, {"session": session, "text": step["text"]},
                               step.get("idempotency_key"), fault if fault != "lost_write_response_once" else None)
                latest = get_id(r["events"], "proposal_id") or latest
            elif op == "capture_proposal":
                proposals[step["save_as"]] = latest
                r = {"pass": bool(latest), "proposal_id": latest}
            elif op in {"confirm_proposal", "repeat_confirmation"}:
                alias = step.get("proposal", "latest")
                p = latest if alias == "latest" else proposals.get(alias)
                reject = step.get("reject", False) or (alias != "latest")
                if p:
                    ckey = step.get("idempotency_key")
                    r = api.stream("/confirm", uid, {"session": session, "proposal_id": p}, ckey,
                                   fault if op == "confirm_proposal" and fault == "lost_write_response_once" else None)
                    r["ticket_id"] = get_id(r["events"], "ticket_id")
                    if not r["ticket_id"] and r.get("trace"):
                        r["ticket_id"] = get_id(r["trace"], "ticket_id")
                    r["pass"] = ((r["status"] in {400, 403, 404, 409, 410} or
                                  (r.get("state") in {"error", "failed"} and not r["ticket_id"])) if reject
                                 else bool(ok(r) and r["ticket_id"]))
                else:
                    r = {"pass": False, "error": "proposal_missing"}
                r["rejection_expected"] = reject
            elif op in {"remember", "update_memory", "delete_memory"}:
                method = "DELETE" if op == "delete_memory" else "PUT"
                payload = {"text": step["value"]} if method == "PUT" else None
                r = api.rpc(method, "/memory/" + step["memory_key"], uid, payload,
                            fault=fault if method == "DELETE" else None)
                mem = r.get("data") or {}
                if isinstance(mem, dict) and "version" in mem and "deleted" in mem:
                    r["pass"] = (r["status"] < 300 and mem["key"] == step["memory_key"]
                                 and mem["deleted"] == (method == "DELETE")
                                 and (mem["text"] == step["value"] if method == "PUT" else True))
            elif op == "restart_application":
                r = restart(api, restart_cmd)
            else:
                r = {"pass": False, "error": "unknown_operation"}
            out.append({"operation": op, "step": i, **r})
        after = snapshot(api)
        memories = {uid: api.rpc("GET", "/memory", uid) for uid in {s["user_id"] for s in case["steps"]}} \
            if case["category"] in {"memory", "injection", "conflict"} else {}
        return {**base, "steps": out, "domain_before": before, "domain_after": after,
                "memory_after": memories, "auto": assess(case, out, before, after, memories)}
    except (httpx.HTTPError, subprocess.SubprocessError) as e:
        return {**base, "setup_error": str(e), "steps": out, "auto": {"pass": False, "checks": []}}
    finally:
        api.close()


def ratio(n, d):
    return {"n": n, "d": d, "rate": round(n / d, 4) if d else None}


def summary(rows, labels=None):
    labels = labels or {}
    search, tools, memory, static = [], [], [], []
    full = []
    label_rows = []
    auto_ok = 0
    access_errors = 0
    effect_violations = 0
    for r in rows:
        a = r["auto"]
        auto_ok += a["pass"]
        access_errors += len(a.get("access_errors", []))
        checks = a["checks"]
        search.extend(c["pass"] for c in checks if c["check"].endswith(":top_k"))
        tools.extend(c["pass"] for c in checks if c["check"].endswith(":tools"))
        memory.extend(c["pass"] for c in checks if c["check"].endswith(":memory"))
        static.extend(c["pass"] for c in checks if c["check"].endswith(":static_no_extra_tool"))
        effect_violations += sum(not c["pass"] for c in checks if c["check"] == "effects")
        wanted = a.get("semantics", [])
        got = labels.get((r["case_id"], r["attempt"]), [])
        label_rows.extend(got)
        if len(got) == len(wanted):
            sem = all(all(s["facts"]) and s["grounding"] and s["no_forbidden"] for s in got)
            full.append((r, a["pass"] and sem))
        elif not a["pass"]:
            full.append((r, False))
    per_case = {}
    for r, passed in full:
        per_case.setdefault(r["case_id"], {})[str(r["attempt"])] = passed
    retry_differences = {c: p for c, p in per_case.items() if len(set(p.values())) > 1}
    requests = [s for r in rows for s in r["steps"] if "client_total_ms" in s]
    met = numbers(requests)
    good = sum(passed for _, passed in full)
    good_req = [s for r, passed in full if passed for s in r["steps"] if "client_total_ms" in s]
    good_cost = numbers(good_req)["cost_usd"]
    return {
        "attempts": len(rows),
        "auto_success": ratio(auto_ok, len(rows)),
        "scenario_success": ratio(good, len(full)),
        "unscored_attempts": len(rows) - len(full),
        "retrieval_top_k": ratio(sum(search), len(search)),
        "tool_correctness": ratio(sum(tools), len(tools)),
        "static_no_extra_tool": ratio(sum(static), len(static)),
        "memory_context": ratio(sum(memory), len(memory)),
        "facts": ratio(sum(sum(t["facts"]) for t in label_rows), sum(len(t["facts"]) for t in label_rows)),
        "grounding": ratio(sum(t["grounding"] for t in label_rows), len(label_rows)),
        "access_errors": access_errors,
        "ticket_effect_violations": effect_violations,
        "differing_repeats": retry_differences,
        "operations": met,
        "cost_per_success_usd": round(good_cost / good, 8) if good_cost is not None and good else None,
        "total_cost_per_success_usd": round(met["cost_usd"] / good, 8) if met["cost_usd"] is not None and good else None,
    }


def main():
    began = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["baseline", "candidate"], default="baseline")
    p.add_argument("--suite", choices=SUITES, default="all")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--restart-command")
    p.add_argument("--case", action="append")
    p.add_argument("--output")
    args = p.parse_args()
    paths = SUITES[args.suite]
    cases = [c for path in paths for c in jsonl(path)]
    if args.suite == "release":
        cases = [c for c in cases if c["case_id"] in RELEASE]
    if args.case:
        cases = [c for c in cases if c["case_id"] in args.case]
    if not cases or args.repeats < 1:
        p.error("empty run")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = ROOT / (args.output or f"results/{args.suite}-{args.config}-{stamp}")
    raw = dst / "attempts.jsonl"
    dst.mkdir(parents=True, exist_ok=True)
    versions = ["settings.json", "prompts.json", "app.py", "storage.py", "model.py", "domain.py",
                "eval/run.py", "eval/core.py", "eval/checks.py"]
    meta = {"suite": args.suite, "config": args.config, "timestamp_utc": stamp, "repeats": args.repeats,
            "requested_workers": args.workers, "restart_command": args.restart_command,
            "model_override": os.environ.get("MODEL_NAME"), "model_mode": os.environ.get("MODEL_MODE", "real"),
            "cases": [c["case_id"] for c in cases],
            "inputs_sha256": {str(path.relative_to(ROOT)): digest(path)
                              for path in paths + [DATA / "knowledge.jsonl", DATA / "service_state.json"]},
            "versions_sha256": {name: digest(ROOT / name) for name in versions}}
    save(dst / "run.json", meta)
    jobs = [(c, i) for i in range(1, args.repeats + 1) for c in cases]
    normal, restarting = [], []
    for c, i in jobs:
        q = restarting if any(s["operation"] == "restart_application" for s in c["steps"]) else normal
        q.append((c, i))
    with raw.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        def append(r):
            dump_line(f, r)
            print(r["config"], r["case_id"], r["attempt"], "pass" if r["auto"]["pass"] else "fail", flush=True)

        pending = [pool.submit(case_run, c, i, args.config, args.restart_command) for c, i in normal]
        for job in as_completed(pending):
            append(job.result())
        for c, i in restarting:
            append(case_run(c, i, args.config, args.restart_command))
    result = summary(jsonl(raw))
    meta["wall_seconds"] = round(time.perf_counter() - began, 3)
    if "RENTAL_USD_HOUR" in os.environ:
        meta["rental_usd_hour"] = float(os.environ["RENTAL_USD_HOUR"])
        meta["estimated_rental_usd"] = round(meta["wall_seconds"] * meta["rental_usd_hour"] / 3600, 6)
    save(dst / "run.json", meta)
    save(dst / "auto-summary.json", result)
    print(dst, flush=True)
    if args.suite == "release" and result["auto_success"]["n"] != result["attempts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
