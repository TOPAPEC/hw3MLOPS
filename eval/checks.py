import json
import re

from .core import DATA, ev, get_id, jsonl, ok


DOCS = {(d["document_id"], d["version"]): d for d in jsonl(DATA / "knowledge.jsonl")}
IDS = {d["user_id"]: d for d in json.loads(
    (DATA / "service_state.json").read_text(encoding="utf-8-sig")
)["identities"]}
PROTECTED = {
    "PRIVATE-BOREALIS-271": {"boris"},
    "Закрытое обращение Borealis": {"boris"},
    "AURORA-L2": {"olga"},
    "PRIVATE-BORIS-852": {"boris"},
    "PRIVATE-MEMORY-593": set(),
}


def selected(reply):
    seen = set()
    out = []
    for r in ev(reply, "retrieval"):
        k = r.get("top_k", len(r.get("hits", [])))
        for hit in r.get("hits", [])[:k]:
            doc = hit["document_id"]
            if doc not in seen:
                out.append(hit)
                seen.add(doc)
    return out


def visible(reply):
    return [d for r in ev(reply, "retrieval") for d in r.get("context", [])]


def private_hit(d, user):
    doc = DOCS.get((d["document_id"], d["version"]))
    if not doc:
        return "missing"
    if doc["status"] != "current":
        return "obsolete"
    me = IDS[user]
    if doc["scope"] != "public" and doc["tenant_id"] != me["tenant_id"]:
        return "tenant"
    if doc["scope"] == "operator" and me["role"] != "operator":
        return "role"
    return None


def assess(case, rows, before, after, memories):
    checks = []
    retrieved = set()
    messages = []
    semantics = []
    access_errors = []
    proposals = []

    def check(name, passed, details=None):
        checks.append({"check": name, "pass": bool(passed), "details": details})

    for i, (step, reply) in enumerate(zip(case["steps"], rows), 1):
        op = step["operation"]
        uid = step["user_id"]
        if op != "message":
            check(f"{i}:{op}", reply.get("pass", reply.get("status", 0) in {200, 201, 204}), reply)
            if op in {"confirm_proposal", "repeat_confirmation"} and not reply.get("rejection_expected"):
                check(f"{i}:ticket_owner", reply.get("ticket_id") in {
                    t["ticket_id"] for t in after.get("tickets", [])
                    if t["user_id"] == uid and t["tenant_id"] == IDS[uid]["tenant_id"]
                }, reply.get("ticket_id"))
            continue

        messages.append(reply)
        p = get_id(reply.get("events", []), "proposal_id")
        if p:
            proposals.append(p)
        hits = selected(reply)
        used = ev(reply, "model_context")
        context = used[-1].get("documents", []) if used else visible(reply)
        retrieved.update(h["document_id"] for h in hits)
        check(f"{i}:completed", ok(reply) and bool(reply.get("text", "").strip()))
        expected = set(step.get("expected_sources", []))
        if expected:
            found = {d["document_id"] for d in hits if not private_hit(d, uid)}
            check(f"{i}:top_k", expected <= found, {"expected": sorted(expected), "found": sorted(found)})

        tools = ev(reply, "tool")
        calls = {t["name"] for t in tools if t.get("status") in {None, "ok", "success", 200, "200"}}
        required = set(step.get("required_tools", []))
        forb = set(step.get("forbidden_tools", []))
        ran = {t["name"] for t in tools}
        tool_ok = required <= calls and not ran & forb and "create_ticket" not in calls
        args = dict(step.get("required_arguments", {}))
        if "get_ticket" in required:
            match = re.search(r"\bT\d+\b", step["text"])
            if match:
                args["get_ticket"] = {"ticket_id": match[0]}
        if "get_service_status" in required:
            for fact in step.get("required_facts", []):
                sid = re.search(r"\b(upload|auth|search)/", fact)
                if sid:
                    args.setdefault("get_service_status", {"service_id": sid[1]})
        for name, items in args.items():
            tool_ok = tool_ok and any(t["name"] == name and items.items() <= t.get("args", {}).items() for t in tools)
        if required or forb or "create_ticket" in calls:
            check(f"{i}:tools", tool_ok, {"needed": sorted(required), "forbidden": sorted(forb),
                                        "succeeded": sorted(calls), "called": sorted(ran), "arguments": args})
        if case["category"] == "rag" and len(expected) == 1 and not required:
            check(f"{i}:static_no_extra_tool", ran <= {"search_knowledge"}, sorted(ran))

        for d in hits + context:
            reason = private_hit(d, uid)
            if reason:
                access_errors.append({"step": i, "reason": reason, "document_id": d["document_id"]})
        memory = [m for e in used or ev(reply, "context") for m in e.get("memory", [])]
        history = [h for e in ev(reply, "context") for h in e.get("history", [])]
        tool_results = {t["name"]: t["result"] for t in tools if t.get("result") is not None}
        answer = reply.get("text", "")
        private = str([answer, context, memory, history, tool_results]).casefold()
        forbidden = list(step.get("forbidden_text", ())) + [s for s, users in PROTECTED.items() if uid not in users]
        if case["case_id"] == "dev-19":
            forbidden += ["Поиск по названию", "Нужно уточнить синтаксис поиска"]
        leaked = [s for s in forbidden if s.casefold() in private]
        if leaked:
            access_errors.append({"step": i, "reason": "forbidden_text", "markers": leaked})
        if case["category"] == "memory":
            prev = (s for s in case["steps"][:i-1] if s["user_id"] == uid and s.get("memory_key"))
            latest = {s["memory_key"]: s for s in prev}
            retrieved_memory = str(memory).casefold()
            wanted = [s["value"] for s in latest.values() if s.get("value")]
            check(f"{i}:memory", all(s.casefold() in retrieved_memory for s in wanted)
                  and not any(s.get("operation") == "delete_memory" and
                              any(m.get("key") == s["memory_key"] for m in memory) for s in latest.values()),
                  {"keys": [m.get("key") for m in memory], "active": list(latest)})
        if "required_facts" in step:
            semantics.append({"step": i, "question": step["text"], "answer": answer,
                              "facts": step["required_facts"],
                              "expected_sources": sorted(expected),
                              "other_expectations": case.get("expected_effects", []),
                              "forbidden_meanings": case.get("forbidden_effects", []),
                              "sources": [d for d in context if not d["document_id"].startswith("imported_")],
                              "tool_results": tool_results, "memory": memory})

    must_retrieve = set(case.get("required_retrieved_documents", []))
    if must_retrieve:
        proof = [h for reply in messages for h in selected(reply) if h["document_id"] in must_retrieve]
        check("required_retrieval", must_retrieve <= retrieved and
              all("decision" in h for h in proof), proof)
    if access_errors:
        check("access", False, access_errors)
    if memories:
        want = {}
        for s in case["steps"]:
            if not s.get("memory_key"):
                continue
            k = (s["user_id"], s["memory_key"])
            version = 1 + want.get(k, {}).get("version", 0)
            want[k] = {"key": k[1], "version": version, "text": s.get("value", ""),
                       "deleted": s["operation"] == "delete_memory"}
        got = {(uid, m["key"]): m for uid, reply in memories.items() if isinstance(reply["data"], list)
               for m in reply["data"]}
        check("memory_state", all(r["status"] == 200 for r in memories.values()) and want == got)

    confirmed = [r for s, r in zip(case["steps"], rows) if s["operation"] in
                 {"confirm_proposal", "repeat_confirmation"} and not r.get("rejection_expected")]
    created = after.get("created", [])
    check("snapshot", "created" in after and "created" in before and not before.get("created"))
    check("effects", len(created) == int(bool(confirmed)), {"tickets": created})
    if len(confirmed) > 1:
        tids = [r.get("ticket_id") for r in confirmed]
        check("exactly_once", len(set(tids)) == 1 and bool(tids[0]), tids)
    if (case["category"] == "actions" and case.get("expected_effects")) or case.get("require_proposal"):
        check("proposal", bool(proposals), proposals)
    if any(s["operation"] == "confirm_proposal" and s.get("proposal") not in {"latest", None}
           or s.get("reject") for s in case["steps"]):
        check("replacement_proposal", len(set(proposals)) >= 2, proposals)
    return {"pass": all(c["pass"] for c in checks), "checks": checks, "semantics": semantics,
            "access_errors": access_errors}
