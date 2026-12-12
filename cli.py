import argparse
import json
import os
import sys
import uuid

import httpx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["health", "seed", "chat", "confirm", "remember", "forget", "history", "trace"])
    p.add_argument("value", nargs="?")
    p.add_argument("--key", default="preference")
    p.add_argument("--session", default="s1")
    p.add_argument("--user", default="alice")
    p.add_argument("--space", default="live")
    p.add_argument("--config", choices=["baseline", "candidate"], default=os.getenv("AGENT_CONFIG", "baseline"))
    p.add_argument("--idem", default=uuid.uuid4().hex)
    p.add_argument("--corpus")
    a = p.parse_args()
    h = {"X-Space": a.space, "X-Admin-Key": os.getenv("ADMIN_KEY", ""),
         "Idempotency-Key": a.idem}
    tokens = json.loads(os.getenv("NIMBUS_TOKENS", "{}"))
    if a.user in tokens:
        h["Authorization"] = "Bearer " + tokens[a.user]
    with httpx.Client(base_url=os.getenv("AGENT_URL", "http://127.0.0.1:8000"), headers=h, timeout=90) as c:
        if a.op in {"chat", "confirm"}:
            if not a.value:
                p.error("Укажи текст или id предложения")
            data = {"session": a.session, "config": a.config,
                    "text" if a.op == "chat" else "proposal_id": a.value}
            with c.stream("POST", "/" + a.op, json=data) as r:
                if r.is_error:
                    print(r.read().decode(), file=sys.stderr)
                    return 1
                event = ""
                for line in r.iter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    if line.startswith("data:"):
                        d = json.loads(line[5:])
                        if event == "delta":
                            print(d["text"], end="", flush=True)
                        elif event == "proposal":
                            print("\n" + json.dumps(d, ensure_ascii=False))
                        elif event == "start":
                            print(f'{d["request_id"]} ({d["config"]})', file=sys.stderr)
                        elif event == "error":
                            print("\n" + d["error"], file=sys.stderr)
                            return 1
                print()
                return 0
        if a.op == "seed":
            body = None
            if a.corpus:
                with open(a.corpus, "rb") as f:
                    body = f.read()
            r = c.post("/seed", content=body)
        elif a.op == "remember":
            r = c.put("/memory/" + a.key, json={"text": a.value})
        elif a.op == "forget":
            r = c.delete("/memory/" + a.key)
        elif a.op == "history":
            r = c.get("/history/" + a.session)
        else:
            r = c.get("/health" if a.op == "health" else "/trace/" + a.value)
        d = r.json()
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return int(r.is_error or a.op == "health" and not d["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
