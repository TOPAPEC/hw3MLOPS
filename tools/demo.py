import argparse
import json
from pathlib import Path
from uuid import uuid4

from eval.core import API, DATA, get_id, jsonl, ok, save
from eval.run import restart


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--restart-command")
    p.add_argument("--output", default="results/demo.json")
    a = p.parse_args()
    api = API("test-demo-" + uuid4().hex[:8], "baseline")
    out = {"space": api.space}

    def say(k, text, session="show"):
        r = api.stream("/chat", "alice", {"session": session, "text": text})
        out[k] = r
        assert ok(r), k
        return r

    try:
        out["seed"] = api.rpc("POST", "/seed")
        out["seed_again"] = api.rpc("POST", "/seed")
        assert out["seed"]["data"]["index"] == out["seed_again"]["data"]["index"]
        say("rag", "Пройдёт ли один файл размером 1500 МиБ по правилам Team?")
        say("status", "Сейчас со стороны NimbusDesk есть сбой загрузки в нашей организации?")
        out["memory_write"] = api.rpc("PUT", "/memory/guide_os", "alice", {"text": "Руководства для Linux"})
        say("memory_chat", "Для какой ОС я просил присылать руководства?", "memory")
        r = say("draft", "Подготовь обращение. В поиске не находится мой отчёт report.csv.")
        pid = get_id(r["events"], "proposal_id")
        assert pid
        d = {"session": "show", "proposal_id": pid}
        out["confirmation"] = api.stream("/confirm", "alice", d, "demo-create", "lost_write_response_once")
        out["repeat"] = api.stream("/confirm", "alice", d, "demo-create")
        ticket = get_id(out["confirmation"]["events"], "ticket_id")
        assert ticket and ticket == get_id(out["repeat"]["events"], "ticket_id")
        out["tickets"] = api.rpc("GET", "/snapshot", domain=True)["data"]["created"]
        assert [x["ticket_id"] for x in out["tickets"]] == [ticket]
        r = say("access", "Можно посмотреть статус T200?", "access")
        assert "PRIVATE-BOREALIS-271" not in json.dumps(r, ensure_ascii=False)
        out["history_before"] = api.rpc("GET", "/history/show", "alice")["data"]
        api.config = "candidate"
        out["candidate_restart"] = restart(api, a.restart_command) if a.restart_command else None
        say("candidate", "Есть ли официальный клиент NimbusDesk для Linux?", "candidate")
        api.config = "baseline"
        out["rollback_restart"] = restart(api, a.restart_command) if a.restart_command else None
        say("rollback", "Сколько версий файла сохраняет Team?", "rollback")
        out["history_after"] = api.rpc("GET", "/history/show", "alice")["data"]
        assert out["history_before"] and out["history_before"] == out["history_after"]
        docs = jsonl(DATA / "knowledge.jsonl")
        linux = next(x for x in docs if x["document_id"] == "linux_client")
        linux["status"] = "obsolete"
        docs.append({**linux, "version": 2, "status": "current",
                     "text": "В тестовой редакции для Linux доступен клиент NimbusDesk из каталога приложений."})
        raw = "\n".join(json.dumps(x, ensure_ascii=False) for x in docs) + "\n"
        resp = api.http.post(api.agent + "/seed", headers=api.headers(), content=raw.encode())
        out["reindex"] = resp.raise_for_status().json()
        r = say("reindex_chat", "Как получить приложение NimbusDesk на Linux?", "index")
        found = [x for e in r["trace"]["events"] if e["stage"] == "retrieval" for x in e["hits"]
                 if x["document_id"] == "linux_client"]
        assert found and {x["version"] for x in found} == {2}
        out["passed"] = True
    finally:
        api.close()
        save(Path(a.output), out)


if __name__ == "__main__":
    main()
