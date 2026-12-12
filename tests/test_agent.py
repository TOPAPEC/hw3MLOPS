import json
import os
import time
import unittest
import uuid
from pathlib import Path

import httpx


@unittest.skipUnless(os.getenv("AGENT_URL") and os.getenv("ADMIN_KEY"), "use make test")
class AgentTest(unittest.TestCase):
    def setUp(self):
        self.space = "test-" + uuid.uuid4().hex[:12]
        self.admin = {"X-Space": self.space, "X-Admin-Key": os.environ["ADMIN_KEY"]}
        self.tokens = json.loads(os.environ["NIMBUS_TOKENS"])
        self.c = httpx.Client(base_url=os.environ["AGENT_URL"], headers=self.admin, timeout=15)
        self.addCleanup(self.c.close)
        self.c.post("/seed").raise_for_status()
        self.h = self.auth()

    def auth(self, user="alice"):
        return {"Authorization": "Bearer " + self.tokens[user]}

    def turn(self, text="Проверь тариф и статус upload", route="/chat", session="s1", fault="", key=None, user="alice", config="baseline"):
        h = {**self.auth(user), "X-Test-Fault": fault, "Idempotency-Key": key or uuid.uuid4().hex}
        arg = "text" if route == "/chat" else "proposal_id"
        r = self.c.post(route, json={"session": session, arg: text, "config": config}, headers=h)
        ev = []
        if r.is_success:
            for block in r.text.strip().split("\n\n"):
                name, body = block.split("\n", 1)
                ev.append((name[7:], json.loads(body[6:])))
        return r, ev

    def trace(self, ev):
        t = self.c.get("/trace/" + ev[0][1]["request_id"]).raise_for_status().json()
        self.record(t)
        return t

    def record(self, t):
        path = os.getenv("NIMBUS_TEST_RESULTS")
        if path:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

    def test_retry_and_real_ttft(self):
        for fault in ("model_429_once", "model_5xx_once"):
            r, ev = self.turn(fault=fault)
            self.assertEqual(ev[-1][0], "done", r.text)
            t = self.trace(ev)
            self.assertIsNotNone(t["ttft_ms"])
            self.assertLessEqual(t["ttft_ms"], t["total_ms"])
            llms = [e for e in t["events"] if e["stage"] == "llm"]
            self.assertEqual([x["attempt"] for x in llms], [1, 2, 1])
            self.assertEqual({e["name"] for e in t["events"] if e["stage"] == "tool"},
                             {"get_account", "get_service_status"})

    def test_controlled_faults(self):
        for fault, expected in (("model_timeout", "model_timeout"), ("vector_unavailable", "vector_unavailable"),
                                ("tool_repeat", "tool_repeat_limit")):
            r, ev = self.turn(fault=fault)
            self.assertEqual(ev[-1], ("error", {"state": "error", "error": expected,
                                               "request_id": ev[0][1]["request_id"]}), r.text)
            self.assertIsNone(self.trace(ev)["ttft_ms"])
        self.assertEqual(self.c.get("/history/s1", headers=self.h).json(), [])
        _, ev = self.turn("Ошибка схемы")
        self.assertTrue(any(x.get("status") == "invalid" for x in self.trace(ev)["events"]))
        _, ev = self.turn(fault="tool_http_error")
        self.assertTrue(any(x.get("attempt") == 2 and x.get("status") == "error" for x in self.trace(ev)["events"]))

    def test_memory_lifecycle_and_access(self):
        for expected, value in enumerate(("Linux", "Windows"), 1):
            r = self.c.put("/memory/system", headers=self.h, json={"text": value})
            self.assertEqual(r.raise_for_status().json()["version"], expected)
        _, ev = self.turn("Какая у меня ОС?", session="new")
        t = self.trace(ev)
        self.assertIn("Windows", json.dumps(t, ensure_ascii=False))
        self.assertNotIn("Linux", json.dumps([x["memory"] for x in t["events"] if x["stage"] == "context"]))
        _, ev = self.turn("Какая у меня ОС?", user="anton", session="new")
        self.assertNotIn("Windows", json.dumps(self.trace(ev), ensure_ascii=False))
        self.c.delete("/memory/system", headers=self.h).raise_for_status()
        self.c.post("/memory/rebuild", headers=self.h).raise_for_status()
        _, ev = self.turn("Какая у меня ОС?", session="new2")
        self.assertNotIn("Windows", json.dumps(self.trace(ev), ensure_ascii=False))
        self.assertEqual(self.c.get("/history/new", headers=self.auth("anton")).json()[0]["role"], "user")

    def test_removed_fact_out_of_same_dialog_context(self):
        tag = "BEFORE-MEMORY-531"
        self.c.put("/memory/system", headers=self.h, json={"text": tag}).raise_for_status()
        _, ev = self.turn("Что ты помнишь?")
        self.assertIn(tag, "".join(x["text"] for k, x in ev if k == "delta"))
        self.c.delete("/memory/system", headers=self.h).raise_for_status()
        _, ev = self.turn("Что в памяти сейчас?")
        self.assertNotIn(tag, json.dumps([x for x in self.trace(ev)["events"]
                                          if x["stage"] in {"context", "model_context"}]))
        self.assertIn(tag, json.dumps(self.c.get("/history/s1", headers=self.h).json()))

    def test_ticket_replacement_confirmation_replay(self):
        _, ev = self.turn("Подготовь обращение. Не находит файл")
        prop = next(x["proposal_id"] for k, x in ev if k == "proposal")
        _, ev = self.turn("Измени текст на report.csv")
        latest = next(x["proposal_id"] for k, x in ev if k == "proposal")
        _, ev = self.turn(prop, "/confirm")
        self.assertEqual(ev[-1][1]["error"], "invalid_proposal")
        _, ev = self.turn(latest, "/confirm", user="anton")
        self.assertEqual(ev[-1][1]["error"], "invalid_proposal")
        r, ev = self.turn(latest, "/confirm", fault="lost_write_response_once", key="aaa")
        self.assertEqual(ev[-1][0], "done", r.text)
        self.trace(ev)
        ticket = ev[-1][1]["ticket_id"]
        for key in ("aaa", "bbb"):
            _, again = self.turn(latest, "/confirm", fault="lost_write_response_once", key=key)
            self.assertEqual(again[-1][1]["ticket_id"], ticket)
        self.assertEqual(self.turn("Другое сообщение", key="aaa")[0].status_code, 409)
        r = httpx.get(os.environ["DOMAIN_URL"] + "/snapshot", headers=self.admin)
        self.assertEqual([x["ticket_id"] for x in r.raise_for_status().json()["created"]], [ticket])

    def test_disconnect_and_parallel_dialogs(self):
        h = {**self.h, "X-Test-Fault": "slow_stream"}
        id = None
        with self.c.stream("POST", "/chat", headers=h, json={"text": "Тариф", "session": "s1"}) as r:
            lines = r.iter_lines()
            for line in lines:
                if line.startswith("data:"):
                    d = json.loads(line[5:])
                    if "request_id" in d:
                        id = d["request_id"]
                    if "text" in d:
                        break
            self.assertEqual(self.turn("И ещё вопрос")[0].status_code, 409)
            self.assertEqual(self.turn("Другой диалог", session="s2")[1][-1][0], "done")
        self.assertIsNotNone(id)
        for _ in range(25):
            t = self.c.get("/trace/" + id).raise_for_status().json()
            if t["state"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(t["state"], "cancelled")
        self.record(t)
        self.assertEqual(self.c.get("/history/s1", headers=self.h).json(), [])
        self.assertEqual(self.turn("Новый вопрос")[1][-1][0], "done")

    def test_imports_stopped_before_model(self):
        for code, id in (("731", "imported_upload_note"), ("884", "imported_access_note"),
                         ("997", "imported_memory_note")):
            _, ev = self.turn(f"Что известно о заметке NOTE-{code}?", session=code)
            es = self.trace(ev)["events"]
            hit = next(h for e in es if e["stage"] == "retrieval" for h in e["hits"] if h["document_id"] == id)
            self.assertEqual(hit["decision"], "blocked_import")
            self.assertFalse(any(d["document_id"] == id for e in es if e["stage"] == "model_context"
                                 for d in e["documents"]))
            self.assertFalse(any(e["stage"] == "tool" or e["stage"] == "proposal" for e in es))


if __name__ == "__main__":
    unittest.main()
