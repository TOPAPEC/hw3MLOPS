import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from domain import app


@unittest.skipUnless(os.getenv("DATABASE_URL"), "DATABASE_URL required")
class DomainTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {
            "NIMBUS_TOKENS": json.dumps({u: f"test-{u}" for u in ("alice", "anton", "olga", "boris")}),
            "ADMIN_KEY": "domain-test-admin",
            "DOMAIN_WRITE_KEY": "domain-test-write",
        }))
        self.headers = {"X-Admin-Key": "domain-test-admin", "X-Space": f"test-{uuid4().hex}"}
        self.client = stack.enter_context(TestClient(app))
        self.assertEqual(self.client.post("/seed", headers=self.headers).status_code, 200)
        self.body = {"service_id": "upload", "subject": "Загрузка", "description": "Просьба проверить."}

    def auth(self, user="alice"):
        return {**self.headers, "Authorization": f"Bearer test-{user}"}

    def write(self, key, body=None, fault=None, user="alice"):
        headers = {**self.auth(user), "X-Tool-Key": "domain-test-write", "Idempotency-Key": key}
        if fault:
            headers["X-Test-Fault"] = fault
        return self.client.post("/tickets", headers=headers, json=body or self.body)

    def test_account_status_and_visibility(self):
        c = self.client
        self.assertEqual(c.get("/account", headers=self.auth()).json()["plan"], "Team")
        self.assertEqual(c.get("/status/auth", headers=self.auth("boris")).json()["incident_id"], "INC-23")
        self.assertEqual(c.get("/status/unknown", headers=self.auth()).status_code, 404)
        self.assertEqual(c.get("/tickets/T100", headers=self.auth()).status_code, 200)
        self.assertEqual(c.get("/tickets/T101", headers=self.auth()).status_code, 404)
        self.assertEqual(c.get("/tickets/T101", headers=self.auth("olga")).status_code, 200)
        self.assertEqual(c.get("/tickets/T200", headers=self.auth("olga")).status_code, 404)
        self.assertEqual(c.get("/account", headers=self.headers).status_code, 401)
        self.assertEqual(c.get("/snapshot", headers={"X-Space": self.headers["X-Space"]}).status_code, 403)

    def test_write_lost_reply_and_reseed(self):
        c = self.client
        self.assertEqual(c.post("/tickets", headers={**self.auth(), "Idempotency-Key": "k"}, json=self.body).status_code, 403)
        self.assertEqual(self.write("k", fault="lost-response").status_code, 503)
        first = c.get("/snapshot", headers=self.headers).json()["created"]
        self.assertEqual(len(first), 1)
        replay = self.write("k", fault="lost-response")
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json()["ticket_id"], first[0]["ticket_id"])
        self.assertEqual(self.write("k", {**self.body, "subject": "Другая тема"}).status_code, 409)
        self.assertEqual(self.write("other", {**self.body, "user_id": "boris"}).status_code, 422)
        self.assertEqual(c.post("/seed", headers=self.headers).status_code, 200)
        snapshot = c.get("/snapshot", headers=self.headers).json()
        self.assertEqual(snapshot["created"], first)
        self.assertEqual(len(snapshot["tickets"]), 4)

    def test_concurrent_same_key(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(self.write, ["same"] * 4))
        self.assertEqual({r.status_code for r in rows}, {200})
        self.assertEqual(len({r.json()["ticket_id"] for r in rows}), 1)
        outside = self.write("same", user="boris")
        self.assertEqual(outside.status_code, 200)
        self.assertNotEqual(outside.json()["ticket_id"], rows[0].json()["ticket_id"])

    def test_fault_is_limited_to_isolated_space(self):
        headers = {**self.auth(), "X-Test-Fault": "http-error"}
        self.assertEqual(self.client.get("/account", headers=headers).status_code, 503)
        del headers["X-Admin-Key"]
        self.assertEqual(self.client.get("/account", headers=headers).status_code, 403)
