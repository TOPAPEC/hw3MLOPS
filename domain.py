import json
import os
import re
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field


fixture = json.loads((Path(__file__).parent / "data/service_state.json").read_text(encoding="utf-8"))
users = {item["user_id"]: item for item in fixture["identities"]}


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int | float
    storage_limit_gib: int | float


class Status(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class NewTicket(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    service_id: str = Field(min_length=1, max_length=64)
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=3000)
    priority: Literal["P1", "P2", "P3", "P4"] = "P3"


class Ticket(NewTicket):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: str


def db():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3, options="-c statement_timeout=5000")


@asynccontextmanager
async def lifespan(app):
    tokens = json.loads(os.getenv("NIMBUS_TOKENS", "{}"))
    if not isinstance(tokens, dict) or any(u not in users or not isinstance(t, str) or not t for u, t in tokens.items()):
        raise ValueError("Invalid NIMBUS_TOKENS")
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("NIMBUS_TOKENS must be unique")
    app.state.tokens = tokens
    with db() as c:
        c.execute("CREATE SCHEMA IF NOT EXISTS nimbus_domain")
        c.execute("""
            CREATE TABLE IF NOT EXISTS nimbus_domain.accounts (
                space text NOT NULL,
                tenant_id text NOT NULL,
                data jsonb NOT NULL,
                PRIMARY KEY (space,tenant_id)
            );
            CREATE TABLE IF NOT EXISTS nimbus_domain.statuses (
                space text NOT NULL,
                service_id text NOT NULL,
                region text NOT NULL,
                data jsonb NOT NULL,
                PRIMARY KEY (space,service_id,region)
            );
            CREATE TABLE IF NOT EXISTS nimbus_domain.tickets (
                space text NOT NULL,
                ticket_id text NOT NULL,
                user_id text NOT NULL,
                tenant_id text NOT NULL,
                idem_key text,
                data jsonb NOT NULL,
                PRIMARY KEY (space,ticket_id),
                UNIQUE (space,user_id,idem_key)
            );
        """)
    yield


app = FastAPI(title="NimbusDesk domain", lifespan=lifespan)


@app.exception_handler(psycopg.Error)
async def unavailable(request, exc):
    return JSONResponse({"detail": "Domain database unavailable"}, status_code=503)


def match(key, value):
    return bool(key and compare_digest(key.encode(), value.encode()))


def admin(req):
    if not match(os.getenv("ADMIN_KEY"), req.headers.get("X-Admin-Key", "")):
        raise HTTPException(403, "Admin key required")


def space(req):
    name = req.headers.get("X-Space", "live")
    if name != "live":
        if not re.fullmatch(r"(?:test|eval)-[a-zA-Z0-9_-]{1,72}", name):
            raise HTTPException(400, "Invalid space")
        admin(req)
    return name


def auth(req: Request):
    kind, _, token = req.headers.get("Authorization", "").partition(" ")
    if kind.lower() == "bearer":
        for u, key in req.app.state.tokens.items():
            if match(key, token):
                return users[u]
    raise HTTPException(401, "Invalid bearer token")


User = Annotated[dict, Depends(auth)]


def read_space(req):
    s = space(req)
    if s != "live" and req.headers.get("X-Test-Fault") == "http-error":
        raise HTTPException(503, "Simulated tool read failure")
    return s


@app.get("/health")
def health():
    with db() as c:
        c.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.post("/seed")
def seed(req: Request):
    admin(req)
    s = space(req)
    with db() as c, c.cursor() as cur:
        cur.executemany("INSERT INTO nimbus_domain.accounts VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                        [(s, a["tenant_id"], Jsonb(a)) for a in fixture["accounts"]])
        cur.executemany("INSERT INTO nimbus_domain.statuses VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                        [(s, a["service_id"], a["region"], Jsonb(a)) for a in fixture["service_statuses"]])
        cur.executemany("INSERT INTO nimbus_domain.tickets VALUES (%s,%s,%s,%s,NULL,%s) ON CONFLICT DO NOTHING",
                        [(s, a["ticket_id"], a["user_id"], a["tenant_id"], Jsonb(a)) for a in fixture["tickets"]])
    return {"space": s, "status": "seeded"}


def own_account(c, s, u):
    row = c.execute("SELECT data FROM nimbus_domain.accounts WHERE space=%s AND tenant_id=%s",
                    (s, u["tenant_id"])).fetchone()
    if row is None:
        raise HTTPException(404, "Account unavailable")
    return row[0]


@app.get("/account")
def account(req: Request, u: User) -> Account:
    s = read_space(req)
    with db() as c:
        return own_account(c, s, u)


def service_status(c, s, service_id, region):
    row = c.execute("SELECT data FROM nimbus_domain.statuses WHERE space=%s AND service_id=%s AND region=%s",
                    (s, service_id, region)).fetchone()
    if row is None:
        raise HTTPException(404, "Unknown service")
    return row[0]


@app.get("/status/{service_id}")
def status(req: Request, service_id: str, u: User) -> Status:
    s = read_space(req)
    with db() as c:
        return service_status(c, s, service_id, own_account(c, s, u)["region"])


@app.get("/tickets/{ticket_id}")
def get_ticket(req: Request, ticket_id: str, u: User) -> Ticket:
    s = read_space(req)
    with db() as c:
        row = c.execute("""
            SELECT data FROM nimbus_domain.tickets
            WHERE space=%s AND ticket_id=%s AND tenant_id=%s AND (user_id=%s OR %s)
        """, (s, ticket_id, u["tenant_id"], u["user_id"], u["role"] == "operator")).fetchone()
    if row is None:
        raise HTTPException(404, "Ticket unavailable")
    return row[0]


@app.post("/tickets")
def create_ticket(req: Request, body: NewTicket, u: User,
                  key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200)]) -> Ticket:
    if not match(os.getenv("DOMAIN_WRITE_KEY"), req.headers.get("X-Tool-Key", "")):
        raise HTTPException(403, "Write service key required")
    s = space(req)
    fields = body.model_dump()
    uid, tid = u["user_id"], u["tenant_id"]
    new = {**fields, "user_id": uid, "tenant_id": tid, "status": "open", "ticket_id": f"T-{uuid4().hex}"}
    with db() as c:
        old = c.execute("SELECT data FROM nimbus_domain.tickets WHERE space=%s AND user_id=%s AND idem_key=%s",
                        (s, uid, key)).fetchone()
        inserted = None
        if old is None:
            service_status(c, s, body.service_id, own_account(c, s, u)["region"])
            inserted = c.execute("""
                INSERT INTO nimbus_domain.tickets VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT (space,user_id,idem_key) DO NOTHING RETURNING data
            """, (s, new["ticket_id"], uid, tid, key, Jsonb(new))).fetchone()
            if inserted is None:
                old = c.execute("SELECT data FROM nimbus_domain.tickets WHERE space=%s AND user_id=%s AND idem_key=%s",
                                (s, uid, key)).fetchone()
        if old and any(old[0][field] != value for field, value in fields.items()):
            raise HTTPException(409, "Idempotency key already used with different ticket content")
    if inserted and s != "live" and req.headers.get("X-Test-Fault") == "lost-response":
        return Response(status_code=503, headers={"Content-Length": "1"})
    return (inserted or old)[0]


@app.get("/snapshot")
def snapshot(req: Request):
    admin(req)
    s = space(req)
    with db() as c:
        rows = c.execute("SELECT data, idem_key FROM nimbus_domain.tickets WHERE space=%s ORDER BY ticket_id",
                         (s,)).fetchall()
    return {"tickets": [row[0] for row in rows], "created": [row[0] for row in rows if row[1] is not None]}
