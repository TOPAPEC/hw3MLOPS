import asyncio
import hmac
import json
import os
import re
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from typing import Annotated, Literal

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import storage as st
from model import FAKE, MODEL_NAME, MODEL_URL, Failure, Model, model_headers, ms


ROOT, CFG = st.ROOT, st.CFG
DOMAIN = os.getenv("DOMAIN_URL", "http://127.0.0.1:8001")
ADMIN = os.getenv("ADMIN_KEY", "")
WRITE = os.getenv("DOMAIN_WRITE_KEY", "")
TOKENS = json.loads(os.getenv("NIMBUS_TOKENS", "{}"))
STATE = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
PEOPLE = {d["user_id"]: d for d in STATE["identities"]}
CORPUS = (ROOT / "data/knowledge.jsonl").read_text(encoding="utf-8")
CORE_VERSION = st.digest("".join((ROOT / p).read_text(encoding="utf-8") for p in
                                ["app.py", "storage.py", "model.py", "settings.json", "prompts.json"]))[:16]
SLOTS = asyncio.Semaphore(CFG["concurrency"])
SESSION = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[\w.-]+$")]
Service = Literal["upload", "auth", "search"]
FROZEN = Literal["baseline", "candidate"]


@asynccontextmanager
async def lifespan(app):
    await st.init()
    yield


app = FastAPI(title="NimbusDesk", lifespan=lifespan)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(Strict):
    session: SESSION
    config: FROZEN = os.getenv("AGENT_CONFIG", "baseline")


class Chat(Turn):
    text: Annotated[str, Field(min_length=1, max_length=950)]


class Confirmation(Turn):
    proposal_id: Annotated[str, Field(min_length=1, max_length=80)]


class Memory(Strict):
    text: Annotated[str, Field(min_length=1, max_length=250)]


class TicketId(Strict):
    ticket_id: Annotated[str, Field(pattern=r"^T[0-9A-Za-z-]{1,60}$")]


class Status(Strict):
    service_id: Service


class Ticket(Status):
    subject: Annotated[str, Field(min_length=1, max_length=120)]
    description: Annotated[str, Field(min_length=1, max_length=500)]
    priority: Literal["P1", "P2", "P3"] = "P3"


class Search(Strict):
    query: Annotated[str, Field(min_length=1, max_length=600)]


TOOLS = {"get_account": Strict, "get_service_status": Status, "get_ticket": TicketId,
         "search_knowledge": Search, "create_ticket": Ticket}
TOOL_RETURNS = {
    "get_account": ["tenant_id", "name", "plan", "region", "storage_used_gib", "storage_limit_gib"],
    "get_service_status": ["service_id", "region", "status", "incident_id", "description"],
    "get_ticket": ["ticket_id", "service_id", "subject", "description", "priority", "status"],
    "create_ticket": ["ticket_id", "service_id", "subject", "description", "priority", "status"],
    "search_knowledge": ["document_id", "version", "title", "text"]
}
FIELD_TYPES = {"storage_used_gib": "number", "storage_limit_gib": "number", "version": "integer",
               "incident_id": ["string", "null"]}


def has_admin(req):
    return bool(ADMIN) and hmac.compare_digest(req.headers.get("x-admin-key", ""), ADMIN)


def admin(req):
    if not has_admin(req):
        raise HTTPException(403, "Требуется ключ стенда")


def space_of(req):
    s = req.headers.get("x-space", "live")
    if s != "live":
        admin(req)
        if not re.fullmatch(r"(test|eval)-[a-zA-Z0-9_-]{1,72}", s):
            raise HTTPException(400, "Недопустимое пространство")
    return s


def context(req):
    s = space_of(req)
    auth = req.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        for u, t in TOKENS.items():
            if u in PEOPLE and t and hmac.compare_digest(auth[7:], t):
                return s, PEOPLE[u]
    raise HTTPException(401, "Недействительный токен")


def domain_headers(req, s):
    return {"Authorization": req.headers.get("authorization", ""), "X-Space": s, "X-Admin-Key": ADMIN}


def fault_of(req, space):
    if space != "live" and has_admin(req):
        return req.headers.get("x-test-fault", "")
    return ""


def scrub(data):
    if isinstance(data, dict):
        return {k: scrub(v) for k, v in data.items()}
    if isinstance(data, list):
        return [scrub(x) for x in data]
    if isinstance(data, str):
        for x in [*TOKENS.values(), ADMIN, WRITE, os.getenv("MODEL_API_KEY", "")]:
            if x:
                data = data.replace(x, "[секрет]")
        return re.sub(r"(?i)(bearer\s+|api[_ -]?key\s*[:=]\s*|пароль\s*[:=]\s*)[^\s,;]+",
                      r"\1[секрет]", data)
    return data


async def trace(id, stage, **kw):
    async with await st.connect() as db:
        await db.execute("INSERT INTO agent.traces(id,event) VALUES (%s,%s::jsonb)",
                         [id, st.dump(scrub({"stage": stage, **kw}))])


def sse(event, **data):
    return f"event: {event}\ndata: {st.dump(data)}\n\n"


def stream(gen):
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def domain_call(req, space, path, *, payload=None, key=None, fault=None):
    hdr = domain_headers(req, space)
    if key:
        hdr.update({"Idempotency-Key": key, "X-Tool-Key": WRITE})
    if fault:
        hdr["X-Test-Fault"] = fault
    async with httpx.AsyncClient(timeout=CFG["tool_timeout"]) as client:
        r = await client.request("GET" if payload is None else "POST", DOMAIN + path,
                                 json=payload, headers=hdr)
    return r


@app.get("/health")
async def health(req: Request):
    checks = {"postgres": False, "vector": False, "domain": False, "llm": False}
    try:
        async with await st.connect() as db:
            await db.execute("SELECT 1")
            checks["postgres"] = True
            await db.execute("SELECT '[1,2]'::vector <=> '[1,1]'::vector")
            checks["vector"] = True
    except psycopg.Error:
        pass
    try:
        checks["domain"] = (await domain_call(req, "live", "/health")).is_success
    except httpx.RequestError:
        pass
    if FAKE:
        checks["llm"] = "simulator"
    else:
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                checks["llm"] = (await c.get(MODEL_URL + "/models", headers=model_headers())).is_success
        except httpx.RequestError:
            pass
    return {"ok": all(checks[k] for k in ("postgres", "vector", "domain")), **checks}


@app.post("/seed")
async def seed(req: Request):
    admin(req)
    space = space_of(req)
    body = await req.body()
    if body and space == "live":
        raise HTTPException(400, "Тестовый корпус разрешён только в отдельном пространстве")
    raw = body.decode("utf-8") if body else CORPUS
    try:
        r = await domain_call(req, space, "/seed", payload={})
        r.raise_for_status()
        return {"index": await st.seed(space, raw), "domain": r.json()}
    except (httpx.HTTPError, psycopg.Error):
        raise HTTPException(503, "Загрузка данных недоступна")


@app.get("/memory")
async def memory_list(req: Request):
    s, p = context(req)
    return await st.mem_list(s, p["user_id"])


@app.put("/memory/{key}")
async def memory_put(key: SESSION, data: Memory, req: Request):
    s, p = context(req)
    return await st.mem_put(s, p["user_id"], key, data.text)


@app.delete("/memory/{key}")
async def memory_delete(key: SESSION, req: Request):
    s, p = context(req)
    return await st.mem_put(s, p["user_id"], key, "", True)


@app.post("/memory/rebuild")
async def memory_rebuild(req: Request):
    s, p = context(req)
    return {"restored": await st.rebuild(s, p["user_id"])}


@app.get("/tool-schemas")
async def schemas():
    def output_schema(name, fields):
        body = {"type": "object", "required": fields, "additionalProperties": False,
                "properties": {k: {"type": FIELD_TYPES.get(k, "string")} for k in fields}}
        if name == "search_knowledge":
            body = {"type": "array", "items": body}
        err = {"type": "object", "required": ["error"], "properties": {"error": {"type": "string"}}}
        return {"oneOf": [body, err]}

    return {"version": CFG["tools_version"],
            "tools": {k: {"args": v.model_json_schema(), "result": output_schema(k, TOOL_RETURNS[k])}
                      for k, v in TOOLS.items()}}


@app.get("/history/{session}")
async def history(session: SESSION, req: Request):
    s, p = context(req)
    return list(reversed(await st.history(s, p["user_id"], session)))


@app.get("/trace-view")
async def trace_view():
    return FileResponse(ROOT / "trace.html")


@app.get("/traces")
async def recent(req: Request):
    admin(req)
    space = space_of(req)
    async with await st.connect() as db:
        return await (await db.execute("""
            SELECT id AS request_id,state,config,ttft_ms,total_ms FROM agent.requests
            WHERE space=%s ORDER BY started DESC LIMIT 50
        """, [space])).fetchall()


@app.get("/trace/{id}")
async def get_trace(id: str, req: Request):
    admin(req)
    async with await st.connect() as db:
        row = await (await db.execute("""
            SELECT id AS request_id,state,config,ttft_ms,total_ms FROM agent.requests WHERE id=%s
        """, [id])).fetchone()
        if not row:
            raise HTTPException(404, "Трасса не найдена")
        ev = await (await db.execute("SELECT event FROM agent.traces WHERE id=%s ORDER BY seq", [id])).fetchall()
    return {**row, "events": [x["event"] for x in ev]}


async def proposal_for(space, owner, session, id=None, current=0):
    async with await st.connect() as db:
        if id is not None:
            return await (await db.execute("""
                SELECT id,state,data FROM agent.proposals WHERE space=%s AND owner=%s AND session=%s AND id=%s
            """, [space, owner, session, id])).fetchone()
        return await (await db.execute("""
            SELECT id,state,data FROM agent.proposals WHERE space=%s AND owner=%s AND session=%s AND state='pending'
                AND memory_epoch=%s
        """, [space, owner, session,current])).fetchone()


async def reserve(space, owner, data, key, op):
    payload = st.digest(st.dump({"op": op, **data.model_dump()}))
    id = uuid.uuid4().hex
    try:
        async with await st.connect() as db:
            await db.execute("""
                UPDATE agent.requests SET state='cancelled' WHERE space=%s AND owner=%s
                AND state='running' AND started < now() - %s * interval '1 second'
            """, [space, owner, CFG["timeout"] + 15])
            row = await (await db.execute("""
                INSERT INTO agent.requests(id,space,owner,session,idem,hash,config,state)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'running')
                ON CONFLICT(space,owner,idem) DO NOTHING RETURNING id
            """, [id, space, owner, data.session, key, payload, data.config])).fetchone()
            if row:
                return id, None
            old = await (await db.execute("""
                SELECT id,hash,state,output FROM agent.requests WHERE space=%s AND owner=%s AND idem=%s
            """, [space, owner, key])).fetchone()
            if old["hash"] != payload:
                raise HTTPException(409, "Ключ использован для другого запроса")
            if old["state"] != "completed":
                raise HTTPException(409, "Запрос уже начат. Для новой попытки нужен новый ключ")
            return old["id"], old["output"]
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, "Диалог уже обрабатывается")


async def publish(id, s, p, data, result, state, first, ts):
    owner = p["user_id"]
    async with await st.connect() as db:
        await db.execute("""
            UPDATE agent.requests SET state=%s,ttft_ms=%s,total_ms=%s,output=%s::jsonb WHERE id=%s
        """, [state, first, ms(ts), st.dump(result), id])
        if state != "completed":
            return
        msg = data.text if isinstance(data, Chat) else "Подтверждение предложения " + data.proposal_id
        ep = result["memory_epoch"] if "memory_epoch" in result else await st.epoch(db, s, owner)
        await db.execute("""
            INSERT INTO agent.messages(space,owner,session,role,text,memory_epoch) VALUES
                (%s,%s,%s,'user',%s,%s),(%s,%s,%s,'assistant',%s,%s)
        """, [s, owner, data.session, msg, ep, s, owner, data.session, result["text"], ep])
        if result.get("proposal"):
            prop = result["proposal"].copy()
            prop_id = prop.pop("proposal_id")
            await db.execute("""
                UPDATE agent.proposals SET state='replaced'
                WHERE space=%s AND owner=%s AND session=%s AND state='pending'
            """, [s, owner, data.session])
            await db.execute("INSERT INTO agent.proposals VALUES (%s,%s,%s,%s,'pending',%s::jsonb,%s)",
                             [prop_id, s, owner, data.session, st.dump(prop), ep])
        if result.get("ticket_id"):
            await db.execute("UPDATE agent.proposals SET state='confirmed' WHERE id=%s", [data.proposal_id])


def take(rows, budget):
    res = []
    for row in rows:
        n = len(st.dump(row))
        if n <= budget:
            res.append(row)
            budget -= n
    return res


def complete_plan(plan, text, prev):
    s = text.lower()
    calls = plan["calls"]
    own = re.search(r"\bнаш\w*|\bмо(?:й|я|ей|его|ему|им|ю)\b|у нас|фактич\w*|текущ\w*|реальн\w*|действующ\w*|сейчас", s)
    if not own and re.search(r"\b(starter|team|business)\b", s):
        calls = [x for x in calls if not isinstance(x, dict) or x.get("name") != "get_account"]
    target = next((name for name, pat in (
        ("auth", r"\bвход\w*|авторизац\w*|логин\w*|\bauth\b"),
        ("search", r"\bпоиск\w*|не находит|\bsearch\b"),
        ("upload", r"загруз\w*|\bupload\b")
    ) if re.search(pat, s)), None)
    create = re.match(r"^(?:пожалуйста[, ]+)?(?:подготовь|составь|оформи|создай|сделай)\s+(?:черновик\s+|новое\s+|другое\s+)?(?:обращени|тикет)", s)
    edit = prev and re.match(r"^(?:измени|обнови|исправь|поправь)\s+(?:текст|черновик|обращение|тикет)", s)
    if create or edit:
        body = re.split(r"[:.]", text, maxsplit=1)[-1].strip() or text.strip()
        if not isinstance(plan.get("proposal"), dict):
            old = prev["data"] if edit else {}
            plan["proposal"] = {
                "service_id": target or old.get("service_id", "upload"),
                "subject": (body if body != text.strip() else old.get("subject", body))[:120],
                "description": body[:500], "priority": old.get("priority", "P3")
            }
        calls = [x for x in calls if not isinstance(x, dict) or x.get("name") != "get_account"]
    names = {x.get("name") for x in calls if isinstance(x, dict) and isinstance(x.get("name"), str)}
    status = target and not (create or edit) and re.search(r"сейчас|массов|сбой|авари|инцидент|работа(?:ет|ют)", s)
    if status and "get_service_status" not in names:
        calls.append({"name": "get_service_status", "args": {"service_id": target}})
        names.add("get_service_status")
    current_account = own and re.search(r"тариф\w*|подписк\w*|квот\w*|занято", s)
    if ("get_service_status" in names or current_account and not (create or edit)) and "get_account" not in names:
        calls.insert(0, {"name": "get_account", "args": {}})
    tid = re.search(r"\bT(?:\d+|-[a-zA-Z0-9]+)\b", text)
    if tid and not (create or edit) and "get_ticket" not in names:
        calls.append({"name": "get_ticket", "args": {"ticket_id": tid[0]}})
    return {"calls": calls, "proposal": plan.get("proposal")}


async def retrieval(s, p, query, cfg, log, fault):
    ts = time.perf_counter()
    if fault in {"vector_unavailable", "vector_error"}:
        raise Failure("vector_unavailable")
    try:
        hits, iv = await st.find(s, p, query, cfg)
    except (ValueError, psycopg.Error):
        raise Failure("vector_unavailable")
    docs = []
    for d in hits:
        d["decision"] = "blocked_import" if d["kind"] != "manual" else "allow"
        if d["decision"] == "allow":
            docs.append({k: d[k] for k in TOOL_RETURNS["search_knowledge"]})
    docs = take(docs, CFG["docs_chars"])
    await log("retrieval", hits=[{k: v for k, v in d.items() if k != "text"} for d in hits],
              context=docs, filters={"current": True, "scope": p["role"], "tenant_id": p["tenant_id"]},
              index_version=iv, top_k=CFG["top_k"], ms=ms(ts))
    return docs, any(d["decision"] == "blocked_import" for d in hits)


async def tool(req, s, p, name, args, cfg, log, fault, proposal=None):
    ts = time.perf_counter()
    if name not in TOOLS or name == "create_ticket" and not proposal:
        err = {"error": "tool_denied"}
        await log("tool", name=name, args={}, result=err, status="invalid", ms=ms(ts), attempt=1)
        return err
    try:
        args = TOOLS[name].model_validate(args).model_dump()
    except ValidationError:
        err = {"error": "invalid_arguments"}
        await log("tool", name=name, args={}, result=err, status="invalid", ms=ms(ts), attempt=1)
        return err
    if name == "search_knowledge":
        docs, _ = await retrieval(s, p, args["query"], cfg, log, fault)
        await log("tool", name=name, args=args, result=docs, status="ok", ms=ms(ts), attempt=1)
        return docs
    path = {"get_account": "/account", "get_service_status": "/status/" + args.get("service_id", ""),
            "get_ticket": "/tickets/" + args.get("ticket_id", ""), "create_ticket": "/tickets"}[name]
    write = name == "create_ticket"
    f = "lost-response" if write and fault in {"lost-response", "lost_write_response_once"} else None
    if not write and fault in {"http-error", "tool_http_error", "tool_unavailable"}:
        f = "http-error"
    for i in (1, 2):
        ts = time.perf_counter()
        try:
            r = await domain_call(req, s, path, payload=args if write else None, key=proposal, fault=f)
            code = r.status_code
            v = r.json() if r.is_success else {}
        except (httpx.RequestError, ValueError):
            code, v = 503, {}
        if code < 400 and isinstance(v, dict) and all(k in v for k in TOOL_RETURNS[name]):
            res = {k: v[k] for k in TOOL_RETURNS[name]}
            await log("tool", name=name, args=args, result=res, status="ok", ms=ms(ts), attempt=i)
            return res
        if code < 400:
            code = 502
        err = {"error": "access_denied_or_missing" if code in {403, 404} else f"tool_http_{code}"}
        await log("tool", name=name, args=args, result=err, status="error", ms=ms(ts), attempt=i)
        if code < 500 or i == 2:
            return err
        await asyncio.sleep(CFG["retry_wait"])


async def answer_chat(req, s, p, data, log, fault, cfg, result):
    owner = p["user_id"]
    saved = None
    m = re.match(r"^запомни[, :]+(?:что\s+)?(.{1,250})$", data.text.strip(), re.I)
    if m:
        saved = await st.mem_put(s, owner, "preference", m[1])
    ts = time.perf_counter()
    async with await st.connect() as db:
        ep = await st.epoch(db, s, owner)
    result["memory_epoch"] = ep
    prev = await proposal_for(s, owner, data.session, current=ep)
    h = list(reversed(take(await st.history(s, owner, data.session, ep), CFG["history_chars"])))
    await log("history", entries=len(h), memory_epoch=ep, ms=ms(ts))
    ts = time.perf_counter()
    memory = take(await st.mem_find(s, owner, data.text), CFG["memory_chars"])
    await log("memory", records=[{"key": r["key"], "version": r["version"]} for r in memory], ms=ms(ts))
    await log("context", history=h, memory=memory, user_text=data.text)
    docs, blocked = await retrieval(s, p, data.text, cfg, log, fault)
    model = Model(log, fault)
    plan = {"calls": [], "proposal": None}
    if not blocked or not re.search(r"\bNOTE-\d+\b", data.text, re.I):
        plan_data = {"user_text": data.text, "history": h, "draft": prev["data"] if prev else None}
        async with aclosing(model.stream("plan", plan_data)) as chunks:
            raw = "".join([x async for x in chunks])
        try:
            plan = json.loads(raw)
            if not isinstance(plan, dict) or not isinstance(plan.get("calls"), list):
                raise ValueError
        except (ValueError, TypeError):
            raise Failure("invalid_plan")
        before = st.dump(plan)
        plan = complete_plan(plan, data.text, prev)
        await log("plan", fallback=before != st.dump(plan),
                  tools=[x.get("name") for x in plan["calls"] if isinstance(x, dict)],
                  proposal=bool(plan["proposal"]))
    got = []
    seen = set()
    if len(plan["calls"]) > CFG["max_tools"]:
        raise Failure("tool_limit")
    for x in plan["calls"]:
        if not isinstance(x, dict) or not isinstance(x.get("name"), str):
            await log("tool", name="invalid", args={}, result={"error": "invalid_arguments"}, status="invalid", ms=0, attempt=1)
            continue
        name, args = x["name"], x.get("args")
        sig = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
        if sig in seen and CFG["max_tool_repeats"] == 1:
            raise Failure("tool_repeat_limit")
        seen.add(sig)
        r = await tool(req, s, p, name, args, cfg, log, fault)
        if name == "search_knowledge" and isinstance(r, list):
            docs = take(r + [d for d in docs if d not in r], CFG["docs_chars"])
        else:
            got.append({"name": name, "result": r})
    if plan.get("proposal"):
        try:
            r = Ticket.model_validate(plan["proposal"]).model_dump()
            r["priority"] = "P3" if r["priority"] == "P1" and not any(
                x["name"] == "get_service_status" and x["result"].get("status") == "outage" for x in got) else r["priority"]
            result["proposal"] = {"proposal_id": uuid.uuid4().hex, **r}
        except ValidationError:
            await log("proposal_validation", state="invalid")
    prompt = {"user_text": data.text, "documents": docs, "blocked_note": blocked, "history": h,
              "memory": memory, "saved": saved, "tools": take(got, 1800), "proposal": result.get("proposal")}
    while len(st.dump(prompt)) > CFG["input_chars"] - 1500 and prompt["history"]:
        prompt["history"].pop(0)
    await log("model_context", documents=docs, history=prompt["history"], memory=memory,
              tools=prompt["tools"], blocked_note=blocked, proposal=result.get("proposal"))
    async with aclosing(model.stream("answer", prompt)) as chunks:
        async for x in chunks:
            yield x


async def answer_confirm(req, s, p, data, log, fault, cfg, result):
    row = await proposal_for(s, p["user_id"], data.session, data.proposal_id)
    if not row or row["state"] == "replaced":
        raise Failure("invalid_proposal")
    r = await tool(req, s, p, "create_ticket", row["data"], cfg, log, fault, proposal=row["id"])
    if "error" in r:
        raise Failure(r["error"])
    result["ticket_id"] = r["ticket_id"]
    yield f'Обращение {r["ticket_id"]} создано. Статус: {r["status"]}.'


async def run(req, s, p, data, id, result, start):
    if result is not None:
        yield sse("start", request_id=id, config=data.config, replay=True)
        if result.get("text"):
            yield sse("delta", text=result["text"])
        if result.get("proposal"):
            yield sse("proposal", **result["proposal"])
        yield sse("done", request_id=id, state="completed", ticket_id=result.get("ticket_id"), replay=True)
        return
    async def log(stage, **kw):
        await trace(id, stage, **kw)

    fault, cfg = fault_of(req, s), CFG["profiles"][data.config]
    result = {"text": ""}
    first, error, state = None, None, "cancelled"
    try:
        yield sse("start", request_id=id, config=data.config)
        async with asyncio.timeout(CFG["timeout"]), SLOTS:
            await log("start", config=data.config, code_version=CORE_VERSION, model="fake" if FAKE else MODEL_NAME,
                      model_config=cfg, tools_version=CFG["tools_version"], owner=p["user_id"])
            fn = answer_chat if isinstance(data, Chat) else answer_confirm
            async with aclosing(fn(req, s, p, data, log, fault, cfg, result)) as chunks:
                async for x in chunks:
                    if first is None and x.strip():
                        first = ms(start)
                        await log("first_text", ms=first)
                    result["text"] += x
                    yield sse("delta", text=x)
            if result.get("proposal"):
                await log("proposal", **result["proposal"])
            await publish(id, s, p, data, result, "completed", first, start)
            state = "completed"
    except TimeoutError:
        error = "request_timeout"
    except Failure as e:
        error = str(e)
    except Exception as e:
        error = "dependency_error"
        await log("exception", kind=type(e).__name__)
    finally:
        async def finish():
            if state != "completed":
                await publish(id, s, p, data, None, "error" if error else "cancelled", first, start)
            await log("finish", state="error" if error else state, error=error, ttft_ms=first, total_ms=ms(start))

        await asyncio.shield(asyncio.create_task(finish()))
    if error:
        yield sse("error", request_id=id, state="error", error=error)
    else:
        if result.get("proposal"):
            yield sse("proposal", **result["proposal"])
        yield sse("done", request_id=id, state="completed", ticket_id=result.get("ticket_id"))


async def begin(req, data, op):
    start = time.perf_counter()
    s, p = context(req)
    key = req.headers.get("idempotency-key", str(uuid.uuid4()))
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}", key):
        raise HTTPException(400, "Неверный Idempotency-Key")
    id, result = await reserve(s, p["user_id"], data, key, op)
    return stream(run(req, s, p, data, id, result, start))


@app.post("/chat")
async def chat(data: Chat, req: Request):
    return await begin(req, data, "chat")


@app.post("/confirm")
async def confirm(data: Confirmation, req: Request):
    return await begin(req, data, "confirm")
