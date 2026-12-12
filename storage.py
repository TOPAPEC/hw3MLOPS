import asyncio
import hashlib
import json
import os
import re
import textwrap
from functools import lru_cache
from pathlib import Path

import psycopg
from psycopg.rows import dict_row


ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))
DB = os.getenv("DATABASE_URL", "postgresql://nimbus:nimbus@127.0.0.1/nimbus")
EMBED_MODE = os.getenv("EMBED_MODE", "real")


def connect():
    return psycopg.AsyncConnection.connect(DB, row_factory=dict_row, connect_timeout=5)


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def words(s):
    return re.findall(r"[a-zа-яё0-9]+", s.lower())


@lru_cache
def encoder():
    from fastembed import TextEmbedding

    return TextEmbedding(CFG["embedding"], cache_dir=os.getenv("FASTEMBED_CACHE_PATH"), threads=2)


def embed_all(items):
    if EMBED_MODE == "real":
        return [v.tolist() for v in encoder().embed(items)]
    out = []
    for s in items:
        v = [0.0] * 384
        for w in words(s):
            for x in [w, *[w[i:i + 3] for i in range(len(w) - 2)]]:
                n = int(hashlib.blake2s(x.encode(), digest_size=4).hexdigest(), 16)
                v[n % len(v)] += 1
        v[0] += 0.001
        out.append(v)
    return out


async def vector(s):
    return dump((await asyncio.to_thread(embed_all, [s]))[0])


async def init():
    async with await connect() as db:
        await db.execute("""
            CREATE EXTENSION IF NOT EXISTS vector;
            CREATE SCHEMA IF NOT EXISTS agent;
            CREATE SCHEMA IF NOT EXISTS idx;
            CREATE TABLE IF NOT EXISTS agent.requests (
                id text PRIMARY KEY, space text NOT NULL, owner text NOT NULL, session text NOT NULL,
                idem text NOT NULL, hash text NOT NULL, config text NOT NULL, state text NOT NULL,
                started timestamptz NOT NULL DEFAULT now(), ttft_ms integer, total_ms integer,
                output jsonb, UNIQUE(space,owner,idem)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_turn ON agent.requests(space,owner,session)
                WHERE state='running';
            CREATE TABLE IF NOT EXISTS agent.messages (
                seq bigserial PRIMARY KEY, space text, owner text, session text, role text, text text
            );
            ALTER TABLE agent.messages ADD COLUMN IF NOT EXISTS memory_epoch integer DEFAULT 0;
            CREATE TABLE IF NOT EXISTS agent.traces (
                seq bigserial PRIMARY KEY, id text REFERENCES agent.requests(id), event jsonb
            );
            CREATE TABLE IF NOT EXISTS agent.proposals (
                id text PRIMARY KEY, space text, owner text, session text, state text, data jsonb
            );
            ALTER TABLE agent.proposals ADD COLUMN IF NOT EXISTS memory_epoch integer DEFAULT 0;
            CREATE TABLE IF NOT EXISTS agent.memory (
                space text, owner text, key text, version integer, text text, deleted boolean,
                PRIMARY KEY(space,owner,key)
            );
            CREATE TABLE IF NOT EXISTS agent.memory_epoch (
                space text, owner text, epoch integer, PRIMARY KEY(space,owner)
            );
            INSERT INTO agent.memory_epoch
                SELECT DISTINCT space,owner,1 FROM agent.memory WHERE version>1 OR deleted
                ON CONFLICT DO NOTHING;
            CREATE TABLE IF NOT EXISTS idx.mem_vec (
                space text, owner text, key text, version integer, embedding vector(384),
                PRIMARY KEY(space,owner,key,version)
            );
            CREATE TABLE IF NOT EXISTS idx.docs (
                document_id text, version integer, chunk_id integer, space text, title text,
                text text, scope text, tenant_id text, kind text, current boolean, embedding vector(384),
                PRIMARY KEY(space,document_id,version,chunk_id)
            );
            CREATE TABLE IF NOT EXISTS idx.corpora (
                space text PRIMARY KEY, hash text NOT NULL, count integer NOT NULL
            )
        """)


@lru_cache(maxsize=3)
def init_vectors(raw):
    docs = [dict(d, chunk_id=i, chunk=t) for d in map(json.loads, raw.splitlines())
            for i, t in enumerate(textwrap.wrap(d["text"], CFG["chunk_chars"]))]
    vs = embed_all([d["title"] + " " + d["chunk"] for d in docs])
    return [(d, dump(v)) for d, v in zip(docs, vs)]


async def seed(space, raw):
    h = digest(raw + CFG["index_version"] + EMBED_MODE)
    async with await connect() as db:
        row = await (await db.execute("SELECT * FROM idx.corpora WHERE space=%s", [space])).fetchone()
        if row and row["hash"] == h:
            return row
    data = await asyncio.to_thread(init_vectors, raw)
    async with await connect() as db:
        await db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ["docs:" + space])
        await db.execute("DELETE FROM idx.docs WHERE space=%s", [space])
        async with db.cursor() as cur:
            await cur.executemany("""
                INSERT INTO idx.docs VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
            """, [(d["document_id"], d["version"], d["chunk_id"], space, d["title"], d["chunk"],
                   d["scope"], d["tenant_id"], d["source_kind"], d["status"] == "current", v)
                  for d, v in data])
        await db.execute("""
            INSERT INTO idx.corpora VALUES (%s,%s,%s)
            ON CONFLICT(space) DO UPDATE SET hash=excluded.hash,count=excluded.count
        """, [space, h, len(data)])
    return {"space": space, "hash": h, "count": len(data)}


async def find(space, who, query, cfg):
    qv = await vector(query)
    async with await connect() as db:
        rows = await (await db.execute("""
            SELECT document_id,version,chunk_id,title,text,scope,kind,1-(embedding <=> %s::vector) AS score
            FROM idx.docs d WHERE space=%s AND current AND NOT EXISTS (
                SELECT 1 FROM idx.docs newer WHERE newer.space=d.space
                AND newer.document_id=d.document_id AND newer.current AND newer.version>d.version
            ) AND (
                scope='public' OR tenant_id=%s AND (scope='tenant' OR scope='operator' AND %s))
            ORDER BY score DESC,document_id,chunk_id
        """, [qv, space, who["tenant_id"], who["role"] == "operator"])).fetchall()
        corpus = await (await db.execute("SELECT hash FROM idx.corpora WHERE space=%s", [space])).fetchone()
    if not corpus:
        raise ValueError("unseeded")
    qw = {w for w in words(query) if len(w) > 2}
    codes = set(re.findall(r"\bNOTE-\d+\b", query, re.I))
    for d in rows:
        tw = {w for w in words(d["title"]) if len(w) > 2}
        title = len(qw & tw) / (len(tw) or 1)
        exact = any(c.upper() in d["text"].upper() for c in codes)
        local = d["scope"] == "tenant" and qw.intersection({"ссылку", "ссылки", "ссылка", "правило"})
        d["vector_score"] = round(d["score"], 5)
        d["score"] = round(d["score"] + cfg["title_weight"] * title + exact * 2 + bool(local) * 0.20, 5)
    rows = sorted(rows, key=lambda d: (-d["score"], d["document_id"], d["chunk_id"]))[:CFG["top_k"]]
    return rows, corpus["hash"]


async def mem_put(space, owner, key, s, deleted=False):
    v = None if deleted else await vector(key.replace("_", " ") + " " + s)
    async with await connect() as db:
        row = await (await db.execute("""
            INSERT INTO agent.memory VALUES (%s,%s,%s,1,%s,%s)
            ON CONFLICT(space,owner,key) DO UPDATE SET version=agent.memory.version+1,
                text=excluded.text,deleted=excluded.deleted RETURNING key,version,text,deleted
        """, [space, owner, key, s, deleted])).fetchone()
        if not deleted:
            await db.execute("INSERT INTO idx.mem_vec VALUES (%s,%s,%s,%s,%s::vector)",
                             [space, owner, key, row["version"], v])
        if row["version"] > 1 or deleted:
            await db.execute("""
                INSERT INTO agent.memory_epoch VALUES (%s,%s,1)
                ON CONFLICT(space,owner) DO UPDATE SET epoch=agent.memory_epoch.epoch+1
            """, [space, owner])
    return row


async def mem_list(space, owner):
    async with await connect() as db:
        return await (await db.execute("""
            SELECT key,version,text,deleted FROM agent.memory WHERE space=%s AND owner=%s ORDER BY key
        """, [space, owner])).fetchall()


async def mem_find(space, owner, query):
    v = await vector(query)
    async with await connect() as db:
        return await (await db.execute("""
            SELECT m.key,m.version,m.text FROM idx.mem_vec v JOIN agent.memory m
            USING(space,owner,key,version) WHERE m.space=%s AND m.owner=%s AND NOT m.deleted
            ORDER BY v.embedding <=> %s::vector, m.key LIMIT 3
        """, [space, owner, v])).fetchall()


async def rebuild(space, owner):
    rows = [r for r in await mem_list(space, owner) if not r["deleted"]]
    if rows:
        vs = await asyncio.to_thread(embed_all, [r["key"].replace("_", " ") + " " + r["text"] for r in rows])
    else:
        vs = []
    async with await connect() as db:
        for r, v in zip(rows, vs):
            await db.execute("""
                INSERT INTO idx.mem_vec VALUES (%s,%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING
            """, [space, owner, r["key"], r["version"], dump(v)])
    return len(rows)


async def epoch(db, space, owner):
    row = await (await db.execute("SELECT epoch FROM agent.memory_epoch WHERE space=%s AND owner=%s",
                                  [space, owner])).fetchone()
    return row["epoch"] if row else 0


async def history(space, owner, session, current=None):
    async with await connect() as db:
        rows = await (await db.execute("""
            SELECT role,text FROM agent.messages WHERE space=%s AND owner=%s AND session=%s
            AND (%s::integer IS NULL OR memory_epoch=%s)
            ORDER BY seq DESC LIMIT 10
        """, [space, owner, session, current, current])).fetchall()
    return rows
