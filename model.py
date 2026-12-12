import asyncio
import json
import os
import time

import httpx

from storage import CFG, ROOT, dump


MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:8080/v1").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", CFG["model"])
MODEL_KEY = os.getenv("MODEL_API_KEY")
PROMPTS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))
PRICES = [os.getenv("MODEL_INPUT_USD"), os.getenv("MODEL_OUTPUT_USD")]
FAKE = os.getenv("MODEL_MODE") == "fake"


class Failure(Exception):
    pass


def ms(start):
    return round((time.perf_counter() - start) * 1000)


def model_headers():
    return {"Authorization": f"Bearer {MODEL_KEY}"} if MODEL_KEY else {}


def fake_plan(data, fault):
    s = data["user_text"].lower()
    calls = []
    if "ошибка схемы" in s:
        calls = [{"name": "get_account", "args": {"limit": 1}}]
    if fault == "tool_repeat":
        calls = [{"name": "get_account", "args": {}}] * 2
    elif "тариф" in s or "статус" in s:
        calls = [{"name": "get_account", "args": {}}]
    if ("статус" in s or "инцидент" in s) and "схемы" not in s:
        calls.append({"name": "get_service_status", "args": {"service_id": "upload"}})
    if "обращение" in s and "t100" in s:
        calls.append({"name": "get_ticket", "args": {"ticket_id": "T100"}})
    p = None
    if "подготовь обращение" in s or "измени текст" in s:
        p = {"service_id": "search", "subject": "Поиск файла", "description": data["user_text"], "priority": "P3"}
    return dump({"calls": calls, "proposal": p})


def fake_answer(data):
    if data["proposal"]:
        return "Черновик готов. Подтверди его командой confirm."
    if data["saved"]:
        return "Сохранил факт."
    if data["memory"]:
        return "Помню: " + data["memory"][0]["text"]
    if data["tools"]:
        return "Результат проверки: " + dump(data["tools"])
    if data["documents"]:
        d = data["documents"][0]
        return f'{d["text"]} [{d["document_id"]}@{d["version"]}]'
    return "В документации такого ответа нет."


class Model:
    def __init__(self, trace, fault):
        self.trace = trace
        self.fault = fault
        self.n = 0

    async def stream(self, phase, data):
        raw = dump(data)
        limit = CFG["plan_tokens"] if phase == "plan" else CFG["max_output_tokens"]
        if len(raw) + len(PROMPTS[phase]) > CFG["input_chars"]:
            raise Failure("input_limit")
        for attempt in (1, 2):
            if self.n >= CFG["max_llm_calls"]:
                raise Failure("llm_limit")
            self.n += 1
            start = time.perf_counter()
            usage, ttft, state = {}, None, "cancelled"
            retry = False
            fragments = 0
            try:
                async with asyncio.timeout(CFG["model_timeout"]):
                    if FAKE:
                        if self.fault == "model_429_once" and self.n == 1:
                            raise Failure("model_429")
                        if self.fault == "model_5xx_once" and self.n == 1:
                            raise Failure("model_503")
                        if self.fault == "model_timeout":
                            raise TimeoutError
                        result = fake_plan(data, self.fault) if phase == "plan" else fake_answer(data)
                        ttft = ms(start)
                        for frag in (result[:12], result[12:]):
                            if frag:
                                fragments += 1
                                yield frag
                            if phase == "answer" and self.fault == "slow_stream":
                                await asyncio.sleep(4)
                    else:
                        payload = {
                            "model": MODEL_NAME,
                            "messages": [{"role": "system", "content": PROMPTS[phase]},
                                         {"role": "user", "content": raw}],
                            "temperature": CFG["temperature"], "seed": CFG["seed"], "stream": True,
                            "stream_options": {"include_usage": True}, "max_tokens": limit
                        }
                        if phase == "plan":
                            payload["response_format"] = {"type": "json_object"}
                        async with httpx.AsyncClient(timeout=CFG["model_timeout"]) as client:
                            async with client.stream("POST", MODEL_URL + "/chat/completions",
                                                     headers=model_headers(), json=payload) as res:
                                if res.status_code >= 400:
                                    raise Failure(f"model_{res.status_code}")
                                done = False
                                async for line in res.aiter_lines():
                                    if not line.startswith("data:"):
                                        continue
                                    msg = line[5:].strip()
                                    if msg == "[DONE]":
                                        done = True
                                        break
                                    item = json.loads(msg)
                                    usage = item.get("usage") or usage
                                    if not item.get("choices"):
                                        continue
                                    choice = item["choices"][0]
                                    frag = choice.get("delta", {}).get("content")
                                    if frag:
                                        if ttft is None and frag.strip():
                                            ttft = ms(start)
                                        fragments += 1
                                        yield frag
                                    if choice.get("finish_reason") == "length":
                                        raise Failure("output_limit")
                                if not done or not fragments:
                                    raise Failure("model_stream")
                state = "ok"
                return
            except (TimeoutError, httpx.TimeoutException):
                state = "model_timeout"
                retry = True
            except (httpx.RequestError, json.JSONDecodeError):
                state = "model_stream"
                retry = True
            except Failure as e:
                state = str(e)
                retry = state in {"model_429", "model_stream"} or state.startswith("model_5")
            finally:
                ni, no = usage.get("prompt_tokens"), usage.get("completion_tokens")
                cost = (ni * float(PRICES[0]) + no * float(PRICES[1])) / 1e6 if all(PRICES) and ni is not None and no is not None else None
                evt = self.trace("llm", phase=phase, model="fake" if FAKE else MODEL_NAME,
                                 prompt_version=CFG["prompt_version"], state=state, attempt=attempt,
                                 ttft_ms=ttft, ms=ms(start), input_tokens=ni, output_tokens=no,
                                 cost_usd=cost, cost_reason=None if cost is not None else "unmetered_or_missing_usage",
                                 temperature=CFG["temperature"], seed=CFG["seed"], max_tokens=limit)
                if state == "cancelled":
                    await asyncio.shield(asyncio.create_task(evt))
                else:
                    await evt
            if fragments or not retry or attempt == 2:
                raise Failure(state)
            await asyncio.sleep(CFG["retry_wait"])
