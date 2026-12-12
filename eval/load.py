import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import time
from uuid import uuid4

from .core import API, ROOT, dump_line, numbers, save


MIX = (
    ("alice", "Сколько версий файла сохраняется на Team?"),
    ("boris", "Вход в нашем регионе сейчас работает?"),
    ("alice", "Что в моей организации разрешено вместо публичных ссылок?"),
    ("olga", "Какой статус у T101?"),
    ("alice", "Какой предельный размер одного файла на Business?"),
    ("boris", "Какой реальный тариф у моей организации?"),
)


def group(api, n, workers, tag):
    t = time.perf_counter()

    def task(i):
        user, question = MIX[i % len(MIX)]
        start = time.perf_counter() - t
        r = api.stream("/chat", user, {"session": f"{tag}-{i}", "text": question}, trace=False)
        end = time.perf_counter() - t
        return {"index": i, "phase": tag, "mix": i % len(MIX), "user_id": user,
                "start_s": round(start, 6), "end_s": round(end, 6), **r}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(task, i) for i in range(n)]
        rows = [f.result() for f in as_completed(jobs)]
    return sorted(rows, key=lambda x: x["index"]), max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)


def main():
    began = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["baseline", "candidate"], default="baseline")
    p.add_argument("--concurrency", type=int, nargs="+", choices=[1, 4, 8], default=[1, 4, 8])
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--output")
    a = p.parse_args()
    if a.requests < 1 or a.warmup < 1:
        p.error("positive warmup and request count required")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / (a.output or f"results/load-{a.config}-{stamp}")
    path.mkdir(parents=True, exist_ok=True)
    result = {}
    with (path / "requests.jsonl").open("w", encoding="utf-8") as f:
        for n in a.concurrency:
            api = API(f"eval-load-{uuid4().hex[:12]}", a.config)
            try:
                seeded = api.rpc("POST", "/seed")
                if seeded["status"] >= 300:
                    raise RuntimeError(f"seed failed: {seeded['status']}")
                warmup, _ = group(api, a.warmup, n, "warmup")
                rows, sec = group(api, a.requests, n, "measured")
                for r in warmup + rows:
                    api.attach_trace(r, r["user_id"])
                    dump_line(f, {"concurrency": n, "space": api.space, "config": a.config, **r})
                result[n] = numbers(rows, sec)
                print(n, result[n]["success"], result[n]["throughput_rps"], flush=True)
            finally:
                api.close()
    meta = {"config": a.config, "timestamp_utc": stamp, "mix": MIX, "metrics": result,
            "wall_seconds": round(time.perf_counter() - began, 3), "warmup_per_level": a.warmup}
    if "RENTAL_USD_HOUR" in os.environ:
        meta["rental_usd_hour"] = float(os.environ["RENTAL_USD_HOUR"])
        meta["estimated_rental_usd"] = round(meta["wall_seconds"] * meta["rental_usd_hour"] / 3600, 6)
    save(path / "summary.json", meta)
    print(path, flush=True)


if __name__ == "__main__":
    main()
