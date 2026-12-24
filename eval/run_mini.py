"""Воспроизведение записанных вызовов или платный запуск шести версий mini-RAG."""

import argparse
import json
import logging
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from threading import local
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

import httpx2
import openai
from dotenv import load_dotenv

from agent.data import Case
from agent.loop import SYSTEM, Investigation
from agent.tools import Tools

from .mini_dataset import (
    LAB,
    ROOT,
    TASK,
    build,
    digest,
    load_apps,
    museum_input,
    payload,
    save,
)

REPEATS = 3
STEPS = 6
SEED = 42


def client(model_config, ledger, limit):
    # Счёт ведётся перед HTTP, включая запросы без ответа.
    sent = 0
    endpoint = urlsplit(model_config["base_url"])
    if not endpoint.hostname or endpoint.scheme not in {"http", "https"}:
        raise ValueError("Проверьте LLM_BASE_URL")

    def on_request(request):
        nonlocal sent
        if sent >= limit:
            raise RuntimeError("Достигнут лимит запросов")
        if request.url.host != endpoint.hostname:
            raise ValueError("Запрос выходит за разрешённый адрес")
        sent += 1
        with ledger.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"number": sent}) + "\n")

    transport = httpx2.Client(follow_redirects=False, event_hooks={"request": [on_request]})
    return openai.OpenAI(**model_config, max_retries=0, timeout=150, http_client=transport)


def investigation(scenario, folder, budget):
    cases = {k: Case.model_validate(v) for k, v in scenario["cases"].items()}
    engine = Investigation(Tools(cases, scenario["docs"], folder), ask=lambda _: False)
    engine.max_steps = budget
    return engine


def paired_job(item, scenario, destination, model_config, budget, state):
    label, number = item
    folder = destination / label / str(number)
    folder.mkdir(parents=True)
    audit_log = []
    state.audits = audit_log
    events = []
    engine = investigation(scenario, folder, budget)
    dispatch = engine.dispatch

    def call(name, raw):
        result = dispatch(name, raw)
        try:
            args = json.loads(raw)
        except ValueError:
            args = raw
        events.append(
            {
                "step": engine.steps,
                "tool": name,
                "args": args,
                "result": engine.summary(name, result),
            }
        )
        return result

    started = time.monotonic()
    model = model_config["model"]
    connect = {k: v for k, v in model_config.items() if k != "model"}
    with client(connect, folder / "requests.jsonl", budget) as llm:
        original = llm.chat.completions.create

        def completion(**kwargs):
            return original(temperature=0, **kwargs)

        with (
            patch.object(engine, "dispatch", call),
            patch.object(llm.chat.completions, "create", completion),
        ):
            try:
                status = engine.run(llm, model, TASK.format(steps=budget))
            except openai.OpenAIError as exc:
                status = type(exc).__name__
    save(
        folder / "run.json",
        {
            "scenario": label,
            "repeat": number,
            "status": "saved" if (folder / "report.json").exists() else status,
            "elapsed": round(time.monotonic() - started, 4),
            "steps": engine.steps,
            "audits": audit_log,
            "calls": events,
        },
    )
    return label, number, engine.steps, "saved" if (folder / "report.json").exists() else status


def make_museum(apps, retrieve, config, ledger):
    from fastapi.testclient import TestClient

    import main as auditor

    package, _ = museum_input(apps, retrieve)
    model = config["model"]
    connect = {k: v for k, v in config.items() if k != "model"}
    with client(connect, ledger, 2) as llm:
        result = llm.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": apps["museum"].prompt(False)},
                {"role": "user", "content": json.dumps(package, ensure_ascii=False)},
            ],
        )
        content = result.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("Генератор музея вернул пустой ответ")
        answer = {**package, "rag_answer": content.strip()}
        with patch.object(auditor, "client", llm), TestClient(auditor.app) as api:
            result = api.post("/evaluate", json=payload(answer))
        if result.status_code != 200:
            raise RuntimeError(f"Аудитор музея вернул HTTP {result.status_code}")
    return answer, result.json()


def sources():
    groups = {
        "agent": [ROOT / "agent" / name for name in ("loop.py", "tools.py", "data.py")],
        "lab": [LAB / name for name in ("rag.py", "pickup.py", "cafe.py", "museum.py")],
        "eval": [Path(__file__), Path(__file__).with_name("mini_dataset.py")],
    }
    return {
        f"{name}/{path.name}": digest(path.read_text(encoding="utf-8"))
        for name, paths in groups.items()
        for path in paths
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Новый платный запуск")
    mode.add_argument("--replay", type=Path, metavar="DIR", help="Каталог сохранённого запуска")
    args = parser.parse_args()
    if args.replay:
        from .replay import reproduce

        destination = ROOT / "reports" / f"replay_{uuid4().hex[:10]}"
        print(destination)
        print(reproduce(args.replay, destination, investigation))
        return
    load_dotenv(ROOT / ".env")
    config = {
        "base_url": os.environ["LLM_BASE_URL"],
        "api_key": os.environ["LLM_API_KEY"],
        "model": os.environ["LLM_MODEL"],
    }
    logging.disable(logging.CRITICAL)
    destination = ROOT / "reports" / f"mini_pairs_{uuid4().hex[:10]}"
    destination.mkdir(parents=True)
    print(destination, flush=True)
    apps, retrieve = load_apps()
    answer, audit = make_museum(apps, retrieve, config, destination / "rag_requests.jsonl")
    sample = build(apps, retrieve, answer, audit)
    jobs = [(label, number) for label in sample["scenarios"] for number in range(1, REPEATS + 1)]
    random.Random(SEED).shuffle(jobs)
    limit = len(jobs) * STEPS + 2
    if limit > 110:
        raise ValueError("Превышен разрешённый бюджет")
    save(destination / "dataset.json", sample)
    save(
        destination / "config.json",
        {
            "date": datetime.now(UTC).isoformat(),
            "command": ["python", "-m", "eval.run_mini", "--live"],
            "model": config["model"],
            "temperature": 0,
            "rag_temperature": 0.2,
            "openai": openai.__version__,
            "pydantic": version("pydantic"),
            "python": sys.version.split()[0],
            "task": TASK.format(steps=STEPS),
            "system_hash": digest(SYSTEM),
            "code": sources(),
            "dataset_hash": digest(sample),
            "audit_mode": "replay",
            "seed": SEED,
            "jobs": jobs,
            "request_limit": limit,
            "steps_limit": STEPS,
        },
    )
    print("Датасет сохранён. Запуск 18 расследований.", flush=True)

    worker = local()

    def replay(url, *, json, **kwargs):
        key = digest(json)
        answer = sample["cache"].get(key)
        status = 200 if answer is not None else 599
        worker.audits.append({"sha256": key, "status": status})
        return httpx2.Response(
            status, json=answer if answer is not None else {"error": "cache miss"}
        )

    with patch("agent.tools.httpx.post", replay), ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(
                paired_job, job, sample["scenarios"][job[0]], destination, config, STEPS, worker
            )
            for job in jobs
        ]
        for future in as_completed(futures):
            print(*future.result(), flush=True)


if __name__ == "__main__":
    main()
