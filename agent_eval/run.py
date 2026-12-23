"""Запуск текущего Investigation. Сеть доступна только клиенту модели."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import httpx2
import openai
from dotenv import load_dotenv

from agent.data import Case
from agent.loop import SYSTEM, Investigation
from agent.tools import Tools

from .dataset import INSTRUCTION, ROOT, build

LIMITS = {"S1": 3, "S2": 5, "S3": 4, "S4": 3, "S5": 5, "S6": 4}
TOTAL = 24


def digest(obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def version():
    paths = [
        *sorted((ROOT / "agent").glob("*.py")),
        Path(__file__),
        Path(__file__).with_name("dataset.py"),
    ]
    return digest({p.name: p.read_text(encoding="utf-8") for p in paths})


class Limit(Exception):
    pass


def execute(key, data, client, model, folder, limit, reserve):
    cases = {k: Case.model_validate(v) for k, v in data["cases"].items()}
    tools = Tools(cases, data["docs"], folder)
    agent = Investigation(tools, ask=lambda _: False)
    task = INSTRUCTION.format(limit=limit) + data["task"]
    record = {
        "id": key,
        "model": model,
        "limit": limit,
        "task": task,
        "dataset_hash": digest(data),
        "prompt_hash": digest(SYSTEM),
        "code_hash": version(),
        "sdk": openai.__version__,
        "python": platform.python_version(),
        "calls": [],
        "responses": [],
        "report": None,
    }
    original = client.chat.completions.create

    def completion(**params):
        if len(record["responses"]) >= limit:
            raise Limit
        reserve()
        step = {}
        record["responses"].append(step)
        result = original(**params)
        step.update(model=result.model, tokens=result.usage.total_tokens if result.usage else None)
        return result

    def evaluate(url, *, json, **kwargs):
        for label, evaluation in data["cached"].items():
            if json == cases[label].model_dump(include={"question", "chunks", "rag_answer"}):
                return httpx2.Response(200, json=evaluation)
        return httpx2.Response(422)

    dispatch = agent.dispatch

    def capture(name, raw):
        result = dispatch(name, raw)
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        event = {"name": name, "args": args, "ok": not ("stop" in result or "error" in result)}
        if not event["ok"]:
            event["error"] = result.get("stop") or result["error"]
        if name == "search_documents" and event["ok"]:
            event["hits"] = [h["doc_id"] for h in result["hits"]]
        record["calls"].append(event)
        return result

    start = time.monotonic()
    with (
        patch.object(client.chat.completions, "create", completion),
        patch.object(agent, "dispatch", capture),
        patch("agent.tools.httpx.post", evaluate),
    ):
        try:
            outcome = agent.run(client, model, task)
            path = folder / "report.json"
            if outcome == str(path):
                record["report"] = json.loads(path.read_text(encoding="utf-8"))
                record["status"] = "saved"
            else:
                record["status"] = outcome
        except Limit:
            record["status"] = "limit"
        except openai.OpenAIError as error:
            record["status"] = type(error).__name__
            record["http"] = getattr(error, "status_code", None)
        finally:
            record.update(
                steps=agent.steps, audits=agent.audits, seconds=round(time.monotonic() - start, 3)
            )
    return record


def main():
    parser = argparse.ArgumentParser(description="Платная оценка модели с фиксированным аудитором")
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("ids", nargs="+", choices=list(LIMITS))
    args = parser.parse_args()
    data = build()
    load_dotenv(ROOT / ".env")
    args.out.mkdir(exist_ok=True, parents=True)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    ledger = args.out / "requests.log"

    def reserve():
        with ledger.open("a+", encoding="utf-8") as stream:
            stream.seek(0)
            if len(stream.readlines()) >= TOTAL:
                raise Limit
            stream.write(key + "\n")

    with openai.OpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        http_client=httpx2.Client(follow_redirects=False),
        timeout=150,
        max_retries=0,
    ) as client:
        for key in args.ids:
            target = args.out / f"{key}.json"
            if target.exists():
                parser.error(f"{target} уже существует")
            with tempfile.TemporaryDirectory(dir=reports) as folder:
                result = execute(
                    key,
                    data[key],
                    client,
                    os.environ["LLM_MODEL"],
                    Path(folder),
                    LIMITS[key],
                    reserve,
                )
            with target.open("x", encoding="utf-8") as out:
                json.dump(result, out, ensure_ascii=False, indent=2)
            print(
                key,
                result["status"],
                result.get("http"),
                result["steps"],
                [c["name"] for c in result["calls"]],
                flush=True,
            )
            if "http" in result:
                break


if __name__ == "__main__":
    main()
