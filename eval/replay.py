"""Повтор действий агента по журналам с локальными ответами модели и аудитора."""

import json
from unittest.mock import patch

import httpx2
from openai import OpenAI

from .mini_dataset import digest, load, save


def recorded_model(record):
    batches = [[] for _ in range(record["steps"])]
    for index, call in enumerate(record["calls"]):
        step = call["step"]
        if not 1 <= step <= len(batches):
            raise ValueError(f"Неизвестный шаг {step}")
        batches[step - 1].append({
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": call["tool"], "arguments": json.dumps(call["args"])},
        })
    responses = iter(batches)

    def respond(request):
        calls = next(responses, None)
        if calls is None:
            raise ValueError("Агент запросил шаг за пределами записи")
        message = {"role": "assistant", "tool_calls": calls}
        return httpx2.Response(200, json={"choices": [{"message": message}]})

    return OpenAI(
        api_key="local", base_url="https://replay.invalid/v1", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )


def verify_calls(folder, expected):
    trace = (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    actual = [event for line in trace if "tool" in (event := json.loads(line))]
    if len(actual) != len(expected):
        raise ValueError(f"{folder}: изменилось число вызовов")
    for event, call in zip(actual, expected):
        if (event["step"], event["tool"]) != (call["step"], call["tool"]):
            raise ValueError(f"{folder}: изменился порядок вызовов")
        result = call["result"]
        if call["tool"] == "save_report" and "report" in result:
            result = {"report": str(folder / "report.json")}
        if event["result"] != result:
            raise ValueError(f"{folder}: другой результат {call['tool']} на шаге {call['step']}")


def reproduce(source, destination, investigation):
    config = load(source / "config.json")
    sample = load(source / "dataset.json")
    if digest(sample) != config["dataset_hash"]:
        raise ValueError("Изменился датасет")

    def cached_audit(url, *, json, **kwargs):
        return httpx2.Response(200, json=sample["cache"][digest(json)])

    destination.mkdir(parents=True)
    checked = []
    for name, repeat in config["jobs"]:
        scenario = sample["scenarios"][name]
        if not name.isidentifier() or not isinstance(repeat, int) or repeat < 1:
            raise ValueError("Недопустимый идентификатор запуска")
        original = source / name / str(repeat)
        record = load(original / "run.json")
        if (record["scenario"], record["repeat"]) != (name, repeat):
            raise ValueError(f"{original}: журнал другого запуска")
        folder = destination / name / str(repeat)
        folder.mkdir(parents=True)
        agent = investigation(scenario, folder, config["steps_limit"])
        with recorded_model(record) as model, patch("agent.tools.httpx.post", cached_audit):
            agent.run(model, config["model"], config["task"])
        if agent.steps != record["steps"]:
            raise ValueError(f"{folder}: изменилось число шагов")
        verify_calls(folder, record["calls"])
        if load(folder / "report.json") != load(original / "report.json"):
            raise ValueError(f"{folder}: изменилось содержимое отчёта")
        checked.append({"scenario": name, "repeat": repeat, "calls": len(record["calls"])})
    summary = {"reports_matched": len(checked), "calls": sum(r["calls"] for r in checked)}
    save(destination / "comparison.json", {**summary, "runs": checked})
    return summary
