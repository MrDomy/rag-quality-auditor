"""Повтор действий агента по журналам с локальными ответами модели и аудитора."""

import json
from unittest.mock import patch

import httpx2
from openai import OpenAI, OpenAIError

from .mini_dataset import digest, load, save
from .score_mini import evaluate


def recorded_model(record):
    batches = [[] for _ in range(record["steps"])]
    for index, call in enumerate(record["calls"]):
        step = call["step"]
        if not 1 <= step <= len(batches):
            raise ValueError(f"Неизвестный шаг {step}")
        batches[step - 1].append({
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": call["tool"],
                "arguments": call["args"] if isinstance(call["args"], str) else json.dumps(call["args"]),
            },
        })
    responses = iter(batches)

    def respond(request):
        calls = next(responses, None)
        if calls is None:
            raise ValueError("Агент запросил шаг за пределами записи")
        message = {"role": "assistant", "tool_calls": calls}
        return httpx2.Response(200, json={"choices": [{"message": message}]})

    model = OpenAI(
        api_key="local", base_url="https://replay.invalid/v1", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )
    # У неудачного запроса к провайдеру нет ни ответа модели, ни номера шага.
    if record["status"].endswith("Error") and record["status"].isidentifier():
        create = model.chat.completions.create
        remaining = record["steps"]

        def replay_until_error(**kwargs):
            nonlocal remaining
            if remaining == 0:
                raise OpenAIError(record["status"])
            remaining -= 1
            return create(**kwargs)

        model.chat.completions.create = replay_until_error
    return model


def verify_calls(folder, expected):
    path = folder / "trace.jsonl"
    trace = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    actual = [event for event in map(json.loads, trace) if "tool" in event]
    if len(actual) != len(expected):
        raise ValueError(f"{folder}: изменилось число вызовов")
    calls = []
    for event, call in zip(actual, expected):
        if (event["step"], event["tool"]) != (call["step"], call["tool"]):
            raise ValueError(f"{folder}: изменился порядок вызовов")
        result = call["result"]
        if call["tool"] == "save_report" and "report" in result:
            result = {"report": str(folder / "report.json")}
        if event["result"] != result:
            raise ValueError(f"{folder}: другой результат {call['tool']} на шаге {call['step']}")
        calls.append({
            "step": event["step"], "tool": event["tool"],
            "args": call["args"], "result": event["result"],
        })
    return calls


def compare_outcome(original, folder, recorded_status, status):
    before, after = original / "report.json", folder / "report.json"
    if before.is_file() != after.is_file():
        raise ValueError(f"{original}: report.json есть только в одном запуске")
    if before.is_file():
        if load(before) != load(after):
            raise ValueError(f"{original}: изменилось содержимое отчёта")
        return "saved"
    if recorded_status != status:
        raise ValueError(f"{original}: причина завершения изменилась с {recorded_status} на {status}")
    return status


def quality(metrics):
    fields = ("completed", "stage", "stage_ok", "pass", "cited", "precision", "recall",
              "target_cited", "source_read", "full_corpus_read", "false_alarm")
    return {
        "complete": metrics["complete"], "correct": metrics["correct"], "pass": metrics["pass"],
        "evidence_precision": metrics["evidence_precision"],
        "runs": [
            {key: row[key] for key in ("scenario", "repeat", *fields)}
            for row in metrics["runs"]
        ],
    }


def reproduce(source, destination, investigation):
    config = load(source / "config.json")
    sample = load(source / "dataset.json")
    if digest(sample) != config["dataset_hash"]:
        raise ValueError("Изменился датасет")

    def cached_audit(url, *, json, **kwargs):
        key = digest(json)
        answer = sample["cache"].get(key)
        status = 200 if answer is not None else 599
        audits.append({"sha256": key, "status": status})
        return httpx2.Response(status, json=answer)

    destination.mkdir(parents=True)
    save(destination / "dataset.json", sample)
    save(destination / "config.json", {**config, "mode": "replay", "request_limit": 0,
         "command": ["python", "-m", "eval.run_mini", "--replay", str(source)]})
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
        audits = []
        with recorded_model(record) as model, patch("agent.tools.httpx.post", cached_audit):
            try:
                status = agent.run(model, config["model"], config["task"])
            except OpenAIError as exc:
                status = str(exc) if type(exc) is OpenAIError else type(exc).__name__
        outcome = compare_outcome(original, folder, record["status"], status)
        if agent.steps != record["steps"]:
            raise ValueError(f"{folder}: изменилось число шагов")
        calls = verify_calls(folder, record["calls"])
        save(folder / "run.json", {
            "scenario": name, "repeat": repeat, "status": outcome, "elapsed": None,
            "steps": agent.steps, "audits": audits, "calls": calls,
        })
        checked.append({"scenario": name, "repeat": repeat, "status": outcome, "calls": len(calls)})
    original_metrics = evaluate(source)
    replay_metrics = evaluate(destination)
    before, after = quality(original_metrics), quality(replay_metrics)
    if before != after:
        raise ValueError("Метрики качества исходной серии и replay расходятся")
    summary = {
        "reports_matched": replay_metrics["complete"],
        "unfinished": len(checked) - replay_metrics["complete"],
        "calls": replay_metrics["calls"], "quality_matched": True,
    }
    save(destination / "metrics.json", replay_metrics)
    save(destination / "comparison.json", {
        **summary, "runs": checked, "original": before, "replay": after,
    })
    return summary
