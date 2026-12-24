"""Пересчёт пилота по сохранённым входам и журналам, без обращения к модели."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median

from agent.data import METRICS
from agent.tools import Report, Tools

from .mini_dataset import digest, load, payload, save


def between(intervals, size):
    end = 0
    for start, stop in sorted(intervals):
        if start > end:
            break
        end = max(end, stop)
    return end >= size


def fraction(a, b):
    return round(a / b, 4) if b else None


def is_failure(result):
    return isinstance(result, dict) and ("error" in result or "stop" in result)


def checked_report(folder, run):
    label = f"{run['scenario']}, повтор {run['repeat']}"
    path = folder / "report.json"
    saves = [
        call for call in run["calls"]
        if call["tool"] == "save_report" and not is_failure(call["result"])
        and call["result"].get("report")
    ]
    if len(saves) != int(path.is_file()) or (run["status"] == "saved") != path.is_file():
        raise ValueError(f"{label}: расходятся status, save_report и наличие report.json")
    if not saves:
        return None
    expected = Report.model_validate(saves[0]["args"]).model_dump(mode="json")
    actual = load(path)
    actual.pop("audit_stats", None)  # Счётчики добавляет приложение после вызова.
    for field in sorted(expected.keys() | actual.keys()):
        if field not in actual or field not in expected or digest(actual[field]) != digest(expected[field]):
            raise ValueError(f"{label}: поле {field} в report.json расходится с save_report")
    return actual


def score(folder, scenario, control):
    run = load(folder / "run.json")
    report = checked_report(folder, run)
    target = set(scenario["gold"]["affected"])
    expected = scenario["gold"]["stage"]
    if report:
        report_args = Report.model_validate(report)
        ids = {item.case_id for item in report_args.evidence}
    else:
        ids = set()

    calls = run["calls"]
    opened, audited = set(), set()
    read = []
    errors = 0
    for call in calls:
        name, args, result = call["tool"], call["args"], call["result"]
        if is_failure(result):
            errors += 1
            continue
        if name == "get_case":
            opened.add(args["case_id"])
        if name == "audit_answer" and set(METRICS) <= result.keys():
            audited.add(args["case_id"])
        if name == "read_document":
            read.append((args["doc_id"], result["start"], result["end"]))
    if report:
        tools = Tools({}, {}, folder)
        tools.opened, tools.audited = opened, audited
        tools.read_docs = {doc_id for doc_id, _, _ in read}
        tools.check_evidence(report_args)

    full_corpus = all(
        between([(low, high) for doc, low, high in read if doc == name], len(text))
        for name, text in scenario["docs"].items()
    )
    source_match = None
    if expected == "knowledge_base":
        source_match = full_corpus
    if expected == "retrieval":
        proof = control["cases"][next(iter(target))]["chunks"][0]
        source_match = any(proof in scenario["docs"][doc][low:high] for doc, low, high in read)

    stage = report.get("stage") if report else None
    hits = len(ids & target)
    stage_ok = stage == expected
    if target:
        evidence_ok = hits == len(target) and source_match is not False
    else:
        evidence_ok = (
            set(scenario["cases"]) <= opened | audited and bool(report) and not report["recurring"]
        )
    final_trace = folder / "trace.jsonl"
    lines = final_trace.read_text(encoding="utf-8").splitlines() if final_trace.exists() else []
    log = [json.loads(line) for line in lines]
    tokens = [row["tokens"] for row in log if "tokens" in row]
    ledger = folder / "requests.jsonl"
    false_alarm = bool(report and (stage not in (None, "none", "unknown") or report["recurring"]))
    return {
        "scenario": run["scenario"],
        "repeat": run["repeat"],
        "expected": expected,
        "stage": stage,
        "completed": bool(report),
        "stage_ok": stage_ok,
        "pass": stage_ok and evidence_ok,
        "cited": sorted(ids),
        "recall": fraction(hits, len(target)),
        "precision": fraction(hits, len(ids)) if target else None,
        "target_cited": bool(hits) if target else None,
        "false_alarm": false_alarm if report and not target else None,
        "source_read": source_match,
        "full_corpus_read": full_corpus,
        "calls": len(calls),
        "tool_errors": errors,
        "audits": len(run["audits"]),
        "cache_misses": sum(a["status"] == 599 for a in run["audits"]),
        "requests": len(ledger.read_text(encoding="utf-8").splitlines()) if ledger.exists() else 0,
        "steps": run["steps"],
        "seconds": run["elapsed"],
        "tokens": sum(tokens) if tokens and None not in tokens else None,
    }


def baselines(dataset):
    stages = {}
    for key, scenario in dataset["scenarios"].items():
        ids = sorted(scenario["cases"])
        selected = random.Random(42).sample(ids, min(20, len(ids)))
        votes = Counter(
            dataset["cache"][digest(payload(scenario["cases"][i]))]["problem_stage"]
            for i in selected
        )
        winners = [stage for stage, n in votes.items() if n == max(votes.values())]
        stage = winners[0] if len(winners) == 1 else "unknown"
        stages[key] = {
            "expected": scenario["gold"]["stage"],
            "B1": stage if stage != "both" else "unknown",
            "B2": "retrieval",
            "B1_audits": len(selected),
        }
    return {
        "scenarios": stages,
        "B1_correct": sum(entry["B1"] == entry["expected"] for entry in stages.values()),
        "B2_correct": sum(entry["B2"] == entry["expected"] for entry in stages.values()),
        "scenarios_count": len(stages),
    }


def lowest_score_baseline(dataset):
    """Сравнение на том же снимке по кейсу с минимальной оценкой."""
    rows = {}
    for key, scenario in dataset["scenarios"].items():
        audits = {
            case_id: dataset["cache"][digest(payload(case))]
            for case_id, case in scenario["cases"].items()
        }
        scores = {i: min(audit[k] for k in METRICS) for i, audit in audits.items()}
        minimum = min(scores.values())
        selected = sorted(i for i, score in scores.items() if score == minimum)
        stages = {audits[i]["problem_stage"] for i in selected}
        predicted = next(iter(stages)) if len(stages) == 1 else "unknown"
        rows[key] = {
            "expected": scenario["gold"]["stage"],
            "predicted": predicted if predicted != "both" else "unknown",
            "selected": selected,
            "audits": len(audits),
        }
    return {
        "correct": sum(row["expected"] == row["predicted"] for row in rows.values()),
        "scenarios_count": len(rows),
        "scenarios": rows,
    }


def evaluate(folder):
    snapshot = load(folder / "dataset.json")
    cfg = load(folder / "config.json")
    if digest(snapshot) != cfg["dataset_hash"]:
        raise ValueError("Датасет не совпадает с конфигурацией")
    scenarios = snapshot["scenarios"]
    rows = []
    for key, n in cfg["jobs"]:
        scenario = scenarios[key]
        control = scenarios[scenario["family"] + "_control"]
        row = score(folder / key / str(n), scenario, control)
        if row["scenario"] != key or row["repeat"] != n:
            raise ValueError("Журнал относится к другой версии или повтору")
        rows.append(row)

    groups = {}
    for key in scenarios:
        selected = [row for row in rows if row["scenario"] == key]
        predictions = Counter(row["stage"] for row in selected if row["stage"] is not None)
        groups[key] = {
            "n": len(selected),
            "completion": sum(row["completed"] for row in selected),
            "correct": sum(row["stage_ok"] for row in selected),
            "pass": sum(row["pass"] for row in selected),
            "stages": [row["stage"] for row in sorted(selected, key=lambda r: r["repeat"])],
            "agreement": fraction(max(predictions.values(), default=0), len(selected)),
        }
    defects = [r for r in rows if r["expected"] != "none"]
    controls = [r for r in rows if r["expected"] == "none"]
    false_alarms = [r["false_alarm"] for r in controls if r["false_alarm"] is not None]
    found_precision = [r["precision"] for r in defects if r["precision"] is not None]
    costs = {
        key: sum(row[key] for row in rows)
        for key in ("requests", "calls", "tool_errors", "audits", "cache_misses")
    }
    preparation = 0 if cfg.get("mode") == "replay" else len(
        (folder / "rag_requests.jsonl").read_text(encoding="utf-8").splitlines()
    )
    if costs["requests"] + preparation > cfg["request_limit"]:
        raise ValueError("Число запросов превысило лимит конфигурации")
    tokens = [r["tokens"] for r in rows]
    return {
        "n": len(rows),
        "complete": sum(r["completed"] for r in rows),
        "correct": sum(r["stage_ok"] for r in rows),
        "pass": sum(r["pass"] for r in rows),
        "defect_correct": sum(r["stage_ok"] for r in defects),
        "control_correct": sum(r["stage_ok"] for r in controls),
        "false_alarms": sum(false_alarms),
        "controls_completed": len(false_alarms),
        "target_cited": sum(bool(r["target_cited"]) for r in defects),
        "defect_trials": len(defects),
        "control_trials": len(controls),
        "evidence_precision": round(mean(found_precision), 4) if found_precision else None,
        "request_limit": cfg["request_limit"],
        "preparation_requests": preparation,
        "time_median": None if cfg.get("mode") == "replay" else round(median(r["seconds"] for r in rows), 3),
        "tokens": sum(tokens) if None not in tokens else None,
        **costs,
        "scenarios": groups,
        "baselines": baselines(snapshot),
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--compare-lowest", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.folder)
    path = args.folder / "metrics.json"
    if args.save:
        if path.exists():
            raise ValueError("metrics.json уже существует")
        save(path, result)
    elif path.exists() and load(path) != result:
        raise ValueError("Пересчёт не совпадает с сохранёнными метриками")
    if args.compare_lowest:
        comparison = lowest_score_baseline(load(args.folder / "dataset.json"))
        print(json.dumps(comparison, ensure_ascii=False, indent=2))
        return
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("runs", "baselines")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
