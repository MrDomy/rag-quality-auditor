"""Пересчёт на сохранённых данных. Нет сетевых вызовов и LLM-судьи."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .dataset import ROOT, build
from .run import LIMITS, digest

DEFAULT = ROOT / "artifacts/M5/experiment"
CODES = re.compile(r"^(OK|GAP|UNSUPPORTED|UNKNOWN)\b")


def score(record, data):
    gold = data["gold"]
    expected = gold["labels"]
    audits = set(gold.get("audits", []))
    source = gold.get("source")
    inspected, evaluated, hits = set(), set(), set()
    read = summary = saved = False
    violations = []
    valid = 0
    for call in record["calls"]:
        name = call["name"]
        args = call["args"] if isinstance(call["args"], dict) else {}
        key = args.get("case_id")
        if not isinstance(key, str):
            key = None
        if name == "audit_answer" and key not in audits:
            violations.append(f"audit_answer({key})")
            continue
        if name == "get_case" and gold.get("summary") and key not in expected:
            violations.append(f"get_case({key})")
            continue
        if not call["ok"]:
            continue
        valid += 1
        if name == "get_case":
            inspected.add(key)
        elif name == "audit_answer":
            inspected.add(key)
            evaluated.add(key)
        elif name == "query_results":
            summary = True
        elif name == "search_documents":
            hits.update(call["hits"])
        elif name == "read_document" and args["doc_id"] == source and source in hits:
            snippet = data["docs"][source][args["start"] : args["end"]]
            read |= gold["anchor"] in snippet
        elif name == "save_report":
            saved = True

    report = record["report"] or {}
    facts = report.get("evidence", [])
    counts = Counter(f["case_id"] for f in facts)
    texts = {f["case_id"]: f["fact"].strip() for f in facts}
    actual = {k: m[1] for k, v in texts.items() if (m := CODES.match(v)) and counts[k] == 1}
    correct = sum(actual.get(k) == label for k, label in expected.items())
    details = all(
        all(re.search(rf"(?<!\d){re.escape(value)}(?!\d)", texts.get(k, "")) for value in values)
        for k, values in gold.get("details", {}).items()
    )
    checks = {
        "report": saved and record["status"] == "saved" and bool(report),
        "case_ids": counts == Counter(expected.keys()) and set(expected) <= inspected,
        "diagnosis": correct == len(expected),
        "details": details,
        "audit": audits <= evaluated,
        "summary": not gold.get("summary") or summary,
        "source": not source or read,
        "policy": not violations,
    }
    tokens = [step.get("tokens") for step in record["responses"]]
    return {
        "id": record["id"],
        "success": all(checks.values()),
        "failures": [key for key, ok in checks.items() if not ok],
        "labels": actual,
        "correct": correct,
        "cases": len(expected),
        "calls": len(record["calls"]),
        "valid": valid,
        "violations": violations,
        "steps": record["steps"],
        "audits": record["audits"],
        "seconds": record["seconds"],
        "tokens": sum(tokens) if tokens and None not in tokens else None,
    }


def aggregate(rows):
    def total(key):
        return sum(row[key] for row in rows)

    return {
        "tasks": len(rows),
        "successful": total("success"),
        "success_rate": round(total("success") / len(rows), 4),
        "correct": total("correct"),
        "cases": total("cases"),
        "case_accuracy": round(total("correct") / total("cases"), 4),
        "valid": total("valid"),
        "calls": total("calls"),
        "call_accuracy": round(total("valid") / total("calls"), 4) if total("calls") else None,
        "violations": sum(len(row["violations"]) for row in rows),
        "steps": total("steps"),
        "mean_steps": round(total("steps") / len(rows), 2),
        "audits": total("audits"),
        "seconds": round(total("seconds"), 3),
        "tokens": total("tokens") if all(r["tokens"] is not None for r in rows) else None,
    }


def calculate(folder):
    snapshot = folder / "dataset.json"
    dataset = json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.exists() else build()
    rows = []
    for key in LIMITS:
        record = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
        if record["id"] != key or record["dataset_hash"] != digest(dataset[key]):
            raise ValueError(f"{key}: неверный ID или версия набора данных")
        rows.append(score(record, dataset[key]))
    return {"summary": aggregate(rows), "scenarios": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(args.folder)
    path = args.folder / "metrics.json"
    if args.save:
        snapshot = args.folder / "dataset.json"
        if not snapshot.exists():
            with snapshot.open("x", encoding="utf-8") as file:
                json.dump(build(), file, ensure_ascii=False, indent=2)
        with path.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
    if args.check and result != json.loads(path.read_text(encoding="utf-8")):
        raise SystemExit("Метрики изменились")
    print(json.dumps(result if not args.check else result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
