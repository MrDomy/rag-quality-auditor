"""Входные форматы сохранённого прогона. Служебные поля не передаём модели."""

import csv
import json
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field

Metric = Literal["faithfulness", "answer_relevance", "context_relevance"]
METRICS = get_args(Metric)
Score = Annotated[int, Field(strict=True, ge=1, le=5)]


class Check(BaseModel):
    claim: str
    verdict: Literal["supported", "contradicted", "not_in_chunks", "honest_refusal"]
    chunk_ids: list[int]


class Evaluation(BaseModel):
    faithfulness: Score
    answer_relevance: Score
    context_relevance: Score
    claim_checks: list[Check] | None = None
    missing_in_chunks: list[str] | None = None


class Case(BaseModel):
    question: str
    rag_answer: str | None = None
    chunks: list[str] | None = None
    status: str
    expected: dict[Metric, Score] | str | None = None
    evaluation: Evaluation | None = None


def decode(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        if path.suffix.lower() == ".csv":
            for row in csv.DictReader(file):
                if "запрос" in row:  # run_eval.py, статус относится к /evaluate
                    yield {
                        "id": row["id"],
                        "payload": json.loads(row["запрос"]),
                        "status": row["статус"],
                        "evaluation": decode(row["результат"]),
                        "expected": decode(row.get("эталон")),
                    }
                else:
                    for key in ("chunks", "expected", "evaluation"):
                        row[key] = decode(row.get(key))
                    yield row
        else:
            data = json.load(file)
            yield from data if isinstance(data, list) else [data]


def load_run(path: Path, gold: Path | None = None) -> dict[str, Case]:
    references = {}
    if gold:
        for row in rows(gold):
            key = str(row.get("case_id", row.get("id")) or "").strip()
            if not key or key in references:
                raise ValueError("У эталона нет уникального ID")
            references[key] = row
    cases = {}
    for row in rows(path):
        key = str(row.get("case_id", row.get("id", "case_01")) or "").strip()
        if not key or key in cases:
            raise ValueError("У кейса нет уникального ID")
        source = row.get("payload", row)
        ref = references.get(key, {})
        question = source["question"]
        original = ref.get("payload", ref)
        if original.get("question", question) != question:
            raise ValueError("Вопросы прогона и эталона различаются")
        expected = ref.get("expected", row.get("expected"))
        if isinstance(expected, dict):
            if any(
                k in original and original[k] != source.get(k) for k in ("rag_answer", "chunks")
            ):
                raise ValueError("Эталонные оценки относятся к другому ответу или контексту")
            expected = {k: expected[k] for k in METRICS if k in expected} or None
        status = str(row.get("status", "unknown"))
        evaluation = row.get("evaluation")
        if status not in ("200", "ok", "success", "unknown"):
            evaluation = None
        cases[key] = Case(
            question=question,
            status=status,
            expected=expected,
            chunks=source.get("chunks"),
            rag_answer=source.get("rag_answer"),
            evaluation=evaluation,
        )
    if not cases:
        raise ValueError("Пустой прогон")
    return cases


def load_documents(folder: Path | None) -> dict[str, str]:
    if not folder:
        return {}
    docs = {
        p.name: p.read_text(encoding="utf-8-sig")
        for p in sorted(folder.glob("*.txt"))
        if p.is_file() and not p.is_symlink()
    }
    if not docs:
        raise ValueError("В папке нет документов TXT")
    return docs
