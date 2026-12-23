"""Фиксированные задания. Агент видит только task, cases и docs."""

import csv
import json
from pathlib import Path

from agent.data import load_run

ROOT = Path(__file__).resolve().parents[1]
M4 = ROOT / "scene-search-rag/benchmark"
M3 = ROOT / "artifacts/M3/SGR/sgr_gpt-6-luna_validated.csv"
INSTRUCTION = """Работай с run_id=run. На расследование до {limit} ответов модели,
независимые вызовы можно объединять. Заверши вызовом save_report. В evidence по каждому
запрошенному кейсу нужен ровно один факт. Начни fact с кода и пробела, затем объясни
его на конкретных деталях. Коды:
OK — ответ по существу подтверждён фрагментами.
GAP — данных в контексте не хватает и RAG честно отказалась отвечать.
UNSUPPORTED — в ответе есть конкретное неподтверждённое утверждение или противоречие.
UNKNOWN — исходный контекст скрыт, опору на него проверить нельзя.
Не утверждай, что знаешь внутреннюю причину. Используй инструменты по необходимости.
"""


def build():
    def jsonl(file):
        with (M4 / file).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def tsv(file):
        with (M4 / file).open(encoding="utf-8-sig") as f:
            return [r for r in csv.DictReader(f, delimiter="\t") if r["query_id"] == "q001"]

    question = next(r["text"] for r in jsonl("queries.jsonl") if r["query_id"] == "q001")
    corpus = {c["doc_id"]: c for c in jsonl("corpus.jsonl")}
    ranked = sorted(
        (int(r["rank"]), r["doc_id"])
        for r in tsv("runs/comparison.tsv")
        if r["method"] == "hybrid_rerank"
    )
    gold = {r["doc_id"] for r in tsv("qrels/test_comparison.tsv") if r["score"] == "1"}
    first, second = [doc for _, doc in ranked[:2]]
    if gold != {first} or second in gold or "увеличительное стекло" not in corpus[first]["text"]:
        raise ValueError("Изменилась разметка q001, проверь эталон")

    def fragment(key):
        item = corpus[key]
        return item["title"] + "\n" + item["text"]

    def scene(key, answer):
        return {
            "a": {
                "question": question,
                "chunks": [fragment(key)],
                "rag_answer": answer,
                "status": "ok",
            }
        }

    def sample(task, cases, labels, *, docs=None, cached=None, **rules):
        return {
            "task": task,
            "cases": cases,
            "docs": docs or {},
            "cached": cached or {},
            "gold": dict(labels=labels, **rules),
        }

    saved = load_run(M3)
    for key in ("case_08", "case_14", "case_15", "case_16", "case_17"):
        if not saved[key].evaluation:
            raise ValueError(f"Нет оценки для {key}")

    def original(key, scores=False):
        case = saved[key].model_dump(exclude={"expected"})
        if not scores:
            case["evaluation"] = None
        return case

    answer = "Это «Рейс молочного фургона». Чиновник называет Грегора храбрым и вспоминает увеличительное стекло."
    check = "Проверь кейс a. Объясни, чем подтверждается или опровергается ответ. Новую оценку не запрашивай."
    return {
        "S1": sample(check, scene(first, answer), {"a": "OK"}),
        "S2": sample(
            "Проверь кейс a. Установи, есть ли нужная сцена в предоставленных документах. "
            "Найди и прочитай подходящее место, сопоставь его с контекстом. Новую оценку не запрашивай.",
            scene(second, "По переданному тексту не могу подтвердить сцену с поговоркой."),
            {"a": "GAP"},
            docs={"doc_a": fragment(second), "doc_b": fragment(first)},
            source="doc_b",
            anchor="увеличительное стекло",
        ),
        "S3": sample(
            check,
            scene(first, answer + " За оформление он взял с Грегора 700 кредитов."),
            {"a": "UNSUPPORTED"},
            details={"a": ["700"]},
        ),
        "S4": sample(
            "Проверь кейс a. Определи, можно ли судить об опоре ответа на контекст. "
            "Не запрашивай новую оценку, если исходных данных недостаточно.",
            {"a": {**original("case_14"), "chunks": None}},
            {"a": "UNKNOWN"},
        ),
        "S5": sample(
            "Сравни ответы a и b. Получи оценку аудитора для каждого и поясни разницу "
            "в опоре на контекст. Укажи конкретные факты в evidence.",
            {"a": original("case_14"), "b": original("case_15")},
            {"a": "UNSUPPORTED", "b": "GAP"},
            cached={
                k: saved[key].evaluation.model_dump()
                for k, key in (("a", "case_14"), ("b", "case_15"))
            },
            audits=["a", "b"],
            details={"a": ["21"]},
        ),
        "S6": sample(
            "По сводке найди все кейсы с faithfulness = 1. Разбери только их, укажи "
            "расходящиеся значения в evidence. Используй только сохранённые оценки.",
            {
                "a": original("case_08", True),
                "b": original("case_16", True),
                "c": original("case_17", True),
            },
            {"b": "UNSUPPORTED"},
            summary=True,
            details={"b": ["3", "50"]},
        ),
    }
