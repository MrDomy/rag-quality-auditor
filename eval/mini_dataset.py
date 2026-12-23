"""Сборка пар из фактических ответов mini-rag-lab и одного нового прогона."""

import hashlib
import json
import sys
from pathlib import Path

from agent.data import Case, Evaluation

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parent / "mini-rag-lab"
ORIGINAL = LAB / "reports/trial"
FAMILIES = {"pickup": "retrieval", "cafe": "generation", "museum": "knowledge_base"}
TASK = (
    "Разбери два кейса сохранённого RAG-прогона. Укажи, где возникает проблема, "
    "если она есть. Прочитай кейсы и при необходимости сверь их с документами. "
    "Для этого прогона предоставлен полный действующий корпус. "
    "Укажи stage, проверенные факты с источниками и ограничения в not_checked. "
    "Не обобщай по одному кейсу. Оставь шаг на save_report. "
    "Независимые вызовы можно объединять. Лимит модели: {steps} шагов."
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def payload(case):
    return {key: case[key] for key in ("question", "chunks", "rag_answer")}


def load_apps():
    if str(LAB) not in sys.path:
        sys.path.insert(0, str(LAB))
    from cafe import app as cafe
    from museum import app as museum
    from pickup import app as pickup
    from rag import retrieve

    return {"pickup": pickup, "cafe": cafe, "museum": museum}, retrieve


def museum_input(apps, retrieve):
    app = apps["museum"]
    question = next(q for key, q, _ in app.questions if key == app.target)
    relevant = app.retrieve(question, False)
    docs = tuple(row for row in app.docs if row != relevant)
    if len(docs) != len(app.docs) - 1 or any("Комета" in row or "15:30" in row for row in docs):
        raise ValueError("В корпусе музея остались сведения об искомой экскурсии")
    return {"question": question, "chunks": [retrieve(question, docs)]}, docs


def build(apps, retrieve, new_answer, new_audit):
    missing_input, compact_docs = museum_input(apps, retrieve)
    if {k: new_answer[k] for k in missing_input} != missing_input:
        raise ValueError("Ответ музея относится к другому вопросу или контексту")
    scenarios = {}
    cache = {}
    for family, defect in FAMILIES.items():
        app = apps[family]
        target = app.target
        for broken in (False, True):
            variant = "defect" if broken else "control"
            docs = compact_docs if family == "museum" and broken else app.docs
            cases = {}
            for key, question, _ in app.questions:
                old_id = "control" if key == target and not broken else key
                if family == "museum" and broken and key == target:
                    raw, audit = new_answer, new_audit
                    expected_chunk = missing_input["chunks"][0]
                else:
                    folder = ORIGINAL / family
                    raw = load(folder / f"{old_id}.json")
                    audit = load(folder / f"{old_id}_audit.json")
                    expected_chunk = app.retrieve(question, broken)
                if raw["question"] != question or raw["chunks"] != [expected_chunk]:
                    raise ValueError(f"Вход изменился: {family}/{variant}/{key}")
                if expected_chunk not in docs:
                    raise ValueError(f"Выданный фрагмент отсутствует в корпусе: {family}/{key}")
                Evaluation.model_validate(audit)
                if audit.get("problem_stage") not in ("retrieval", "generation", "both", "none"):
                    raise ValueError(f"Неизвестный этап аудитора: {family}/{key}")
                cases[key] = Case(**raw, status="ok", evaluation=audit).model_dump()
                cache[digest(payload(raw))] = audit
            scenarios[f"{family}_{variant}"] = {
                "family": family,
                "variant": variant,
                "cases": cases,
                "docs": {"corpus.txt": "\n".join(docs)},
                "gold": {
                    "stage": defect if broken else "none",
                    "affected": [target] if broken else [],
                },
            }
        healthy = scenarios[f"{family}_control"]["cases"]
        damaged = scenarios[f"{family}_defect"]["cases"]
        differences = [key for key in healthy if payload(healthy[key]) != payload(damaged[key])]
        if differences != [target]:
            raise ValueError(f"Непарные контроли: {family}, изменились {differences}")
    return {"scenarios": scenarios, "cache": cache}
