"""Инструменты расследования. Все пути и адреса задаёт приложение."""

import json
import re
from collections import Counter
from heapq import nlargest
from pathlib import Path
from statistics import mean
from typing import Annotated, Literal

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .data import METRICS, Case, Evaluation, Metric, Score

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Stage = Literal["retrieval", "generation", "knowledge_base", "auditor", "labels", "none", "unknown"]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Run(Args):
    run_id: Text


class Query(Run):
    status: Text | None = None
    metric: Metric | None = None
    max_score: Score | None = None
    limit: int = Field(10, ge=1, le=20)
    offset: int = Field(0, ge=0)

    @model_validator(mode="after")
    def check_filter(self):
        if self.max_score is not None and self.metric is None:
            raise ValueError("Для max_score укажи metric")
        return self


class GetCase(Run):
    case_id: Text


class Audit(GetCase):
    purpose: Text = Field(max_length=300, description="Зачем нужна проверка этого кейса")


class Search(Args):
    query: Text = Field(max_length=300)
    limit: int = Field(5, ge=1, le=10)


class Read(Args):
    doc_id: Text
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def check_range(self):
        if not 0 < self.end - self.start <= 3000:
            raise ValueError("Допустимо от 1 до 3000 символов")
        return self


class EvidenceFact(Args):
    case_id: Text
    fact: Text


class Evidence(EvidenceFact):
    source: Literal["case_data", "audit", "document"] = Field(
        description=(
            "case_data — данные из get_case, включая сохранённую оценку. "
            "audit — результат успешного audit_answer в этом запуске. "
            "document — исходный текст, прочитанный через read_document."
        ),
    )
    doc_id: Text | None = Field(
        default=None, description="ID прочитанного документа для source=document"
    )

    @model_validator(mode="after")
    def check_source(self):
        if (self.source == "document") != (self.doc_id is not None):
            raise ValueError("doc_id нужен только для источника document")
        return self


class ReportFields(Run):
    stage: Stage = Field(
        description=(
            "Укажи основной этап проблемы. retrieval — пропущен доступный фрагмент, "
            "generation — ошибка ответа, knowledge_base — пробел в базе, auditor — ошибка "
            "оценки, labels — ошибка разметки, none — проблемы нет, unknown — данных мало."
        ),
    )
    hypothesis: Text
    checked: list[Text]
    not_checked: list[Text]
    recommendation: Text
    recurring: bool = False


class Report(ReportFields):
    evidence: list[Evidence] = Field(min_length=1)

    @classmethod
    def from_saved(cls, path: Path) -> "SavedReport":
        """Чтение сохранённых отчётов, включая версии без этапа и источника."""
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data.pop("audit_stats", None)
        return SavedReport.model_validate(data)


class SavedReport(ReportFields):
    stage: Stage = "unknown"
    evidence: list[Evidence | EvidenceFact] = Field(min_length=1)


def words(text):
    return set(re.findall(r"\w+", text.lower().replace("ё", "е")))


class Tools:
    def __init__(self, cases: dict[str, Case], docs: dict[str, str], reports: Path):
        self.cases, self.docs, self.reports = cases, docs, reports
        self.listed: set[str] = set()
        self.opened: set[str] = set()
        self.audited: set[str] = set()
        self.read_docs: set[str] = set()
        self.registry = {
            "query_results": (Query, self.query_results),
            "get_case": (GetCase, self.get_case),
            "audit_answer": (Audit, self.audit_answer),
            "save_report": (Report, self.save_report),
        }
        if docs:
            self.registry.update(
                search_documents=(Search, self.search_documents),
                read_document=(Read, self.read_document),
            )

    @property
    def inspected(self) -> set[str]:
        return self.opened | self.audited

    def schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": fn.__doc__,
                    "parameters": schema.model_json_schema(),
                },
            }
            for name, (schema, fn) in self.registry.items()
        ]

    def query_results(self, a: Query):
        """Сводка по выборке и страница кейсов. max_score включительно, offset с нуля."""
        rows = []
        for key, case in self.cases.items():
            scores = case.evaluation.model_dump(include=set(METRICS)) if case.evaluation else {}
            if a.status is not None and case.status != a.status:
                continue
            if a.metric and (a.metric not in scores or scores[a.metric] > (a.max_score or 5)):
                continue
            rows.append({"case_id": key, "status": case.status, "scores": scores})
        rated = [row["scores"] for row in rows if row["scores"]]
        page = rows[a.offset : a.offset + a.limit]
        self.listed.update(row["case_id"] for row in page)
        return {
            "total": len(rows),
            "rated": len(rated),
            "statuses": Counter(row["status"] for row in rows),
            "means": {k: round(mean(s[k] for s in rated), 3) for k in METRICS} if rated else {},
            "cases": page,
        }

    def get_case(self, a: GetCase):
        """Вопрос, ответ, исходный контекст, статус, эталон и сохранённая оценка."""
        case = self.cases[a.case_id]
        self.opened.add(a.case_id)
        return case.model_dump()

    def search_documents(self, a: Search):
        """Поиск по совпадению слов в независимой копии документов. Уточняй словоформы."""
        terms = words(a.query)

        def matches():
            for name, text in self.docs.items():
                for start in range(0, len(text), 350):
                    snippet = text[start : start + 500]
                    score = len(terms & words(snippet))
                    if score:
                        yield (
                            score,
                            {
                                "doc_id": name,
                                "start": start,
                                "end": start + len(snippet),
                                "text": snippet,
                            },
                        )

        return {"hits": [hit for _, hit in nlargest(a.limit, matches(), key=lambda x: x[0])]}

    def read_document(self, a: Read):
        """Прочитать документ по ID из поиска. Символы [start, end), максимум 3000."""
        text = self.docs[a.doc_id]
        if a.start >= len(text):
            raise ValueError("Начало за концом документа")
        self.read_docs.add(a.doc_id)
        return {
            "doc_id": a.doc_id,
            "start": a.start,
            "end": min(a.end, len(text)),
            "length": len(text),
            "text": text[a.start : a.end],
        }

    def audit_answer(self, a: Audit, authorize):
        """Платная проверка исходного ответа через /evaluate. Нужен известный контекст."""
        case = self.cases[a.case_id]
        if case.chunks is None or not (case.rag_answer or "").strip() or not case.question.strip():
            return {"error": "Недостаточно данных для аудита"}
        if not authorize(a):
            return {"error": "Инженер отказал в дополнительных проверках"}
        payload = case.model_dump(include={"question", "chunks", "rag_answer"})
        try:
            response = httpx.post(
                "http://127.0.0.1:8000/evaluate", json=payload, timeout=150, trust_env=False
            )
            if response.status_code != 200:
                return {
                    "error": f"Нет оценки, HTTP {response.status_code}",
                    "retryable": response.status_code in (502, 503, 504),
                }
            result = Evaluation.model_validate_json(response.content)
        except (httpx.TimeoutException, httpx.NetworkError):
            return {"error": "Нет оценки, таймаут или ошибка соединения", "retryable": True}
        except httpx.HTTPError:
            return {"error": "Нет оценки, ошибка HTTP"}
        except ValueError:
            return {"error": "Нет оценки, неверный ответ аудитора"}
        self.audited.add(a.case_id)
        return result.model_dump()

    def check_evidence(self, a: Report):
        ids = {item.case_id for item in a.evidence}
        if missing := ids - self.inspected:
            raise ValueError(
                f"Сначала изучи кейсы через get_case или audit_answer: {sorted(missing)}"
            )
        if a.recurring and len(ids) < 3:
            raise ValueError("Недостаточно разных кейсов для повторяющейся проблемы")
        for item in a.evidence:
            if item.source == "audit" and item.case_id not in self.audited:
                raise ValueError(f"Кейс {item.case_id} не прошёл успешный audit_answer")
            if item.source == "case_data" and item.case_id not in self.opened:
                raise ValueError(f"Сначала открой кейс {item.case_id} через get_case")
            if item.source == "document" and item.doc_id not in self.read_docs:
                raise ValueError(f"Сначала прочитай документ {item.doc_id} через read_document")

    def save_report(self, a: Report, *, audits: int = 0, denied: int = 0):
        """Укажи stage и источник каждого факта. Для recurring=true нужны три изученных кейса."""
        self.check_evidence(a)
        path = self.reports / "report.json"
        report = a.model_dump(mode="json")
        report["audit_stats"] = {"sent": audits, "denied": denied}
        content = json.dumps(report, ensure_ascii=False, indent=2)
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
        return {"report": str(path)}
