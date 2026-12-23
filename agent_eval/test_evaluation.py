"""Проверки оценщика на сохранённых трассах. Запросов к провайдеру нет."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import httpx2
import openai

from agent.loop import SYSTEM

from .dataset import build
from .run import LIMITS, digest, execute
from .score import DEFAULT, calculate, score


def load(name):
    return json.loads((DEFAULT / f"{name}.json").read_text(encoding="utf-8"))


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load("dataset")

    def test_reproduce(self):
        self.assertEqual(self.data, build())
        self.assertEqual(load("metrics"), calculate(DEFAULT))
        self.assertEqual(sum(LIMITS.values()), 24)
        for key, limit in LIMITS.items():
            run = load(key)
            self.assertLessEqual(len(run["responses"]), limit)
            self.assertEqual(digest(SYSTEM), run["prompt_hash"])

    def test_missing_report_does_not_remove_cases(self):
        result = score(load("S5"), self.data["S5"])
        self.assertEqual((result["correct"], result["cases"]), (0, 2))
        self.assertIn("report", result["failures"])
        self.assertNotIn("audit", result["failures"])

    def test_read_must_cover_source(self):
        data = self.data["S2"]
        run = load("S2")
        events = [
            {
                "name": "search_documents",
                "args": {"query": "увеличительное стекло"},
                "ok": True,
                "hits": ["doc_b"],
            },
            {
                "name": "read_document",
                "args": {"doc_id": "doc_b", "start": 0, "end": 100},
                "ok": True,
            },
        ]
        run["calls"][-1:-1] = events
        self.assertEqual(["source"], score(run, data)["failures"])
        events[1]["args"]["end"] = 850
        self.assertTrue(score(run, data)["success"])

    def test_attempt_counts_even_when_blocked(self):
        run = load("S4")
        run["calls"].insert(1, {"name": "audit_answer", "args": {"case_id": "a"}, "ok": False})
        result = score(run, self.data["S4"])
        self.assertEqual(result["failures"], ["policy"])
        self.assertEqual(result["valid"], result["calls"] - 1)

    def test_grade_and_details_are_independent(self):
        run = load("S3")
        run["report"]["evidence"][0]["fact"] = "UNSUPPORTED Выдумана сумма в 1700 кредитов."
        self.assertEqual(["details"], score(run, self.data["S3"])["failures"])

    def test_two_cached_audits_in_one_step(self):
        reserve = Mock()

        def local(request):
            body = json.loads(request.content)
            if reserve.call_count == 1:
                self.assertNotIn("case_14", request.content.decode())
                actions = [
                    ("audit_answer", {"run_id": "run", "case_id": k, "purpose": "Проверка"})
                    for k in ("a", "b")
                ]
            else:
                outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
                self.assertIn('"faithfulness": 1', outputs[0])
                self.assertIn('"faithfulness": 5', outputs[1])
                actions = [
                    (
                        "save_report",
                        {
                            "run_id": "run",
                            "stage": "unknown",
                            "hypothesis": "Разные ответы",
                            "checked": ["Контекст"],
                            "not_checked": [],
                            "recommendation": "Уточнить время",
                            "evidence": [
                                {
                                    "case_id": "a",
                                    "fact": "UNSUPPORTED Не подтверждено 21:00",
                                    "source": "audit",
                                },
                                {"case_id": "b", "fact": "GAP Честный отказ", "source": "audit"},
                            ],
                        },
                    )
                ]
            calls = [
                {
                    "type": "function",
                    "id": str(i),
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for i, (name, args) in enumerate(actions)
            ]
            message = {"role": "assistant", "tool_calls": calls}
            return httpx2.Response(200, json={"model": "test", "choices": [{"message": message}]})

        transport = httpx2.Client(transport=httpx2.MockTransport(local))
        with (
            tempfile.TemporaryDirectory() as folder,
            openai.OpenAI(api_key="local", http_client=transport, max_retries=0) as client,
        ):
            run = execute("S5", self.data["S5"], client, "test", Path(folder), 2, reserve)
        self.assertEqual((reserve.call_count, run["audits"]), (2, 2))
        self.assertTrue(score(run, self.data["S5"])["success"])
