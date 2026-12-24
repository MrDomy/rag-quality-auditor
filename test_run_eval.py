import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import run_eval


class ResumeTests(unittest.TestCase):
    def test_same_id_new_payload_or_label(self):
        payload = {"question": "Q", "chunks": ["A"], "rag_answer": "A"}
        answer = json.dumps({**dict.fromkeys(run_eval.METRICS, 5), "reasoning": "ok"})
        item = {"id": "1", "payload": payload, "expected": {"faithfulness": 5}}
        with (
            tempfile.TemporaryDirectory() as temp, chdir(temp),
            patch("sys.argv", ["run_eval", "trial"]), patch("run_eval.time.sleep"),
            patch("run_eval.call_api", return_value=(200, answer, 1)) as api,
        ):
            path = Path("result/trial.csv")
            path.parent.mkdir()
            run_eval.save(path, [run_eval.make_row(item, 200, answer, 1)])
            item["expected"]["faithfulness"] = 3
            item["payload"] = dict(reversed(payload.items()))
            Path("dataset.json").write_text(json.dumps([item]), encoding="utf-8")
            with patch("builtins.print") as output:
                run_eval.main()
            api.assert_not_called()
            output.assert_any_call("faithfulness: совпало 0/1, в пределах ±1 0/1")
            self.assertEqual(json.loads(run_eval.load_rows(path)["1"]["эталон"]), item["expected"])
            for field, value in (("question", "Q2"), ("chunks", ["B"]), ("rag_answer", "B")):
                api.reset_mock()
                item["payload"][field] = value
                Path("dataset.json").write_text(json.dumps([item]), encoding="utf-8")
                run_eval.main()
                api.assert_called_once()
                self.assertEqual(json.loads(run_eval.load_rows(path)["1"]["запрос"]), item["payload"])

    def test_rate_limit_preserves_later_success(self):
        data = [{"id": str(i), "payload": {"question": str(i)}} for i in range(1, 4)]
        answer = json.dumps({**dict.fromkeys(run_eval.METRICS, 5), "reasoning": "ok"})
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            Path("dataset.json").write_text(json.dumps(data), encoding="utf-8")
            path = Path("result/trial.csv")
            path.parent.mkdir()
            run_eval.save(path, [
                run_eval.make_row(data[0], 200, answer, 1),
                run_eval.make_row(data[1], 502, "", 2),
                run_eval.make_row(data[2], 200, answer, 3),
            ])
            before = run_eval.load_rows(path)
            with (
                patch("sys.argv", ["run_eval", "trial"]),
                patch("run_eval.call_api", return_value=(429, "", 1)) as api,
            ):
                run_eval.main()
            api.assert_called_once()
            self.assertEqual(api.call_args.args[1], data[1]["payload"])
            after = run_eval.load_rows(path)
            self.assertEqual(after["2"]["статус"], "429")
            for key in ("1", "3"):
                self.assertEqual(before[key], after[key])
