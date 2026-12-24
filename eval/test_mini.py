import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .mini_dataset import ROOT, build, digest, load, load_apps, payload, save
from .replay import compare_outcome, reproduce
from .run_mini import investigation
from .score_mini import evaluate

PILOT = ROOT / "reports/mini_pairs_3b4aafdc93"


class MiniRagTests(unittest.TestCase):
    def test_rebuild_from_included_inputs(self):
        sample = load(PILOT / "dataset.json")
        case = sample["scenarios"]["museum_defect"]["cases"]["a"]
        answer = payload(case)
        audit = sample["cache"][digest(answer)]
        self.assertEqual(sample, build(*load_apps(), answer, audit))

    def test_offline_replay(self):
        with tempfile.TemporaryDirectory() as temp, patch(
            "socket.socket.connect", side_effect=AssertionError("Сеть запрещена")
        ):
            result = reproduce(PILOT, Path(temp) / "replay", investigation)
            replay = Path(temp) / "replay"
            self.assertEqual(evaluate(replay), load(replay / "metrics.json"))
            comparison = load(replay / "comparison.json")
            self.assertEqual(comparison["original"], comparison["replay"])
            self.assertEqual(comparison["replay"]["correct"], 16)
        self.assertEqual(result["reports_matched"], 18)
        self.assertEqual(result["calls"], 104)
        self.assertEqual(evaluate(PILOT), load(PILOT / "metrics.json"))

    def test_mismatched_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            source = shutil.copytree(PILOT, Path(temp) / "source")
            path = source / "museum_defect/2/report.json"
            save(path, {**load(path), "stage": "knowledge_base"})
            with self.assertRaisesRegex(ValueError, "museum_defect.*2.*stage"):
                evaluate(source)

    def test_unfinished_and_completed_in_one_series(self):
        with tempfile.TemporaryDirectory() as temp:
            source = shutil.copytree(PILOT, Path(temp) / "source")
            config = load(source / "config.json")
            config["jobs"] = [["museum_defect", 2], ["museum_defect", 3], ["museum_defect", 1]]
            save(source / "config.json", config)
            folder = source / "museum_defect/2"
            record = load(folder / "run.json")
            (folder / "report.json").unlink()
            record.update(steps=1, calls=record["calls"][:1],
                          status="Бюджет исчерпан. Отчёт не сохранён. Изучено кейсов: 0. Результаты в trace.jsonl")
            save(folder / "run.json", record)
            failed = folder.parent / "3"
            (failed / "report.json").unlink()
            save(failed / "run.json", {
                **record, "repeat": 3, "status": "APIConnectionError", "steps": 0, "calls": [],
            })

            def limited(scenario, output, budget):
                return investigation(scenario, output, 1 if output.name == "2" else budget)

            result = reproduce(source, Path(temp) / "out", limited)
            self.assertEqual((result["unfinished"], result["reports_matched"]), (2, 1))
            with self.assertRaisesRegex(ValueError, "причина завершения"):
                compare_outcome(folder, folder, "timeout", record["status"])
            with self.assertRaisesRegex(ValueError, "только в одном"):
                compare_outcome(folder, folder.parent / "1", record["status"], "saved")
