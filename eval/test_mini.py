import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .mini_dataset import ROOT, build, digest, load, load_apps, payload
from .replay import reproduce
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
        self.assertEqual(result, {"reports_matched": 18, "calls": 104})
        self.assertEqual(evaluate(PILOT), load(PILOT / "metrics.json"))
