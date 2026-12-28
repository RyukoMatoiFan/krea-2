import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tempdirs import TemporaryDirectory

import torch

import fit_convergence as fit
import provenance
from eval_control import BestTracker
from trackers import Tracker


class EvaluationTests(unittest.TestCase):
    def test_chained_tolerance(self):
        with TemporaryDirectory() as tmp:
            tracker = BestTracker(tmp, keep=2, min_delta=.05, patterns=())
            for step, score in enumerate((.50, .54, .58), 1):
                result = tracker.update(step, score, lambda tag: None)
            self.assertTrue(result["improved"])
            self.assertTrue(result["saved_best"])
            self.assertEqual(tracker.summary()["kept"], [(3, .58), (2, .54)])

    def test_resume_and_tolerance(self):
        with TemporaryDirectory() as tmp:
            kwargs = dict(keep=3, criteria=[("quality", "max", .1), ("loss", "min", 0)],
                          min_delta=.001, patterns=())
            t = BestTracker(tmp, **kwargs)
            scores = [{"quality": .9, "loss": .4}, {"quality": .85, "loss": .2},
                      {"quality": 1., "loss": .1}]
            for i, score in enumerate(scores):
                self.assertTrue(t.update(i, score, lambda tag: None)["improved"])
            self.assertEqual(t.summary()["best_value"], scores[2])
            t = BestTracker(tmp, **kwargs)
            self.assertEqual(t.drop_after(1), 1)
            t = BestTracker(tmp, **kwargs)
            self.assertEqual(t.best_value, scores[1])
            self.assertEqual(t.summary()["best_value"], scores[1])
            self.assertEqual(t.summary()["kept"][0], (1, scores[1]))
            for invalid in (True, {"quality": True, "loss": .5}):
                self.assertTrue(t.update(4, invalid)["invalid"])
            self.assertFalse(t._as_scores(False))

    def test_convergence(self):
        for target in (-.1, 0, 1, 2):
            with self.assertRaises(ValueError):
                fit.step_for_fraction(1, .2, target)
        self.assertIsNone(fit.fit_b([(1, 10), (2, 0)]))
        with self.assertWarnsRegex(UserWarning, "boundary"):
            fit.fit_b([(s, 1 + s**-3) for s in range(1, 8)])
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "metrics")
            path.write_text('{"step":null,"loss":2}\n{"step":3,"loss":1}')
            self.assertEqual(fit.read_series(path, "loss"), [(3, 1.)])

    def test_manifest(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
                torch.cuda, "current_device", return_value=2), patch.object(
                torch.cuda, "get_device_name", return_value="GPU") as name:
            man = provenance.build_manifest({}, extra={"path": Path("a")}, root="nonexistent")
            name.assert_called_once_with(2)
            self.assertEqual(man["data"]["path"], "a")
            json.dumps(man)
            self.assertEqual(man["env"]["gpu_index"], 2)
            for key in ("cuda", "hip", "allow_tf32"):
                self.assertIn(key, man["env"])
        with patch.object(os.path, "normcase", side_effect=lambda p: p.lower()), patch.object(
                provenance, "_file_sha", return_value="ok"):
            root = os.path.dirname(provenance.__file__).upper()
            self.assertTrue(any(p.endswith("provenance.py") for p in provenance.code_hashes(root)))

    def test_tracker(self):
        tracker = Tracker()
        tracker.backend = "tensorboard"
        writer = tracker._tb = Mock()
        tracker.log({"ok": .2, "bad": float("inf"), "worse": float("nan"), "flag": True}, 1)
        writer.add_scalar.assert_called_once_with("ok", .2, 1)
        writer.add_scalar.side_effect = OSError()
        tracker.log({"ok": 4})
        tracker.close()
        writer.close.assert_called_once()
