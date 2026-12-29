"""CPU checks for evaluation-only 4W."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_quality_4w as w


class TestOutdoor(unittest.TestCase):
    def setUp(self):
        self.base = {p + k: 0.5 for p in ("original_", "png_") for k in w.j.TOL}
        self.good = {k: (0.4 if k.endswith("lpips_vgg") else 0.6) for k in self.base}
        self.refs = {k: [self.base] * 3 for k in ("clip", "native", "gain9")}

    def test_strict_and_inherited_time(self):
        rows = [self.good] * 3
        self.assertTrue(w.compare(rows, self.refs, 2)["passed"])
        self.assertFalse(w.compare(rows, self.refs, 1.999)["passed"])
        for field in self.good:
            tie = {**self.good, field: 0.5}
            self.assertFalse(w.compare([tie] * 3, self.refs, 2)["passed"])
        self.refs["native"] = [{**self.base, "original_psnr": 0.7}] * 3
        self.assertFalse(w.compare(rows, self.refs, 2)["passed"])

    def test_diagnostics_and_missing(self):
        self.refs["gain9"] = [self.good] * 3
        self.refs["native"] = [{**self.base, "png_psnr": 0.8}] * 3
        result = w.compare([self.base, self.base, self.good], self.refs, 2)
        self.assertTrue(result["passed"])
        self.assertEqual(result["loo_quality_passes"], 2)
        self.assertLess(result["vs_gain9_png_psnr"], 0)
        with self.assertRaises(ValueError):
            w.compare([self.good], self.refs, 2)
        with self.assertRaises(ValueError):
            w.compare([self.good] * 3, {}, 2)
        with self.assertRaises(ValueError):
            w.compare([dict(self.good, png_ssim=float("nan"))] * 3, self.refs, 2)

    def test_all_pairs(self):
        rows = [{"scene": s, "seed": i, "passed": True} for s, i in w.PAIRS]
        self.assertTrue(w.summary(rows)["all_six_pass"])
        rows[-1]["passed"] = False
        self.assertEqual(w.summary(rows)["misses"], [["garden", 45]])
        with self.assertRaises(ValueError):
            w.summary(rows[:-1])
        with self.assertRaises(ValueError):
            w.summary(rows[:-1] + rows[:1])

    def test_model_and_deployment(self):
        with (
            TemporaryDirectory() as d,
            patch.object(w.t, "OUT", Path(d) / "4t"),
            patch.object(w, "OUT", Path(d)),
        ):
            root = w.parent("garden", 44)
            root.mkdir(parents=True)
            w.write_json(w.OUT / "registration.json", {})
            model = root / "final.pt"
            model.write_bytes(b"fixture")
            rec = {
                "identity": {"scene": "garden", "seed": 44, "band": 0.4},
                "allocation": {"moved": 1},
                "checkpoint": w.sha256(model),
                "updates": 19178,
                "prefix_seconds": 120,
                "seconds": 220,
                "gaussians": 10,
            }
            w.write_json(root / "trained.json", rec)
            self.assertEqual(w.validate_model("garden", 44), rec)
            spec = w.spec("garden", 44)
            self.assertAlmostEqual(spec["identity"]["band"], 0.3)
            self.assertEqual(spec["training_band"], 0.4)
            self.assertEqual(spec["seconds"], 220)
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                w.validate_model("garden", 44)

    def test_two_worker_lanes(self):
        jobs = {"bicycle": {"device": "one"}, "garden": {"device": "two"}}
        lanes = list(w.j.assign(jobs, {"two", "one"}, {}, 64))
        with patch.object(w, "run_logged") as log:
            for lane in lanes:
                w.launch(lane)
            self.assertEqual(log.call_count, 6)
            for call, (s, i) in zip(log.call_args_list, w.PAIRS, strict=True):
                cmd, env, _ = call.args
                self.assertEqual(cmd[-3:], [str(i), "--worker", s])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + jobs[s]["device"])
                self.assertEqual(env["OMP_NUM_THREADS"], "32")
