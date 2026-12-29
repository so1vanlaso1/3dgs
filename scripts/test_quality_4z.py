"""CPU checks for the 4Z timing, gradient paths and paired design."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import run_quality_4z as z
import torch
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data
from test_quality_4p import features, simulate
from test_quality_4t import arms, p, u

e = z.engine


def design():
    return e.design(u.design(p.design(arms()))["gain9"])


class Tests(unittest.TestCase):
    def test_guard_roundoff_and_tamper(self):
        scores = {"band": [[1, 1], [1, 1]], "three_quarters": [[2, 2], [2, 2]]}
        decision = z.x.decide(scores)
        decision["mse_db"] += 1e-15
        ref = {"registration": "r", "checkpoint": "c"}
        info = dict(ref, scores=scores, decision=decision, seconds=1, guard=[1, 2])
        with (
            patch.object(z.m, "receipt", return_value=info),
            patch.object(z.a, "split_for", return_value={"train": [0, 1, 2]}),
            patch.object(z.v.v, "groups", return_value=([0], [1, 2])),
        ):
            z.policy(Path("scene/arm"), ref)
            decision["source"] = "three_quarters"
            with self.assertRaises(ValueError):
                z.policy(Path("scene/arm"), ref)

    def test_horizon(self):
        self.assertEqual(e.horizon(272.78, 227.72, 15), 17600)
        self.assertEqual(e.horizon(10, 100, 12), 16800)
        self.assertEqual(e.horizon(500, 100, 12), 19178)
        with self.assertRaises(ValueError):
            e.horizon(1, 2, float("nan"))
        for cfg in design().values():
            clocks = e.expected(cfg)
            self.assertEqual(clocks["means"], cfg["end"] - 1200 * cfg["freeze"])
            self.assertEqual(clocks["shN"], (12000 + cfg["end"]) // 2)
            self.assertEqual(clocks["sh0"], cfg["end"])

    def test_lanes(self):
        jobs = {s: {"device": "first" if s == "bicycle" else "second"} for s in z.SCENES}
        with (
            patch.object(z, "read_json", return_value={"arms": design()}),
            patch.object(z, "run_logged") as run,
            patch("builtins.print"),
        ):
            for pair in z.j.assign(jobs, {"first", "second"}, {}, 64):
                z.launch(pair)
            self.assertEqual(len(run.call_args_list), 60)
            tasks = set()
            for call in run.call_args_list:
                cmd, env, _ = call.args
                tasks.add((cmd[-3], cmd[-1]))
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + jobs[cmd[-3]]["device"])
                self.assertEqual(env["OMP_NUM_THREADS"], "32")
            self.assertEqual(len(tasks), 60)

    def test_residual(self):
        x = torch.ones(1, 16, 16, 3, requires_grad=True)
        y = x.detach().clone()
        y[:, :, ::2] = -1
        self.assertEqual(e.color_loss(y).item(), 0)
        e.color_loss(x).backward()
        self.assertTrue((x.grad > 0).all())
        self.assertTrue((e.detail_scale(x.detach(), y) > 1).all())
        self.assertTrue((e.detail_scale(y, y) == 1).all())
        torch.testing.assert_close(
            e.quantize(torch.tensor([-0.1, 0.5, 1.1])), torch.tensor([0.0, 128 / 255, 1.0])
        )

    def test_summary(self):
        rows = [
            dict(
                scene=s,
                arm=arm,
                policy="adaptive",
                passed=True,
                quality_pass=True,
                seconds=2,
                a0_seconds=4,
                speedup=2,
                **dict.fromkeys(z.x.METRICS, 1.0),
            )
            for s in z.SCENES
            for arm in design()
        ]
        next(r for r in rows if r["arm"] == e.PRIMARY).update(passed=False, speedup=1.999)
        result = z.summary(rows, design())
        self.assertFalse(result["primary_passed"])
        self.assertEqual(len(result["strict_all_five"]), 11)
        with self.assertRaises(ValueError):
            z.summary(rows[:-1], design())

    def test_tiny_suffixes(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

        def restore(r, *args):
            return {k: v.detach().clone() for k, v in r.splats.items()}

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

        with (
            TemporaryDirectory() as tmp,
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(e.t.n, "restore", restore),
            patch.object(e.t.n, "run_blocks", simulate),
            patch.object(e.t, "redistribute", return_value={"moved": 1}),
            patch.object(e.t.o, "render", render),
            patch.object(e.t, "feature_weights", features),
            patch.object(e.t, "FEATURE_START", 12002),
            patch("quality_4r_engine.FEATURE_START", 12002),
            patch.object(e, "PIVOT", 12002),
            patch.object(e, "horizon", return_value=12006),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
        ):
            for name, cfg in design().items():
                r = dummy()
                r.cfg.strategy = NS()
                r.cfg.near_plane = 0.5
                r.check_camera = lambda i, j: None
                root = Path(tmp) / name
                shared = {
                    "gaussians": 1,
                    "seconds": 1,
                    "peak_bytes": 1,
                    "identity": {"band": 0.5},
                    "ema": "e",
                    "checkpoint": "c",
                }
                cfg.update(end=12006)
                with patch.object(e, "FREEZE_STEPS", 4):
                    e.train(r, None, root, shared, name, cfg, "h", [data(i) for i in range(6)], 5)
                    rec = z.m.receipt(root)
                    self.assertEqual(rec["clocks"], e.expected(cfg))
                    self.assertEqual(rec["feature_calls"], 2)
                    self.assertTrue(all(v.requires_grad for v in r.splats.values()))
                    z.v.load(r, root, rec)
