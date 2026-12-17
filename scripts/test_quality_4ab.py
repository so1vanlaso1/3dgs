"""4AB CPU checks for clock accounting, matched tapers, paired lanes and calibration."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import run_quality_4ab as run
import torch
from test_quality_4aa import base
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data
from test_quality_4p import features, simulate

e = run.engine


def configs():
    return e.design(e.aa.design(base())["dual_rms"])


class Tests(unittest.TestCase):
    def test_explain_misses(self):
        row = {
            f"vs_{plane}_{metric}": -0.01 if metric.endswith("lpips_vgg") else 0.01
            for plane in ("native", "clip")
            for metric in run.x.METRICS
        }
        row.update(quality_pass=True, vs_native_png_ssim=-1)
        self.assertEqual(run.quality_misses(row), [])
        row.update(
            quality_pass=False, vs_clip_original_ssim=-0.000355, vs_clip_png_ssim=0
        )
        self.assertEqual(
            run.quality_misses(row), ["vs_clip_original_ssim", "vs_clip_png_ssim"]
        )

    def test_schedules(self):
        cfg = configs()
        self.assertEqual(e.FORK, 19000)
        self.assertEqual(e.ENDS, {"short": 21000, "long": 23000})
        for i in range(15000, e.FORK):
            self.assertEqual(len({e.t.q.p.rates(c, i) for c in cfg.values()}), 1)
        for arm, end in e.ENDS.items():
            self.assertAlmostEqual(e.t.q.p.rates(cfg[arm], end - 1)[1], 0.2)
        with patch.object(e, "FORK", 20000), self.assertRaises(ValueError):
            configs()

    def test_joint_and_quality(self):
        rows = [
            dict(
                scene=s,
                arm=arm,
                policy=mode,
                passed=False,
                quality_pass=True,
                speedup=1.85,
                seconds=10,
                a0_seconds=18.5,
                improves=False,
                protected=True,
                **dict.fromkeys(run.x.METRICS, 1),
            )
            for s in run.SCENES
            for arm in e.ENDS
            for mode in run.MODES
        ]
        result = run.summary(rows)
        self.assertTrue(result["primary_quality_pass"])
        self.assertFalse(result["joint_winners"])
        self.assertFalse(result["policies"]["short"]["adaptive"]["contribution_pass"])
        rows[0].update(quality_pass=False)
        self.assertEqual(run.summary(rows)["quality_winners"], ["long"])
        with self.assertRaises(ValueError):
            run.summary(rows[:-1])

    def test_lanes(self):
        jobs = {s: {"device": "one" if s == "bicycle" else "two"} for s in run.SCENES}
        with patch.object(run, "run_logged") as launch, patch("builtins.print"):
            for lane in run.j.assign(jobs, {"one", "two"}, {}, 64):
                run.launch(lane)
        sequence = {s: [] for s in jobs}
        for call in launch.call_args_list:
            cmd, env, _ = call.args
            scene = cmd[-3]
            sequence[scene].append(cmd[-1])
            self.assertEqual(
                env["CUDA_VISIBLE_DEVICES"], "GPU-" + jobs[scene]["device"]
            )
            self.assertEqual(env["OMP_NUM_THREADS"], "32")
        self.assertTrue(
            all(v == ["shared", "short", "long"] for v in sequence.values())
        )

    def test_restored_branches(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        def model():
            r = dummy()
            r.cfg.strategy = NS()
            r.check_camera = lambda i, j: self.assertEqual(j, r.order[i])
            return r

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

        cfg = configs()
        cache = [data(i) for i in range(32)]
        with (
            TemporaryDirectory() as tmp,
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(
                torch.cuda, "get_rng_state", lambda device: torch.get_rng_state()
            ),
            patch.object(e.t.n, "run_blocks", simulate),
            patch.object(e.t.o, "render", render),
            patch.object(e.t, "feature_weights", features),
            patch.object(e.aa, "PIVOT", 12000),
            patch.object(e, "FORK", 12008),
            patch.object(e, "ENDS", {"short": 12016, "long": 12032}),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
        ):
            parent = Path(tmp)
            r = model()
            e.t.o.e.save_fork(r, parent / "fork.pt", 12000)
            torch.save(r.splats.state_dict(), parent / "ema.pt")
            shared = {
                "updates": 12000,
                "clocks": e.t.n.clocks(r),
                "gaussians": 1,
                "seconds": 99,
                "peak_bytes": 1,
                "identity": {"band": 0.4},
                "ema": run.sha256(parent / "ema.pt"),
                "checkpoint": run.sha256(parent / "fork.pt"),
            }
            for arm in cfg:
                end = e.ENDS.get(arm, e.FORK)
                c = dict(cfg[arm], stop=end, end=e.ENDS.get(arm, e.ENDS["short"]))
                root = Path(tmp) / arm
                root.mkdir()
                e.train(model(), parent, root, shared, c, "reg", cache)
                rec = e.validate(root, shared, c, "reg")
                self.assertEqual(rec["clocks"]["shN"], 12000 + (end - 12000) // 2)
                self.assertGreaterEqual(rec["seconds"], shared["seconds"] + 1)
                with self.assertRaises(ValueError):
                    e.validate(root, dict(shared, seconds=0), c, "reg")
                if arm == "shared":
                    parent, shared = root, rec
                else:
                    run.v.load(model(), root, rec)
                    (root / "final.pt").write_bytes(b"tampered")
                    with self.assertRaises(ValueError):
                        e.validate(root, shared, c, "reg")
