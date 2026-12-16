"""CPU tests for Stage 4AA routing, gradients, restored branches and result integrity."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import run_quality_4aa as run
import torch
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data
from test_quality_4p import features, simulate
from test_quality_4t import arms, p, u

e = run.engine


def base():
    return u.design(p.design(arms()))["gain9"]


def schedule(tight):
    return e.schedule(
        [
            {"end": 14000, "seconds": 12},
            {"end": 15000, "seconds": 14, "cumulative": 226},
        ],
        272.78 if tight else 307,
        e.design(base()),
    )


class Tests(unittest.TestCase):
    def test_clock_and_profiles(self):
        fast = schedule(False)
        slow = schedule(True)
        self.assertEqual(fast["routes"][e.PRIMARY], "dual")
        self.assertEqual(slow["routes"][e.PRIMARY], "sparse_rms")
        self.assertEqual(len(fast["active"]), 5)
        self.assertEqual(len(slow["active"]), 9)
        self.assertEqual(slow["nominal"], 18000)
        self.assertGreater(slow["active"]["sparse"]["end"], slow["nominal"])
        self.assertGreater(fast["nominal"], 19178)
        self.assertEqual(e.horizon(10000, 226, 14), 21000)
        self.assertEqual(e.horizon(1, 226, 14), 16800)
        with self.assertRaises(ValueError):
            e.horizon(float("nan"), 226, 14)
        for cfg in slow["active"].values():
            self.assertEqual(e.t.q.p.expected(cfg)["means"], cfg["end"])
            self.assertEqual(
                e.calls(cfg),
                sum((i - 15000) % cfg["every"] == 0 for i in range(15000, cfg["end"])),
            )

    def test_input_range_and_control(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        profiles = e.design(base())
        x = torch.linspace(0, 1, 3 * 16 * 16).reshape(1, 16, 16, 3)
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        graph = (x + torch.tensor([0.030, 0.088, 0.188])) / torch.tensor(
            [0.458, 0.448, 0.450]
        )
        torch.testing.assert_close((x * 0.5 + 0.5 - mean) / std, graph)
        self.assertEqual(
            [e.compressed(profiles["dual"], i) for i in range(15000, 15008, 2)],
            [False, True, False, True],
        )
        for i in (15000, 15001, 15002):
            a = x.clone().requires_grad_()
            b = x.clone().requires_grad_()
            target = 1 - x
            e.t.backward(a, target, base(), i, features("cpu"), [])
            e.backward(b, target, profiles["time"], i, features("cpu"), [])
            torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)

    def test_local_gradient_guard(self):
        residual = torch.randn(1, 16, 24, 3)
        residual[:, :8, :8] = 0
        direction, _ = e.t.q.local_direction(torch.randn_like(residual), residual, True)
        mixed = e.local_mix(direction, residual)
        self.assertTrue(torch.isfinite(mixed).all())
        torch.testing.assert_close(mixed[:, :8, :8], direction[:, :8, :8])

        def avg(x):
            return x.reshape(1, 2, 8, 3, 8, 3).mean((2, 4, 5))

        self.assertLessEqual(avg(mixed.square()).amax(), 1.00001)
        self.assertGreaterEqual(avg((mixed - direction) * residual).amin(), -1e-6)

    def test_paired_lanes(self):
        jobs = {s: {"device": "gpu1" if s == "bicycle" else "gpu2"} for s in run.SCENES}

        def receipt(root):
            return {"schedule": schedule(root.parent.name == "counter")}

        with (
            patch.object(run.m, "receipt", receipt),
            patch.object(run, "run_logged") as launch,
            patch("builtins.print"),
        ):
            for lane in run.j.assign(jobs, {"gpu1", "gpu2"}, {}, 64):
                run.launch(lane)
        self.assertEqual(launch.call_count, 34)
        seen = set()
        for call in launch.call_args_list:
            cmd, env, _ = call.args
            scene, profile = cmd[-3], cmd[-1]
            self.assertEqual(
                env["CUDA_VISIBLE_DEVICES"], "GPU-" + jobs[scene]["device"]
            )
            self.assertEqual(env["OMP_NUM_THREADS"], "32")
            if profile != "common":
                self.assertIn((scene, "common"), seen)
            self.assertNotIn((scene, profile), seen)
            seen.add((scene, profile))

    def test_gate(self):
        rows = [
            dict(
                scene=s,
                arm=arm,
                policy=policy,
                profile=profile,
                passed=True,
                quality_pass=True,
                seconds=2,
                a0_seconds=4,
                speedup=2,
                **dict.fromkeys(run.x.METRICS, 1.0),
            )
            for s in run.SCENES
            for arm, profile in schedule(s == "counter")["routes"].items()
            for policy in ("adaptive", *run.x.OPTIONS)
        ]
        next(r for r in rows if r["arm"] == e.PRIMARY).update(
            passed=False, speedup=1.999
        )
        result = run.summary(rows)
        self.assertFalse(result["primary_passed"])
        self.assertEqual(result["distinct_continuations"], 29)
        self.assertEqual(len(result["strict_all_five"]), 8)
        with self.assertRaises(ValueError):
            run.summary(rows[:-1])

    def test_restore_each_suffix(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

        def restore(r, *args):
            return {k: v.detach().clone() for k, v in r.splats.items()}

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

        def model():
            r = dummy()
            r.cfg.strategy = NS()
            r.check_camera = lambda i, j: None
            return r

        profiles = e.design(base())
        active = {k: dict(cfg, end=12016) for k, cfg in profiles.items()}
        shared = {
            "gaussians": 1,
            "seconds": 1,
            "peak_bytes": 1,
            "identity": {"band": 0.5},
            "ema": "e",
            "checkpoint": "c",
            "clocks": e.t.n.clocks(model()),
        }
        cache = [data(i) for i in range(16)]
        with (
            TemporaryDirectory() as tmp,
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(
                torch.cuda, "get_rng_state", lambda device: torch.get_rng_state()
            ),
            patch.object(e.t.n, "restore", restore),
            patch.object(e.t.n, "run_blocks", simulate),
            patch.object(e.t, "redistribute", return_value={"moved": 1}),
            patch.object(e.t.o, "render", render),
            patch.object(e.t, "feature_weights", features),
            patch.object(e.t, "FEATURE_START", 12004),
            patch("quality_4r_engine.FEATURE_START", 12004),
            patch.object(e, "PIVOT", 12008),
            patch.object(e, "schedule", return_value={"active": active}),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
            patch.object(run, "OUT", Path(tmp)),
        ):
            common = Path(tmp) / "scene" / "common"
            run.write_json(run.OUT / "registration.json", profiles)
            reg = run.sha256(run.OUT / "registration.json")
            e.train(
                model(),
                None,
                common,
                shared,
                "common",
                base(),
                reg,
                cache,
                10,
                profiles,
            )
            parent = run.m.receipt(common)
            self.assertEqual(parent["clocks"]["shN"], 12004)
            for name, cfg in active.items():
                folder = common.parent / name
                r = model()
                e.train(r, common, folder, parent, name, cfg, reg, cache, 10, profiles)
                rec = run.validate(folder, parent, cfg, {}, 10)
                self.assertEqual(rec["clocks"]["shN"], 12008)
                self.assertEqual(rec["feature_calls"], e.calls(cfg))
                run.v.load(r, folder, rec)
            (folder / "final.pt").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                run.validate(folder, parent, cfg, {}, 10)
