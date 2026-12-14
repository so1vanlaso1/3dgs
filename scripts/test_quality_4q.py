"""CPU verification for 4Q using tiny tensors and synthetic training records."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4q as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval
from test_quality_4n import cpu_update, dummy
from test_quality_4o import example
from test_quality_4p import features, simulate

p = q.engine


def arms():
    return p.design(p.p.design(100, 90, 60)["hybrid"])


class Tests(unittest.TestCase):
    def test_design(self):
        modes = arms()
        self.assertEqual(list(modes), [f"q{i}" for i in range(7)])
        self.assertEqual(
            [(v["ssim"], v["mse"]) for v in list(modes.values())[1:5]],
            [(0.32, 1.5), (0.32, 0.75), (0.35, 1.5), (0.35, 0.75)],
        )
        for name, v in modes.items():
            self.assertEqual(p.p.expected(v)["shN"], 19178 if name == "q0" else 15589)
            self.assertEqual((v["end"] - p.FEATURE_START) // 2, 2589)
        for name, control in (("q5", "q3"), ("q6", "q3"), ("q1", "q0"), ("q4", "q3")):
            self.assertEqual(
                sum(modes[name][k] != modes[control][k] for k in modes[name] if k != "control"), 1
            )
        with self.assertRaises(ValueError):
            p.design(dict(modes["q0"], period=2))

    def test_hybrid_gradient(self):
        prev = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev)
        torch.set_num_threads(1)
        with patch.object(p, "PATCH", 16), patch.object(p.p, "PATCH", 16):
            target = torch.rand(1, 32, 48, 3)
            cfg = arms()["q0"]
            for i in (13998, 14000, 14001, 19176):
                a = torch.rand_like(target, requires_grad=True)
                b = a.detach().clone().requires_grad_(True)
                x, y = [], []
                ref = p.p.backward(a, target, cfg, i, features("cpu"), x)
                act = p.backward(b, target, cfg, i, features("cpu"), y, None, 0)
                for u, v in [(ref, act), (a.grad, b.grad), (x, y)]:
                    torch.testing.assert_close(u, v, atol=0, rtol=0)

    def test_adaptation(self):
        hist = p.History(3)
        self.assertEqual(hist.choose(0), (0, "refresh"))
        hist.observe([0.1, 0.5, 0.8])
        hist.observe([0.1, 0.3, 0.8])
        self.assertEqual(hist.choose(0), (1, "progress"))
        for _ in range(12):
            hist.choose(0)
        self.assertTrue(min(hist.last) > 0)
        with self.assertRaises(ValueError):
            hist.observe([0.1, float("nan"), 0.1])

    def test_trace(self):
        with patch.object(p, "PATCH", 16):
            s = p.Scheduler(32, 48, "cpu")
            rgb = torch.rand(1, 32, 48, 3, requires_grad=True)
            self.assertFalse(p.structural_errors(rgb, rgb, s.indices).requires_grad)
            self.assertTrue((p.structural_errors(rgb, rgb, s.indices) < 1e-6).all())
            self.assertTrue((p.structural_errors(rgb, 1 - rgb, s.indices) > 0.1).all())
            end = 14050
            order = [i % 3 for i in range(end)]
            for i in range(14000, end, 2):
                if i % 10 == 0:
                    s.flush()
                s.select(i, order[i], rgb, torch.rand_like(rgb))
            s.flush()
            rec = {"trace": s.trace, "updates": end, "dimensions": [32, 48], "config": arms()["q6"]}
            stats, rows = q.allocations(rec, order)
            self.assertEqual(len(rows), 25)
            self.assertGreater(stats["progress_calls"], 0)
            self.assertGreater(stats["refresh_calls"], 0)
            s.trace[-1][2] = -1
            with self.assertRaises(ValueError):
                q.allocations(rec, order)

    def test_geometry(self):
        for h, w in ((840, 1297), (822, 1237)):
            rec = {"trace": [], "updates": 19178, "dimensions": [h, w]}
            for name, ratio in (("q0", 0.12), ("q5", 0.53)):
                stats, _ = q.allocations(
                    dict(rec, config=arms()[name]), [i % 7 for i in range(19178)]
                )
                self.assertAlmostEqual(
                    stats["border_visits"] / stats["interior_visits"], ratio, delta=0.005
                )
            self.assertEqual(len(p.grid(h, w)), 12)
            for y, x in p.grid(h, w):
                self.assertTrue(0 <= y <= h - 384 and 0 <= x <= w - 384)

    def test_gate_and_lanes(self):
        arms = ["a", "b"]
        rows = [
            {"scene": s, "arm": arm, "quality_pass": True, "speed_pass": i == j, "passed": i == j}
            for i, s in enumerate(q.A0)
            for j, arm in enumerate(arms)
        ]
        self.assertEqual(q.summary(rows, arms)["strict_pass_both"], [])
        rows[2].update(speed_pass=True, passed=True)
        self.assertEqual(q.summary(rows, arms)["strict_pass_both"], ["a"])
        with self.assertRaises(ValueError):
            q.summary(rows[:-1], arms)
        jobs = {s: {"device": s} for s in q.A0}
        with patch.object(q, "run_logged") as launch, patch("builtins.print"):
            for pair in q.j.assign(jobs, set(q.A0), {}, 64):
                q.launch(pair)
            self.assertEqual(launch.call_count, 2)
            for call in launch.call_args_list:
                cmd, env, _ = call.args
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + cmd[-1])
                self.assertEqual(env["OMP_NUM_THREADS"], "32")

    def test_pipeline(self):
        def render(r, data):
            return data["image"][None].float() / 510 + sum(r.splats.values()) / 24

        dummy()
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "OUT", Path(tmp) / "q"),
            patch.object(q.previous, "OUT", Path(tmp) / "p"),
            patch.object(q.prior, "OUT", Path(tmp) / "o"),
            patch.object(q.j, "ROOT", Path(tmp) / "quality"),
            patch.object(q.a.stage, "A06_ARCHIVE", Path(tmp) / "inputs"),
            patch.object(torch.cuda, "get_rng_state", lambda device: torch.tensor([0])),
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(p.n, "run_blocks", simulate),
            patch.object(p.o, "render", render),
            patch.object(p, "feature_weights", features),
            patch.object(p, "FEATURE_START", 12000),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
            patch("builtins.print"),
        ):
            write_json(q.OUT / "registration.json", {})
            write_json(q.prior.OUT / "registration.json", {})
            write_json(q.previous.OUT / "registration.json", {})
            write_csv(
                q.previous.OUT / "comparisons.csv",
                [{"scene": s, "arm": "hybrid", "alex_vs_clip_a0": 0.02} for s in q.A0],
            )
            write_json(q.j.ROOT / "protocol.json", {})
            write_csv(q.prior.OUT / "comparisons.csv", [])
            h = sha256(q.OUT / "registration.json")
            controls = []
            designs = {}
            shared = {}
            for s in q.A0:
                root = q.OUT / s
                r, ident = example(root, s)
                parent = q.prior.OUT / s
                for name in ("camera_order.json", "development_split.json"):
                    write_json(parent / name, q.read_json(root / name))
                folder = parent / "shared"
                folder.mkdir()
                p.o.e.save_fork(r, folder / "fork.pt", 12000)
                torch.save(r.splats.state_dict(), folder / "ema.pt")
                x = {
                    "gaussians": 1,
                    "growth": [],
                    "identity": ident,
                    "seconds": 4,
                    "peak_bytes": 10,
                    "checkpoint": sha256(folder / "fork.pt"),
                    "ema": sha256(folder / "ema.pt"),
                    "clocks": p.n.clocks(r),
                }
                shared[s] = x
                q.m.seal(folder, x)
                metrics = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2, "lpips_alex": 0.1}
                write_json(
                    q.j.ROOT / s / "a0/completed.json",
                    {"identity": ident, "seconds": 100, "rows": dict.fromkeys(q.j.MODES, metrics)},
                )
                view = {
                    "view": "1",
                    "target": "hash",
                    **{b + k: 1 for b in q.j.BINS for k in ("_pixels", "_sum")},
                    **{
                        pre + k: metrics[k]
                        for pre in ("trainer_", "png_", "original_")
                        for k in q.j.TOL
                    },
                }
                controls.append(dict(arm="hybrid", seconds=10, scene=s, plane="clip", **view))
                cache, _ = p.o.cache_views(r)
                designs[s] = arms()
                for arm, cfg in designs[s].items():
                    cfg["end"] = 12002
                    path = root / arm
                    self.assertEqual(q.status(path, x, cfg), (None, False))
                    p.train(r, parent, path, x, arm, cfg, h, cache)
                    self.assertFalse(q.status(path, x, cfg)[1])
                    fake_eval(path, view, metrics)
                    self.assertTrue(q.status(path, x, cfg)[1])
            for name in ("views", "scenes"):
                write_csv(q.prior.OUT / (name + ".csv"), controls)
                write_csv(q.previous.OUT / (name + ".csv"), controls)
            with (
                patch.object(q, "designs", lambda: designs),
                patch.object(q.prior, "check_shared", lambda parent: shared[parent.name]),
            ):
                self.assertEqual(q.report()["strict_pass_both"], [])
                with ZipFile(q.OUT / "review_4q.zip") as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("garden/q6/replay.json", z.namelist())
                    self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
                rows = q.a.stage.csv_rows(q.OUT / "comparisons.csv")
                self.assertEqual(len(rows), 14)
                self.assertEqual(rows[0]["control"], "4p_hybrid")
                self.assertAlmostEqual(float(rows[0]["alex_vs_control"]), -0.02)
                self.assertEqual(len(q.a.stage.csv_rows(q.OUT / "visits.csv")), 2)
                with self.assertRaises(ValueError):
                    q.status(path, x, dict(cfg, end=12004))
                (path / "final.pt").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    q.report()
