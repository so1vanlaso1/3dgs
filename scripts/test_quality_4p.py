"""CPU verification for 4P using tiny tensors and synthetic training records."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4p as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval
from test_quality_4n import cpu_update, dummy, fake_backward
from test_quality_4o import example

p = q.engine


def features(device):
    return ([(torch.eye(3).view(3, 3, 1, 1), torch.zeros(3))] * 4, torch.zeros(1), torch.ones(1))


def simulate(r, start, end, prior, step):
    for i in range(start, end):
        if not torch.isfinite(step(i)):
            raise ValueError("Bad synthetic loss")
    block = {"start": start, "end": end, "seconds": 1, "gaussians": 1, "cumulative": prior + 1}
    return {"blocks": [block], "seconds": prior + 1, "peak_bytes": 10, "telemetry": []}


class Tests(unittest.TestCase):
    def test_horizons(self):
        for times, ends in [
            ((339.6215, 294.8793, 162.8292), (21300, 21900)),
            ((271.4095, 259.6876, 158.2838), (19700, 20100)),
        ]:
            arms = p.design(*times)
            self.assertEqual(len(arms), 13)
            self.assertEqual([v["end"] for v in arms.values()], [19178] * 11 + list(ends))
            for cfg in arms.values():
                self.assertEqual(p.rates(cfg, 12000), p.rates(arms["plain"], 12000))
                self.assertAlmostEqual(
                    p.rates(cfg, cfg["end"] - 1)[1], 0.2 if cfg["polish"] else 1.0
                )
                self.assertIn(cfg["control"], arms)
                self.assertEqual(p.expected(cfg)["means"], cfg["end"])
            with self.assertRaises(ValueError):
                p.expected(dict(arms["paired"], end=19179))
        with self.assertRaises(ValueError):
            p.design(90, 91, 80)

    def test_guard(self):
        d = torch.ones(1, 16, 24, 3)
        g = d.clone()
        g[:, :8] = -1
        free, frac = p.local_direction(g, d, False)
        self.assertEqual(frac.item(), 0.5)
        torch.testing.assert_close(free, g)
        safe, _ = p.local_direction(g, d, True)
        torch.testing.assert_close(safe, g.clamp_min(0))
        cases = [(torch.randn_like(d), torch.randn_like(d)), (g, d * 0), (g * 0, d)]
        for g, d in cases:
            safe, _ = p.local_direction(g, d, True)
            self.assertTrue(torch.isfinite(safe).all())
            self.assertGreaterEqual(
                (safe * d).reshape(1, 2, 8, 3, 8, 3).mean((2, 4, 5)).amin(), -1e-6
            )
            self.assertLessEqual(safe.square().mean(), 1.00001)

    def test_updates(self):
        arms = p.design(100, 90, 60)
        base, alt, paired = dummy(), dummy(), dummy()
        a, b, c = map(p.n.clocks, (base, alt, paired))
        with patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)):
            for i in range(12000, 12002):
                fake_backward(base, i)
                fake_backward(alt, i)
                p.n.apply(base, "position", i, a)
                p.optimize(alt, arms["plain"], i, b)
                (sum(paired.splats.values()) * (1 if i == 12000 else 3)).sum().backward()
                p.optimize(paired, arms["paired"], i, c)
                self.assertEqual(paired.splats["shN"].grad is None, i == 12001)
            for k, v in base.splats.items():
                torch.testing.assert_close(v, alt.splats[k], rtol=0, atol=0)
            self.assertEqual(c["shN"], 12001)
            self.assertEqual(c["means"], 12002)
            first = paired.optimizers["shN"].state[paired.splats["shN"]]["exp_avg"]
            self.assertAlmostEqual(first.item(), 0.2)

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
            patch.object(q, "OUT", Path(tmp) / "p"),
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
                controls.append(dict(arm="plain", scene=s, plane="clip", **view))
                cache, _ = p.o.cache_views(r)
                designs[s] = p.design(100, 90, 60)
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
            with (
                patch.object(q, "designs", lambda: designs),
                patch.object(q.prior, "check_shared", lambda parent: shared[parent.name]),
            ):
                self.assertEqual(q.report()["strict_pass_both"], [])
                with ZipFile(q.OUT / "review_4p.zip") as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("garden/guarded/replay.json", z.namelist())
                    self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
                self.assertEqual(len(q.a.stage.csv_rows(q.OUT / "comparisons.csv")), 26)
                with self.assertRaises(ValueError):
                    q.status(path, x, dict(cfg, end=12004))
                (path / "final.pt").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    q.report()
