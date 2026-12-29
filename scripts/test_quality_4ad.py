"""CPU regression tests for 4AD, including failed and successful freezes."""

import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import run_quality_4ad as run
import torch
from test_quality_4ab import configs
from test_quality_4ac import row
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data
from test_quality_4p import features, simulate

e = run.ad


def metric(s, i, name):
    r = row(s, i, name)
    r.update(
        speedup=1.85,
        vs_clip_original_ssim=0.001,
        vs_clip_png_ssim=0.001,
        views=22,
        loo_quality_passes=22,
    )
    return r


class Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.arms = e.design(configs()["short"])

    def test_projection(self):
        d = torch.randn(1, 39, 47, 3, dtype=torch.float64)
        g = torch.randn_like(d)
        for mode in [True, False]:
            delta, _, _ = e.repair(d, g, None, mode)
            for y in range(0, 39, 16):
                for x in range(0, 47, 16):
                    block = (slice(None), slice(y, y + 16), slice(x, x + 16))
                    self.assertLess(abs((delta[block] * d[block]).sum()), 1e-11)
                    self.assertGreaterEqual((delta[block] * g[block]).sum(), 0)
        _, state, base = e.repair(d, g, None, True)
        _, _, better = e.repair(d * 0.2, g, state, True)
        self.assertGreater(base, better)
        for val in (0.0, 1.0):
            delta, _, priority = e.repair(torch.full_like(d, val), g, None, True)
            self.assertTrue(torch.isfinite(delta).all())
            self.assertAlmostEqual(priority.item(), 0.15)

    def test_gradients(self):
        target = torch.rand(1, 35, 43, 3)
        for i in [19000, 19001, 19002]:
            x = torch.rand_like(target, requires_grad=True)
            y = x.detach().clone().requires_grad_(True)
            cfg = dict(self.arms["persistent"], strength=0)
            e.aa.backward(x, target, cfg, i, features("cpu"), [])
            h = {}
            e.backward(y, target, cfg, i, 4, features("cpu"), [], h, [])
            torch.testing.assert_close(x.grad, y.grad, rtol=1e-5, atol=1e-8)
            self.assertEqual(set(h), {4})
            self.assertFalse(h[4].requires_grad)

    def test_short_tails(self):
        def model(start):
            r = dummy()
            r.cfg.strategy = NS()
            r.check_camera = lambda i, j: self.assertEqual(j, r.order[i])
            for k, opt in r.optimizers.items():
                opt.state[r.splats[k]]["step"].fill_(
                    12000 + (start - 12000) // 2 if k == "shN" else start
                )
            return r

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

        cache = [data(i) for i in range(120)]
        model(15000)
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
            patch.object(e.ac, "relocate", return_value=0),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
        ):
            parent = Path(tmp)
            for name, original in self.arms.items():
                start = original["start"]
                r = model(start)
                e.t.o.e.save_fork(r, parent / "fork.pt", start)
                torch.save(r.splats.state_dict(), parent / "ema.pt")
                shared = {
                    "updates": start,
                    "clocks": e.t.n.clocks(r),
                    "gaussians": 1,
                    "seconds": 99,
                    "peak_bytes": 1,
                    "identity": {"band": 0.4},
                    "ema": run.sha256(parent / "ema.pt"),
                    "checkpoint": run.sha256(parent / "fork.pt"),
                }
                folder = parent / name
                folder.mkdir()
                cfg = dict(original, end=start + 16, stop=start + 16)
                e.train(model(start), parent, folder, shared, cfg, "h", cache)
                rec = e.validate(folder, shared, cfg, "h")
                self.assertEqual(rec["feature_calls"], 8)
                self.assertEqual(
                    rec["tracked_cameras"], 16 if cfg["repair"] == "persistent" else 0
                )
                with self.assertRaises(ValueError):
                    e.validate(folder, dict(shared, ema="bad"), cfg, "h")
                (folder / "final.pt").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    e.validate(folder, shared, cfg, "h")

    def test_official_chain(self):
        root = Path("stage")
        for n, cfg in self.arms.items():
            steps = run.official_chain(root, cfg, n)
            self.assertEqual(steps[-1], root / n)
            self.assertEqual(root / "tail/shared" in steps, cfg["start"] == 19000)
            self.assertEqual(len(steps), len(set(steps)))
            with (
                patch.object(run.official, "validate", return_value={"p": 1}) as check,
                patch.object(e, "validate", return_value={"p": 2}) as last,
            ):
                path, r = run.official_state(
                    root, {"variants": self.arms}, n, {}, "h", []
                )
                self.assertEqual(check.call_count, len(steps) - 1)
                self.assertEqual(path, root / n)
                self.assertEqual(r["p"], 2)
                last.assert_called_once_with(path, {"p": 1}, cfg, "h")

    def test_campaign(self):
        reg = {
            "variants": self.arms,
            "limit": 4,
            "finalists": 2,
            "devices": {s: str(i % 2) for i, (s, _) in enumerate(run.NINE)},
        }

        def controls():
            return [
                metric(s, i, n) for s, i in run.PAIRS for n in (run.REFERENCE, run.LONG)
            ]

        for scenario in ("fail", "pass", "reserve"):

            def endpoint(s, i, n, reg, files, scenario=scenario):
                r = metric(s, i, n)
                if (scenario == "fail" and (s, i) == run.SCREEN[0]) or (
                    scenario == "reserve"
                    and s == "room"
                    and n in ("release", "structure")
                ):
                    r["quality_pass"] = False
                return [r]

            with (
                TemporaryDirectory() as tmp,
                patch.object(run, "OUT", Path(tmp)),
                patch.object(run, "endpoint", endpoint),
                patch.object(run, "controls", controls),
                patch.object(run, "run_logged") as launch,
                patch.object(run, "package"),
                patch.object(
                    run, "official_report", return_value={"mean": {}, "published": {}}
                ),
                patch("builtins.print"),
            ):
                run.write_json(run.OUT / "registration.json", reg)
                run.campaign(reg, reg["devices"], True, True)
                result = run.read_json(run.OUT / "summary.json")
                jobs = [tuple(c.args[0][-5::2]) for c in launch.call_args_list]
                self.assertEqual(len(set(jobs)), len(jobs))
                self.assertEqual(
                    sum(n == "official" for _, _, n in jobs),
                    0 if scenario == "fail" else 9,
                )
                self.assertEqual(
                    result["development_endpoints"],
                    {"fail": 24, "pass": 56, "reserve": 66}[scenario],
                )
                if scenario == "fail":
                    self.assertIsNone(result["winner"])
                    self.assertEqual(result["new_updates"], 80000)
                else:
                    self.assertEqual(run.frozen_choice(reg), result["winner"])
                launch.reset_mock()
                run.campaign(reg, {}, False, False)
                launch.assert_not_called()
                (run.OUT / "comparisons.csv").write_text("bad")
                with self.assertRaises(ValueError):
                    run.frozen_choice(reg)

    def test_package(self):
        with TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            p = run.OUT / "data.csv"
            p.write_text("test")
            run.package([p, p])
            with zipfile.ZipFile(run.OUT / "review_4ad.zip") as z:
                self.assertEqual(z.namelist(), ["data.csv"])
                self.assertIsNone(z.testzip())
            with self.assertRaises(ValueError):
                run.package([run.OUT / "fork.pt"])
