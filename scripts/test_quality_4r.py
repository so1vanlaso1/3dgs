"""CPU verification for 4R using tiny tensors and synthetic training records."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4r as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval
from test_quality_4n import cpu_update, dummy
from test_quality_4o import example
from test_quality_4p import features, simulate

p = q.engine


def arms(slack=6.01293, suffix=107.112):
    return p.design(p.q.design(p.q.p.design(100, 90, 60)["hybrid"])["q3"], slack, suffix)


def evidence(r, n):
    r.cfg.strategy = NS(
        recycle_min_views=2,
        recycle_max_coverage=1e-5,
        grow_grad2d=0.01,
        split_distance=0.45,
        opacity_reduction=0.6,
    )
    r.strategy_state.update(
        count=torch.ones(n),
        grad2d=torch.arange(n).float(),
        error_mass=torch.ones(n),
        score_count=torch.full((n,), 3.0),
        recycle_views=torch.full((n,), 3.0),
        recycle_coverage=torch.zeros(n),
        allocation_high_views=torch.zeros(n),
    )


class Tests(unittest.TestCase):
    def test_design(self):
        for modes, end in [(arms(), 19378), (arms(44.163876, 132.628), 20978)]:
            self.assertEqual(len(modes), 18)
            for name, cfg in modes.items():
                self.assertEqual(cfg["end"], end if name.startswith("long") else 19178)
                self.assertEqual(p.q.p.expected(cfg)["shN"], 12000 + (cfg["end"] - 12000) // 2)
                if name != "repeat":
                    self.assertIn(cfg["control"], modes)
            for name, limits in [("rising", [0.75, 1.5]), ("falling", [1.5, 0.75])]:
                self.assertEqual([p.mse_weight(modes[name], i) for i in (12000, 19177)], limits)
        for seconds in (0, 2, float("nan")):
            with self.assertRaises(ValueError):
                arms(seconds)

    def test_gradients(self):
        prev = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev)
        torch.set_num_threads(1)
        target = torch.rand(1, 17, 21, 3)
        self.assertAlmostEqual(p.coarse_error(target + 1, target).item(), 1)
        stripes = torch.tensor([-1.0, 1.0]).repeat(8).view(1, 16, 1, 1).expand(1, 16, 16, 3)
        self.assertEqual(p.coarse_error(stripes, torch.zeros_like(stripes)).item(), 0)
        a = torch.rand_like(target, requires_grad=True)
        for step in (13998, 14000, 14001, 19176):
            reference = a.detach().clone().requires_grad_(True)
            cfg = arms()["repeat"]
            ref = p.q.backward(reference, target, cfg, step, features("cpu"), [], None, 1)
            grads = {}
            for name in ("repeat", "mid", "boost", "strong", "coarse", "coarse_boost"):
                a.grad = None
                stats = []
                val = p.backward(a, target, arms()[name], step, features("cpu"), stats)
                self.assertTrue(torch.isfinite(a.grad).all())
                self.assertEqual(len(stats), int(step >= 14000 and step % 2 == 0))
                grads[name] = a.grad
                if name == "repeat":
                    torch.testing.assert_close(val, ref, atol=0, rtol=0)
                    torch.testing.assert_close(a.grad, reference.grad, atol=0, rtol=0)
            torch.testing.assert_close(
                grads["boost"] * 2, grads["mid"] + grads["strong"], atol=1e-7, rtol=1e-6
            )
            if step == 14000:
                self.assertFalse(torch.equal(grads["mid"], grads["strong"]))

    def test_real_split(self):
        r = dummy()
        n = 250
        evidence(r, n)
        # Highest score is a recent birth, so the next row must be the parent.
        r.lineage.ids = torch.arange(n)
        r.lineage.birth = torch.full((n,), -1)
        r.lineage.birth[-1] = 11900
        r.lineage.next_id = n

        def remove(mask):
            r.lineage.ids = r.lineage.ids[~mask]
            r.lineage.birth = r.lineage.birth[~mask]

        def split(sel, rest):
            self.assertEqual(r.lineage.ids[sel].tolist(), [n - 2])
            r.lineage.ids = torch.cat((r.lineage.ids[rest], torch.tensor([n, n + 1])))
            r.lineage.birth = torch.cat((r.lineage.birth[rest], torch.full((2,), 12000)))
            r.lineage.next_id += 2

        r.lineage.on_remove = remove
        r.lineage.on_split = split
        ema = {}
        for k, v in r.splats.items():
            dims = {"means": 3, "quats": 4, "scales": 3, "opacities": 1, "sh0": 3, "shN": 45}
            v.data = torch.ones(n, dims[k])
            state = r.optimizers[k].state[v]
            state["exp_avg"] = torch.ones_like(v)
            state["exp_avg_sq"] = torch.ones_like(v)
            ema[k] = torch.zeros_like(v)
        clocks = p.n.clocks(r)
        info = p.redistribute(r, ema, 40)
        self.assertEqual(info["moved"], 1)
        self.assertEqual(p.n.clocks(r), clocks)
        for k, v in r.splats.items():
            state = r.optimizers[k].state[v]
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertTrue((state[key][:-2] == 1).all())
                self.assertTrue((state[key][-2:] == 0).all())
            torch.testing.assert_close(ema[k][-2:], v[-2:])
            self.assertTrue((ema[k][:-2] == 0).all())
        q.check_allocation({"gaussians": n, "allocation": info}, arms()["swap"])
        with self.assertRaises(ValueError):
            q.check_allocation({"gaussians": n, "allocation": dict(info, moved=2)}, arms()["swap"])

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
            patch.object(p.q.p, "FEATURE_START", 12000),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
            patch("builtins.print"),
        ):
            write_json(q.OUT / "registration.json", {})
            write_json(q.prior.OUT / "registration.json", {})
            write_json(q.previous.OUT / "registration.json", {})
            write_csv(
                q.previous.OUT / "comparisons.csv",
                [{"scene": s, "arm": "q3", "alex_vs_clip_a0": 0.02} for s in q.A0],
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
                evidence(r, 1)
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
                controls.append(dict(arm="q3", seconds=10, scene=s, plane="clip", **view))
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
                with ZipFile(q.OUT / "review_4r.zip") as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("garden/long_swap/replay.json", z.namelist())
                    self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
                rows = q.a.stage.csv_rows(q.OUT / "comparisons.csv")
                self.assertEqual(len(rows), 36)
                self.assertEqual(rows[0]["control"], "4q_q3")
                self.assertAlmostEqual(float(rows[0]["alex_vs_control"]), -0.02)
                self.assertEqual(sum(x["active"] == "False" for x in rows), 6)
                with self.assertRaises(ValueError):
                    q.status(path, x, dict(cfg, end=12004))
                (path / "final.pt").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    q.report()
