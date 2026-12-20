"""CPU checks of indoor transfer, fitting-only policy, scoring and resume."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import quality_4u_engine as u
import run_quality_4u as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data, example, grow
from test_quality_4o import simulate as prefix_blocks
from test_quality_4p import features, simulate
from test_quality_4r import arms, evidence


def scores(delta):
    metrics = {
        "psnr": 20.0 + delta,
        "ssim": 0.8 + delta,
        "lpips_vgg": 0.2 - delta,
        "lpips_alex": 0.1,
    }
    view = {
        "view": "1",
        "target": "hash",
        **{b + k: 1 for b in q.j.BINS for k in ("_pixels", "_sum")},
        **{pre + k: metrics[k] for pre in ("trainer_", "png_", "original_") for k in q.j.TOL},
    }
    return view, metrics


class Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_camera_sets_and_guards(self):
        for n in [64, 112, 181]:
            risk, spread = u.camera_sets(n, list(range(n, 0, -1)))
            groups = [risk, spread, *u.color.groups(n)]
            self.assertEqual(len({i for g in groups for i in g}), 64)
            self.assertGreater(min(risk), max(spread))
        with self.assertRaises(ValueError):
            u.camera_sets(63, [1.0] * 63)
        x = torch.ones(3, 24, 2)
        x[1, :2, 0] = 0.5
        x[2, :3, 0] = 0.1
        self.assertEqual(u.select(x), 2)
        x[2, 23, 0] = 1.2
        self.assertEqual(u.select(x), 1)
        x[1, 23, 1] = 1.2
        self.assertEqual(u.select(x), 0)
        x[1, 23, 1] = torch.nan
        with self.assertRaises(ValueError):
            u.select(x)

    def test_rejected_work_still_charged(self):
        rec = {"identity": {"band": 0.5}, "seconds": 99.0}
        policy = {
            "depth": {"near": 0.5, "seconds": 1.0},
            "color": {"accepted_scale": 0, "seconds": 0.5},
        }
        self.assertEqual(q.variants(rec, policy)["refit"], ("gain9", 0.5, 100.5))
        ref, base = scores(0.0)
        fixed, _ = scores(0.01)
        now, current = scores(0.02)

        def compare(seconds):
            return q.compare(
                "room",
                "refit",
                "refit",
                dict(
                    rec,
                    seconds=seconds,
                    updates=19178,
                    prefix_seconds=60,
                    rows={"clip": dict(current, training_seconds=seconds)},
                ),
                now,
                {"seconds": 200, "rows": {"native": base, "clip": base}},
                ref,
                fixed,
                {"seconds": 99, "allocation": {"moved": 1}},
            )

        self.assertFalse(compare(100.5)["confirmed"])
        self.assertTrue(compare(100)["confirmed"])
        self.assertTrue(compare(100)["improves_fixed"])
        now["png_lpips_vgg"] = 0.195
        self.assertFalse(compare(100)["improves_fixed"])
        now["png_lpips_vgg"] = 0.2
        self.assertFalse(compare(100)["confirmed"])

    def test_pipeline(self):
        class Data(list):
            def preload_images(self, num_workers):
                pass

        def runner(root, job, s, arm):
            r, ident = example(root, s)
            r.trainset = Data(data(i) for i in range(72))
            r.camera_sha = ident["order"]
            r.cfg.image_cache_workers = 1
            r.writer = NS(close=lambda: None)
            old = r.cfg.strategy
            evidence(r, 1)
            r.cfg.strategy._grow_gs = old._grow_gs
            r.cfg.strategy._prune_gs = old._prune_gs
            dc = r.splats["sh0"]
            dc.data = torch.ones(1, 1, 3)
            state = r.optimizers["sh0"].state[dc]
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = torch.zeros_like(dc)
            return r

        def render(r, d):
            if not r.strategy_state:
                target = d["image"][None].float() / 255
                bias = 0.03 if r.cfg.near_plane == 0.5 else 0.01
                dc = r.splats["sh0"]
                return target - bias + u.color.Y00 * (dc - 1)
            return d["image"][None].float() / 510 + sum(x.mean() for x in r.splats.values()) / 24

        def update(r, i):
            if i in q.o.CHECKS:
                return {"step": i, "camera": r.order[i], "parameter_abs": 0, "moment_rel": 0}

        def blocks(r, start, *args):
            return (simulate if start else prefix_blocks)(r, start, *args)

        def evaluate(r, folder, mode, near, n, sec):
            _, metrics = scores(deltas[folder.name])
            row = dict(
                **metrics, training_seconds=sec, gaussians=1, updates=n, views=1, sh_degree=3
            )
            write_json(folder / mode / "stats" / f"metrics_{n}.json", row)
            write_csv(
                q.j.views(folder, mode, n), [dict(name="1", decoded_rgb_sha256="hash", **metrics)]
            )
            return row

        dummy()
        self.addCleanup(setattr, sys, "path", sys.path[:])
        deltas = {"gain9": 0.01, "depth": 0.02, "refit": 0.03}
        jobs = {s: {"device": s} for s in q.A0}
        plan = {"jobs": jobs, "runtime": {"torch": str(torch.__version__)}}
        cfg = dict(arms()["strong"], gain=9.0, swap_bp=40, cadence="original", end=12006)
        split = {"train": list(range(72)), "development": ["1"], "test": []}
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            tmp = Path(tmp)
            for item in (
                patch.object(q, "OUT", tmp / "4u"),
                patch.object(q.j, "ROOT", tmp / "old"),
                patch.object(q.j, "OUT", tmp / "4j"),
                patch.object(q.t, "OUT", tmp / "4t"),
                patch.object(q.a.stage, "A06_ARCHIVE", tmp / "inputs"),
                patch.object(torch.cuda, "get_rng_state", lambda device: torch.tensor([0])),
                patch.object(torch.cuda, "synchronize", lambda: None),
                patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
                patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
                patch.object(torch.cuda, "get_device_properties", lambda i: NS(uuid=scene)),
                patch.object(q.engine.n, "run_blocks", blocks),
                patch.object(q.o, "prefix_update", update),
                patch.object(q.a.s, "refine", lambda r, i: grow(r, i) if i % 100 == 0 else None),
                patch.object(q.a.s.g, "compute", lambda *a, **kw: (torch.tensor(0.1),)),
                patch.object(q.a.s, "fingerprint", lambda obj: "f" * 64),
                patch.object(q.a.g.probe, "fitting_band", lambda r: 0.5),
                patch.object(q.j, "scorer", lambda: None),
                patch.object(q.a, "runner", runner),
                patch.object(q.a, "split_for", lambda s: split),
                patch.object(q.o, "render", render),
                patch.object(u, "depths_for", lambda r: [1.0] * 72),
                patch.object(q.a, "evaluate", evaluate),
                patch.object(
                    q.j, "replay", lambda r, folder, *args: [scores(deltas[folder.name])[0]]
                ),
                patch.object(q.engine, "feature_weights", features),
                patch.object(q.engine, "FEATURE_START", 12002),
                patch("quality_4r_engine.FEATURE_START", 12002),
                patch.object(q.engine.q.p, "FEATURE_START", 12002),
                patch.dict(
                    sys.modules,
                    quality_4m_triton=NS(update=cpu_update),
                    fcntl=NS(LOCK_EX=2, flock=lambda *a: None),
                ),
                patch("builtins.print"),
            ):
                stack.enter_context(item)
            write_json(q.t.OUT / "registration.json", {"arms": {"gain9": cfg}, "sources": {}})
            write_json(q.t.OUT / "summary.json", {})
            write_json(q.j.ROOT / "protocol.json", plan)
            q.j.OUT.mkdir()
            write_csv(
                q.j.OUT / "views.csv",
                [dict(scene=s, arm="a0", plane="clip", **scores(0)[0]) for s in jobs],
            )
            for mod, key, path in [
                (q, "J_VIEWS", q.j.OUT / "views.csv"),
                (q, "T_REG", q.t.OUT / "registration.json"),
                (q, "T_RESULT", q.t.OUT / "summary.json"),
                (q.j, "PROTOCOL", q.j.ROOT / "protocol.json"),
            ]:
                stack.enter_context(patch.object(mod, key, sha256(path)))
            hashes = {}
            for s in jobs:
                _, ident = example(tmp / s, s)
                ident.update(
                    scene=s, torch=str(torch.__version__), initial="f" * 64, protocol=q.j.PROTOCOL
                )
                path = q.j.ROOT / s / "a0/completed.json"
                write_json(
                    path,
                    {
                        "identity": ident,
                        "seconds": 100,
                        "rows": dict.fromkeys(q.j.MODES, scores(0)[1]),
                    },
                )
                hashes[s] = sha256(path)
            stack.enter_context(patch.object(q, "A0", hashes))
            write_json(q.OUT / "registration.json", q.registration(plan))
            with patch.object(q, "run_logged") as launch:
                for pair in q.j.assign(jobs, set(jobs), {}, 64):
                    q.launch(pair)
                self.assertEqual(launch.call_count, 2)
                for cmd, env, _ in (c.args for c in launch.call_args_list):
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + cmd[-1])
                    self.assertEqual(env["OMP_NUM_THREADS"], "32")
            for scene in jobs:
                q.worker(scene)
            root = q.OUT / scene
            with patch.object(q.a, "runner", side_effect=AssertionError("unexpected restart")):
                q.worker(scene)
            (root / "scores/gain9/complete.sha256").unlink()
            with patch.object(q.engine, "train", side_effect=AssertionError("unexpected training")):
                q.worker(scene)
            result = q.report()
            self.assertFalse(result["primary_confirmed"])  # one Gaussian cannot support a split
            self.assertTrue(result["color_used_both"])
            self.assertEqual(len(q.a.stage.csv_rows(q.OUT / "comparisons.csv")), 6)
            with ZipFile(q.OUT / "review_4u.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()), len(set(z.namelist())))
                self.assertFalse(any(p.endswith(".pt") for p in z.namelist()))
                self.assertIn("kitchen/policy/trained.json", z.namelist())
                self.assertIn("room/scores/depth/replay.json", z.namelist())
            (root / "policy/sh0.pt").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                q.worker(scene)
