"""4T. CPU schedule checks and six miniature paired continuations."""

import sys
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4s as q
import run_quality_4t as t
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval
from test_quality_4n import cpu_update, dummy
from test_quality_4o import example, grow
from test_quality_4o import simulate as prefix_blocks
from test_quality_4p import features, simulate
from test_quality_4r import arms, evidence

p = q.engine


u = t.engine


class Tests(unittest.TestCase):
    def test_design(self):
        base = p.design(arms())
        designs = u.design(base)
        self.assertEqual(len(designs), 11)
        self.assertEqual(
            designs["repeat"], dict(base["strong_swap"], control="a0", cadence="original")
        )
        self.assertEqual(designs[u.PRIMARY], dict(designs["repeat"], control="repeat", gain=9.0))
        original = set(range(14000, 19178, 2))
        for name, cfg in designs.items():
            self.assertEqual(cfg["end"], 19178)
            self.assertIn(cfg["control"], [*designs, "a0"])
            self.assertEqual(cfg["swap_bp"], {"wide9": 80, "plain9": 0}.get(name, 40))
            indices = [u.feature_index(cfg, i) for i in range(12000, 19178)]
            calls = [x for x in indices if x >= 14000 and x % 2 == 0]
            self.assertEqual(len(calls), u.calls(cfg))
            self.assertEqual(len(calls), len(set(calls)))
            self.assertEqual(
                len(calls), {"early": 3589, "spread": 3884, "original": 2589}[cfg["cadence"]]
            )
            for i in original:
                self.assertEqual(indices[i - 12000], i)
            self.assertEqual(u.q.p.expected(cfg)["shN"], 15589)
        with self.assertRaises(ValueError):
            u.design({"strong_swap": dict(base["strong_swap"], ramp=0.1)})

    def test_gates(self):
        rows = [
            {
                "scene": s,
                "seed": i,
                "arm": "gain9",
                "passed": True,
                "png_win": True,
                "quality_pass": True,
                "speed_pass": True,
                "seconds_left": 5.0,
                "alex_vs_clip_a0": 0.01,
                "png_vs_clip_a0_lpips_vgg": -0.001,
            }
            for s in t.A0
            for i in t.SEEDS
        ]
        rows[-1].update(png_win=False, png_vs_clip_a0_lpips_vgg=0.0001)
        result = t.summarize(rows, ["gain9"])
        self.assertTrue(result["primary_passed"])
        self.assertFalse(result["primary_png_confirmed"])
        self.assertEqual(
            result["counts"]["gain9"]["worst_margin"]["png_vs_clip_a0_lpips_vgg"], -0.0001
        )
        rows[0].update(passed=False, speed_pass=False, seconds_left=-0.01)
        self.assertFalse(t.summarize(rows, ["gain9"])["primary_passed"])
        with self.assertRaises(ValueError):
            t.summarize(rows[:-1], ["gain9"])

    def test_pipeline(self):
        class Data(list):
            def preload_images(self, num_workers):
                pass

        def runner(root, job, s, arm, seed):
            r, _ = example(root, s)
            r.cfg.seed = seed
            r.cfg.image_cache_workers = 1
            r.trainset = Data(r.trainset)
            r.order = p.order_for(seed, len(r.trainset))
            r.camera_sha = p.order_hash(r.order)
            write_json(root / "camera_order.json", r.order)
            r.writer = NS(close=lambda: None)
            old = r.cfg.strategy
            evidence(r, 1)
            r.cfg.strategy._grow_gs = old._grow_gs
            r.cfg.strategy._prune_gs = old._prune_gs
            return r

        def blocks(r, start, *args):
            return (simulate if start else prefix_blocks)(r, start, *args)

        def update(r, i):
            if i in q.o.CHECKS:
                return {"step": i, "camera": r.order[i], "parameter_abs": 0, "moment_rel": 0}

        def baseline(r, folder, arm, identity, setup):
            (folder / "final.pt").write_bytes(b"a0")
            write_json(
                folder / "growth.json", [{"step": i, "after": 1} for i in range(600, 20001, 100)]
            )
            return {
                "arm": arm,
                "updates": 30000,
                "identity": identity,
                "seconds": 100,
                "prefix_seconds": 0,
                "peak_bytes": 10,
                "parent": None,
                "checkpoint": sha256(folder / "final.pt"),
            }

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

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
                **{
                    pre + k: metrics[k]
                    for pre in ("trainer_", "png_", "original_")
                    for k in q.j.TOL
                },
            }
            return view, metrics

        def evaluate(r, folder, metrics):
            fake_eval(folder, *scores(0 if folder.name == "a0" else 0.01))

        dummy()
        prev = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev)
        torch.set_num_threads(1)
        self.addCleanup(setattr, sys, "path", sys.path[:])
        jobs = {s: {"device": s} for s in q.A0}
        plan = {"jobs": jobs, "runtime": {"torch": str(torch.__version__)}}
        configs = arms()
        for cfg in configs.values():
            cfg["end"] = 12006
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            for item in (
                patch.object(t, "OUT", Path(tmp) / "t"),
                patch.object(q, "OUT", Path(tmp) / "s"),
                patch.object(q.previous, "OUT", Path(tmp) / "r"),
                patch.object(q.j, "ROOT", Path(tmp) / "quality"),
                patch.object(q.a.stage, "A06_ARCHIVE", Path(tmp) / "inputs"),
                patch.object(torch.cuda, "get_rng_state", lambda device: torch.tensor([0])),
                patch.object(torch.cuda, "synchronize", lambda: None),
                patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
                patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
                patch.object(torch.cuda, "get_device_properties", lambda i: NS(uuid=scene)),
                patch.object(p.n, "run_blocks", blocks),
                patch.object(q.o, "prefix_update", update),
                patch.object(q.o.l, "monitor", lambda *args: nullcontext()),
                patch.object(q.a.s, "refine", lambda r, i: grow(r, i) if i % 100 == 0 else None),
                patch.object(q.a.s.g, "compute", lambda *a, **kw: (torch.tensor(0.1),)),
                patch.object(q.a.s, "fingerprint", lambda obj: "f" * 64),
                patch.object(q.a.g.probe, "fitting_band", lambda r: 0.5),
                patch.object(q.e, "train", baseline),
                patch.object(q, "evaluate", evaluate),
                patch.object(q.j, "scorer", lambda: None),
                patch.object(p, "runner", runner),
                patch.object(p.o, "render", render),
                patch.object(p, "feature_weights", features),
                patch.object(u, "feature_weights", features),
                patch.object(u, "FEATURE_START", 12002),
                patch.object(q.previous.engine, "FEATURE_START", 12002),
                patch.object(p.q.p, "FEATURE_START", 12002),
                patch.dict(
                    sys.modules,
                    quality_4m_triton=NS(update=cpu_update),
                    fcntl=NS(LOCK_EX=2, flock=lambda *a: None),
                ),
                patch("builtins.print"),
            ):
                stack.enter_context(item)
            write_json(q.previous.OUT / "registration.json", {"arms": dict.fromkeys(jobs, configs)})
            for name in ("comparisons.csv", "summary.json"):
                (q.previous.OUT / name).write_bytes(b"test")
            write_csv(
                q.previous.OUT / "views.csv",
                [dict(scene=s, arm="strong", plane="clip", **scores(0)[0]) for s in jobs],
            )
            write_json(q.j.ROOT / "protocol.json", plan)
            reg = q.registration(plan)
            write_json(q.OUT / "registration.json", reg)
            with patch.object(q.j, "PROTOCOL", sha256(q.j.ROOT / "protocol.json")):
                reg = q.registration(plan)
                write_json(q.OUT / "registration.json", reg)
                for scene in jobs:
                    for seed in q.SEEDS:
                        for phase in ("a0", "tails"):
                            q.worker(scene, seed, phase)
                q.report()
                stack.enter_context(patch.object(t, "RECEIPTS", t.receipt_digest()))
                stack.enter_context(patch.object(t, "OLD", {n: sha256(q.OUT / n) for n in t.OLD}))
                stack.enter_context(patch.object(q, "verify", return_value=plan))
                reg = t.registration(plan)
                write_json(t.OUT / "registration.json", reg)
                self.assertEqual(t.verify(False), plan)
                with patch.object(t, "run_logged") as launch:
                    for pair in t.j.assign(jobs, set(jobs), {}, 64):
                        t.launch(pair)
                    self.assertEqual(launch.call_count, 6)
                    for cmd, env, _ in (c.args for c in launch.call_args_list):
                        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + cmd[-1])
                        self.assertEqual(env["OMP_NUM_THREADS"], "32")
                for scene in jobs:
                    for seed in q.SEEDS:
                        t.worker(scene, seed)
                with patch.object(p, "runner", side_effect=AssertionError("unexpected restart")):
                    t.worker(scene, seed)
                root = t.OUT / scene / str(seed)
                (root / "gain9/complete.sha256").unlink()
                with patch.object(u, "train", side_effect=AssertionError("unexpected retrain")):
                    t.worker(scene, seed)
                result = t.report()
                # One synthetic row cannot support a split.
                self.assertEqual(result["strict_and_png_all_pairs"], ["plain9"])
                self.assertFalse(result["primary_passed"])
                self.assertEqual(len(t.a.stage.csv_rows(t.OUT / "comparisons.csv")), 66)
                with ZipFile(t.OUT / "review_4t.zip") as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("garden/45/gain9/replay.json", z.namelist())
                    self.assertIn("bicycle/44/a0/completed.json", z.namelist())
                    self.assertIn("controls/4s/bicycle/44/random_swap/trained.json", z.namelist())
                    self.assertEqual(len(z.namelist()), len(set(z.namelist())))
                    self.assertFalse(any(x.endswith(".pt") for x in z.namelist()))
                (root / "gain9/final.pt").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    t.worker(scene, seed)
                (q.OUT / scene / str(seed) / "shared/trained.json").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    t.registration(plan)


if __name__ == "__main__":
    unittest.main()
