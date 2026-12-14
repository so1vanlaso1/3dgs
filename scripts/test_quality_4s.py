"""Tiny CPU replicas exercise both lanes, all seeds and the full 4S review path."""

import sys
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4s as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval
from test_quality_4n import cpu_update, dummy
from test_quality_4o import example, grow
from test_quality_4o import simulate as prefix_blocks
from test_quality_4p import features, simulate
from test_quality_4r import arms, evidence

p = q.engine


class Tests(unittest.TestCase):
    def test_design(self):
        configs = p.design(arms())
        self.assertEqual(len(configs), 8)
        self.assertEqual(configs["strong"], dict(arms()["strong"], control="mid"))
        for name, cfg in configs.items():
            self.assertEqual(cfg["end"], 19178)
            self.assertEqual(cfg["gain"], 3 if name in ("mid", "swap", "small_swap") else 6)
            self.assertEqual(cfg.get("random_parent", False), name.startswith("random"))
        for seed in q.SEEDS:
            a, b = [q.schedule(s, seed, configs) for s in q.A0]
            self.assertCountEqual(a["tails"], configs)
            self.assertEqual(a["tails"], b["tails"][::-1])
            self.assertEqual(a["phases"], b["phases"][::-1])
        orders = [p.order_for(seed, 147) for seed in q.SEEDS]
        self.assertEqual(len(set(map(p.order_hash, orders))), 3)
        for order in orders:
            self.assertCountEqual(order[:147], range(147))
        with self.assertRaises(ValueError):
            p.order_for(42, 147)

    def test_random(self):
        r = dummy()
        n = 5000
        r.cfg.seed = 43
        evidence(r, n)
        r.lineage.ids = torch.arange(n)
        r.lineage.birth = torch.full((n,), -1)
        r.lineage.birth[-20:] = 11999
        r.strategy_state["grad2d"][:100] = 0
        state = torch.get_rng_state()
        for bp in (10, 40):
            src, dst, x = q.previous.engine.select_rows(r, bp)
            alt, donors, y = p.random_rows(r, bp)
            self.assertTrue(torch.equal(dst, donors))
            self.assertEqual(x["moved"], n * bp // 10000)
            self.assertEqual(x["moved"], y["moved"])
            self.assertEqual(y, p.random_rows(r, bp)[2])
            self.assertFalse(alt[-20:].any() or (alt & dst).any())
            self.assertFalse(torch.equal(src, alt))
            self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_random_split(self):
        r = dummy()
        n = 250
        evidence(r, n)
        r.cfg.seed = 43
        r.lineage.ids = torch.arange(n)
        r.lineage.birth = torch.full((n,), -1)
        r.lineage.birth[-1] = 11900
        r.lineage.next_id = n

        expected = p.random_rows(r, 40)[0].nonzero().flatten().tolist()

        def remove(mask):
            r.lineage.ids = r.lineage.ids[~mask]
            r.lineage.birth = r.lineage.birth[~mask]

        def split(sel, rest):
            self.assertEqual(r.lineage.ids[sel].tolist(), expected)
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
        info = p.random_split(r, ema, 40)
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

    def test_strict(self):
        rows = [
            {
                "scene": s,
                "seed": seed,
                "arm": name,
                "speed_pass": True,
                "quality_pass": True,
                "passed": True,
                "png_win": True,
            }
            for s in q.A0
            for seed in q.SEEDS
            for name in ("strong", "swap")
        ]
        rows[0]["png_win"] = False
        rows[-1]["passed"] = False
        result = q.summarize(rows, ["strong", "swap"])
        self.assertEqual(result["strict_all_pairs"], ["strong"])
        self.assertFalse(result["primary_png_confirmed"])
        self.assertEqual(result["strict_and_png_all_pairs"], [])
        with self.assertRaises(ValueError):
            q.summarize(rows[:-1] + rows[:1], ["strong", "swap"])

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
            cfg["end"] = 12002
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            for item in (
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
                patch.object(q.previous.engine, "FEATURE_START", 12000),
                patch.object(p.q.p, "FEATURE_START", 12000),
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
                with patch.object(q, "run_logged") as launch:
                    for pair in q.j.assign(jobs, set(jobs), {}, 64):
                        q.launch(pair)
                    self.assertEqual(launch.call_count, 12)
                    for cmd, env, _ in (c.args for c in launch.call_args_list):
                        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + cmd[-1])
                        self.assertEqual(env["OMP_NUM_THREADS"], "32")
                for scene in jobs:
                    for seed in q.SEEDS:
                        for phase in reg["schedule"][scene][str(seed)]["phases"]:
                            q.worker(scene, seed, phase)
                with patch.object(p, "runner", side_effect=AssertionError("unexpected restart")):
                    q.worker(scene, seed, "a0")
                    q.worker(scene, seed, "tails")
                root = q.OUT / scene / str(seed)
                (root / "strong/complete.sha256").unlink()
                with patch.object(p, "train", side_effect=AssertionError("unexpected retrain")):
                    q.worker(scene, seed, "tails")
                result = q.report()
                self.assertEqual(result["strict_and_png_all_pairs"], ["strong", "mid"])
                self.assertTrue(result["primary_replicated"])
                self.assertEqual(len(q.a.stage.csv_rows(q.OUT / "comparisons.csv")), 48)
                with ZipFile(q.OUT / "review_4s.zip") as z:
                    self.assertIsNone(z.testzip())
                    self.assertIn("garden/45/random_swap/replay.json", z.namelist())
                    self.assertEqual(len(z.namelist()), len(set(z.namelist())))
                    self.assertFalse(any(x.endswith(".pt") for x in z.namelist()))
                with self.assertRaises(ValueError):
                    q.assert_pair(root, dict(q.check_shared(root)["identity"], initial="b" * 64))
                write_json(root / "camera_order.json", p.order_for(43, 6))
                with self.assertRaises(ValueError):
                    q.baseline_status(root)
                write_json(root / "camera_order.json", p.order_for(seed, 6))
                (root / "swap/final.pt").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    q.status(root / "swap", q.check_shared(root), reg["arms"]["swap"])


if __name__ == "__main__":
    unittest.main()
