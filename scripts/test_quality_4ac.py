"""Offline CPU and synthetic two-lane campaign checks for the unified experiment."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import run_quality_4ac as run
import torch
from quality_4ac_engine import LONG, REFERENCE
from test_quality_4ab import configs
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data
from test_quality_4p import features, simulate
from test_quality_4r import evidence

e = run.ac
off = run.official


def row(s, i, n):
    return dict(
        scene=s,
        seed=i,
        arm=n,
        policy="adaptive",
        quality_pass=True,
        passed=False,
        quality_misses="",
        seconds=100.0,
        a0_seconds=185.0,
        **dict.fromkeys(run.x.METRICS, 1.0),
    )


class Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.variants = e.design(configs()["short"])

    def test_rules(self):
        rows = [
            row(s, i, n)
            for s, i in run.NINE + run.REPEATS
            for n in (REFERENCE, "fast", "quality")
        ]
        for r in rows:
            if r["arm"] == "fast":
                r["seconds"] = 89.0
            if r["arm"] == "quality":
                r["png_psnr"] += 0.12
        names = [REFERENCE, "fast", "quality"]
        self.assertEqual(
            run.shortlist(rows, names, run.SCREEN, 2)[0], ["quality", "fast"]
        )
        self.assertEqual(run.choose(rows, names), "fast")
        rows[-2]["quality_pass"] = False
        self.assertEqual(run.choose(rows, names), "quality")
        rows[-1]["png_ssim"] = 0.99
        self.assertEqual(run.choose(rows, names), REFERENCE)
        rows[-1]["quality_pass"] = rows[-3]["quality_pass"] = False
        self.assertIsNone(run.choose(rows, names))
        with self.assertRaises(ValueError):
            run.choose(rows[:-1], names)
        with self.assertRaises(ValueError):
            run.choose(rows + [rows[0]], names)

    def test_randomized_increment(self):
        router = e.Router(384, 768, "uplift", 42)
        first = (0, 1, True, (False, False, False), 384)
        router.observe(1, 15000, first, [[0.2, 0], [0.2, 0]], 0.1, 1.0)
        router.observe(1, 15100, first, [[0.1, 0], [0.16, 0]], 0.1, 1.0)
        self.assertAlmostEqual(router.report()["paired_delta"], 0.06)
        self.assertEqual(router.report()["randomized"], 1)
        with self.assertRaises(ValueError):
            router.observe(1, 15200, first, [[float("nan"), 0], [0, 0]], 0.1, 1.0)
        for name in e.POLICIES:
            router = e.Router(784, 1184, name, 42)
            for t in range(100):
                (y, x, size), dec = router.choose(2, 15000 + 4 * t)
                self.assertLessEqual(y + size, 784)
                self.assertLessEqual(x + size, 1184)
                self.assertEqual(size % 8, 0)
                router.observe(
                    2, 15000 + 4 * t, dec, [[0.1, 0.2]] * len(router.windows), 0.1, 1.0
                )
            if name != "random":
                self.assertEqual(router.trace["refresh"], 25)
                self.assertTrue(all(r["last"] >= 0 for r in router.state(2)))

    def test_official(self):
        names = [f"{i}.jpg" for i in range(41)]
        split = off.partition(names)
        self.assertEqual(split["test"], names[::8])
        self.assertFalse(set(split["test"]) & set(split["train"]))
        self.assertEqual(len(split["train"]), 35)
        self.assertEqual(len(off.sequence(35)), 30000)

        class Dataset:
            images = None

            def __len__(self):
                return len(self.indices)

        with (
            TemporaryDirectory() as tmp,
            patch.object(run.a, "configure"),
            patch.object(run.a.s, "schedule", return_value=[]),
        ):
            runner = NS(
                trainset=Dataset(),
                valset=Dataset(),
                parser=NS(image_names=names),
                cfg=NS(seed=42, test_every=8),
                arm="fast",
                output=Path(tmp),
            )
            off.full_split(runner, split)
            self.assertEqual([names[i] for i in runner.valset.indices], split["test"])
            self.assertEqual(
                [names[i] for i in runner.trainset.indices], split["train"]
            )
            self.assertEqual(set(runner.order), set(range(35)))
            with self.assertRaises(ValueError):
                off.full_split(runner, dict(split, test=[]))
        self.assertEqual(off.chain(REFERENCE), ["shared", "common", "trunk", "short"])
        self.assertEqual(off.chain(LONG)[-1], "long")
        self.assertEqual(off.chain("combined"), ["shared", "common", "combined"])
        with (
            patch.object(
                run.m, "receipt", return_value={"identity": {}, "registration": "h"}
            ),
            patch.object(run.engine, "validate", return_value="ok"),
        ):
            self.assertEqual(
                off.validate(
                    Path("tail/shared"),
                    {"updates": 15000},
                    {},
                    {"variants": {}, "configs": {"shared": {}}},
                    "h",
                ),
                "ok",
            )
        rows = [
            {
                "scene": s,
                "seconds": 300,
                "gaussians": 10,
                "peak_bytes": 500,
                "fps_1080p": 5,
                "png_psnr": 27.8,
                "png_ssim": 0.82,
                "png_lpips_vgg": 0.22,
            }
            for s in run.y.SCENES
        ]
        result = off.benchmark(rows)
        self.assertFalse(result["matched_speed_comparison"])
        self.assertTrue(result["published"]["FastGS"]["quality_dominates"])
        self.assertFalse(result["published"]["FastGS-Big"]["quality_dominates"])
        with self.assertRaises(ValueError):
            off.benchmark(rows[:-1])

    def test_crop(self):
        router = e.Router(768, 768, "budget", 42)
        self.assertIsNone(router.quadrant(0, 768, 768))
        router.observe(
            0,
            15000,
            (0, 3, False, (False, False, False), 384),
            [[0.01, 0.02], [0.01, 0.02], [0.01, 0.02], [0.5, 0.1]],
            0.2,
            1.0,
        )
        self.assertEqual(router.quadrant(0, 768, 768), 3)
        self.assertEqual(router.reserve(0, 1), 2)
        d = data(1)
        d["image"] = torch.rand(17, 23, 3)
        for i in (1, 3, 5, 7):
            part = e.crop(d, i)
            x, y = (-part["K"][:2, 2]).long().tolist()
            torch.testing.assert_close(part["image"], d["image"][y : y + 9, x : x + 12])
            self.assertEqual(part["image"].shape, (9, 12, 3))
            torch.testing.assert_close(d["K"], torch.eye(3))
        self.assertEqual(
            sum(e.tiled(self.variants["crop"], i) for i in range(15000, 21000)), 2100
        )

    def test_reference_gradients(self):
        cfg = dict(configs()["short"], detail=False)
        target = torch.rand(1, 27, 33, 3)
        for i in (15000, 15001, 15002):
            x = torch.rand_like(target, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            ref = e.aa.backward(x, target, cfg, i, features("cpu"), [])
            p = None if i % 2 else (*e.t.q.position("original", i, 27, 33), 24)
            actual = e.backward(y, target, cfg, i, features("cpu"), [], p)
            torch.testing.assert_close(ref, actual, rtol=0, atol=0)
            torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)

    def test_edit(self):
        r = dummy()
        n = 1000
        evidence(r, n)
        r.lineage.birth = torch.full((n,), -1)

        def remove(mask):
            r.lineage.birth = r.lineage.birth[~mask]

        def split(sel, rest):
            r.lineage.birth = torch.cat(
                (r.lineage.birth[rest], torch.full((2,), 15000))
            )

        r.lineage.on_remove = remove
        r.lineage.on_split = split
        ema = {}
        for k, p in r.splats.items():
            p.data = torch.ones(n, {"quats": 4, "opacities": 1}.get(k, 3))
            if k == "opacities":
                p.data[0] = -10
            state = r.optimizers[k].state[p]
            state["exp_avg"] = state["exp_avg_sq"] = torch.ones_like(p)
            ema[k] = p.detach().clone()
        self.assertEqual(e.relocate(r, ema, 15000), 1)
        for k, p in r.splats.items():
            self.assertEqual(len(p), n)
            self.assertEqual(len(ema[k]), n)
            self.assertTrue((r.optimizers[k].state[p]["exp_avg_sq"][-2:] == 0).all())

    def test_continuations(self):
        class Event:
            def __init__(self, enable_timing):
                pass

            def record(self):
                pass

            def elapsed_time(self, other):
                return 1.0

        def model():
            r = dummy()
            r.cfg.strategy = NS()
            r.cfg.seed = 42
            r.check_camera = lambda i, j: self.assertEqual(j, r.order[i])
            for k, opt in r.optimizers.items():
                opt.state[r.splats[k]]["step"].fill_(13500 if k == "shN" else 15000)
            return r

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

        cache = [data(i) for i in range(120)]
        model()
        with (
            TemporaryDirectory() as tmp,
            patch.object(torch.cuda, "Event", Event),
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(torch.cuda, "get_rng_state", lambda d: torch.get_rng_state()),
            patch.object(e.t.n, "run_blocks", simulate),
            patch.object(e.t.o, "render", render),
            patch.object(e.t, "feature_weights", features),
            patch.object(e, "END", 15016),
            patch.object(e, "relocate", return_value=1),
            patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
        ):
            parent = Path(tmp)
            r = model()
            e.t.o.e.save_fork(r, parent / "fork.pt", 15000)
            torch.save(r.splats.state_dict(), parent / "ema.pt")
            shared = {
                "updates": 15000,
                "clocks": e.t.n.clocks(r),
                "gaussians": 1,
                "seconds": 99,
                "peak_bytes": 1,
                "identity": {"band": 0.4},
                "ema": run.sha256(parent / "ema.pt"),
                "checkpoint": run.sha256(parent / "fork.pt"),
            }
            for name, cfg in self.variants.items():
                folder = parent / name
                folder.mkdir()
                cfg = dict(cfg, end=15016, stop=15016)
                e.train(model(), parent, folder, shared, cfg, "hash", cache)
                rec = run.m.receipt(folder)
                self.assertEqual(rec["feature_calls"], e.calls(cfg))
                if cfg["edit"]:
                    self.assertEqual(rec["edits"], [1])
                    continue
                e.validate(folder, shared, cfg, "hash")
                with self.assertRaises(ValueError):
                    e.validate(folder, shared, cfg, "wrong")

    def test_campaign_replay(self):
        reg = {
            "variants": self.variants,
            "limit": 2,
            "devices": {s: str(i % 2) for i, (s, _) in enumerate(run.NINE)},
        }

        def hist(s, files):
            return [row(s, 42, n) for n in (REFERENCE, LONG)]

        def endpoint(s, i, arm, *args):
            r = row(s, i, run.OLD.get(arm, arm))
            if arm == "combined":
                r["seconds"] = 85.0
            r.update(speedup=1.8)
            return [r]

        with (
            TemporaryDirectory() as tmp,
            patch.object(run, "OUT", Path(tmp)),
            patch.object(run, "historical", hist),
            patch.object(run, "endpoint", endpoint),
            patch.object(run, "run_logged") as launch,
            patch.object(run, "package"),
            patch("builtins.print"),
        ):
            run.write_json(run.OUT / "registration.json", reg)
            run.campaign({}, reg, reg["devices"], True, False)
            self.assertEqual(
                run.read_json(run.OUT / "freeze.json")["winner"], "combined"
            )
            launched = [
                (c.args[0][-5], int(c.args[0][-3]), c.args[0][-1])
                for c in launch.call_args_list
            ]
            self.assertEqual(len(set(launched)), len(launched))
            self.assertEqual(sum(n == "common" for _, _, n in launched), 10)
            self.assertFalse(any(n == "official" for _, _, n in launched))
            launch.reset_mock()
            run.campaign({}, reg, {}, False, False)
            launch.assert_not_called()
            run.write_json(run.OUT / "freeze.json", {"winner": "modified"})
            with self.assertRaises(ValueError):
                run.campaign({}, reg, {}, False, False)
