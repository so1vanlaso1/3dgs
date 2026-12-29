"""Small CPU tests of visibility attribution, fixed budgets, transfer and resume."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4v as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4n import cpu_update, dummy
from test_quality_4o import data, example
from test_quality_4p import features, simulate
from test_quality_4r import arms, evidence
from test_quality_4u import scores

v = q.v


class Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_clocks(self):
        for anchor, sec, budget, end in [
            (182.37673, 251.61585, 260.45328, 19178),
            (241.35941, 328.63769, 317.80138, 18000),
        ]:
            old = {
                "updates": 19178,
                "seconds": sec,
                "blocks": [{"end": 14000, "cumulative": anchor}],
            }
            plan = v.schedule(old, budget)
            self.assertEqual(plan["end"], end)
            self.assertEqual(plan["reuse"], end == 19178)
            self.assertGreaterEqual(budget - plan["projected"], 8)
            with self.assertRaises(ValueError):
                v.schedule(old, anchor)
        x = {"identity": {"band": 0.4}}
        self.assertEqual(v.training_parent(x, "recover")["identity"]["band"], 0.2)
        self.assertEqual(x["identity"]["band"], 0.4)

    def test_resistance_to_one_view_and_charge(self):
        for n in (238, 213):
            a, b = v.groups(n)
            self.assertFalse(set(a) & set(b))
            self.assertEqual(sorted(a + b), list(range(n)))
        rows = {k: [[1.0, 1.0]] * 8 for k in v.RENDERS}
        rows["half"][2] = [0.01, 1]
        self.assertEqual(v.decision(rows, v.FIXED)["source"], "band")
        rows["half"][1] = [0.5, 1]
        self.assertEqual(v.decision(rows, v.FIXED)["source"], "half")
        rows["half"][1] = [0.5, 10]
        self.assertEqual(v.decision(rows, v.FIXED)["source"], "band")
        rec = {
            "select_seconds": 1,
            "filter_seconds": 2,
            "extra_seconds": 0.25,
            "select": v.decision(rows, v.FIXED),
            "adaptive": v.decision(rows, v.RENDERS),
        }
        variants = v.variants(dict(rec, changed=1))
        self.assertEqual(variants["adaptive"], ("band", 3.25))
        self.assertEqual(variants["select"], ("band", 1))
        self.assertEqual(variants["filter"], ("filter", 2))
        self.assertEqual(v.variants(dict(rec, changed=0))["filter"], ("half", 2))
        self.assertNotIn("filter", q.sources({"changed": 0}))
        rows["half"][0] = [float("nan"), 1]
        with self.assertRaises(ValueError):
            v.decision(rows, v.FIXED)
        self.assertFalse(q.improves({"png_psnr": 0.0, "original_psnr": 0.1}))

    def test_static_filter(self):
        x = torch.tensor([0.0, 1.0, -36.0, 0.0, 50.0])
        peaks = torch.zeros(5, 3)
        v.accumulate(
            peaks,
            torch.arange(4),
            torch.tensor([0.3, 0.3, 0.5, 0.3]),
            torch.tensor([[-2.0, 2.0, 1.0], [2.0, 2.0, 1.0], [-1.0, 1.0, 4.0], [-9.0, 9.0, 2.0]]),
            0.5,
        )
        v.accumulate(
            peaks,
            torch.tensor([0, 1]),
            torch.tensor([0.6, 0.3]),
            torch.tensor([[-100.0, 100.0, 2.0], [1.0, 1.0, 0.0]]),
            0.5,
        )
        new = v.attenuate(x, peaks)
        self.assertAlmostEqual(new[0].sigmoid().item(), 0.25)
        self.assertLess(new[3], -15)
        self.assertTrue(torch.equal(x[[1, 2, 4]], new[[1, 2, 4]]))
        self.assertEqual(peaks[1, 0], 2.0)
        with self.assertRaises(ValueError):
            v.attenuate(x, -peaks)

    def test_phase_and_rollback(self):
        p = torch.nn.Parameter(torch.ones(1))
        d = [data(i) for i in range(12)]

        def render(scene, **kw):
            h, w = kw["height"], kw["width"]
            self.assertEqual(kw["eps2d"], 0.075)
            self.assertEqual((h, w), (8, 8))
            if p.item() != 1:
                raise RuntimeError("forced guard failure")
            return (
                torch.zeros(1, h, w, 3),
                None,
                {"gaussian_ids": torch.tensor([0]), "depths": torch.tensor([0.4])},
            )

        r = NS(
            stage=NS(render=render),
            scene=NS(id=0),
            cfg=NS(far_plane=1.0),
            trainset=d,
            splats={"opacities": p},
        )
        with (
            patch("probe_a07_stage4g.credit", return_value=torch.tensor([[-1.0, 1.0, 2.0]])),
            self.assertRaisesRegex(RuntimeError, "forced guard"),
        ):
            v.calibrate(r, d, 0.5)
        self.assertEqual(p.item(), 1)
        d[1]["image_id"] = 3
        with self.assertRaises(ValueError):
            v.calibrate(r, d, 0.5)

    def test_both_scenes_required(self):
        rows = [
            {
                "scene": s,
                "arm": arm,
                "passed": True,
                "speed_pass": True,
                "quality_pass": True,
                "png_win": True,
                "confirmed": True,
                "improves_budget": True,
                "improves_control": False,
                "vs_native_a0_psnr": 0.1,
                "vs_clip_a0_psnr": 0.2,
                "png_vs_clip_a0_psnr": 0.2,
                "speedup": 2.1,
            }
            for s in q.A0
            for arm in q.ARMS
        ]
        self.assertEqual(len(rows), 28)
        self.assertTrue(q.summarize(rows)["primary_confirmed"])
        rows[-1]["confirmed"] = False
        self.assertFalse(q.summarize(rows)["primary_confirmed"])
        self.assertFalse(q.summarize(rows)["contribution_pass"])
        rows[0]["vs_native_a0_psnr"] = 0.01
        rows[-2]["speedup"] = 2.4
        rows[len(q.ARMS) - 2]["speedup"] = 2.2
        ranked = q.summarize(rows)["exploratory_shortlist"]
        self.assertEqual(ranked[0]["arm"], "recover_select")
        self.assertEqual(ranked[-1]["arm"], "budget_band")
        self.assertNotIn(v.PRIMARY, [x["arm"] for x in ranked])
        for x in rows:
            x["confirmed"] = False
        self.assertEqual(q.summarize(rows)["exploratory_shortlist"], [])
        with self.assertRaises(ValueError):
            q.summarize(rows[:-1])

    def test_two_lanes(self):
        jobs = {s: {"device": s} for s in q.A0}
        with patch.object(q, "run_logged") as launch, patch("builtins.print"):
            for pair in q.j.assign(jobs, set(jobs), {}, 64):
                q.launch(pair)
            self.assertEqual(launch.call_count, 2)
            for call in launch.call_args_list:
                cmd, env, log = call.args
                self.assertIn("run_quality_4v.py", cmd[2])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-" + cmd[-1])
                self.assertEqual(env["OMP_NUM_THREADS"], "32")
                self.assertEqual(log.stem, cmd[-1])

    def test_pipeline(self):
        class Data(list):
            def preload_images(self, num_workers):
                pass

        n = 250
        split = {"train": list(range(12)), "development": ["1"], "test": []}

        def runner(root, job, s, arm):
            r, ident = example(root, s)
            evidence(r, n)
            r.trainset = Data(data(i) for i in range(12))
            r.camera_sha = ident["order"]
            r.cfg.image_cache_workers = 1
            r.writer = NS(close=lambda: None)
            r.lineage.ids = torch.arange(n)
            r.lineage.birth = torch.full((n,), -1)
            r.lineage.next_id = n

            def remove(mask):
                r.lineage.ids = r.lineage.ids[~mask]
                r.lineage.birth = r.lineage.birth[~mask]

            def split_rows(sel, rest):
                r.lineage.ids = torch.cat((r.lineage.ids[rest], torch.tensor([n, n + 1])))
                r.lineage.birth = torch.cat((r.lineage.birth[rest], torch.full((2,), 12000)))
                r.lineage.next_id += 2

            r.lineage.on_remove = remove
            r.lineage.on_split = split_rows
            for k, p in r.splats.items():
                dims = {
                    "means": (3,),
                    "quats": (4,),
                    "scales": (3,),
                    "opacities": (),
                    "sh0": (1, 3),
                    "shN": (15, 3),
                }
                p.data = torch.ones(n, *dims[k])
                state = r.optimizers[k].state[p]
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            return r

        def render(r, d):
            return d["image"][None].float() / 510 + sum(p.mean() for p in r.splats.values()) / 24

        def blocks(*args):
            result = simulate(*args)
            result["blocks"][0]["gaussians"] = n
            return result

        def phase(r, d, i, near):
            y = torch.ones(1, 8, 8, 3) * 0.5
            bias = 0.02 if near == 0.25 else 0.04
            if r.splats["opacities"][0].item() < 0:
                bias = 0.01
            return y + bias, y, {"gaussian_ids": torch.tensor([0]), "depths": torch.tensor([0.3])}

        def delta(folder):
            return {"gain9": 0.01, "filter": 0.03, "half": 0.02}.get(folder.name, 0.01)

        def evaluate(r, folder, mode, near, end, sec):
            row = dict(
                scores(delta(folder))[1],
                training_seconds=sec,
                gaussians=n,
                updates=end,
                views=1,
                sh_degree=3,
            )
            write_json(folder / mode / "stats" / f"metrics_{end}.json", row)
            write_csv(
                q.j.views(folder, mode, end),
                [dict(name="1", decoded_rgb_sha256="hash", **scores(delta(folder))[1])],
            )
            return row

        def schedule(old, budget):
            reuse = old["identity"]["scene"] == "room"
            return {"end": 12008 if reuse else 12006, "reuse": reuse}

        dummy()
        self.addCleanup(setattr, sys, "path", sys.path[:])
        cfg = dict(arms()["strong"], gain=9.0, swap_bp=40, cadence="original", end=12008)
        plan = {"jobs": {s: {"device": s} for s in q.A0}, "runtime": {}}
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            tmp = Path(tmp)
            for item in (
                patch.object(q, "OUT", tmp / "4v"),
                patch.object(q.u, "OUT", tmp / "4u"),
                patch.object(q.j, "ROOT", tmp / "quality"),
                patch.object(q.j, "OUT", tmp / "4j"),
                patch.object(q.u.t, "OUT", tmp / "4t"),
                patch.object(q.a.stage, "A06_ARCHIVE", tmp / "inputs"),
                patch.object(torch.cuda, "get_rng_state", lambda device: torch.tensor([0])),
                patch.object(torch.cuda, "synchronize", lambda: None),
                patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
                patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
                patch.object(torch.cuda, "get_device_properties", lambda i: NS(uuid=scene)),
                patch.object(q.a.s.g, "compute", lambda *a, **kw: None),
                patch.object(q.a.s, "fingerprint", lambda x: "f" * 64),
                patch.object(q.a.g.probe, "fitting_band", lambda r: 0.5),
                patch.object(q.j, "scorer", lambda: None),
                patch.object(q.a, "runner", runner),
                patch.object(q.a, "split_for", lambda s: split),
                patch.object(q.o, "render", render),
                patch.object(q.engine.n, "run_blocks", blocks),
                patch.object(q.engine, "feature_weights", features),
                patch.object(q.engine, "FEATURE_START", 12002),
                patch("quality_4r_engine.FEATURE_START", 12002),
                patch.object(q.engine.q.p, "FEATURE_START", 12002),
                patch.object(v, "schedule", schedule),
                patch.object(v, "phase", phase),
                patch("probe_a07_stage4g.credit", return_value=torch.tensor([[-1.0, 1.0, 2.0]])),
                patch.object(q.a, "evaluate", evaluate),
                patch.object(q.j, "replay", lambda r, folder, *a: [scores(delta(folder))[0]]),
                patch.dict(
                    sys.modules,
                    quality_4m_triton=NS(update=cpu_update),
                    fcntl=NS(LOCK_EX=2, flock=lambda *a: None),
                ),
                patch("builtins.print"),
            ):
                stack.enter_context(item)
            write_json(q.j.ROOT / "protocol.json", plan)
            write_json(q.u.t.OUT / "registration.json", {"arms": {"gain9": cfg}, "sources": {}})
            write_json(q.u.t.OUT / "summary.json", {})
            q.j.OUT.mkdir()
            write_csv(
                q.j.OUT / "views.csv",
                [
                    dict(scene=s, arm="a0", plane=p, **scores(0)[0])
                    for s in q.A0
                    for p in ("native", "clip")
                ],
            )
            for mod, key, path in [
                (q.u, "J_VIEWS", q.j.OUT / "views.csv"),
                (q.u, "T_REG", q.u.t.OUT / "registration.json"),
                (q.u, "T_RESULT", q.u.t.OUT / "summary.json"),
                (q.j, "PROTOCOL", q.j.ROOT / "protocol.json"),
            ]:
                stack.enter_context(patch.object(mod, key, sha256(path)))
            hashes = {}
            stack.enter_context(patch.object(q.u, "A0", hashes))
            for s in q.A0:
                r = runner(q.u.OUT / s, {}, s, "uniform")
                ident = {
                    "scene": s,
                    "device": s,
                    "torch": str(torch.__version__),
                    "band": 0.5,
                    "order": r.camera_sha,
                    "protocol": q.j.PROTOCOL,
                    "initial": "f" * 64,
                }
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
            write_json(q.u.OUT / "registration.json", q.u.registration(plan))
            write_json(q.u.OUT / "summary.json", {})
            h = sha256(q.u.OUT / "registration.json")
            for s in q.A0:
                parent = q.u.OUT / s
                r = runner(parent, {}, s, "uniform")
                folder = parent / "shared"
                folder.mkdir()
                growth = [
                    {"step": i, "before": n, "after": n, "added": 0, "pruned": 0, "recycled": 0}
                    for i in range(600, 12000, 100)
                ]
                r.strategy_state["growth_history"] = growth
                q.u.e.save_fork(r, folder / "fork.pt", 12000)
                torch.save(r.splats.state_dict(), folder / "ema.pt")
                shared = {
                    "identity": q.u.baseline(s)["identity"],
                    "updates": 12000,
                    "registration": h,
                    "resets": [3000, 6000],
                    "growth": growth,
                    "setup": 1,
                    "transfer": 0.5,
                    "seconds": 13,
                    "gaussians": n,
                    "peak_bytes": 10,
                    "clocks": q.engine.n.clocks(r),
                    "checkpoint": sha256(folder / "fork.pt"),
                    "ema": sha256(folder / "ema.pt"),
                    "checks": [
                        {"step": i, "camera": r.order[i], "parameter_abs": 0, "moment_rel": 0}
                        for i in q.o.CHECKS
                    ],
                    "blocks": [
                        {
                            "start": i * 1000,
                            "end": (i + 1) * 1000,
                            "seconds": 1,
                            "cumulative": i + 2,
                            "gaussians": n,
                        }
                        for i in range(12)
                    ],
                }
                q.m.seal(folder, shared)
                q.engine.train(r, parent, parent / "gain9", shared, "gain9", cfg, h, r.trainset)
                rec = q.m.receipt(parent / "gain9")
                write_json(parent / "policy/trained.json", {})
                q.u.evaluate(
                    r,
                    parent / "scores/gain9",
                    q.u.spec(parent, rec, "gain9", 0.5, rec["seconds"]),
                    None,
                )
            stack.enter_context(patch.object(q, "RECEIPTS", q.receipt_digest()))
            write_json(q.OUT / "registration.json", q.registration(plan))
            with patch.object(q.engine, "train", wraps=q.engine.train) as train:
                for scene in q.A0:
                    q.worker(scene)
                self.assertEqual(train.call_count, 3)
                self.assertEqual(
                    [x.args[3]["identity"]["band"] for x in train.call_args_list], [0.25, 0.5, 0.25]
                )
            with patch.object(q.a, "runner", side_effect=AssertionError("unexpected resume")):
                q.worker(scene)
            root = q.OUT / scene / "recover"
            (root / "scores/filter/complete.sha256").unlink()
            with patch.object(q.engine, "train", side_effect=AssertionError("unexpected training")):
                q.worker(scene)
            report = q.report()
            self.assertTrue(report["primary_confirmed"])
            self.assertTrue(report["contribution_pass"])
            self.assertEqual(report["filter_beats_half_both"], list(v.TRACKS))
            self.assertEqual(report["adaptive_beats_select_both"], list(v.TRACKS))
            rows = q.a.stage.csv_rows(q.OUT / "comparisons.csv")
            self.assertEqual(len(rows), 28)
            self.assertEqual(rows[-1]["source"], "filter")
            self.assertGreater(float(rows[-1]["seconds"]), float(rows[-3]["seconds"]))
            with ZipFile(q.OUT / "review_4v.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()), len(set(z.namelist())))
                self.assertFalse(any(p.endswith(".pt") for p in z.namelist()))
                self.assertIn("controls/4u/room/shared/trained.json", z.namelist())
                self.assertIn("kitchen/recover/policy/trained.json", z.namelist())
            path = root / "policy/opacity.pt"
            path.write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                q.worker(scene)
