"""CPU fixtures only. CUDA LPIPS and optimizer parity are also required at launch."""

import contextlib
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import edit
import export
import external
import internal
import inventory
import numpy as np
import run
import scoring
import torch
from core import (
    CACHE,
    METRICS,
    PIN,
    ROOT,
    SCENES,
    VAR,
    digest,
    directory,
    load,
    read,
    rows,
    scheduled,
    seal,
    sealed,
    sha,
    split,
    task,
    write,
)

import report


class Final(unittest.TestCase):
    def test_handoff_conditions(self):
        import resume_shared as handoff

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(handoff, "OUT", Path(d)),
            patch.object(handoff, "matches", return_value=True),
        ):
            proc = Path(d) / "proc"
            log = Path(d) / "runs/official/room/42/DRGS/fit/worker.log"
            write(log.with_name("job.json"), {})
            children = proc / "task/10/children"
            write(children, "135 ")
            self.assertFalse(handoff.waiting(proc))
            write(children, "")
            self.assertTrue(handoff.waiting(proc))
            write(log, "")
            self.assertFalse(handoff.waiting(proc))

    def test_shared_fit(self):
        import core

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(core, "OUT", Path(d)),
            patch.object(run, "OUT", Path(d)),
        ):
            job = scheduled({})["official/room/42/DRGS"]
            fit = directory(job["task"]) / "fit"
            write(Path(d) / "registration.json", {})
            write(fit / "job.json", job)

            def launch(*args, **kwargs):
                write(fit / "fit.json", {})
                return SimpleNamespace(returncode=0)

            with (
                patch.object(run, "capture", return_value="new") as git,
                patch.object(run.subprocess, "run", side_effect=launch) as spawn,
            ):
                run.run_stage(job, "fit", {})
                run.run_stage(job, "fit", {})
                git.assert_called_once_with("git", "rev-parse", "HEAD")
                spawn.assert_called_once()
            self.assertTrue(run.completed(job, "fit"))
            self.assertEqual(load(fit / "execution.json")["gpu_policy"], "shared")

    def test_renderer_headers(self):
        import environment

        with tempfile.TemporaryDirectory() as d:
            for name in ("FastGS", "Graphdeco"):
                source = Path(d) / name
                header = source / environment.RENDER_HEADER
                write(
                    header, "#pragma once\nstd::uintptr_t a; uint32_t b; uint64_t c;\n"
                )
                raw = header.read_bytes()
                self.assertEqual(
                    environment.renderer_headers(source),
                    b"#include <cstdint>\n#include <stdint.h>\n" + raw,
                )
                self.assertEqual(header.read_bytes(), raw)

    def test_upgrade_guard(self):
        with (
            patch.object(
                run,
                "capture",
                side_effect=[
                    run.OFFICIAL,
                    "scripts/drgs_final/core.py\nscripts/drgs_final/environment.py",
                ],
            ),
            self.assertRaisesRegex(ValueError, "unexpected changes"),
        ):
            run.shared_upgrade({"revision": run.ORIGINAL}, "new")

    def test_split(self):
        names = list(range(33))
        self.assertEqual(split(names, "dev")["development"], [1, 10, 19, 28])
        self.assertEqual(split(names, "official")["test"], [0, 8, 16, 24, 32])
        with self.assertRaises(ValueError):
            split(names + [1], "dev")

    def test_clocks(self):
        from quality_4ac_official import order_hash, sequence
        from quality_4s_engine import order_for
        from quality_4s_engine import order_hash as repeat

        self.assertEqual(repeat(sequence(250)), order_hash(sequence(250)))
        self.assertNotEqual(repeat(order_for(43, 250)), repeat(order_for(44, 250)))
        import quality_4p_engine as p

        self.assertEqual(p.expected(PIN["short"])["shN"], 16500)
        self.assertEqual(p.expected(dict(PIN["short"], period=1))["shN"], 21000)
        self.assertTrue(internal.o.n is internal.t.n)
        import quality_4ab_engine as ab

        self.assertEqual(ab.design(PIN["short"])["short"], PIN["short"])

    def test_history(self):
        self.assertAlmostEqual(inventory.history()["speed"], 1.8907159)
        self.assertEqual(inventory.history()["quality_pass"], 14)
        self.assertEqual(
            digest(read(ROOT / "scripts/a07_quality_config.json").encode()),
            PIN["config"],
        )

    def test_plan(self):
        jobs = scheduled()
        self.assertEqual(len(jobs), 33)
        self.assertEqual(inventory.estimate(jobs)["new_updates"], 729000)
        self.assertEqual({j["phase"] for j in jobs.values()}, {0, 1, 2, 6, 7})
        self.assertEqual({j["seed"] for j in jobs.values()}, {42})
        self.assertEqual(len({j["device"] for j in jobs.values()}), 2)
        old = {**jobs, "dev/room/45/DRGS": {}, "dev/bicycle/42/no_rms": {}}
        args = SimpleNamespace(
            action="run", benchmark=None, method=None, seed=None, scene=None
        )
        self.assertEqual(run.select(old, args), jobs)
        for scene in SCENES:
            self.assertEqual(
                {j["method"] for j in jobs.values() if j["scene"] == scene},
                {"DRGS", "FastGS", "Graphdeco"},
            )

    def test_partial_resume(self):
        import core

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(core, "OUT", Path(d)),
            patch.object(run, "OUT", Path(d)),
        ):
            jobs = scheduled()
            write(Path(d) / "registration.json", {"jobs": jobs})
            subset = {name: job for name, job in jobs.items() if job["scene"] == "room"}

            def finish(job, mode, env):
                stage = directory(job["task"]) / mode
                write(
                    stage / (mode + ".json"),
                    {"training_s": 1, "updates": 1, "peak_bytes": 1},
                )
                seal(stage, run.stage_key(job, mode))

            finish(subset["official/room/42/DRGS"], "fit", {})
            finish(subset["official/room/42/DRGS"], "score", {})
            finish(subset["official/room/42/FastGS"], "fit", {})
            failures = {}
            with patch.object(run, "run_stage", side_effect=finish) as start:
                run.runner(
                    SimpleNamespace(action="run", scene=None),
                    {"jobs": jobs},
                    subset,
                    [(["room"], {}), ([], {})],
                    failures,
                    set(),
                )
            self.assertEqual(failures, {})
            self.assertEqual(
                [
                    (call.args[0]["method"], call.args[1])
                    for call in start.call_args_list
                ],
                [
                    ("DRGS", "mesh"),
                    ("FastGS", "score"),
                    ("Graphdeco", "fit"),
                    ("Graphdeco", "score"),
                    ("Graphdeco", "mesh"),
                ],
            )

    def test_mesh_upgrade(self):
        import core

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(core, "OUT", Path(d)),
            patch.object(run, "OUT", Path(d)),
        ):
            jobs = scheduled()
            old = {k: j for k, j in jobs.items() if j["protocol"] == "official"}
            self.assertEqual(len(old), 27)
            self.assertEqual(core.official_jobs(old), jobs)
            mesh = "mesh/room/42/DRGS"
            parent = "closeout/room/42/DRGS"
            old[parent] = {"task": parent}
            old[mesh] = dict(jobs[mesh], deps=[parent])
            write(directory(parent) / "fit/complete.json", {})
            self.assertEqual(core.official_jobs(old)[mesh], old[mesh])
            wall = directory(mesh) / "mesh/wall.json"
            write(wall, {"seconds": 90})
            meshes = {k: j for k, j in jobs.items() if j["protocol"] == "mesh"}
            pending = set(meshes) - {mesh}
            run.mesh_estimate(meshes, pending)
            self.assertEqual(
                load(Path(d) / "mesh_estimate.json")["serial_seconds"], 450
            )

    def test_stop_targets(self):
        import stop

        log = stop.RESULTS / "drgs_recovery.log"
        self.assertEqual(stop.identify(["bash", "-c", stop.RETRY], log), "queue")
        self.assertEqual(stop.identify(stop.RETRY.split(), log), "queue")
        self.assertIsNone(
            stop.identify(["bash", "-c", stop.RETRY], log.parent / "other.log")
        )
        self.assertIsNone(stop.identify(["python", "-u", "/other/run.py", "run"], log))
        self.assertEqual(
            stop.identify(["python", "-u", "scripts/drgs_final/run.py", "run"], log),
            "runner",
        )

    def test_control_trajectory(self):
        # Exercise every post-update boundary without CUDA or actual optimization.
        r = SimpleNamespace(
            cfg=SimpleNamespace(near_plane=0.01, image_cache_workers=1),
            order=[0],
            splats=torch.nn.ParameterDict(
                {"means": torch.nn.Parameter(torch.ones(1, 3))}
            ),
            trainset=SimpleNamespace(preload_images=lambda **kw: None),
            strategy_state={
                "growth_history": [{"step": i} for i in range(600, 20001, 100)]
            },
        )

        class Samples:
            def __getitem__(self, k):
                return {}

            def preload_images(self, **kw):
                pass

        r.trainset = Samples()
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            loss = torch.ones(1)
            stack.enter_context(patch.object(internal.a, "baseline", lambda *a: loss))
            stack.enter_context(
                patch.object(internal.a.s.g, "compute", lambda *a: None)
            )
            for name in (
                "synchronize",
                "reset_peak_memory_stats",
                "max_memory_reserved",
                "max_memory_allocated",
            ):
                stack.enter_context(patch.object(torch.cuda, name, lambda: 0))
            job = dict(
                scheduled()["official/room/42/DRGS"],
                protocol="dev",
                method="control",
                new_updates=30000,
            )
            rec = internal.train(job, Path(d), r, {})
            self.assertEqual(
                [s["updates"] for s in rec["states"]], list(range(3000, 30001, 3000))
            )
            self.assertEqual(
                torch.load(Path(d) / "live_21000.pt", weights_only=True)["step"], 20999
            )

    def test_drgs_boundaries(self):
        # Run real orchestration and EMA clocks with tiny synthetic operations.
        import types

        g = internal
        loss = torch.ones(1)
        ident = {
            "initial": "A",
            "order": "B",
            "scene": "room",
            "device": "test",
            "band": 0.2,
            "fit_s": 0,
            "seed": 42,
        }

        class Samples:
            def __getitem__(self, k):
                return {"image_id": 0, "image": torch.ones(1, 1, 3)}

            def preload_images(self, **kw):
                pass

        splats = torch.nn.ParameterDict({"means": torch.nn.Parameter(torch.ones(1, 3))})
        r = SimpleNamespace(
            splats=splats,
            device="cpu",
            cfg=SimpleNamespace(
                near_plane=0.01, image_cache_workers=1, strategy=SimpleNamespace()
            ),
            order=[0] * 30000,
            trainset=Samples(),
            check_camera=lambda *a: None,
            strategy_state={"growth_history": []},
        )

        def save(r, f, u):
            torch.save(u, f)

        def prefix(r, p, identity, reg, fit, cache, transfer):
            folder = p / "shared"
            folder.mkdir()
            info = g.t.n.run_blocks(r, 0, 12000, 0, lambda i: loss)
            save(r, folder / "fork.pt", 12000)
            torch.save(r.splats.state_dict(), folder / "ema.pt")
            g.o.m.seal(
                folder,
                dict(
                    identity=ident,
                    updates=12000,
                    setup=0,
                    gaussians=1,
                    clocks=g.t.q.p.expected(dict(PIN["short"], end=12000)),
                    checkpoint=sha(folder / "fork.pt"),
                    ema=sha(folder / "ema.pt"),
                    resets=[3000, 6000],
                    checks=list(g.o.CHECKS),
                    growth=[{"step": i} for i in range(600, 12000, 100)],
                    **info,
                ),
            )

        def backward(rgb, target, cfg, i, weights, stats):
            if i >= 14000 and not i % 2:
                stats.append(torch.zeros(()))
            return loss

        def step(r, cfg, i, steps):
            for k in steps:
                if k != "shN" or i % 2 or cfg["period"] == 1:
                    steps[k] += 1
            r.current = steps

        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as ctx:
            ctx.enter_context(
                patch.dict(
                    sys.modules,
                    {"quality_4m_triton": types.SimpleNamespace(update=None)},
                )
            )
            import core

            ctx.enter_context(patch.object(core, "OUT", Path(d)))
            for name in (
                "synchronize",
                "reset_peak_memory_stats",
                "max_memory_reserved",
                "max_memory_allocated",
            ):
                ctx.enter_context(patch.object(torch.cuda, name, lambda: 0))

            def restore(r, f, u):
                r.current = g.t.q.p.expected(dict(PIN["short"], end=u))

            for obj, name, func in [
                (g.a.s.g, "compute", lambda *a: None),
                (g.o, "cache_views", lambda r: (r.trainset, 0)),
                (g.o, "prefix", prefix),
                (g.o.e, "restore", restore),
                (g.o.e, "save_fork", save),
                (g.t.n, "clocks", lambda r: r.current.copy()),
                (g.t, "feature_weights", lambda d: None),
                (g.t, "redistribute", lambda *x: {"moved": 1}),
                (g.o, "render", lambda *x: None),
                (g.t, "backward", backward),
                (g.aa, "backward", backward),
                (g.t, "optimize", step),
                (g, "sample_opt", lambda r, j, fn, ev: fn()),
                (g, "apply_model", lambda *a: None),
                (g.calibration, "calibration", lambda *a: None),
            ]:
                ctx.enter_context(patch.object(obj, name, func))
            for m in (
                "DRGS",
                "standard",
                "no_rms",
                "no_projection",
                "no_swap",
                "single_sh",
                "fused",
            ):
                job = dict(
                    scheduled()["official/room/42/DRGS"],
                    task="dev/room/42/" + m,
                    protocol="dev",
                    method=m,
                    new_updates=21000 - VAR.get(m, 0),
                )
                folder = g.directory(job["task"]) / "fit"
                folder.mkdir(parents=True)
                result = g.train(job, folder, r, ident)
                self.assertEqual(
                    result["clocks"]["shN"], 21000 if m == "single_sh" else 16500
                )
                self.assertEqual(result["states"][-1]["kind"], "ema")
                if m == "DRGS":
                    h = result["fork15"]
                    self.assertEqual(len(result["states"]), 8)
                    for checkpoint in (
                        "shared/trained.json",
                        "14000/fork.json",
                        "15000/fork.json",
                    ):
                        self.assertTrue(
                            (
                                Path(d) / "runs/dev/room/42/DRGS/fit" / checkpoint
                            ).is_file()
                        )
                if m in ("standard", "no_rms"):
                    self.assertEqual(result["fork15"], h)

    def test_model(self):
        x = {
            "splats": {
                k: torch.ones((4, *shape))
                for k, shape in {
                    "means": (3,),
                    "scales": (3,),
                    "opacities": (),
                    "quats": (4,),
                    "sh0": (1, 3),
                    "shN": (15, 3),
                }.items()
            },
            "step": 20999,
            "near_plane": 0.3,
        }
        internal.check_model(x, 21000)
        with self.assertRaises(ValueError):
            internal.check_model(x, 20999)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ema.pt"
            torch.save(x, f)
            r = SimpleNamespace(
                cfg=SimpleNamespace(strategy=SimpleNamespace()),
                device="cpu",
                splats={k: torch.nn.Parameter(v * 0) for k, v in x["splats"].items()},
            )
            self.assertEqual(internal.apply_model(r, f, 21000), 0.3)
            self.assertTrue(torch.equal(r.splats["means"], x["splats"]["means"]))
        x["splats"]["shN"] = torch.ones(4, 3, 15)
        with self.assertRaises(ValueError):
            internal.check_model(x, 21000)

    def test_planes(self):
        from run_quality_4x import decide

        scores = {"band": [[2, 2], [3, 3]], "three_quarters": [[1, 1], [1, 1]]}
        policy = {"scores": scores, "decision": decide(scores)}
        vals = list(
            scoring.conditions(
                {"method": "DRGS"},
                {
                    "identity": {"band": 0.4},
                    "states": [{"near": 0.01}, {}],
                    "policy": policy,
                },
            )
        )
        np.testing.assert_allclose([v[2] for v in vals], [0.01, 0.4, 0.3])

    def test_pixels(self):
        a, b = scoring.tensors(
            np.array([[[0, 0, 0], [255, 128, 0]]], dtype=np.uint8), "cpu"
        )
        self.assertEqual(tuple(b.shape), (1, 3, 1, 1))
        self.assertAlmostEqual(b[0, 1, 0, 0].item(), 128 / 255)
        self.assertEqual(a.max().item(), 0)
        with self.assertRaises(ValueError):
            scoring.tensors(np.zeros((1, 3, 3), np.uint8), "cpu")

    def test_edit(self):
        x = np.arange(30, dtype=np.float32).reshape(10, 3)
        faces = np.array([[i, i + 1, i + 2] for i in range(8)])
        ids, w = edit.selection(x, faces, x[0], 42)
        pred = x.copy()
        pred[ids, 0] += w
        self.assertTrue(edit.compare(x, faces, pred, pred, faces, ids, 1e-5)["passed"])
        bad = pred.copy()
        bad[-1, 1] += 1
        self.assertFalse(edit.compare(x, faces, pred, bad, faces, ids, 1e-5)["passed"])
        with self.assertRaises(ValueError):
            edit.compare(x, faces, pred, pred, faces[::-1], ids, 1e-5)

    def test_seals(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write(p / "state", "frozen")
            self.assertFalse(sealed(p))
            seal(p, "v")
            self.assertTrue(sealed(p, "v"))
            with self.assertRaises(ValueError):
                sealed(p, "w")
            write(p / "state", "edited")
            with self.assertRaises(ValueError):
                sealed(p, "v")

    def test_report(self):
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            import core

            out = Path(d) / "fixture"
            for module in (core, run, report, export):
                stack.enter_context(patch.object(module, "OUT", out))
            jobs = scheduled({})
            reg = {
                "jobs": jobs,
                "revision": "fixture",
                "workload": inventory.estimate(jobs),
            }
            write(out / "registration.json", reg)
            write(out / "registration.sha256", sha(out / "registration.json"))
            write(out / "environment.json", {"torch": "fixture"})
            for s, count, metric in [("room", 2, 30), ("garden", 3, 20)]:
                for m in ("DRGS", "FastGS", "Graphdeco"):
                    j = jobs[task("official", s, 42, m)]
                    root = directory(j["task"])
                    state = {
                        "file": "x.pt",
                        "kind": "ema",
                        "updates": 21000,
                        "seconds": 5,
                        "near": 0.1,
                        "count": 100,
                        "checkpoint": "fixture",
                    }
                    fit = root / "fit"
                    write(
                        fit / "fit.json",
                        {
                            "training_s": 5,
                            "identity": {"order": "order", "initial": "initial"},
                            "history": False,
                        },
                    )
                    write(fit / "x.pt", "fixture")
                    write(
                        fit / "monitor.json",
                        {
                            "telemetry": [
                                {"compute_processes": 2, "worker_pid_visible": True}
                            ]
                        },
                    )
                    write(fit / "execution.json", {"revision": "updated"})
                    v = [
                        {
                            "view": str(i),
                            "width": 1,
                            "height": 1,
                            "target": "target",
                            "path": "sample.png",
                            "psnr": metric,
                            "ssim": 0.7,
                            "lpips_vgg": 0.2,
                            "lpips_alex": 0.25,
                        }
                        for i in range(count)
                    ]
                    write(
                        root / "score/scores.json",
                        [
                            dict(
                                state,
                                views=v,
                                condition="deployment" if m == "DRGS" else "native",
                                fps=5,
                            )
                        ],
                    )
                    for mode in ("fit", "score"):
                        write(root / mode / "wall.json", {"seconds": 6})
                        seal(root / mode, run.stage_key(j, mode))
            from PIL import Image

            Image.new("RGB", (2, 1)).save(out / "sample.png")
            report.generate(reg, {})
            for record in rows(out / "benchmark_per_scene.csv"):
                self.assertEqual(record["fit_revision"], "updated")
                self.assertEqual(record["isolated"], "False")
                self.assertEqual(record["peak_compute_processes"], "2")
            self.assertEqual(
                float(rows(out / "benchmark_aggregate.csv")[0]["psnr"]), 25
            )
            self.assertFalse(load(out / "benchmark_summary.json")["complete"])
            self.assertTrue((out / "figures/06_training.pdf").is_file())
            write(out / "runs/dev/room/45/DRGS/fit/old.pt", "exclude")
            write(out / "runs/mesh/room/42/DRGS/mesh/surface.ply", "mesh")
            run.package()
            with zipfile.ZipFile(out.parent / "fixture_review.zip") as z:
                self.assertIn("SHA256SUMS", z.namelist())
                self.assertIn("benchmark_mesh.csv", z.namelist())
                self.assertIn("runs/mesh/room/42/DRGS/mesh/surface.ply", z.namelist())
                self.assertNotIn("runs/dev/room/45/DRGS/fit/old.pt", z.namelist())
                self.assertIn("runs/official/room/42/DRGS/fit/x.pt", z.namelist())
                self.assertIsNone(z.testzip())

    def test_modes(self):
        v = {
            "targets": "t",
            "device": "x",
            "scene": "room",
            "seed": 42,
            "protocol": "dev",
            "dataset": "h",
            "method": "DRGS",
            "order": "q",
            "initial": "x",
            "seconds": 1,
            "task": "example",
            "updates": 21000,
            "isolated": True,
        }
        for p in ("", "trainer_"):
            v.update({p + k: t for k, t in zip(METRICS, [28, 0.8, 0.2, 0.2])})
        b = dict(
            v,
            method="control",
            seconds=2,
            psnr=27,
            ssim=0.79,
            lpips_vgg=0.21,
            trainer_psnr=27,
            trainer_ssim=0.79,
            trainer_lpips_vgg=0.21,
        )
        self.assertTrue(report.joint(v, b, b)["quality_pass"])
        self.assertFalse(report.joint(v, b, dict(b, ssim=0.8))["quality_pass"])
        with self.assertRaises(ValueError):
            report.joint(v, b, dict(b, order="different"))
        self.assertIsNone(
            report.paired(v, dict(b, isolated=False), "control")["speedup"]
        )

    def test_external_sources(self):
        import ast

        for path, name in (
            (ROOT / ".cache/drgs-original", "Graphdeco"),
            (ROOT / ".tools/FastGS-a07", "FastGS"),
            (CACHE / "FastGS", "FastGS"),
            (CACHE / "Graphdeco", "Graphdeco"),
        ):
            if not (path / "train.py").exists():
                continue
            src = read(path / "train.py")
            tree = ast.parse(src)
            fn = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "training"
            )
            ns = {}
            exec(compile(ast.Module([fn], []), str(path / "train.py"), "exec"), ns)  # noqa: S102 - pinned trainer source
            external.instrument(ns["training"], None, None, None)
            mod = {}
            exec(compile(read(path / "arguments/__init__.py"), "args", "exec"), mod)  # noqa: S102 - pinned trainer source
            for s in SCENES:
                external.arguments(path, SimpleNamespace(**mod), name, s, path, path)


class MeshSmoke(unittest.TestCase):
    def test_mesh(self):
        import importlib.util

        if os.getenv("DRGS_SKIP_MESH") == "1" or not importlib.util.find_spec("open3d"):
            self.skipTest("no local Open3D")
        import geometry as g
        import open3d as od

        mesh = od.geometry.TriangleMesh.create_sphere(
            radius=0.8, resolution=100
        ).translate([0, 0, 2])
        model, _oriented = g.clean(mesh, 0.01)
        self.assertLess(g.topology(model)["triangles"], g.topology(mesh)["triangles"])
        K = np.array([[200.0, 0, 120], [0, 200.0, 100], [0, 0, 1]])
        im, res = g.panel(g.scene(model), K, np.eye(4), 200, 240)
        self.assertEqual(im.shape, (200, 240, 3))
        z = res["t_hit"].numpy()
        z[~np.isfinite(z)] = 0
        self.assertLess(
            np.median(g.consistency((z, K, np.eye(4)), (z, K, np.eye(4)))), 1e-6
        )
        exe = ROOT / ".tools/blender-4.5.4-windows-x64/blender.exe"
        if (CACHE / "blender.path").exists():
            exe = Path(read(CACHE / "blender.path").strip())
        if not exe.exists():
            return
        with tempfile.TemporaryDirectory() as d, patch.object(g, "CACHE", Path(d)):
            write(Path(d) / "blender.path", str(exe))
            value = g.edit(Path(d), "bonsai", model, K, np.eye(4), 200, 240, 4.0)
            self.assertTrue(value["passed"], value)
            self.assertEqual(value["outside"], 0)
