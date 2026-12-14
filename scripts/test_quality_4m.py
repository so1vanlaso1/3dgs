"""Synthetic Stage 4M checks. No training, Calypso files or remote access."""

import hashlib
import struct
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4m as q
import torch
from run_a05_mip360 import read_json, sha256, write_csv, write_json

m = q.m


def samples(order, n):
    rows = []
    for j in range(q.bench.PAIRS):
        for variant in ("unpacked", "foreach", "triton"):
            rows.append(
                dict(
                    step=n + j,
                    camera=order[n + j],
                    first=j % 2 == 0,
                    variant=variant,
                    rgb_mae=0.0,
                    loss_abs=0.0,
                    gradient_rel=0.0,
                    parameter_abs=0.0,
                    moment_rel=0.0,
                    **{
                        pre + k + "_ms": 1 if pre else 0.8
                        for pre in ("ref_", "")
                        for k in ("total", "forward", "backward", "blend", "adam", "shN")
                    },
                )
            )
    return rows


def probes(step):
    return [
        {"step_index": step, "camera": str(c), "patch": p, "rgb_mse": 1.0, "gradient_mse": 1.0}
        for c in (2, 3)
        for p in range(16)
    ]


def fake_eval(folder, view, metrics):
    rec = m.receipt(folder)
    rec["rows"] = {}
    n = rec["updates"]
    for mode in (*q.j.MODES, "raw_clip"):
        metric = dict(
            **metrics, training_seconds=rec["seconds"], gaussians=1, updates=n, views=1, sh_degree=3
        )
        rec["rows"][mode] = metric
        write_json(folder / mode / "stats" / f"metrics_{n}.json", metric)
        write_csv(
            q.j.views(folder, mode, n), [dict(name="1", decoded_rgb_sha256="hash", **metrics)]
        )
    write_json(folder / "completed.json", rec)
    write_json(folder / "replay.json", {key: [view] for key in q.j.MODES})
    (folder / "complete.sha256").write_text(q.k.seal(folder))


def simulate(root, parent):
    order = read_json(root / "camera_order.json")
    r = NS(
        splats=torch.nn.ParameterDict({"means": torch.ones(1)}),
        trainset=range(120),
        order=order,
        cfg=NS(),
        device="cpu",
        reset_steps=[3000, 6000],
        strategy_state={},
        scene=NS(validate=lambda: None),
        lineage=NS(ids=torch.tensor([0]), birth=torch.tensor([-1]), next_id=1),
    )
    loss = torch.tensor(0.1)

    def history(u):
        return [
            {"step": i, "before": 1, "after": 1, "pruned": 0, "recycled": 0, "added": 0}
            for i in range(600, min(12000, u), 100)
        ]

    def restore(r, path, u):
        r.strategy_state["growth_history"] = history(u)
        r.reset_steps = [3000, 6000] + ([9000] if "reset" in path.parts else [])

    def first(r, policy, i, ema):
        policy.counts["full"] += 1
        if i % 100 == 0:
            r.strategy_state["growth_history"] = history(i + 1)
        ema["means"].zero_()
        return loss

    def late(r, i, ema):
        if i == 19178:
            if stop:
                raise InterruptedError
            assert ema["means"].item() == 0
        return loss

    def intervene(r, arm):
        if arm == "reset":
            r.reset_steps.append(9000)
        return {"means": torch.ones(1)}

    with (
        patch.object(m.l, "monitor", lambda *_: nullcontext()),
        patch.object(m.e, "suffix", first),
        patch.object(m.l, "dense_step", late),
        patch.object(m.e, "restore", restore),
        patch.object(m.e, "save_fork", lambda r, path, i: path.write_bytes(b"fork")),
        patch.object(m, "intervene", intervene),
        patch.object(m, "probe", lambda r, i, *args: probes(i)),
        patch.object(torch.cuda, "synchronize", lambda: None),
        patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
        patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
        patch("builtins.print"),
    ):
        m.branch_point(r, root, root, parent, sha256(q.OUT / "registration.json"))
        shared = q.check_shared(root, parent)
        for arm in q.ARMS:
            stop = arm == "reset"
            if stop:
                with unittest.TestCase().assertRaises(InterruptedError):
                    m.train(r, root, arm, parent, shared, shared)
                stop = False
            prev, _ = q.status(root, arm, parent, shared)
            assert prev["updates"] == (19178 if arm == "reset" else 9001)
            m.train(r, root, arm, parent, shared, prev)
            assert q.status(root, arm, parent, shared)[0]["updates"] == 30000


def fixture():
    base = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2}
    win = {"psnr": 21.0, "ssim": 0.81, "lpips_vgg": 0.19}
    controls = []
    for path in (q.OUT, q.l.OUT, q.k.OUT):
        write_json(path / "registration.json", {})
    write_json(q.j.ROOT / "protocol.json", {})
    for scene in q.A0:
        root = q.OUT / scene
        order = [i % 120 for i in range(30000)]
        identity = {
            "band": 0.4,
            "device": scene,
            "order": hashlib.sha256(struct.pack("<30000q", *order)).hexdigest(),
        }
        write_json(root / "camera_order.json", order)
        write_json(
            q.a.stage.A06_ARCHIVE / "datasets" / f"{scene}.json",
            {"views": [{"name": str(i)} for i in range(8)]},
        )
        write_json(root / "development_split.json", q.a.split_for(scene))
        parent = {
            "identity": identity,
            "checkpoint": scene,
            "seconds": 60,
            "updates": 9000,
            "peak_bytes": 1,
        }
        write_json(q.k.OUT / scene / "prefix/completed.json", parent)
        write_json(
            q.j.ROOT / scene / "a0/completed.json",
            {"seconds": 100, "rows": dict.fromkeys(q.j.MODES, base)},
        )
        for n, state in q.bench.STATES[scene].items():
            m.seal(
                root / "bench" / str(n),
                {
                    "registration": sha256(q.OUT / "registration.json"),
                    "identity": identity,
                    "state": state,
                    "updates": n,
                    "rows": samples(order, n),
                },
            )
        simulate(root, parent)
        view = dict(
            view="1",
            target="hash",
            **{b + s: 1 for b in q.j.BINS for s in ("_pixels", "_sum")},
            **{p + k: v for p in ("trainer_", "png_", "original_") for k, v in win.items()},
        )
        controls.append(dict(arm="full_prefix", scene=scene, plane="clip", **view))
        for arm in q.ARMS:
            for n in q.ENDS:
                fake_eval(root / arm / str(n), view, win)
    for name in ("views", "scenes"):
        write_csv(q.k.OUT / (name + ".csv"), controls)


class Tests(unittest.TestCase):
    def test_measurement(self):
        order = list(range(12))
        rows = samples(order, 0)
        self.assertTrue(all(x["promising"] for x in q.bench.summarize(rows, order, 0)))
        rows[0]["gradient_rel"] = 0.004
        rows[1]["moment_rel"] = 1e-4
        rows[2]["nonfinite"] = "parameter_abs"
        self.assertFalse(any(x["promising"] for x in q.bench.summarize(rows, order, 0)))
        with self.assertRaises(ValueError):
            q.bench.summarize(rows[:-1], order, 0)

    def test_recovery(self):
        before = probes(9000)
        rows = [r for t in m.HORIZONS for r in probes(9000 + t)]
        rows[0]["gradient_mse"] = 2
        rows[-1]["rgb_mse"] = 2
        result = m.recovery(before, rows)
        self.assertEqual(result[0]["returned"], 31)
        self.assertEqual(result[-1]["returned"], 32)
        self.assertEqual(result[-1]["currently_recovered"], 31)
        with self.assertRaises(ValueError):
            m.recovery(before, rows[:-1])

    def test_reset(self):
        params = torch.nn.ParameterDict({"opacities": torch.tensor([1.0, -9.0])})
        p = params["opacities"]
        opt = torch.optim.Adam([p])
        opt.state[p] = {
            "step": torch.tensor(9001.0),
            "exp_avg": torch.ones(2),
            "exp_avg_sq": torch.ones(2),
        }
        r = NS(
            splats=params,
            optimizers={"opacities": opt},
            cfg=NS(strategy=NS(prune_opa=0.005)),
            strategy_state={},
            reset_steps=[3000, 6000],
        )
        before = m.intervene(r, "off")
        after = m.intervene(r, "reset")
        self.assertEqual(before["opacities"][0], 1.0)
        self.assertAlmostEqual(after["opacities"][0].sigmoid().item(), 0.01)
        self.assertEqual(after["opacities"][1], -9.0)
        state = opt.state[params["opacities"]]
        self.assertEqual(state["step"].item(), 9001)
        self.assertEqual(state["exp_avg"].sum() + state["exp_avg_sq"].sum(), 0)
        with self.assertRaises(ValueError):
            m.intervene(r, "reset")

    def test_report(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(q, "OUT", Path(temp) / "new"),
            patch.object(q.l, "OUT", Path(temp) / "l"),
            patch.object(q.k, "OUT", Path(temp) / "k"),
            patch.object(q.j, "ROOT", Path(temp) / "original"),
            patch.object(q.a.stage, "A06_ARCHIVE", Path(temp) / "inputs"),
        ):
            fixture()
            result = q.report()
            self.assertEqual(result["strict_pass_both"], [])
            self.assertEqual(len(result["quality_pass_both"]), 4)
            self.assertFalse(result["reset_followup"])
            self.assertEqual(len(result["benchmark_candidates"]), 3)
            with ZipFile(q.OUT / "review_4m.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("garden/reset/30000/replay.json", z.namelist())
                self.assertIn("bicycle/bench/19178/trained.json", z.namelist())
                self.assertFalse(any(n.endswith(".pt") for n in z.namelist()))
            root = q.OUT / "garden"
            folder = root / "reset/19178"
            rec = m.receipt(folder)
            m.seal(folder, {**rec, "resets": [3000, 6000]})
            with self.assertRaisesRegex(ValueError, "Training evidence"):
                q.report()
            m.seal(folder, rec)
            (folder / "replay.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "evaluation"):
                q.report()
            (root / "bench/24000/trained.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "record"):
                q.report()
