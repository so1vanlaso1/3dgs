"""CPU tests for Stage 4L, without training or access to Calypso."""

import hashlib
import struct
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4l as q
import torch
from run_a05_mip360 import read_json, sha256, write_csv, write_json

engine = q.engine


class Tests(unittest.TestCase):
    def test_schedule_and_ema(self):
        self.assertEqual(q.ENDS, (19178, 24000, 30000))
        for i in (9000, 11999):
            self.assertEqual(engine.rates(i), q.a.g.rates(i))
        for i in (12000, 19177, 19178, 23999, 29999):
            self.assertEqual(engine.rates(i), (q.a.g.rates(min(i, 19177))[0], 1.0))
        with self.assertRaises(ValueError):
            engine.rates(30000)
        ema = {"x": torch.zeros(2)}
        splats = {"x": torch.ones(2)}
        snap = engine.endpoint_ema(splats, ema, 19178)
        torch.testing.assert_close(snap["x"], torch.full((2,), 1 - 2 ** (-2 / 64)))
        self.assertEqual(ema["x"].sum(), 0)
        self.assertIs(engine.endpoint_ema(splats, ema, 24000), ema)

    def test_screen(self):
        base = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2}
        ref = {"seconds": 100, "rows": {"native": base, "clip": {**base, "ssim": 0.81}}}
        scores = {pre + m: x for pre in ("trainer_", "png_") for m, x in base.items()}
        for ssim, time, quality, passed in [
            (0.81, 50, False, False),
            (0.82, 50.1, True, False),
            (0.82, 50, True, True),
        ]:
            metrics = {"training_seconds": time, "psnr": 21, "ssim": ssim, "lpips_vgg": 0.19}
            rec = {
                "seconds": time,
                "updates": 19178,
                "prefix_seconds": 38,
                "rows": {"clip": metrics},
            }
            out = q.compare("garden", rec, scores, scores, ref)
            self.assertEqual((out["quality_pass"], out["passed"]), (quality, passed))
        rows = [
            {
                "scene": s,
                "updates": n,
                "quality_pass": True,
                "speed_pass": True,
                "passed": (n == 24000 if s == "bicycle" else n == 30000),
            }
            for s in q.A0
            for n in q.ENDS
        ]
        self.assertEqual(q.summary(rows)["strict_pass_both"], [])
        with self.assertRaises(ValueError):
            q.summary(rows[1:])

    def test_devices(self):
        jobs = {"bicycle": {"device": "first"}, "garden": {"device": "second"}}
        lanes = list(q.j.assign(jobs, {"second", "first"}, {}, 64))
        self.assertEqual(
            [(s, e["CUDA_VISIBLE_DEVICES"], e["OMP_NUM_THREADS"]) for s, e in lanes],
            [(["bicycle"], "GPU-first", "32"), (["garden"], "GPU-second", "32")],
        )
        with self.assertRaises(ValueError):
            list(q.j.assign(jobs, {"first", "other"}, {}, 64))

    def test_run_and_resume(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "OUT", Path(tmp) / "new"),
            patch.object(q.k, "OUT", Path(tmp) / "4k"),
            patch.object(q.j, "ROOT", Path(tmp) / "quality"),
            patch.object(q.a.stage, "A06_ARCHIVE", Path(tmp) / "inputs"),
        ):
            fixture()
            result = q.report()
            self.assertEqual(result["strict_pass_both"], [])
            self.assertEqual(result["quality_pass_both"], list(q.ENDS))
            with ZipFile(q.OUT / "review_4l.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("garden/30000/replay.json", z.namelist())
                self.assertIn("controls/4k/views.csv", z.namelist())
                self.assertFalse(any(n.endswith(".pt") for n in z.namelist()))
            self.assertEqual(len(q.a.stage.csv_rows(q.OUT / "views.csv")), 12)
            folder = q.OUT / "garden/30000"
            (folder / "replay.json").write_text("[]")
            with self.assertRaises(ValueError):
                q.status("garden")
            (folder / "final.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                q.status("garden")


def simulate(root, parent, scene):
    # Simulate the actual segment ledger and serialization, with all rendering
    # and optimizer calls replaced. Interrupt just after the first checkpoint.
    hist = [{"step": i, "after": 1} for i in range(600, 12000, 100)]
    r = SimpleNamespace(
        splats=torch.nn.ParameterDict({"means": torch.ones(1)}),
        trainset=range(120),
        order=[i % 120 for i in range(30000)],
        cfg=SimpleNamespace(),
        device="cpu",
        reset_steps=[3000, 6000],
        optimizers={"shN": None},
        strategy_state={"growth_history": hist},
        scene=SimpleNamespace(validate=lambda: None),
        lineage=SimpleNamespace(ids=[1], birth=[0]),
    )
    loss = torch.tensor(0.1)

    def first(r, policy, i, ema):
        policy.counts["full"] += 1
        ema["means"].zero_()
        return loss

    def late(r, i, ema, timer):
        if i == 19178 and stop:
            raise InterruptedError()
        if i == 19178:
            assert ema["means"].item() == 0
        return loss

    def run():
        par, prev, src, _ = q.status(scene)
        engine.train(r, root, par, sha256(q.OUT / "registration.json"), prev, src)

    with (
        patch.object(engine, "monitor", lambda *_: nullcontext()),
        patch.object(engine, "Timer", lambda: SimpleNamespace(result=dict)),
        patch.object(engine.e, "suffix", first),
        patch.object(engine, "dense_step", late),
        patch.object(engine.e, "restore", lambda *_: None),
        patch.object(engine.e, "save_fork", lambda r, path, i: path.write_bytes(b"fork")),
        patch.object(torch.cuda, "synchronize", lambda: None),
        patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
        patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
        patch("builtins.print"),
    ):
        stop = True
        with unittest.TestCase().assertRaises(InterruptedError):
            run()
        rec = read_json(root / "19178/trained.json")
        for key, val in (
            ("prefix_seconds", 0),
            ("shN_steps", 0),
            ("previous", "changed"),
            ("profile", []),
        ):
            with unittest.TestCase().assertRaises(ValueError):
                q.validate({**rec, key: val}, parent, parent, 19178)
        stop = False
        run()
        assert q.status(scene)[1]["updates"] == 30000


def fixture():
    base = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2}
    win = {"psnr": 21.0, "ssim": 0.81, "lpips_vgg": 0.19}
    rows = []
    controls = []
    write_json(q.OUT / "registration.json", {})
    write_json(q.j.ROOT / "protocol.json", {})
    write_json(q.k.OUT / "registration.json", {})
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
        simulate(root, parent, scene)
        view = {
            "view": "1",
            "target": "hash",
            **{b + s: 1 for b in q.j.BINS for s in ("_pixels", "_sum")},
            **{p + m: v for p in ("png_", "trainer_", "original_") for m, v in win.items()},
        }
        controls.append({"arm": "full_prefix", "scene": scene, "plane": "clip", **view})
        rows.append(controls[-1])
        for n in q.ENDS:
            folder = root / str(n)
            rec = read_json(folder / "trained.json")
            rec["rows"] = {}
            for mode in (*q.j.MODES, "raw_clip"):
                metric = {
                    **win,
                    "training_seconds": rec["seconds"],
                    "gaussians": 1,
                    "updates": n,
                    "views": 1,
                    "sh_degree": 3,
                }
                rec["rows"][mode] = metric
                write_json(folder / mode / "stats" / f"metrics_{n}.json", metric)
                write_csv(
                    q.j.views(folder, mode, n), [{"name": "1", "decoded_rgb_sha256": "hash", **win}]
                )
            write_json(folder / "completed.json", rec)
            write_json(folder / "replay.json", {key: [view] for key in q.j.MODES})
            (folder / "complete.sha256").write_text(q.k.seal(folder))
    write_csv(q.k.OUT / "views.csv", rows)
    write_csv(q.k.OUT / "scenes.csv", controls)


if __name__ == "__main__":
    unittest.main()
