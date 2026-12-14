"""Offline policy, accounting, gate and archive tests. No model training."""

import hashlib
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4k as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json


class Tests(unittest.TestCase):
    def test_texture(self):
        y = (torch.arange(99).reshape(1, 9, 11, 1) % 2).float().expand(-1, -1, -1, 3)
        x = (0.3 + 0.4 * y).requires_grad_()
        loss = q.k.texture_loss(x, y)
        self.assertGreater(float(loss.detach()), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(float((x.grad * (y - x.detach())).sum()), 0)
        for z in (y, 1 - y, torch.ones_like(y), 1.3 * y):
            self.assertEqual(float(q.k.texture_loss(z, y)), 0)
        self.assertEqual(float(x.grad[:, 8:].abs().sum()), 0)

    def test_accumulation(self):
        grads = []
        p = SimpleNamespace(grad=None)
        opt = SimpleNamespace(
            param_groups=[{}],
            step=lambda: grads.append((p.grad.item(), opt.param_groups[0]["lr"])),
            zero_grad=lambda **kw: setattr(p, "grad", None),
        )
        r = SimpleNamespace(splats={"shN": p}, base_lr={"shN": 1}, optimizers={"shN": opt})
        pending = 0
        for i in range(1, 8):
            p.grad = torch.tensor(float(i)) if p.grad is None else p.grad + i
            pending = q.k.update(r, 1, 1, pending, 4, i in (1, 7))
        self.assertEqual(pending, 0)
        self.assertEqual(grads, [(1, 1), (3.5, 2), (6.5, 2**0.5)])
        self.assertIsNone(p.grad)
        self.assertEqual(q.k.rates(9000, 16000), q.k.rates(9000, 19178))
        self.assertEqual(q.k.rates(15999, 16000), q.k.rates(19177, 19178))

    def test_gate(self):
        base = {"png_psnr": 20, "png_ssim": 0.8, "png_lpips_vgg": 0.2}
        dense = {**base, "png_lpips_vgg": 0.3, "png_psnr": 19}
        midpoint = {**dense, "png_lpips_vgg": 0.25}
        self.assertTrue(q.gate(midpoint, base, dense, "png")["png_half_gap"])
        for k, v in zip(midpoint, [18.999, 0.799, 0.251], strict=True):
            self.assertFalse(q.gate({**midpoint, k: v}, base, dense, "png")["png_half_gap"])

    def test_strict(self):
        base = {"psnr": 20, "ssim": 0.8, "lpips_vgg": 0.2}
        scores = {"png_" + key: value for key, value in base.items()}
        scores.update({"trainer_" + key: value for key, value in base.items()})
        ref = {"rows": {"native": base, "clip": {**base, "psnr": 21}}, "seconds": 20}
        with patch.object(q, "read_json", return_value=ref):
            for psnr, seconds, expected in [(21, 10, False), (22, 10.01, False), (22, 10, True)]:
                val = {"psnr": psnr, "ssim": 0.81, "lpips_vgg": 0.19, "training_seconds": seconds}
                rec = {"rows": {"clip": val}, "seconds": seconds}
                out = q.compare("bicycle", "detail", rec, scores, scores, scores, scores)
                self.assertEqual(out["passed"], expected)

    def test_campaign(self):
        with (
            TemporaryDirectory() as name,
            patch.object(q, "OUT", Path(name) / "new"),
            patch.object(q.j, "ROOT", Path(name) / "root"),
            patch.object(q.j, "OUT", Path(name) / "old"),
            patch.object(q.a.stage, "A06_ARCHIVE", Path(name)),
        ):
            setup()
            summary = q.report()
            self.assertEqual(summary["strict_pass_both"], [])
            self.assertTrue(summary["full_prefix_png_diagnostic"])
            with ZipFile(q.OUT / "review_4k.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("garden/detail/replay.json", z.namelist())
                self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
            with patch.object(q, "run_logged", side_effect=AssertionError):
                q.launch((["garden"], {}))
            folder = q.OUT / "garden/detail"
            rec = q.read_json(folder / "completed.json")
            for key, value in (("shN_steps", 3), ("parent", "bad"), ("prefix_seconds", 0)):
                with self.assertRaises(ValueError):
                    q.validate("garden", "detail", {**rec, key: value})
            (folder / "final.pt").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                q.check_done("garden", "detail")
            (folder / "replay.json").write_text("[]")
            with self.assertRaises(ValueError):
                q.check_done("garden", "detail")


def setup():
    q.a.stage.A06_ARCHIVE = q.j.ROOT / "inputs"
    write_json(q.OUT / "registration.json", {})
    write_json(q.j.ROOT / "protocol.json", {})
    write_json(q.j.OUT / "registration.json", {})
    base = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2}
    scores = {p + m: v for p in ("trainer_", "png_", "original_") for m, v in base.items()}
    views = []
    scenes = []
    for scene in q.SCENES:
        write_json(
            q.a.stage.A06_ARCHIVE / "datasets" / (scene + ".json"),
            {"views": [{"name": str(i)} for i in range(8)]},
        )
        split = q.a.split_for(scene)
        order = [i % len(split["train"]) for i in range(30000)]
        identity = {
            "order": hashlib.sha256(struct.pack("<30000q", *order)).hexdigest(),
            "device": scene,
        }
        view = {
            "view": "1",
            "target": "hash",
            **{b + s: 1 for b in q.j.BINS for s in ("_pixels", "_sum")},
            **scores,
        }
        for mode in q.j.MODES:
            views.append({"scene": scene, "plane": mode, "arm": "a0", **view})
        for arm in ("a0", "dense_growth"):
            scenes.append({"scene": scene, "plane": "clip", "arm": arm, **scores})
            write_json(
                q.j.ROOT / scene / arm / "completed.json",
                {"rows": dict.fromkeys(q.j.MODES, base), "seconds": 100},
            )
        write_json(
            q.j.ROOT / scene / "prefix/completed.json",
            {"identity": identity, "seconds": 10, "checkpoint": "old"},
        )
        for arm in ("prefix", *q.ARMS):
            folder = q.OUT / scene / arm
            prefix = arm == "prefix"
            end, stop, period, _ = (9000, 9000, 1, False) if prefix else q.ARMS[arm]
            write_json(folder / "camera_order.json", order)
            write_json(folder / "development_split.json", split)
            write_json(folder / "growth.json", [{"step": step} for step in range(600, stop, 100)])
            model = folder / ("fork.pt" if prefix else "final.pt")
            model.write_bytes(b"model")
            rec = {
                "arm": arm,
                "registration": sha256(q.OUT / "registration.json"),
                "identity": identity,
                "updates": end,
                "seconds": 11 if prefix else 50,
                "peak_bytes": 1,
                "checkpoint": sha256(model),
                "parent": None,
            }
            if prefix:
                write_json(folder / "phases.json", [-1] * 9000)
            else:
                parent = q.read_json(q.parent_path(scene, arm) / "completed.json")
                rec.update(
                    parent=parent["checkpoint"],
                    prefix_seconds=parent["seconds"],
                    counts={"full": end - 9000},
                )
                if arm == "full_prefix":
                    policy = q.e.Schedule("dense_growth", len(split["train"]))
                    for step in range(9000, end):
                        policy.choose(step, order[step])
                    write_json(folder / "decisions.json", policy.uniform.rows)
                else:
                    rec.update(
                        ema_restarts=list(range(9000, stop, 100)),
                        shN_steps=1751 if period == 4 else 10178,
                    )
                write_json(folder / "replay.json", {key: [view] for key in q.j.MODES})
            write_json(folder / "trained.json", rec)
            if not prefix:
                rec["rows"] = {}
                for mode in (*q.j.MODES, "raw_clip"):
                    row = {
                        **base,
                        "training_seconds": 50,
                        "updates": end,
                        "views": 1,
                        "sh_degree": 3,
                        "gaussians": 5,
                    }
                    rec["rows"][mode] = row
                    write_json(folder / mode / "stats" / f"metrics_{end}.json", row)
                    write_csv(
                        q.j.views(folder, mode, end),
                        [{"name": "1", "decoded_rgb_sha256": "hash", **base}],
                    )
            write_json(folder / "completed.json", rec)
            (folder / "complete.sha256").write_text(q.seal(folder))
    write_csv(q.j.OUT / "views.csv", views)
    write_csv(q.j.OUT / "scenes.csv", scenes)


if __name__ == "__main__":
    unittest.main()
