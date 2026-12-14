"""CPU regressions for the two-lane quality experiment. No training."""

import contextlib
import hashlib
import io
import struct
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import a07_quality as cli
import a07_quality_engine as e
from a07_quality_score import report, score_scene
from run_a05_mip360 import lane_environments, read_json, sha256, write_csv, write_json


class QualityTests(unittest.TestCase):
    def test_patch_pixel_centres_and_budget(self):
        import torch

        for h, w in ((30, 36), (31, 37)):
            image = torch.arange(h * w).reshape(h, w)
            k = torch.tensor([[25.0, 0, 15], [0, 25, 16], [0, 0, 1]])
            data = {"K": k, "image": image}
            parts = []
            for phase in range(4):
                part = e.quadrant(data, phase)
                phase_k, pixels = e.a.s.d.phase_camera(data, phase)
                self.assertEqual(pixels.shape, part["image"].shape)
                parts.extend(part["image"].flatten().tolist())
                y, x = divmod(int(part["image"][0, 0]), w)
                self.assertEqual(part["K"][0, 2], 15 - x)
                self.assertEqual(part["K"][1, 2], 16 - y)
                self.assertEqual(part["K"][0, 0], 2 * phase_k[0, 0])
            self.assertEqual(sorted(parts), list(range(h * w)))

    def test_sampling_controls(self):
        for n in (95, 149, 238):
            traces = {}
            for arm in e.CONTRAST:
                p = e.Schedule(arm, n)
                traces[arm] = [p.choose(i, i % n) for i in range(e.FORK, p.stop)]
                self.assertTrue(all(x == ("full", -1) for x in traces[arm][-3 * n :]))
                self.assertAlmostEqual(p.rates(p.stop - 1)[0], 0.01)
            self.assertEqual(traces["growth"], traces["scorefull"])
            self.assertEqual(traces["dense_growth"], traces["dense"])
            for arm in ("patch", "hybrid", "uncool", "native"):
                self.assertEqual([v[1] for v in traces[arm]], [v[1] for v in traces["uniform"]])
            self.assertTrue(all(mode == "full" for mode, _ in traces["growth"][:3000:10]))

    def test_two_lanes_and_resume(self):
        seen = []
        barrier = threading.Barrier(2, timeout=5)

        def fake(cmd, env, log, stopping):
            scene, arm = cmd[-2:]
            if "--check" in cmd:
                return
            if arm == "a0":
                barrier.wait()
            seen.append((scene, arm, env["CUDA_VISIBLE_DEVICES"], env["OMP_NUM_THREADS"]))
            write_json(log.parent / scene / arm / "completed.json", {})

        jobs = {"room": {"device": "A"}, "bicycle": {"device": "B"}}
        lanes = list(zip(("A", "B"), lane_environments({}, ["3", "1"], 63), strict=True))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cli, "run_logged", fake),
            patch.object(cli, "score_scene"),
            patch.object(cli, "report"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for _ in range(2):
                cli.run_campaign(Path(tmp), jobs, lanes, False)
        self.assertEqual(len(seen), 2 * len(e.ARMS))
        for scene, device, threads in (("room", "3", "32"), ("bicycle", "1", "31")):
            self.assertEqual(
                [x for x in seen if x[0] == scene],
                [(scene, a, device, threads) for a in cli.scene_arms(scene)],
            )

    def test_gate(self):
        candidate = {"psnr": 31, "ssim": 0.95, "lpips_vgg": 0.21, "training_seconds": 5}
        base = {"psnr": 30, "ssim": 0.94, "lpips_vgg": 0.22}
        gate = e.a.peak.h.screen
        self.assertTrue(gate(candidate, base, base, 10)["native_screen_pass"])
        self.assertFalse(
            gate(candidate, base, {**base, "lpips_vgg": 0.21}, 10)["native_screen_pass"]
        )
        self.assertFalse(gate(candidate, base, base, 9.99)["native_screen_pass"])

    def test_replay_and_tampering(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(e.a.stage, "A06_ARCHIVE", Path(tmp) / "inputs"),
        ):
            root = Path(tmp)
            path = root / "inputs/datasets/room.json"
            write_json(path, {"views": [{"name": str(i)} for i in range(32)]})
            job = {"device": "A", "manifest": sha256(path)}
            write_json(root / "protocol.json", {"jobs": {"room": job}})
            split = e.a.split_for("room")
            n = len(split["train"])
            order = [i % n for i in range(30000)]
            who = {
                "scene": "room",
                "device": "A",
                "protocol": sha256(root / "protocol.json"),
                "order": hashlib.sha256(struct.pack("<30000q", *order)).hexdigest(),
            }
            for arm in e.ARMS:
                f = root / "room" / arm
                write_json(f / "camera_order.json", order)
                write_json(f / "development_split.json", split)
                model = f / ("fork.pt" if arm == "prefix" else "final.pt")
                model.write_bytes(arm.encode())
                seconds = 10 if arm == "a0" else 2 if arm == "prefix" else 5
                rec = {
                    "arm": arm,
                    "identity": who,
                    "updates": e.end_step(arm),
                    "seconds": seconds,
                    "peak_bytes": 8,
                    "checkpoint": sha256(model),
                }
                if arm in e.CONTRAST:
                    p = e.Schedule(arm, n)
                    for i in range(e.FORK, p.stop):
                        p.choose(i, order[i])
                    write_json(f / "decisions.json", p.uniform.rows)
                    rec.update(
                        parent=sha256(root / "room/prefix/fork.pt"),
                        prefix_seconds=2,
                        counts=dict(p.counts),
                    )
                write_json(f / "trained.json", rec)
                if arm != "prefix":
                    rec["rows"] = {}
                    for mode in (
                        ["native", "clip"] if arm == "a0" else ["native", "clip", "raw_clip"]
                    ):
                        improved = arm != "a0"
                        metrics = {
                            "psnr": 30 + improved,
                            "ssim": 0.94 + 0.01 * improved,
                            "lpips_vgg": 0.22 - 0.01 * improved,
                        }
                        row = {
                            **metrics,
                            "training_seconds": seconds,
                            "updates": e.end_step(arm),
                            "sh_degree": 3,
                            "gaussians": 100,
                            "views": len(split["development"]),
                        }
                        rec["rows"][mode] = row
                        dest = f / mode / "stats"
                        write_json(dest / f"metrics_{e.end_step(arm)}.json", row)
                        write_csv(
                            dest / f"views_{e.end_step(arm)}.csv",
                            [
                                {"name": v, "decoded_rgb_sha256": v, **metrics}
                                for v in split["development"]
                            ],
                        )
                write_json(f / "completed.json", rec)
            rows = score_scene(root, "room", job)
            with contextlib.redirect_stdout(io.StringIO()):
                report(root, {"room": rows}, {"room": job})
            with zipfile.ZipFile(root / "review.zip") as archive:
                self.assertIn("room/patch/clip/stats/views_19178.csv", archive.namelist())
                self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
            self.assertTrue(
                all(r["passed"] == 1 for r in read_json(root / "summary.json")["aggregate"])
            )
            with self.assertRaises(ValueError):
                score_scene(root, "room", {**job, "device": "B"})
            (root / "room/uniform/final.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                score_scene(root, "room", job)


if __name__ == "__main__":
    unittest.main()
