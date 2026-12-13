"""CPU coverage for Stage 4J, no dataset or checkpoints required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import run_quality_4j as j


class ReplayTests(unittest.TestCase):
    def test_uuid(self):
        jobs = {s: {"device": str(i % 2)} for i, s in enumerate(j.quality.data.ORDER[:-1])}
        first, second = j.assign(jobs, {"1", "0"}, {}, 63)
        self.assertEqual(first[0], ["bicycle", "room", "treehill", "stump"])
        self.assertEqual(second[0], ["garden", "flowers", "counter", "kitchen"])
        self.assertEqual(second[1]["CUDA_VISIBLE_DEVICES"], "GPU-1")
        self.assertEqual([x[1]["OMP_NUM_THREADS"] for x in (first, second)], ["32", "31"])
        with self.assertRaises(ValueError):
            list(j.assign(jobs, {"0", "2"}, {}, 64))

    def test_detail(self):
        ref = np.repeat(np.array([[0, 4, 20]], dtype=np.uint8)[..., None], 3, axis=2)
        bins = j.regions(np.concatenate([ref, ref + np.uint8(10)], axis=1))
        for key in j.BINS:
            self.assertEqual(bins[key + "_pixels"], 1)
            self.assertAlmostEqual(bins[key + "_sum"], 10 / 255)

    def test_drift(self):
        old = {
            "name": "x",
            "width": 2,
            "height": 1,
            "decoded_rgb_sha256": "abc",
            "psnr": 21,
            "ssim": 0.7,
            "lpips_vgg": 0.2,
        }
        j.check_view(old, old)
        for k, v in (
            ("decoded_rgb_sha256", "def"),
            ("ssim", 0.72),
            ("psnr", float("nan")),
            ("name", "y"),
        ):
            with self.assertRaises(ValueError):
                j.check_view(old, {**old, k: v})

    def test_report(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(j, "ROOT", Path(tmp)),
            patch.object(j, "OUT", Path(tmp) / "out"),
            patch.object(j.a.stage, "A06_ARCHIVE", None),
        ):
            jobs = {s: {"device": str(i % 2)} for i, s in enumerate(j.quality.data.ORDER[:-1])}
            j.write_json(j.ROOT / "protocol.json", {"jobs": jobs})
            for scene in jobs:
                # 210 registered cameras yield 183 non-test and 23 development views.
                j.write_json(
                    j.ROOT / "inputs/datasets" / f"{scene}.json",
                    {"views": [{"name": str(i)} for i in range(210)]},
                )
                j.a.stage.A06_ARCHIVE = j.ROOT / "inputs"
                names = j.a.split_for(scene)["development"]
                for arm in j.ARMS:
                    n = j.end_step(arm)
                    folder = j.ROOT / scene / arm
                    j.write_json(
                        folder / "completed.json", {"updates": n, "seconds": 1, "checkpoint": "x"}
                    )
                    results = {}
                    for mode in j.MODES:
                        path = j.views(folder, mode, n)
                        path.parent.mkdir(parents=True)
                        j.write_csv(
                            path,
                            [
                                {"decoded_rgb_sha256": name, **dict.fromkeys(j.TOL, 1)}
                                for name in names
                            ],
                        )
                        results[mode] = [
                            {
                                "view": name,
                                "target": name,
                                **{k + suffix: 1 for k in j.BINS for suffix in ("_sum", "_pixels")},
                                **{
                                    p + k: 1
                                    for p in ("original_", "trainer_", "png_")
                                    for k in j.TOL
                                },
                                "png_lpips_vgg": (2 if arm != "a0" else 1) + (mode == "native"),
                            }
                            for name in names
                        ]
                    j.write_json(j.OUT / f"{scene}_{arm}.json", results)
            j.write_json(j.OUT / "registration.json", {})
            j.report(jobs)
            with ZipFile(j.OUT / "review_4j.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("views.csv", z.namelist())
            self.assertEqual(
                j.read_json(j.OUT / "summary.json")["dense_growth_clip_png_vgg_minus_a0"],
                {"bicycle": 1, "garden": 1},
            )
            rows = j.a.stage.csv_rows(j.OUT / "comparisons.csv")
            self.assertTrue(all(float(r["delta_png_lpips_vgg"]) == 1 for r in rows))
            path = j.OUT / "room_long.json"
            data = j.read_json(path)
            data["clip"].reverse()
            j.write_json(path, data)
            with self.assertRaises(ValueError):
                j.report(jobs)
