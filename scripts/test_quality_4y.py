import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_quality_4y as y


def guards(pixel=0.8, structure=0.9):
    return {
        "scores": {"band": [[1, 1]] * 3, "three_quarters": [[pixel, structure]] * 3},
        "seconds": 1,
    }


def group(level):
    return [
        {
            "view": str(i),
            "target": str(i),
            **{k: (1 - level if "lpips" in k else level) for k in y.x.METRICS},
        }
        for i in range(3)
    ]


def rows(scene, cost=9):
    return list(
        y.compare_scene(
            scene,
            guards(),
            cost,
            20,
            {"band": group(0.5), "three_quarters": group(0.6)},
            {"clip": group(0.3), "native": group(0.4)},
        )
    )


class TransferTests(unittest.TestCase):
    def test_guard_disagreement(self):
        rule = y.choices(guards(0.7, 1.2))
        self.assertEqual(rule["adaptive"], "band")
        self.assertEqual(rule["mse_only"], "three_quarters")
        self.assertEqual(rule["structure_only"], "band")

    def test_gates_and_missing_scene(self):
        table = [r for scene in y.SCENES for r in rows(scene)]
        self.assertEqual(len(table), 45)
        self.assertTrue(y.summary(table)["contribution_pass"])
        table[0]["protected"] = False
        self.assertTrue(y.summary(table)["all_nine_pass"])
        self.assertFalse(y.summary(table)["contribution_pass"])
        with self.assertRaises(ValueError):
            y.summary(table[:-1])

    def test_clock(self):
        result = rows("room", 9.5)
        self.assertFalse(result[0]["passed"])
        self.assertTrue(result[1]["passed"])
        self.assertTrue(result[2]["passed"])
        self.assertEqual(result[3]["seconds"], 10.5)

    def test_target_mismatch(self):
        bad = group(0.6)
        bad[0]["target"] = "bad"
        with self.assertRaises(ValueError):
            list(
                y.compare_scene(
                    "counter",
                    guards(),
                    9,
                    20,
                    {"band": group(0.5), "three_quarters": bad},
                    {"clip": group(0.3), "native": group(0.4)},
                )
            )

    def test_pairing(self):
        jobs = {s: {"device": str(i % 2)} for i, s in enumerate(y.SCENES)}
        jobs["bonsai"]["device"] = "1"
        pairs = list(y.j.assign({s: jobs[s] for s in y.FRESH}, {"0", "1"}, {}, 64))
        self.assertEqual(
            [p[0] for p in pairs],
            [["bicycle", "treehill", "stump"], ["garden", "flowers", "counter", "bonsai"]],
        )
        with patch.object(y, "run_logged") as run:
            for pair in pairs:
                y.launch(pair)
            self.assertEqual(run.call_count, 8)
            self.assertEqual(
                [c.args[0][-1] for c in run.call_args_list], ["candidate"] * 6 + ["a0", "candidate"]
            )
            self.assertTrue(all(c.args[1]["OMP_NUM_THREADS"] == "32" for c in run.call_args_list))

    def test_resume_protection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(y.a0_state(root), (None, False))
            (root / "a0").mkdir()
            (root / "a0/complete.sha256").touch()
            with self.assertRaises(ValueError):
                y.a0_state(root)

    def test_prefix_location(self):
        reg = {"reuse": ["bicycle"]}
        self.assertEqual(y.parent("bicycle", reg), y.old.OUT / "bicycle")
        self.assertEqual(y.parent("garden", reg), y.OUT / "garden")
