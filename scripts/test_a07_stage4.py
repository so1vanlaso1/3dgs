"""Stage 4 CPU regressions, no data or training required."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import a07_stage4 as f
import torch


class Stage4Tests(unittest.TestCase):
    def test_schedule(self):
        order = [i % 223 for i in range(f.END)]
        a, b = [f.schedule(arm, order) for arm in f.ARMS]
        self.assertEqual(a[f.START :], b[f.START :])
        self.assertEqual(set(a[: f.START]), {-1})
        self.assertEqual(b[f.START :].count(-1), 3748)
        self.assertEqual(set(b[3301 : f.FORK]), set(range(-1, 4)))
        for i in range(f.FORK):
            if i <= 3000 or i % 10 == 0 or i % 3000 <= 300:
                self.assertEqual(b[i], -1)
        with self.assertRaises(ValueError):
            f.schedule("fast", order[:-1])

    def test_blocks(self):
        rows = list(f.blocks())
        self.assertEqual(len(rows), 60)
        self.assertEqual([x for a, b, _ in rows for x in range(a, b)], list(range(f.END)))
        self.assertEqual(sum(order[0] == "fast" for _, _, order in rows), 30)

    def test_padding_ties_and_packed_ids(self):
        names = (
            "error_mass",
            "edge_mass",
            "score_count",
            "allocation_views",
            "allocation_high_views",
            "allocation_residual",
            "allocation_overlap",
            "allocation_edge",
            "recycle_views",
            "recycle_coverage",
        )
        state = {k: torch.zeros(3) for k in names}
        ids = torch.tensor([[0, 1, -1, 0], [1, 0, -1, -1]])
        w = torch.tensor([[0.5, 0.25, 1.0, float("nan")], [0.25, 0.25, 0.0, 0.0]])
        f.g.reduce_view(
            state,
            ids,
            w,
            torch.tensor([0.2, 0.4]),
            torch.tensor([0.1, 0.0]),
            torch.tensor([2, 0]),
            0.29,
            True,
        )
        for key, vector in {
            "score_count": [1.0, 0.0, 1.0],
            "allocation_views": [1.0, 0.0, 1.0],
            "allocation_high_views": [1.0, 0.0, 0.0],
            "recycle_views": [1.0, 0.0, 1.0],
            "recycle_coverage": [0.25, 0.0, 0.375],
            "error_mass": [0.15, 0.0, 0.2],
            "edge_mass": [0.025, 0.0, 0.05],
            "allocation_overlap": [0.5, 0.0, 0.0],
            "allocation_residual": [0.3, 0.0, 0.0],
            "allocation_edge": [0.05, 0.0, 1 / 15],
        }.items():
            torch.testing.assert_close(state[key], torch.tensor(vector))

    def test_pruning_survives_fast_path(self):
        s = Mock()
        r = SimpleNamespace(
            cfg=SimpleNamespace(strategy=s),
            strategy_state={"growth_history": []},
            splats={"means": [1, 2]},
            optimizers={},
            lineage=Mock(),
            arm="fast",
        )
        for step in (14999, 15000, 15001, 18000, 20000, 20001):
            f.refine(r, step)
        self.assertEqual(s._prune_gs.call_count, 3)
        s._grow_gs.assert_not_called()
        self.assertEqual(
            [v["step"] for v in r.strategy_state["growth_history"]], [15000, 18000, 20000]
        )

    def test_gate(self):
        keys = [("seconds", i) for i in (120, 240, 360)] + [("updates", f.END)]
        old = {"psnr": 30.0, "ssim": 0.92, "lpips_vgg": 0.27}
        new = {"psnr": 31.0, "ssim": 0.93, "lpips_vgg": 0.25}
        times = {"fixed": [100.0] * 6, "fast": [70.0] * 6}
        samples = {"fixed": dict.fromkeys(keys, old), "fast": dict.fromkeys(keys, new)}

        def gate(t):
            return f.compare(samples, times, old, t)[0]

        self.assertTrue(gate(840.0)["stage4_bonsai_pass"])
        self.assertFalse(gate(839.0)["stage4_bonsai_pass"])
        samples["fast"][keys[0]] = samples["fast"][keys[1]] = dict(new, ssim=0.92)
        self.assertFalse(gate(900.0)["fixed_pilot_pass"])
        self.assertTrue(gate(900.0)["twofold_screen_pass"])
        samples["fast"][keys[-1]] = dict(new, lpips_vgg=0.28)
        self.assertFalse(gate(900.0)["twofold_screen_pass"])

    @patch.object(f, "check_views")
    def test_reject_incomplete_clock(self, check):
        records = [
            {
                "updates": u,
                "training_seconds": t,
                "model": "raw" if u <= f.START else "ema",
                "gaussians": 100,
            }
            for u, t in zip(f.MILESTONES, [10, 25, 50, 75, 100, 125], strict=True)
        ]
        with self.assertRaises(ValueError):
            f.validate_samples(f.Path("."), records, {}, 125)
        records.insert(
            -1, dict(records[-1], updates=29000, training_seconds=120.1, target_seconds=120)
        )
        self.assertEqual(len(f.validate_samples(f.Path("."), records, {}, 125)), 7)
        records[-1]["model"] = "raw"
        with self.assertRaises(ValueError):
            f.validate_samples(f.Path("."), records, {}, 125)


if __name__ == "__main__":
    unittest.main()
