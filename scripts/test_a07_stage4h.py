"""CPU regression tests for frozen visibility conversion."""

import unittest

import a07_stage4h as h
import torch


class Stage4HTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "step": h.g.END - 1,
            "near_plane": 0.4,
            "ids": torch.arange(5),
            "birth": torch.arange(5) + 100,
            "splats": {"opacities": torch.zeros(5), "means": torch.ones(5, 3)},
        }
        self.near = torch.tensor([0.0, 3.0, 1.0, 1.0, 0.0])
        self.far = torch.tensor([0.0, 1.0, 1.0, 0.0, 3.0])

    def test_balance_and_control(self):
        for mode, ids in [("balance", [2, 4]), ("visible", [1, 2, 4])]:
            m = h.convert(self.state, self.near, self.far, 0.01, mode)
            self.assertEqual(m["ids"].tolist(), ids)
            self.assertEqual(m["birth"].tolist(), [i + 100 for i in ids])
            self.assertEqual(m["near_plane"], 0.01)
            self.assertEqual(len(m["splats"]["means"]), len(ids))

    def test_soft_projection(self):
        m = h.convert(self.state, self.near, self.far, 0.01, "soft")
        torch.testing.assert_close(
            m["splats"]["opacities"].sigmoid(), torch.tensor([0.125, 0.25, 0.5])
        )
        self.assertEqual(self.state["near_plane"], 0.4)
        self.assertFalse(self.state["splats"]["opacities"].any())

    def test_bad_visibility(self):
        for bad in (-1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                h.masks(torch.tensor([bad]), torch.ones(1))
        with self.assertRaises(ValueError):
            h.masks(self.near, self.far[:2])
        with self.assertRaises(ValueError):
            h.subset(self.state, torch.zeros(5, dtype=torch.bool), 0.01)

    def test_strict_quality_and_time(self):
        a0 = {"psnr": 31, "ssim": 0.93, "lpips_vgg": 0.27}
        clipped = {**a0, "ssim": 0.94}
        row = {"psnr": 32, "ssim": 0.95, "lpips_vgg": 0.26, "training_seconds": 50}
        self.assertTrue(h.screen(row, a0, clipped, 100)["native_screen_pass"])
        for k, v in [("psnr", 31), ("ssim", 0.94), ("lpips_vgg", 0.27), ("training_seconds", 50.1)]:
            self.assertFalse(h.screen({**row, k: v}, a0, clipped, 100)["native_screen_pass"])


if __name__ == "__main__":
    unittest.main()
