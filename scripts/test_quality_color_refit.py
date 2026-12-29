"""Small CPU cameras with known compositing weights. No training or CUDA required."""

import unittest
from types import SimpleNamespace as NS

import torch
from quality_color_refit import MAX_RGB, Y00, choose, groups, proposal, refit


def fixture():
    dc = torch.nn.Parameter(torch.zeros(2, 1, 3))
    mix = torch.nn.Parameter(torch.tensor([0.75, 0.25]))
    images = [
        {
            "image_id": i,
            "image": torch.full((9, 11, 3), 132, dtype=torch.uint8),
            "K": torch.eye(3),
            "camtoworld": torch.eye(4),
        }
        for i in range(40)
    ]
    return NS(splats={"sh0": dc, "mix": mix}, cfg=NS(strategy=NS(absgrad=True)), trainset=images)


def render(r, view):
    weights = r.splats["mix"]
    if view["image_id"] % 2:
        weights = weights.flip(0)
    value = 128 / 255 + Y00 * (weights[:, None, None] * r.splats["sh0"]).sum(0)
    return value.expand(1, 9, 11, 3)


class ColorRefit(unittest.TestCase):
    def test_partition(self):
        for n in [40, 41, 167, 289]:
            a, b, c = groups(n)
            self.assertEqual([len(a), len(b), len(c)], [16, 16, 8])
            self.assertEqual(len(set(a + b + c)), 40)
            self.assertTrue(set(a + b + c) <= set(range(n)))
        with self.assertRaises(ValueError):
            groups(39)

    def test_conflicts_and_visibility(self):
        a = torch.tensor([0.01, 0.05, -0.01, 0.01, 0.01])
        b = torch.tensor([0.02, 0.09, -0.02, -0.01, 0.01])
        visible = torch.ones_like(a)
        weak = visible.clone()
        weak[-1] = 0.01
        delta = proposal((a, visible), (b * weak, weak))
        torch.testing.assert_close(Y00 * delta, torch.tensor([0.01, MAX_RGB, -0.01, 0.0, 0.0]))

    def test_guard(self):
        score = torch.ones(3, 8, 2)
        score[1, :4, 0] = 0.1
        score[2, :, 0] = 0.25
        score[2, :, 1] = 1.5
        self.assertEqual(choose(score), 0)
        score[1, 4, 0] = 0.5
        self.assertEqual(choose(score), 1)
        score[2, :, 1] = 1.0
        self.assertEqual(choose(score), 2)
        score[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            choose(score)

    def test_fit_and_rollback(self):
        prev = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prev)
        torch.set_num_threads(1)
        r = fixture()
        dc = r.splats["sh0"]
        dc.grad = torch.ones_like(dc)
        r.splats["mix"].requires_grad_(False)
        with torch.no_grad():
            new, rec = refit(r, render)
        self.assertEqual(rec["accepted_scale"], 1)
        torch.testing.assert_close(Y00 * new, torch.full_like(new, 4 / 255))
        self.assertFalse(dc.any())
        for i in groups(40)[2]:
            r.trainset[i]["image"].fill_(125)
        changed, rec = refit(r, render)
        self.assertEqual(rec["accepted_scale"], 0)
        torch.testing.assert_close(changed, dc)

        def fail(r, view):
            if r.splats["sh0"].detach().any():
                raise RuntimeError("failed render")
            return render(r, view)

        with self.assertRaisesRegex(RuntimeError, "failed render"):
            refit(r, fail)
        self.assertFalse(dc.any())
        self.assertTrue(dc.requires_grad)
        self.assertFalse(r.splats["mix"].requires_grad)
        self.assertTrue(r.cfg.strategy.absgrad)
        torch.testing.assert_close(dc.grad, torch.ones_like(dc))


if __name__ == "__main__":
    unittest.main()
