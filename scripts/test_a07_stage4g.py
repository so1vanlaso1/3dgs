"""Regression checks without training."""

import unittest
from types import SimpleNamespace

import a07_stage4g as g
import torch


class Stage4GTests(unittest.TestCase):
    def test_epochs(self):
        order = [i % g.N for i in range(g.END)]
        for arm in g.ARMS:
            p = g.Policy(arm)
            for step in range(g.FORK, g.END):
                idx = order[step]
                _, measure = p.choose(step, idx)
                if measure:
                    p.observe(idx, [float(idx)] * 96)
            g.replay(arm, p.rows, order)
            self.assertEqual(len(p.rows), 10178)
            self.assertEqual(sum("damage" in v for v in p.rows), 1561 if arm == "recovery" else 0)
            if arm == "recovery":
                self.assertEqual(p.selected, set(range(112, 223)))
            p.rows[-1]["phase"] = 0
            with self.assertRaises(ValueError):
                g.replay(arm, p.rows, order)

    def test_rate_and_order(self):
        blocks = list(g.blocks())
        self.assertEqual([i for a, b, _ in blocks for i in range(a, b)], list(range(g.FORK, g.END)))
        self.assertAlmostEqual(g.rates(g.FORK)[0], 0.01**0.3)
        self.assertAlmostEqual(g.rates(g.END - 1)[0], 0.01)
        self.assertAlmostEqual(g.rates(g.END - 1)[1], 0.2)
        self.assertTrue(all(g.rates(i)[0] > g.rates(i + 1)[0] for i in range(g.FORK, g.END - 1)))

    def test_damage(self):
        region = [0.0] * 90 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        self.assertEqual(g.priority(region, None), 18.0)
        self.assertEqual(g.priority(region, region), 36.0)
        self.assertEqual(g.priority(region, [0.0] * 96), 18.0)
        with self.assertRaises(ValueError):
            g.priority([float("nan")] * 96, None)

    def test_votes(self):
        a = b = torch.ones(4)
        evidence = torch.tensor(
            [[1.0, 1.0, 5.0], [1.0, 8.0, 2.0], [2.0, 3.0, 0.5], [-1.0, 1.0, 5.0]]
        )
        a, b = g.probe.update_votes(a, b, torch.full_like(a, 0.4), evidence, 1.0)
        torch.testing.assert_close(b, torch.ones(4))
        a, b = g.probe.update_votes(a, b, torch.full_like(a, 0.3), evidence, 1.0)
        torch.testing.assert_close(b, torch.tensor([0.4, 1.0, 1.0, 1.0]))

    def test_restore(self):
        r = SimpleNamespace(cfg=SimpleNamespace(near_plane=0.01), stage="original")
        with self.assertRaises(RuntimeError), g.probe.intervention(r, "clip", 0.4, None):
            self.assertEqual(r.cfg.near_plane, 0.4)
            raise RuntimeError
        self.assertEqual(r.cfg.near_plane, 0.01)
        self.assertEqual(r.stage, "original")


if __name__ == "__main__":
    unittest.main()
