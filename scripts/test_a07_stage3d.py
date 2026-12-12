"""CPU regressions for the Stage 3D pilot. No training or datasets required."""

from collections import Counter
from copy import deepcopy
import random
import unittest

import a07_stage3d as d


class Stage3DTests(unittest.TestCase):
    def test_coverage_and_replay(self):
        rng = random.Random(42)
        order = []
        while len(order) < d.END:
            order += rng.sample(range(d.CAMERAS), d.CAMERAS)
        policies = {}
        for arm in d.ARMS:
            policy = policies[arm] = d.Schedule(arm)
            by_camera = {}
            for step in range(d.START, d.END):
                index = order[step]
                phase, measure = policy.choose(step, index)
                if measure:
                    policy.observe(index, [[.01, .0001 * (1+index), 100]] * 4)
                if phase >= 0:
                    by_camera.setdefault(index, []).append(phase)
            d.replay(arm, policy.rows, order[d.stage.FORK:])
            for sequence in by_camera.values():
                for j in range(0, len(sequence)-3, 4):
                    self.assertEqual(set(sequence[j:j+4]), set(range(4)))
            for row in policy.rows:
                if row["reason"] == "correction" and arm == "adaptive":
                    self.assertGreaterEqual(row["camera"], 112)
        fixed, adaptive = policies["fixed"].rows, policies["adaptive"].rows
        self.assertGreater(sum(a["reason"] != b["reason"] for a, b in zip(adaptive, fixed)), 1000)
        bad = next(r for r in adaptive if r["phase"] >= 0)
        bad["phase"] ^= 1
        with self.assertRaises(ValueError):
            d.replay("adaptive", adaptive, order[d.stage.FORK:])

    def test_recovery_and_cost(self):
        base = [[.05, .03, 500]] * 4
        damaged = deepcopy(base)
        damaged[0] = [.1, .08, 500]
        self.assertGreater(d.priority(base, damaged), d.priority(None, damaged))
        self.assertLess(d.priority(None, [[.05,.03,1000]] * 4), d.priority(None, base))
        with self.assertRaises(ValueError):
            d.priority(None, [[float("nan"), .01, 1]] * 4)

    def test_paired_positions(self):
        blocks = list(d.blocks())
        self.assertEqual(blocks[0][0], d.START)
        self.assertEqual(blocks[-1][1], d.END)
        self.assertTrue(all(u[1] == v[0] for u, v in zip(blocks, blocks[1:])))
        for i in range(3):
            self.assertEqual(Counter(b[2][i] for b in blocks), dict.fromkeys(d.ARMS, 14))

    def test_primary_gate(self):
        metric = dict(psnr=31., ssim=.93, lpips_vgg=.25)
        values = {a:{v:{("seconds", t):metric.copy() for t in (60,120,180)}
                     for v in ("ema","raw")} for a in d.ARMS}
        times = {a:[10.]*42 for a in d.ARMS}
        key = "ema_adaptive_vs_cool"
        def passed():
            return d.compare(values, times, 100.)[0][key]["pilot_pass"]
        self.assertFalse(passed())
        times["adaptive"] = [9.]*42
        self.assertFalse(passed())
        for t in (60,120):
            values["adaptive"]["ema"]["seconds", t].update(psnr=32.,ssim=.94,lpips_vgg=.24)
        self.assertTrue(passed())
        times["adaptive"] = [9.]*21 + [10.]*21
        self.assertFalse(passed())
        times["adaptive"] = [9.]*42
        values["adaptive"]["ema"]["seconds",120]["lpips_vgg"] = .25
        self.assertFalse(passed())

    def test_pixel_center_and_average(self):
        import torch
        k = torch.tensor([[700.,0.,10.],[0.,725.,15.],[0.,0.,1.]])
        data = dict(K=k, image=torch.arange(13*15*3).view(13,15,3))
        pieces = []
        for phase in range(4):
            kp, im = d.phase_camera(data, phase)
            pieces.append(im.flatten())
            original = torch.tensor([4.5 + phase%2, 6.5 + phase//2, 1.])
            self.assertTrue(torch.allclose(kp @ torch.linalg.solve(k,original),
                                           torch.tensor([2.5,3.5,1.])))
        self.assertTrue(torch.equal(torch.cat(pieces).sort().values, data["image"].flatten()))
        ema = {"weight": torch.zeros(1)}
        d.average({"weight": torch.ones(1)}, ema, d.EMA_HALF_LIFE)
        self.assertEqual(ema["weight"].item(), .5)


if __name__ == "__main__":
    unittest.main()
