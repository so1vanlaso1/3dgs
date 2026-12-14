"""CPU-only tests. Never starts a training worker."""
from collections import Counter
import random
import unittest

import a07_stage3e as e


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(42)
        self.order = [rng.randrange(e.CAMERAS) for _ in range(e.FIRST - e.START)]
        while len(self.order) < e.END - e.START:
            self.order.extend(rng.sample(range(e.CAMERAS), e.CAMERAS))
        self.order = self.order[:e.END - e.START]

    def test_balanced(self):
        rows = e.schedule("balanced", self.order)
        self.assertEqual(Counter(r["reason"] for r in rows),
                         dict(anchor=1784, interlaced=7136, full=1079))
        for camera in range(e.CAMERAS):
            visits = [r for r in rows if r["camera"] == camera and e.FIRST <= r["step"] < e.POLISH]
            self.assertEqual(len(visits), 40)
            for j in range(36):
                group = visits[j:j+5]
                self.assertEqual({r["phase"] for r in group}, set(range(-1, 4)))
                self.assertAlmostEqual(sum(r["weight"] for r in group), 1.)
                for r in group:
                    self.assertEqual(r["weight"], .4 if r["phase"] == -1 else .15)
        self.assertTrue(all(r["weight"] == .2 and r["phase"] == -1
                            for r in rows if r["reason"] == "full"))

    def test_invalid_order(self):
        i = e.FIRST - e.START
        self.order[i] = self.order[i+1]
        with self.assertRaises(ValueError):
            e.schedule("balanced", self.order)

    def test_controls_unchanged(self):
        for arm in ("cool", "fixed"):
            rows = e.schedule(arm, self.order)
            for row in rows:
                self.assertEqual(row.pop("weight"), .2)
            e.d.replay(arm, rows, [0]*(e.START-e.stage.FORK) + self.order)

    def test_pairing(self):
        blocks = list(e.blocks())
        self.assertEqual(len(blocks), 42)
        self.assertEqual([i for a,b,_ in blocks for i in range(a,b)], list(range(e.START,e.END)))
        for j in range(3):
            self.assertEqual(Counter(order[j] for _,_,order in blocks), dict.fromkeys(e.ARMS,14))

    def test_gate(self):
        def scores(n):
            return dict(psnr=30+n, ssim=.9+n/100, lpips_vgg=.3-n/100)
        samples = {a:{m:{("seconds",t):scores(i) for t in (60,120,180)}
                      for m in ("raw","ema")} for i,a in enumerate(e.ARMS)}
        times = {a:[10-i]*42 for i,a in enumerate(e.ARMS)}
        def passed():
            report, rows = e.compare(samples, times, 1000)
            self.assertFalse(any("adaptive" in str(row) for row in rows))
            return all(report[f"ema_balanced_vs_{a}"]["pilot_pass"] for a in ("cool","fixed"))
        self.assertTrue(passed())
        times["balanced"] = [9]*42
        self.assertFalse(passed())
        times["balanced"] = [8]*42
        for t in (120,180):
            samples["balanced"]["ema"]["seconds",t]["ssim"] = scores(1)["ssim"]
        self.assertFalse(passed())


if __name__ == "__main__":
    unittest.main()
