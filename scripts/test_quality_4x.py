import unittest

import run_quality_4x as x


class GuardTests(unittest.TestCase):
    def pick(self, rows):
        return x.decide({"band": [[1, 1]] * 3, "three_quarters": rows})["source"]

    def test_both_objectives(self):
        self.assertEqual(self.pick([[0.8, 0.9]] * 3), "three_quarters")
        self.assertEqual(self.pick([[0.8, 1.1]] * 3), "band")
        self.assertEqual(self.pick([[1, 1]] * 3), "band")

    def test_one_view_cannot_decide(self):
        self.assertEqual(self.pick([[0.1, 0.1], [1, 1], [1, 1]]), "band")
        self.assertEqual(self.pick([[0.5, 1], [0.5, 1], [1, 0.1]]), "band")

    def test_invalid(self):
        for rows in ([], [[1, 1]] * 2, [[1, float("nan")]] * 3, [[-1, 1]] * 3):
            with self.assertRaises(ValueError):
                self.pick(rows)

    def test_cost_can_fail(self):
        row = x.result("room", 42, {"source": "band"}, 1, 100, 2, True, dict.fromkeys(x.METRICS, 0))
        self.assertFalse(row["passed"])
        self.assertTrue(row["protected"])
        self.assertFalse(row["improves"])

    def test_contribution_is_separate(self):
        rows = [
            x.result(s, i, {"source": "band"}, 1, 100, 2.1, True, dict.fromkeys(x.METRICS, 0))
            for s, i in [("room", 42), ("kitchen", 42), *x.PAIRS]
        ]
        self.assertTrue(x.summary(rows)["all_eight_pass"])
        self.assertFalse(x.summary(rows)["contribution_pass"])
        rows[0]["improves"] = True
        self.assertTrue(x.summary(rows)["contribution_pass"])
        rows[-1]["protected"] = False
        self.assertFalse(x.summary(rows)["contribution_pass"])
        with self.assertRaises(ValueError):
            x.summary(rows[:-1])
