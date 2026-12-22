import unittest

from experiments.boundary_sensitivity import sensitivity


class TestSensitivity(unittest.TestCase):
    def setUp(self):
        seeds = list(range(6))
        groups = {k: {} for k in "abcd"}
        groups["Macro"] = {"boundary_F": {"boundary_minus": {"uniform": {"values": [
            (i + 1.5) / 10 for i in seeds
        ]}}}}
        self.stats = {"seeds": seeds, "milestones": {"30": groups}}
        self.rows = [dict(arm=a, seed=i, n=j+1, mode="model", epoch=30, split=k,
                          boundary_F=(i+j)/10 if a == "boundary" else 0)
                     for i in seeds for j, k in enumerate("abcd") for a in ("uniform", "boundary")]

    def test_weights_and_deletions(self):
        result = sensitivity(self.stats, self.rows)
        self.assertAlmostEqual(result["primary"], .4)
        self.assertAlmostEqual(result["image_weighted"], .45)
        self.assertAlmostEqual(result["omit_seed"]["0"], .45)
        self.assertAlmostEqual(result["omit_dataset"]["d"], .35)

    def test_reject_duplicate(self):
        with self.assertRaises(ValueError):
            sensitivity(self.stats, self.rows + [self.rows[0]])

    def test_reject_mismatched_summary(self):
        self.rows[0]["boundary_F"] = .1
        with self.assertRaises(ValueError):
            sensitivity(self.stats, self.rows)
