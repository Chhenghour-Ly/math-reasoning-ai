"""Scientific metric denominators and independently verified rollout checks."""

import unittest

from benchmark_versions import learned_rollout, verification_rates
from v2_reasoning.solver import Equation


class BenchmarkTests(unittest.TestCase):
    def test_verification_does_not_hide_failures(self):
        rates = verification_rates([True, False], [True, False])
        self.assertEqual(rates["verified_solution_rate"], .5)
        self.assertEqual(rates["verification_rate_given_completion"], 1)
        self.assertIsNone(verification_rates([False], [False])["verification_rate_given_completion"])
        with self.assertRaises(ValueError):
            verification_rates([False], [True])

    def test_independent_rollout_verification(self):
        def guide(e):
            desired = "SUBTRACT_CONSTANT" if e.b else "DIVIDE_COEFFICIENT" if e.a != 1 else "STOP"
            return {r: 0 if r == desired else 1 for r in ("SUBTRACT_CONSTANT","DIVIDE_COEFFICIENT","STOP")}
        result = learned_rollout(Equation(3, 5, 20), guide)
        self.assertTrue(result["success"])
        self.assertTrue(result["verified"])
        self.assertEqual(result["applied_steps"], 2)
        failure = learned_rollout(Equation(3,5,20), lambda e: {"SUBTRACT_CONSTANT":1,"DIVIDE_COEFFICIENT":1,"STOP":0})
        self.assertFalse(failure["success"])
        self.assertFalse(failure["verified"])


if __name__ == "__main__":
    unittest.main()
