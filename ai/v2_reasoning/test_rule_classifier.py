"""Structural holdout, exact labels, and verified neural execution contracts."""

import unittest

from rule_classifier import RULES, SPLITS, generate_splits, label, rollout
from solver import Equation


class RuleClassifierTests(unittest.TestCase):
    def test_splits_and_structure_isolation(self):
        splits = generate_splits()
        self.assertEqual(splits, generate_splits())
        seen = set()
        for name, equations in splits.items():
            self.assertEqual(len(equations), SPLITS[name][0])
            self.assertEqual(len(set(equations)), len(equations))
            self.assertTrue(seen.isdisjoint(equations))
            seen.update(equations)
            for e in equations:
                self.assertNotEqual(e.a, 0)
                if name == "test_combined":
                    self.assertNotEqual(e.a, 1)
                    self.assertNotEqual(e.b, 0)
                else:
                    self.assertTrue(e.a == 1 or e.b == 0)
            if name != "test_combined":
                self.assertEqual([sum(label(e) == k for e in equations) for k in range(3)],
                                 [len(equations) // 3] * 3)

    def test_labels_from_symbolic_solver(self):
        for eq, expected in ((Equation(1, 2, 3), 0), (Equation(-2, 0, 3), 1),
                             (Equation(1, 0, "1/3"), 2), (Equation(3, 5, 20), 0)):
            self.assertEqual(label(eq), expected)

    def test_deterministic_completes_all_generated_states(self):
        for equations in generate_splits().values():
            for equation in equations:
                self.assertTrue(rollout(equation, lambda e: RULES[label(e)])["success"])

    def test_invalid_predictions_never_fall_back(self):
        eq = Equation(3, 5, 20)
        self.assertFalse(rollout(eq, lambda e: "STOP")["success"])
        self.assertFalse(rollout(eq, lambda e: "UNKNOWN")["success"])
        self.assertFalse(rollout(eq, lambda e: "SUBTRACT_CONSTANT")["success"])
        self.assertFalse(rollout(eq, lambda e: RULES[label(e)], max_decisions=1)["success"])

    def test_valid_noncanonical_divide_first(self):
        def selector(e):
            if e.a != 1:
                return "DIVIDE_COEFFICIENT"
            return "SUBTRACT_CONSTANT" if e.b else "STOP"
        result = rollout(Equation(3, 5, 20), selector)
        self.assertTrue(result["success"])
        trace = result["trace"]
        if not isinstance(trace, list):
            self.fail("Expected trace to be a list")
        self.assertEqual(len(trace), 2)


if __name__ == "__main__":
    unittest.main()
