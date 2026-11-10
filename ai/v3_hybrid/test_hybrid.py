"""Targeted parser, search bounds, visited-state, and verification tests."""

import unittest

from hybrid import Equation, NeuralGuide, parse_equation, search


class HybridTests(unittest.TestCase):
    def test_parser_exact_and_negative(self):
        self.assertEqual(parse_equation(" 3x + 5 = 20 "), Equation(3, 5, 20))
        self.assertEqual(parse_equation("-x-2=3"), Equation(-1, -2, 3))
        self.assertEqual(parse_equation("1/2x-3/4=2/3"), Equation("1/2", "-3/4", "2/3"))
        self.assertEqual(parse_equation("x=5"), Equation(1, 0, 5))

    def test_reject_invalid_input(self):
        for text in ("x*x=2", "3x=2x", "__import__('os')", "x+=2", "0.5x=1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_equation(text)
        with self.assertRaises(ZeroDivisionError):
            parse_equation("1/0x=2")

    def test_bfs_verified_trace_and_deduplication(self):
        result = search(Equation(3, 5, 20))
        self.assertTrue(result.success)
        self.assertIsNotNone(result.solution)
        if result.solution is not None:
            self.assertTrue(result.solution.verify())
            self.assertEqual([str(s) for s in result.solution.states], ["3x+5=20", "3x=15", "x=5"])
        self.assertEqual(result.explored, 4)
        self.assertEqual(result.visited, 4)  # The two paths merge at x=5.

    def test_budget_failures(self):
        eq = Equation(3, 5, 20)
        for budget in (0, 1, 2, 3):
            result = search(eq, max_states=budget)
            self.assertFalse(result.success)
            self.assertEqual(result.reason, "state_budget")
            self.assertLessEqual(result.explored, budget)
        self.assertEqual(search(eq, max_states=10, max_depth=1).reason, "depth_budget")
        with self.assertRaises(ValueError):
            search(eq, max_states=-1)

    def test_guided_prioritization_without_pruning(self):
        def guide(e):
            return {"SUBTRACT_CONSTANT": 0.1, "DIVIDE_COEFFICIENT": 10.0, "STOP": 0.0}
        result = search(Equation(3, 5, 20), "guided", 3, 2, guide)
        # With cumulative cost the alternate child is still explored before goal.
        self.assertFalse(result.success)
        self.assertLessEqual(result.explored, 3)
        # A guide preferring the remaining legal action reaches the goal first.
        def contextual(e):
            return {"SUBTRACT_CONSTANT": .1, "DIVIDE_COEFFICIENT": .1 if not e.b else 10., "STOP": 0.}
        result = search(Equation(3, 5, 20), "guided", 3, 2, contextual)
        self.assertTrue(result.success)
        self.assertEqual(result.explored, 3)
        if result.solution is not None:
            self.assertTrue(result.solution.verify())

    def test_zero_coefficients_and_already_solved(self):
        for eq, reason in ((Equation(0, 2, 3), "no_solution"),
                           (Equation(0, 2, 2), "infinitely_many"), (Equation(1, 0, "2/3"), "unique")):
            result = search(eq, max_states=1)
            self.assertTrue(result.success)
            self.assertEqual(result.reason, reason)
            self.assertEqual(result.explored, 1)

    def test_frozen_checkpoint_and_invalid_guide(self):
        guide = NeuralGuide()
        costs = guide(Equation(3, 5, 20))
        self.assertEqual(set(costs), {"SUBTRACT_CONSTANT", "DIVIDE_COEFFICIENT", "STOP"})
        result = search(Equation(-2, "-1/3", 4), "guided", 4, 2, guide)
        self.assertTrue(result.success)
        if result.solution is not None:
            self.assertTrue(result.solution.verify())
        self.assertEqual(search(Equation(3, 5, 20), "guided", guide=lambda e: {}).reason, "invalid_guide")
        with self.assertRaises(ValueError):
            search(Equation(3, 5, 20), "guided")


if __name__ == "__main__":
    unittest.main()
