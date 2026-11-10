"""Exact arithmetic, legal transformations, trace integrity, and edge cases."""

from dataclasses import replace
from fractions import Fraction
import unittest

from solver import Equation, Operation, Step, solve, transform


class SolverTests(unittest.TestCase):
    def test_requested_demonstration(self):
        result = solve(Equation(3, 5, 20))
        self.assertEqual([str(s) for s in result.states], ["3x+5=20", "3x=15", "x=5"])
        self.assertEqual(result.value, Fraction(5))
        self.assertTrue(result.verify())
        self.assertTrue(all(step.verify() for step in result.steps))
        self.assertIn("Subtract 5 on both sides", result.trace())

    def test_exact_fraction_and_negative_solutions(self):
        for equation, expected in ((Equation(3, 1, 2), Fraction(1, 3)),
                                   (Equation(-2, -3, 4), Fraction(-7, 2)),
                                   (Equation("2/3", "-1/4", "5/6"), Fraction(13, 8))):
            with self.subTest(equation=equation):
                result = solve(equation)
                self.assertEqual(result.value, expected)
                self.assertTrue(result.verify())
                self.assertTrue(all(isinstance(v, Fraction) for state in result.states
                                    for v in (state.a, state.b, state.c)))

    def test_zero_coefficient_classification(self):
        for b, c, status in ((5, 5, "infinitely_many"), (0, 0, "infinitely_many"),
                              (5, 3, "no_solution"), (0, -2, "no_solution")):
            result = solve(Equation(0, b, c))
            self.assertEqual(result.status, status)
            self.assertIsNone(result.value)
            self.assertTrue(result.verify())
            self.assertFalse(any(s.operation == Operation.DIVIDE_COEFFICIENT for s in result.steps))

    def test_division_scales_every_term(self):
        self.assertEqual(transform(Equation(-2, 3, 5), "DIVIDE_COEFFICIENT", -2),
                         Equation(1, "-3/2", "-5/2"))

    def test_invalid_operations(self):
        eq = Equation(3, 5, 20)
        for operation, operand in (("MULTIPLY", 2), ("SUBTRACT_CONSTANT", 4),
                                    ("DIVIDE_COEFFICIENT", 2)):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                transform(eq, operation, operand)
        with self.assertRaises(ZeroDivisionError):
            transform(Equation(0, 1, 2), "DIVIDE_COEFFICIENT", 0)

    def test_forged_steps_and_broken_chain_rejected(self):
        result = solve(Equation(3, 5, 20))
        bad = replace(result.steps[0], after=Equation(3, 0, 16))
        self.assertFalse(bad.verify())
        self.assertFalse(replace(result, steps=(bad,) + result.steps[1:]).verify())
        # Individually valid steps can still form an invalid history.
        self.assertFalse(replace(result, steps=result.steps[::-1]).verify())
        self.assertFalse(replace(result, value=Fraction(6)).verify())
        self.assertFalse(Step(Equation(0, 0, 1), Operation.DIVIDE_COEFFICIENT, Fraction(0),
                              Equation(1, 0, 1)).verify())
        self.assertFalse(replace(result.steps[0], operand=4).verify())

    def test_already_solved_and_zero_target(self):
        result = solve(Equation(1, 0, "-2/3"))
        self.assertEqual(result.steps, ())
        self.assertTrue(result.verify())
        self.assertEqual(solve(Equation(-7, 2, 2)).value, 0)

    def test_rational_grid_against_algebra(self):
        values = [Fraction(-3, 2), Fraction(-1), Fraction(0), Fraction(1, 3), Fraction(2)]
        for a in values:
            for b in values:
                for c in values:
                    result = solve(Equation(a, b, c))
                    self.assertTrue(result.verify())
                    if a:
                        self.assertEqual(result.value, (c - b) / a)
                    else:
                        self.assertEqual(result.status, "infinitely_many" if b == c else "no_solution")

    def test_exact_input_validation_and_formatting(self):
        self.assertRaises(TypeError, Equation, 0.1, 0, 1)
        with self.assertRaises(TypeError):
            Equation(True, 0, 1)
        with self.assertRaises(ZeroDivisionError):
            Equation("1/0", 0, 1)
        self.assertEqual(str(Equation(-1, "-2/3", 0)), "-x-2/3=0")
        self.assertEqual(str(Equation(0, 0, 1)), "0=1")


if __name__ == "__main__":
    unittest.main()
