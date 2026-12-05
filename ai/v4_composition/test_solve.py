import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from .learning import Guide
from .solve import CHECKPOINT, main, parse_equation


class TerminalTests(unittest.TestCase):
    def test_polynomial_notation(self):
        expected = parse_equation("x^4 - 5*x^2 + 4 = 0")
        self.assertEqual(parse_equation("x⁴ − 5x² + 4 = 0"), expected)
        self.assertEqual(parse_equation("x**4 - 6*x**2 + x² + 4 = 0"), expected)
        for expr in ("x^^2=4", "x^-1=4", "x**20=0", "x + =0", "1 2x=0", "x=x", "=1"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                parse_equation(expr)

    def test_interactive_recovery_and_quartic(self):
        output, errors = StringIO(), StringIO()
        with patch("builtins.input", side_effect=["bad", "x^4-5*x^2+4=0", "quit"]), \
                redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(main([]), 0)
        self.assertIn("Input error", errors.getvalue())
        self.assertIn("Step 1:", output.getvalue())
        self.assertIn("Solution: x = -2, -1, 1, 2", output.getvalue())
        self.assertIn("Verification: PASSED", output.getvalue())

    def test_budget_and_degenerate_cases(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--max-states", "1", "x^2=4"]), 1)
        self.assertNotIn("Solution:", output.getvalue())
        self.assertIn("state_budget", output.getvalue())
        for expr,expected in (("0=0","all real numbers"), ("x²=-1","no real solutions"),
                              ("2x=1","x = 1/2")):
            with self.subTest(expr=expr), redirect_stdout(StringIO()) as stream:
                self.assertEqual(main([expr]), 0)
                self.assertIn("Solution: "+expected, stream.getvalue())

    def test_cli_scores_with_the_frozen_checkpoint(self):
        freeze = json.loads((CHECKPOINT.parents[1] / "freeze.json").read_text())
        self.assertEqual(CHECKPOINT.name, "seed7011.npz")
        self.assertEqual(hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                         freeze["models"][CHECKPOINT.name])
        active = []
        score = Guide.__call__

        def observe(guide, equation):
            active.append(guide)
            return score(guide, equation)

        with patch.object(Guide, "__call__", observe), redirect_stdout(StringIO()):
            self.assertEqual(main(["x^4-5*x^2+4=0"]), 0)
        self.assertTrue(active)
        guide = active[0]
        self.assertTrue(all(g is guide for g in active))
        with np.load(CHECKPOINT, allow_pickle=False) as saved:
            np.testing.assert_array_equal(guide.mean, saved["mean"])
            np.testing.assert_array_equal(guide.scale, saved["scale"])
            for i, (weights, biases) in enumerate(zip(guide.model.weights, guide.model.biases)):
                np.testing.assert_array_equal(weights, saved[f"w{i}"])
                np.testing.assert_array_equal(biases, saved[f"b{i}"])

    def test_non_monic_quartic_reports_incomplete_search(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["2x^4-13x^2+15=0"]), 1)
        self.assertIn("exhausted", output.getvalue())
        self.assertNotIn("Verification: PASSED", output.getvalue())
        self.assertNotIn("Solution:", output.getvalue())
