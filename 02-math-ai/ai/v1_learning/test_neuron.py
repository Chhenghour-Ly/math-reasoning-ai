"""Run: python3 -B -m unittest discover -s 02-math-ai/ai/v1_learning -v"""

import math
import unittest

from neuron import Neuron, identity, neuron, relu, sigmoid


class ActivationTests(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(identity(-3), -3)
        self.assertEqual(identity(4), 4)

    def test_relu(self):
        for value, expected in [(-3, 0), (0, 0), (4, 4)]:
            with self.subTest(value=value):
                self.assertEqual(relu(value), expected)

    def test_sigmoid(self):
        self.assertEqual(sigmoid(0), 0.5)
        self.assertAlmostEqual(sigmoid(2), 1 / (1 + math.exp(-2)))
        self.assertAlmostEqual(sigmoid(-2), 1 / (1 + math.exp(2)))
        self.assertEqual(sigmoid(1000), 1.0)
        self.assertEqual(sigmoid(-1000), 0.0)


class NeuronTests(unittest.TestCase):
    def test_single_input_example(self):
        self.assertEqual(Neuron(2, 1, "identity").forward(3), 7)
        self.assertEqual(neuron(3, 2, 1), 7)

    def test_multiple_inputs_and_bias(self):
        # 2*3 + 4*(-2) + 5 = 3.
        self.assertEqual(Neuron([3, -2], 5).forward([2, 4]), 3)

    def test_default_and_none_activation(self):
        self.assertEqual(Neuron(2).forward(3), 6)
        self.assertEqual(Neuron(2, activation=None).forward(3), 6)

    def test_activation_in_forward(self):
        self.assertEqual(Neuron(2, -7, "relu").forward(3), 0)
        self.assertEqual(Neuron([1, -1], 0, "sigmoid").forward([2, 2]), 0.5)
        self.assertEqual(Neuron(2, activation=relu).forward(-3), 0)

    def test_mismatched_input_count(self):
        for inputs in ([1], [1, 2, 3], []):
            with self.subTest(inputs=inputs):
                with self.assertRaises(ValueError):
                    Neuron([1, 2]).forward(inputs)

    def test_empty_weights(self):
        with self.assertRaises(ValueError):
            Neuron([])

    def test_unknown_activation(self):
        with self.assertRaises(ValueError):
            Neuron(1, activation="unknown")


if __name__ == "__main__":
    unittest.main()
