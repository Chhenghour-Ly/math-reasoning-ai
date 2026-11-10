"""Deterministic tests for network dimensions, initialization, and outputs."""

import unittest

import numpy as np

from network import Network
from neuron import Neuron


class NetworkTests(unittest.TestCase):
    def test_architecture_dimensions(self):
        model = Network([3, 32, 32, 1], seed=42)
        self.assertEqual([w.shape for w in model.weights], [(3, 32), (32, 32), (32, 1)])
        self.assertEqual([b.shape for b in model.biases], [(32,), (32,), (1,)])
        self.assertEqual(model.forward([1, 2, 3]).shape, (1,))
        output = model.forward(np.ones((5, 3)))
        self.assertEqual(output.shape, (5, 1))
        self.assertTrue(np.isfinite(output).all())

    def test_seeded_initialization_and_scaling(self):
        model = Network([3, 4, 1], seed=12)
        repeat = Network([3, 4, 1], seed=12)
        other = Network([3, 4, 1], seed=13)
        rng = np.random.default_rng(12)
        for index, shape in enumerate([(3, 4), (4, 1)]):
            scale = np.sqrt(2 / 3) if index == 0 else np.sqrt(1 / 4)
            np.testing.assert_array_equal(model.weights[index], rng.normal(0, scale, shape))
            np.testing.assert_array_equal(model.weights[index], repeat.weights[index])
            np.testing.assert_array_equal(model.biases[index], np.zeros(shape[1]))
        self.assertFalse(np.array_equal(model.weights[0], other.weights[0]))

    def test_known_forward_pass(self):
        model = Network([2, 2, 1], seed=0)
        model.weights[0][:] = [[1, -1], [2, 1]]
        model.biases[0][:] = [-1, 0]
        model.weights[1][:] = [[2], [-3]]
        model.biases[1][:] = [-5]
        # [1, 2] -> ReLU([4, 1]) -> 8 - 3 - 5 = 0.
        # [-2, 0] -> ReLU([-3, 2]) -> 0 - 6 - 5 = -11.
        np.testing.assert_array_equal(model.forward([[1, 2], [-2, 0]]), [[0], [-11]])

    def test_single_layer_matches_neuron(self):
        model = Network([1, 1], seed=0)
        model.weights[0][:] = 2
        model.biases[0][:] = 1
        self.assertEqual(model.forward([3])[0], Neuron(2, 1).forward(3))
        self.assertEqual(model.forward([-3])[0], -5)  # Linear output keeps negatives.

    def test_batch_matches_individual_samples(self):
        model = Network([3, 32, 32, 1], seed=7)
        inputs = np.array([[1, 2, 3], [-1, 0, 2]])
        np.testing.assert_allclose(
            model.forward(inputs), np.stack([model.forward(x) for x in inputs])
        )

    def test_invalid_architectures(self):
        for sizes in ([], [3], [3, 0], [-1, 2], [3, 1.5], [True, 1]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                Network(sizes)

    def test_invalid_input_shapes(self):
        model = Network([3, 1], seed=0)
        for inputs in (1, [1, 2], [[1, 2]], np.zeros((2, 1, 3))):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                model.forward(inputs)


if __name__ == "__main__":
    unittest.main()
