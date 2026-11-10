"""Numerical derivatives and leakage/early-stopping checks on synthetic data."""

import unittest

import numpy as np

from network import Network
from train import CONFIG, fit, loss_and_gradients, mse, normalization, standardize


class TrainingTests(unittest.TestCase):
    def test_epoch_budget_validation_and_zero_epoch_checkpoint(self):
        model = Network([1, 1], seed=2)
        x = np.ones((2, 1))
        original = model.forward(x).copy()
        with self.assertRaises(ValueError):
            fit(model, x, x, x, x, dict(CONFIG, max_epochs=-1))
        history, best = fit(model, x, x, x, x, dict(CONFIG, max_epochs=0))
        self.assertEqual(best, 0)
        self.assertEqual(len(history), 1)
        np.testing.assert_array_equal(model.forward(x), original)

    def test_mse_and_shape_guard(self):
        self.assertEqual(mse(np.array([[1.], [3.]]), np.array([[0.], [1.]])), 2.5)
        with self.assertRaises(ValueError):
            mse(np.ones((2, 1)), np.ones(2))

    def test_all_parameter_numerical_gradients(self):
        # Small float64 networks; avoid ReLU's nondifferentiable zero boundary.
        rng = np.random.default_rng(8)
        for architecture in ([2, 2], [2, 3, 2, 2]):
            model = Network(architecture, seed=9)
            inputs, targets = rng.normal(size=(4, 2)), rng.normal(size=(4, 2))
            _, dw, db = loss_and_gradients(model, inputs, targets)
            for parameters, gradients in ((model.weights, dw), (model.biases, db)):
                for parameter, gradient in zip(parameters, gradients):
                    numerical = np.zeros_like(parameter)
                    for index in np.ndindex(parameter.shape):
                        original = parameter[index]
                        try:
                            parameter[index] = original + 1e-6
                            plus = mse(model.forward(inputs), targets)
                            parameter[index] = original - 1e-6
                            minus = mse(model.forward(inputs), targets)
                            numerical[index] = (plus - minus) / 2e-6
                        finally:
                            parameter[index] = original
                    np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-7)

    def test_train_only_normalization_and_constant_feature(self):
        train = np.array([[1., 5.], [3., 5.]])
        target = np.array([[2.], [6.]])
        stats = normalization(train, target)
        np.testing.assert_array_equal(stats["input_mean"], [2, 5])
        np.testing.assert_array_equal(stats["input_scale"], [1, 1])
        np.testing.assert_allclose(standardize(train, stats, "input").mean(0), 0)
        np.testing.assert_array_equal(standardize(np.array([[102., 5.]]), stats, "input"), [[100, 0]])
        np.testing.assert_array_equal(stats["target_mean"], [4])

    def test_learning_and_reproducibility(self):
        x = np.arange(-5., 6.).reshape(-1, 1) / 5
        y = 2 * x + 1
        config = dict(CONFIG, max_epochs=100, patience=100, batch_size=4, learning_rate=.05)
        models = [Network([1, 1], seed=2) for _ in range(2)]
        results = [fit(model, x, y, x, y, config) for model in models]
        self.assertLess(mse(models[0].forward(x), y), results[0][0][0]["train_mse"] * .01)
        self.assertEqual(results[0], results[1])
        np.testing.assert_array_equal(models[0].weights[0], models[1].weights[0])

    def test_early_stopping_restores_best(self):
        # Train pushes output toward +1; validation favors initial zero output.
        model = Network([1, 1], seed=0)
        model.weights[0][:] = 0
        x = np.ones((3, 1))
        history, best = fit(model, x, x, x, -x,
                            dict(CONFIG, patience=2, max_epochs=20, batch_size=2))
        self.assertEqual(best, 0)
        self.assertEqual(len(history), 3)
        np.testing.assert_array_equal(model.forward(x), np.zeros((3, 1)))

    def test_validation_does_not_change_training_updates(self):
        x = np.array([[1.], [2.]])
        models = [Network([1, 1], seed=3) for _ in range(2)]
        config = dict(CONFIG, max_epochs=1, patience=10, batch_size=1)
        # Both validation targets prefer the updated model to initialization.
        for model, validation_target in zip(models, (10 * x, 20 * x)):
            _, best = fit(model, x, 3 * x, x, validation_target, config)
            self.assertEqual(best, 1)
        np.testing.assert_array_equal(models[0].weights[0], models[1].weights[0])
        np.testing.assert_array_equal(models[0].biases[0], models[1].biases[0])


if __name__ == "__main__":
    unittest.main()
