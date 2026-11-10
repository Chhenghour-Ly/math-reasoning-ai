"""Synthetic checks for metrics and inverse preprocessing; no test-set tuning."""

import unittest

import numpy as np

from evaluate import metrics, predict
from network import Network


class EvaluationTests(unittest.TestCase):
    def test_known_metrics_and_inclusive_tolerances(self):
        result = metrics(np.array([0., .01, .1, .5, 1., 2.]), np.zeros(6))
        self.assertAlmostEqual(result["mae"], 3.61 / 6)
        self.assertAlmostEqual(result["rmse"], np.sqrt(5.2601 / 6))
        self.assertEqual(result["accuracy"], {"0.01": 2/6, "0.1": 3/6, "0.5": 4/6, "1.0": 5/6})

    def test_invalid_metrics_inputs(self):
        for prediction, target in (([1], []), ([], []), ([np.nan], [1]), ([1], [np.inf])):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                metrics(prediction, target)

    def test_predict_uses_saved_stats_without_mutation(self):
        model = Network([1, 1], seed=0)
        model.weights[0][:] = 2
        model.biases[0][:] = 1
        stats = dict(input_mean=np.array([10.]), input_scale=np.array([2.]),
                     target_mean=np.array([5.]), target_scale=np.array([3.]))
        before = {key: value.copy() for key, value in stats.items()}
        np.testing.assert_array_equal(predict(model, stats, np.array([[12.], [10.]])), [14, 8])
        for key in stats:
            np.testing.assert_array_equal(stats[key], before[key])


if __name__ == "__main__":
    unittest.main()
