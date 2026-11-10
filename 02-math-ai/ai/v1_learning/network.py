"""Dense neural network with ReLU hidden layers and linear output."""

from numbers import Integral

import numpy as np


class Network:
    """Connect dense layers, e.g. Network([3, 32, 32, 1], seed=42).

    Each layer uses Z = X @ W + b: the vectorized form of Neuron's
    weighted sum. Hidden layers apply ReLU, A = max(0, Z); the output
    layer uses identity (linear output). NumPy handles all neurons at once.
    """

    def __init__(self, layer_sizes, seed=None):
        self.layer_sizes = tuple(layer_sizes)
        if len(self.layer_sizes) < 2 or any(
            isinstance(size, (bool, np.bool_))
            or not isinstance(size, Integral)
            or size <= 0
            for size in self.layer_sizes
        ):
            raise ValueError("Provide at least two positive integer layer sizes.")

        # A local generator makes seeded experiments reproducible.
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for index, (fan_in, fan_out) in enumerate(
            zip(self.layer_sizes[:-1], self.layer_sizes[1:])
        ):
            # He scaling for ReLU layers; fan-in scaling for linear output.
            scale = np.sqrt((2.0 if index < len(self.layer_sizes) - 2 else 1.0) / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))

    def forward(self, inputs):
        """Accept (features,) or (batch, features); preserve batch dimensions.

        Return (outputs,) for one sample or (batch, outputs) for a batch.
        """
        values = np.asarray(inputs, dtype=float)
        if values.ndim not in (1, 2) or values.shape[-1] != self.layer_sizes[0]:
            raise ValueError("Inputs must have shape (features,) or (batch, features).")

        for index, (weights, bias) in enumerate(zip(self.weights, self.biases)):
            values = values @ weights + bias
            if index < len(self.weights) - 1:
                # Same ReLU formula as neuron.relu, applied to an entire array.
                values = np.maximum(0.0, values)
        return values
