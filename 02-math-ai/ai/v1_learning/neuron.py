"""Neuron output = activation(sum(x_i * w_i) + bias).

Inputs x_i are supplied numbers. Weights w_i scale their contributions.
Bias shifts the weighted sum; activation transforms it into the output.
"""

import math
from collections.abc import Iterable
from numbers import Real


def identity(z):
    """Identity: f(z) = z."""
    return z


def relu(z):
    """ReLU: f(z) = max(0, z)."""
    return max(0.0, z)


def sigmoid(z):
    """Sigmoid: f(z) = 1 / (1 + exp(-z)), avoiding overflow."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class Neuron:
    """Store parameters and calculate outputs with forward(inputs).

    One input: z = x * weight + bias.
    Multiple inputs: z = x_1*w_1 + ... + x_n*w_n + bias.
    Activation accepts 'identity', 'relu', 'sigmoid', or a callable.
    Omitting activation or passing None uses identity.
    """

    def __init__(self, weights: float | Iterable[float], bias=0.0, activation=None):
        # A tuple lets single and multiple weights share the same calculation.
        self.weights = (float(weights),) if isinstance(weights, (int, float, Real)) else tuple(weights)
        if not self.weights:
            raise ValueError("A neuron needs at least one weight.")
        self.bias = bias
        activations = {"identity": identity, "relu": relu, "sigmoid": sigmoid}
        if activation is None:
            self.activation = identity
        elif callable(activation):
            self.activation = activation
        elif isinstance(activation, str) and activation in activations:
            self.activation = activations[activation]
        else:
            raise ValueError("Use identity, relu, sigmoid, None, or a callable.")

    def forward(self, inputs: float | Iterable[float]):
        """Return activation(z), pairing each input with one weight."""
        inputs = (float(inputs),) if isinstance(inputs, (int, float, Real)) else tuple(inputs)
        if len(inputs) != len(self.weights):
            raise ValueError("The number of inputs must match the weights.")
        # Scale each input, add the contributions, and add the bias.
        z = sum(x * w for x, w in zip(inputs, self.weights)) + self.bias
        return self.activation(z)


def neuron(x, weight, bias):
    """Preserve the original single-input function: z = x * weight + bias."""
    return Neuron(weight, bias).forward(x)


if __name__ == "__main__":
    # 3 * 2 + 1 = 7; identity leaves this result unchanged.
    example = Neuron(weights=2, bias=1, activation="identity")
    print(example.forward(3))
