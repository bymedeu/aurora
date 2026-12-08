"""XOR training updates, reproducibility, and seeded end-to-end learning."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path

import numpy as np

from aurora.nn import Linear

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/xor/tensor_train.py"
INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
TARGETS = np.array([[0], [1], [1], [0]], dtype=np.float64)


def numpy_loss(parameters):
    """Evaluate the batch MSE independently of Aurora's graph and updates."""
    hidden = 1 / (1 + np.exp(-(INPUTS @ parameters[0] + parameters[1])))
    predictions = 1 / (1 + np.exp(-(hidden @ parameters[2] + parameters[3])))
    return np.mean((predictions - TARGETS) ** 2)


def numerical_step(parameters, learning_rate):
    """Use central differences as an independent one-update numerical oracle."""
    updated = []
    epsilon = 1e-6
    for position, parameter in enumerate(parameters):
        gradient = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            plus = [value.copy() for value in parameters]
            minus = [value.copy() for value in parameters]
            plus[position][index] += epsilon
            minus[position][index] -= epsilon
            gradient[index] = (numpy_loss(plus) - numpy_loss(minus)) / (2 * epsilon)
        updated.append(parameter - learning_rate * gradient)
    return updated


class TensorXorTrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        with contextlib.redirect_stdout(io.StringIO()):
            self.example = runpy.run_path(str(EXAMPLE))
        if "train" not in self.example:
            self.fail(
                "Add train(epochs, learning_rate, seed), returning the two Linear layers"
            )
        self.train = self.example["train"]
        self.make_layers = self.example["make_layers"]

    def parameters(self, layers):
        self.assertIsInstance(layers, (list, tuple))
        self.assertEqual(len(layers), 2)
        hidden, output = layers
        self.assertIsInstance(hidden, Linear)
        self.assertIsInstance(output, Linear)
        return hidden.parameters() + output.parameters()

    def run_training(self, epochs, learning_rate, seed):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.train(epochs=epochs, learning_rate=learning_rate, seed=seed)

    def test_zero_epochs_returns_the_seeded_initial_network(self):
        initial = self.parameters(self.make_layers(5))

        trained = self.parameters(self.run_training(0, 0.1, 5))

        for actual, expected in zip(trained, initial):
            np.testing.assert_array_equal(actual.value, expected.value)
            np.testing.assert_array_equal(actual.gradient, np.zeros(actual.value.shape))
            self.assertEqual(actual.parents, ())

    def test_one_and_two_epochs_match_numerical_gradient_updates(self):
        for epochs, learning_rate, seed in ((1, 0.07, 0), (2, 0.03, 3)):
            with self.subTest(epochs=epochs, learning_rate=learning_rate, seed=seed):
                initial = self.parameters(self.make_layers(seed))
                expected = [parameter.value.copy() for parameter in initial]
                for _ in range(epochs):
                    expected = numerical_step(expected, learning_rate)

                actual = self.parameters(self.run_training(epochs, learning_rate, seed))

                for parameter, values in zip(actual, expected):
                    np.testing.assert_allclose(
                        parameter.value, values, rtol=1e-7, atol=1e-8
                    )
                    np.testing.assert_array_equal(
                        parameter.gradient, np.zeros(values.shape)
                    )
                    self.assertEqual(parameter.parents, ())

    def test_zero_learning_rate_preserves_parameter_values(self):
        initial = self.parameters(self.make_layers(3))

        trained = self.parameters(self.run_training(3, 0.0, 3))

        for actual, expected in zip(trained, initial):
            np.testing.assert_array_equal(actual.value, expected.value)

    def test_same_seed_reproduces_training_without_sharing_parameter_storage(self):
        first = self.parameters(self.run_training(5, 0.08, 2))
        repeated = self.parameters(self.run_training(5, 0.08, 2))

        for left, right in zip(first, repeated):
            self.assertIsNot(left, right)
            np.testing.assert_array_equal(left.value, right.value)
            self.assertFalse(np.shares_memory(left.value, right.value))

    def test_short_training_reduces_mse_and_preserves_the_xor_dataset(self):
        initial = self.parameters(self.make_layers(0))
        initial_loss = numpy_loss([parameter.value for parameter in initial])

        trained = self.parameters(self.run_training(20, 0.1, 0))
        final_loss = numpy_loss([parameter.value for parameter in trained])

        self.assertTrue(np.isfinite(final_loss))
        self.assertLess(final_loss, initial_loss)
        globals_after_training = self.train.__globals__
        np.testing.assert_array_equal(globals_after_training["X"].value, INPUTS)
        np.testing.assert_array_equal(globals_after_training["Y"].value, TARGETS)

    def test_seeded_training_learns_all_four_xor_cases(self):
        layers = self.run_training(50_000, 0.1, 0)
        predictions = self.example["forward"](self.example["X"], *layers)

        self.assertEqual(predictions.value.shape, (4, 1))
        self.assertTrue(np.all(np.isfinite(predictions.value)))
        np.testing.assert_array_equal(
            (predictions.value >= 0.5).astype(int), TARGETS.astype(int)
        )
        self.assertLess(float(np.mean((predictions.value - TARGETS) ** 2)), 0.01)
