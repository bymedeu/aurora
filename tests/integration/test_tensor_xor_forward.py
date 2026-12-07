"""Batched XOR-shaped forward values and composed parameter gradients."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path

import numpy as np

from aurora.autograd import backward
from aurora.nn import Linear
from aurora.tensor import Tensor

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/xor/tensor_train.py"


def numpy_predictions(inputs, parameters):
    """Evaluate the two-layer sigmoid definition independently of autograd."""
    hidden = 1 / (1 + np.exp(-(inputs @ parameters[0] + parameters[1])))
    return 1 / (1 + np.exp(-(hidden @ parameters[2] + parameters[3])))


class TensorXorForwardTests(unittest.TestCase):
    def setUp(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.forward = runpy.run_path(str(EXAMPLE))["forward"]
        self.inputs = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
        self.values = [
            np.array([[0.2, -0.4, 0.7], [0.6, 0.1, -0.3]]),
            np.array([0.1, -0.2, 0.3]),
            np.array([[0.5], [-0.8], [0.4]]),
            np.array([-0.1]),
        ]
        self.hidden = Linear(Tensor(self.values[0]), Tensor(self.values[1]))
        self.output = Linear(Tensor(self.values[2]), Tensor(self.values[3]))
        self.parameters = self.hidden.parameters() + self.output.parameters()

    def test_forward_matches_two_sigmoid_layers_for_the_whole_xor_batch(self):
        prediction = self.forward(self.inputs, self.hidden, self.output)

        self.assertIsInstance(prediction, Tensor)
        self.assertEqual(prediction.value.shape, (4, 1))
        np.testing.assert_allclose(
            prediction.value, numpy_predictions(self.inputs.value, self.values)
        )
        np.testing.assert_array_equal(prediction.gradient, np.zeros((4, 1)))
        for parameter, values in zip(self.parameters, self.values):
            np.testing.assert_array_equal(parameter.value, values)
            np.testing.assert_array_equal(parameter.gradient, np.zeros(values.shape))

    def test_all_parameter_gradients_match_finite_differences(self):
        incoming = np.array([[1.0], [-2.0], [0.5], [3.0]])
        prediction = self.forward(self.inputs, self.hidden, self.output)
        backward((prediction * Tensor(incoming)).sum())
        epsilon = 1e-6

        for position, parameter in enumerate(self.parameters):
            expected = np.empty_like(parameter.value)
            for index in np.ndindex(parameter.value.shape):
                plus = [values.copy() for values in self.values]
                minus = [values.copy() for values in self.values]
                plus[position][index] += epsilon
                minus[position][index] -= epsilon
                above = numpy_predictions(self.inputs.value, plus)
                below = numpy_predictions(self.inputs.value, minus)
                expected[index] = np.sum((above - below) * incoming) / (2 * epsilon)
            with self.subTest(parameter=position):
                np.testing.assert_allclose(
                    parameter.gradient, expected, rtol=1e-5, atol=1e-8
                )
