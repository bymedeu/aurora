"""Connected Linear forward passes, gradients, and current parameters."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.nn import mean_squared_error
from aurora.optim import gradient_descent_step
from aurora.tensor import Tensor


class LinearForwardTests(unittest.TestCase):
    def setUp(self):
        from aurora.nn.layers import Linear

        self.layer_type = Linear
        self.weights = Tensor([[1, 2, 3], [4, 5, 6]])
        self.bias = Tensor([0.5, -1, 2])
        self.layer = Linear(self.weights, self.bias)

    def test_forward_returns_batched_values_without_changing_existing_state(self):
        inputs = Tensor([[1, 2], [-1, 3]], gradient=[[2, 3], [4, 5]])
        self.weights.gradient = np.full((2, 3), 7.0)
        self.bias.gradient = [3, 4, 5]

        output = self.layer.forward(inputs)

        self.assertIsInstance(output, Tensor)
        self.assertEqual(output.value.shape, (2, 3))
        np.testing.assert_array_equal(output.value, [[9.5, 11, 17], [11.5, 12, 17]])
        np.testing.assert_array_equal(output.gradient, np.zeros((2, 3)))
        np.testing.assert_array_equal(inputs.value, [[1, 2], [-1, 3]])
        np.testing.assert_array_equal(inputs.gradient, [[2, 3], [4, 5]])
        np.testing.assert_array_equal(self.weights.value, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(self.weights.gradient, np.full((2, 3), 7.0))
        np.testing.assert_array_equal(self.bias.value, [0.5, -1, 2])
        np.testing.assert_array_equal(self.bias.gradient, [3, 4, 5])

    def test_weighted_backward_reaches_inputs_weights_and_broadcast_bias(self):
        inputs = Tensor([[1, 2], [-1, 3]])
        incoming = np.array([[1, -2, 0.5], [3, 0, -1]])
        loss = (self.layer.forward(inputs) * Tensor(incoming)).sum()

        backward(loss)

        np.testing.assert_allclose(inputs.gradient, incoming @ self.weights.value.T)
        np.testing.assert_allclose(self.weights.gradient, inputs.value.T @ incoming)
        np.testing.assert_allclose(self.bias.gradient, incoming.sum(axis=0))

    def test_forward_rejects_invalid_input_rank_or_feature_count(self):
        for shape in ((), (2,), (1, 2, 2), (2, 4)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.layer.forward(Tensor(np.ones(shape)))

    def test_parameters_returns_the_owned_tensors_in_weight_bias_order(self):
        parameters = self.layer.parameters()

        self.assertIsInstance(parameters, list)
        self.assertEqual(len(parameters), 2)
        self.assertIs(parameters[0], self.weights)
        self.assertIs(parameters[1], self.bias)

    def test_forward_and_parameters_use_fresh_leaves_assigned_after_an_update(self):
        inputs = Tensor([[1, 0], [0, 1]])
        targets = Tensor(np.zeros((2, 3)))
        loss = mean_squared_error(self.layer.forward(inputs), targets)
        backward(loss)
        updated = gradient_descent_step(self.layer.parameters(), 0.01)

        self.layer.weights, self.layer.bias = updated
        current = self.layer.parameters()
        output = self.layer.forward(inputs)
        next_loss = mean_squared_error(output, targets)

        self.assertIs(current[0], updated[0])
        self.assertIs(current[1], updated[1])
        self.assertIsNot(current[0], self.weights)
        self.assertIsNot(current[1], self.bias)
        np.testing.assert_allclose(
            output.value, inputs.value @ updated[0].value + updated[1].value
        )
        self.assertLess(next_loss.value.item(), loss.value.item())

    def test_public_package_export(self):
        from aurora.nn import Linear

        self.assertIs(Linear, self.layer_type)
