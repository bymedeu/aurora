"""Tensor parameter updates, fresh leaves, and a complete batched learning step."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.nn import tensor_mean_squared_error
from aurora.tensor import Tensor


class TensorGradientDescentTests(unittest.TestCase):
    def setUp(self):
        from aurora.optim.gradient_descent import tensor_gradient_descent_step

        self.step = tensor_gradient_descent_step

    def test_updates_mixed_parameter_shapes_using_their_supplied_gradients(self):
        parameters = [
            Tensor([[2, 4], [1, -3]], gradient=[[1, -2], [0, 5]]),
            Tensor([0.5, -1], gradient=[2, -1]),
            Tensor(3, gradient=-4),
        ]

        updated = self.step(parameters, 0.1)

        self.assertIsInstance(updated, list)
        self.assertEqual(len(updated), 3)
        for old, new, expected in zip(
            parameters, updated, ([[1.9, 4.2], [1, -3.5]], [0.3, -0.9], 3.4)
        ):
            self.assertIsInstance(new, Tensor)
            self.assertEqual(new.value.shape, old.value.shape)
            np.testing.assert_allclose(new.value, expected)

    def test_returns_independent_leaves_and_preserves_original_graph_state(self):
        parameter = Tensor([2, 4]) + Tensor([1, 1])
        parameter.gradient = [1, -2]
        parameters = [parameter]
        parents, operation = parameter.parents, parameter.operation

        updated = self.step(parameters, 0.1)

        self.assertIsNot(updated, parameters)
        self.assertIsNot(updated[0], parameter)
        self.assertEqual(updated[0].parents, ())
        np.testing.assert_array_equal(updated[0].gradient, [0, 0])
        np.testing.assert_allclose(updated[0].value, [2.9, 5.2])
        self.assertFalse(np.shares_memory(updated[0].value, parameter.value))
        self.assertFalse(np.shares_memory(updated[0].gradient, parameter.gradient))
        np.testing.assert_array_equal(parameter.value, [3, 5])
        np.testing.assert_array_equal(parameter.gradient, [1, -2])
        self.assertIs(parameter.parents, parents)
        self.assertIs(parameter.operation, operation)

    def test_zero_gradient_or_zero_learning_rate_preserves_numerical_values(self):
        for gradient, rate in (([0, 0], 0.25), ([2, -3], 0.0)):
            with self.subTest(gradient=gradient, learning_rate=rate):
                parameter = Tensor([4, -5], gradient=gradient)

                updated = self.step([parameter], rate)

                np.testing.assert_array_equal(updated[0].value, [4, -5])
                np.testing.assert_array_equal(updated[0].gradient, [0, 0])
                self.assertEqual(updated[0].parents, ())

    def test_backward_and_parameter_update_reduce_a_batched_loss(self):
        inputs = Tensor([[1, 0], [0, 1]])
        weights, bias = Tensor([[1], [2]]), Tensor([0])
        targets = Tensor([[0], [0]])
        loss = tensor_mean_squared_error(inputs @ weights + bias, targets)

        backward(loss)
        updated_weights, updated_bias = self.step([weights, bias], 0.1)
        new_loss = tensor_mean_squared_error(
            inputs @ updated_weights + updated_bias, targets
        )

        self.assertAlmostEqual(loss.value.item(), 2.5)
        np.testing.assert_array_equal(weights.gradient, [[1], [2]])
        np.testing.assert_array_equal(bias.gradient, [3])
        np.testing.assert_allclose(updated_weights.value, [[0.9], [1.8]])
        np.testing.assert_allclose(updated_bias.value, [-0.3])
        self.assertAlmostEqual(new_loss.value.item(), 1.305)
        self.assertLess(new_loss.value.item(), loss.value.item())

    def test_public_package_export(self):
        from aurora.optim import tensor_gradient_descent_step

        self.assertIs(tensor_gradient_descent_step, self.step)


if __name__ == "__main__":
    unittest.main(verbosity=2)
