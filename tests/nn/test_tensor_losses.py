"""Tensor MSE values, connected gradients, and input validation."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorMeanSquaredErrorTests(unittest.TestCase):
    def setUp(self):
        from aurora.nn.losses import mean_squared_error

        self.mse = mean_squared_error

    def test_forward_returns_a_scalar_mean_for_nonempty_input_ranks(self):
        cases = (
            (7.0, 5.0, 4.0),
            ([1, 3], [0, 1], 2.5),
            ([[1, 2], [3, 4]], [[0, 0], [1, 1]], 4.5),
            (np.arange(8).reshape(2, 2, 2), np.zeros((2, 2, 2)), 17.5),
        )
        for predictions, targets, expected in cases:
            with self.subTest(shape=np.shape(predictions)):
                loss = self.mse(Tensor(predictions), Tensor(targets))
                self.assertIsInstance(loss, Tensor)
                self.assertEqual(loss.value.shape, ())
                self.assertAlmostEqual(loss.value.item(), expected)
                self.assertEqual(loss.gradient.item(), 0.0)

    def test_forward_preserves_input_state_and_backward_accumulates(self):
        predictions = Tensor([1, 3], gradient=[10, 20])
        targets = Tensor([0, 1], gradient=[-10, -20])

        loss = self.mse(predictions, targets)

        np.testing.assert_array_equal(predictions.value, [1, 3])
        np.testing.assert_array_equal(targets.value, [0, 1])
        np.testing.assert_array_equal(predictions.gradient, [10, 20])
        np.testing.assert_array_equal(targets.gradient, [-10, -20])
        backward(loss)
        np.testing.assert_array_equal(predictions.gradient, [11, 22])
        np.testing.assert_array_equal(targets.gradient, [-11, -22])
        self.assertEqual(predictions.gradient.shape, (2,))
        self.assertEqual(targets.gradient.shape, (2,))

    def test_prediction_gradients_match_nonsquare_finite_differences(self):
        values = np.array([[-1.0, 0.5, 2], [3, -0.25, 1.5]])
        target_values = np.array([[0.5, -0.5, 1], [2, 0, 2.5]])
        predictions = Tensor(values)
        loss = self.mse(predictions, Tensor(target_values))

        backward(loss)

        expected = np.empty_like(values)
        epsilon = 1e-6
        for index in np.ndindex(values.shape):
            plus, minus = values.copy(), values.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            expected[index] = (
                np.mean((plus - target_values) ** 2)
                - np.mean((minus - target_values) ** 2)
            ) / (2 * epsilon)
        np.testing.assert_allclose(predictions.gradient, expected, rtol=1e-6, atol=1e-8)

    def test_perfect_predictions_have_zero_loss_and_gradients(self):
        predictions = Tensor([[-2, 3], [1, 4]])
        targets = Tensor([[-2, 3], [1, 4]])

        loss = self.mse(predictions, targets)
        backward(loss)

        self.assertEqual(loss.value.item(), 0.0)
        np.testing.assert_array_equal(predictions.gradient, np.zeros((2, 2)))
        np.testing.assert_array_equal(targets.gradient, np.zeros((2, 2)))

    def test_unequal_shapes_raise_even_when_broadcastable(self):
        for target_shape in ((3,), (1, 3), (3, 2)):
            with self.subTest(target_shape=target_shape):
                predictions = Tensor(np.ones((2, 3)))
                targets = Tensor(np.ones(target_shape))
                with self.assertRaises(ValueError):
                    self.mse(predictions, targets)

    def test_empty_inputs_raise(self):
        for shape in ((0,), (0, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.mse(Tensor(np.empty(shape)), Tensor(np.empty(shape)))

    def test_public_package_export(self):
        from aurora.nn import mean_squared_error

        self.assertIs(mean_squared_error, self.mse)

    def test_mixing_scalar_lists_and_tensors_raises_type_error(self):
        from aurora.autograd import AutoNode

        scalar_nodes = [AutoNode(1)]
        tensor = Tensor([1])
        for predictions, targets in ((tensor, scalar_nodes), (scalar_nodes, tensor)):
            with (
                self.subTest(predictions=type(predictions)),
                self.assertRaises(TypeError),
            ):
                self.mse(predictions, targets)


if __name__ == "__main__":
    unittest.main(verbosity=2)
