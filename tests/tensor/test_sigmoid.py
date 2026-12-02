"""Array sigmoid values, stable evaluation, and connected elementwise gradients."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorSigmoidTests(unittest.TestCase):
    def test_forward_preserves_shape_and_connects_its_single_parent(self):
        cases = (0.0, [-2, 0, 2], np.arange(8).reshape(2, 2, 2) - 4, np.empty((0, 3)))
        for values in cases:
            with self.subTest(shape=np.shape(values)):
                source = Tensor(values)

                result = source.sigmoid()

                self.assertIsInstance(result, Tensor)
                self.assertEqual(result.value.shape, np.shape(values))
                self.assertEqual(result.value.dtype, np.dtype(np.float64))
                expected = 0.5 * (1 + np.tanh(np.asarray(values) / 2))
                np.testing.assert_allclose(
                    result.value, expected, rtol=1e-13, atol=1e-15
                )
                self.assertEqual(len(result.parents), 1)
                self.assertIs(result.parents[0], source)
                np.testing.assert_array_equal(
                    result.gradient, np.zeros(np.shape(values))
                )

    def test_forward_preserves_input_state_and_independent_storage(self):
        source = Tensor([[-2, 0], [1, 3]], gradient=[[10, 20], [30, 40]])

        result = source.sigmoid()

        np.testing.assert_array_equal(source.value, [[-2, 0], [1, 3]])
        np.testing.assert_array_equal(source.gradient, [[10, 20], [30, 40]])
        self.assertFalse(np.shares_memory(result.value, source.value))
        self.assertFalse(np.shares_memory(result.gradient, source.gradient))

    def test_nonuniform_incoming_gradients_accumulate_elementwise(self):
        log_three = np.log(3)
        source = Tensor(
            [[-log_three, 0], [log_three, 2 * log_three]], gradient=[[1, 2], [3, 4]]
        )
        result = source.sigmoid()
        weights = Tensor([[2, -4], [0, 0.5]])

        backward((result * weights).sum())

        np.testing.assert_allclose(result.value, [[0.25, 0.5], [0.75, 0.9]])
        np.testing.assert_array_equal(result.gradient, [[2, -4], [0, 0.5]])
        np.testing.assert_allclose(source.gradient, [[1.375, 1], [3, 4.045]])
        self.assertEqual(source.gradient.shape, (2, 2))

    def test_shared_activation_receives_both_later_paths(self):
        source = Tensor([[0, 0], [0, 0]])
        activation = source.sigmoid()

        backward((activation * activation + activation).sum())

        np.testing.assert_array_equal(activation.gradient, np.full((2, 2), 2))
        np.testing.assert_array_equal(source.gradient, np.full((2, 2), 0.5))

    def test_sigmoid_after_matmul_matches_parameter_finite_differences(self):
        inputs = np.array([[0.5, -2, 1], [3, 0.25, -0.5]])
        values = np.array([[0.2, -0.4], [0.5, 0.3], [-0.1, 0.7]])
        weights = Tensor(values)
        coefficients = np.array([[1.0, -2], [0.5, 3]])

        loss = (((Tensor(inputs) @ weights).sigmoid()) * Tensor(coefficients)).sum()
        backward(loss)

        expected = np.empty_like(values)
        epsilon = 1e-6
        for index in np.ndindex(values.shape):
            plus, minus = values.copy(), values.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            positive = 0.5 * (1 + np.tanh((inputs @ plus) / 2))
            negative = 0.5 * (1 + np.tanh((inputs @ minus) / 2))
            expected[index] = np.sum(coefficients * (positive - negative)) / (
                2 * epsilon
            )
        np.testing.assert_allclose(weights.gradient, expected, rtol=1e-6, atol=1e-8)

    def test_large_finite_inputs_do_not_overflow(self):
        source = Tensor([[-1000, 0, 1000], [1000, -1000, 0]])

        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            result = source.sigmoid()
            backward(result.sum())

        np.testing.assert_array_equal(result.value, [[0, 0.5, 1], [1, 0, 0.5]])
        np.testing.assert_array_equal(source.gradient, [[0, 0.25, 0], [0, 0, 0.25]])
        self.assertTrue(np.all(np.isfinite(result.value)))
        self.assertTrue(np.all(np.isfinite(source.gradient)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
