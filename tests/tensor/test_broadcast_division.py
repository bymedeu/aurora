"""Check broadcast division values, accumulation, and numerical gradients."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorBroadcastDivisionTests(unittest.TestCase):
    def test_weighted_matrix_vector_operation_in_both_orders(self):
        matrix_values = np.array([[2.0, 6], [4, 8]])
        vector_values = np.array([2.0, 4])
        weights = np.array([[1.0, -2], [3, 0.5]])
        for vector_first in (False, True):
            with self.subTest(vector_first=vector_first):
                matrix, vector = Tensor(matrix_values), Tensor(vector_values)
                a, b = (vector, matrix) if vector_first else (matrix, vector)
                av, bv = a.value.copy(), b.value.copy()

                result = a / b
                backward((result * Tensor(weights)).sum())

                np.testing.assert_array_equal(result.value, av / bv)
                full_a, full_b = weights / bv, -weights * av / bv**2
                expected_a = full_a.sum(axis=0) if vector_first else full_a
                expected_b = full_b if vector_first else full_b.sum(axis=0)
                np.testing.assert_allclose(a.gradient, expected_a)
                np.testing.assert_allclose(b.gradient, expected_b)
                self.assertEqual(a.gradient.shape, av.shape)
                self.assertEqual(b.gradient.shape, bv.shape)

    def test_both_broadcast_operand_gradients_match_finite_differences(self):
        av = np.array([[[1.5, -2, 3]], [[4, 2.5, -1]]])
        bv = np.array([[[2.0], [-3], [4], [1.5]]])
        weights = np.arange(1, 25, dtype=float).reshape(2, 4, 3) / 4
        a = Tensor(av, gradient=np.full(av.shape, 2.0))
        b = Tensor(bv, gradient=np.full(bv.shape, -3.0))

        result = a / b
        backward((result * Tensor(weights)).sum())

        np.testing.assert_array_equal(result.value, av / bv)
        epsilon = 1e-6
        for operand, values, node, initial in ((0, av, a, 2.0), (1, bv, b, -3.0)):
            expected = np.empty_like(values)
            for index in np.ndindex(values.shape):
                plus, minus = [av, bv], [av, bv]
                offset = np.zeros_like(values)
                offset[index] = epsilon
                plus[operand], minus[operand] = values + offset, values - offset
                expected[index] = (
                    np.sum(weights * (plus[0] / plus[1]))
                    - np.sum(weights * (minus[0] / minus[1]))
                ) / (2 * epsilon)
            self.assertEqual(node.gradient.shape, values.shape)
            np.testing.assert_allclose(
                node.gradient, initial + expected, rtol=1e-6, atol=1e-7
            )
            np.testing.assert_array_equal(node.value, values)

    def test_scalar_operand_collects_contributions_in_both_orders(self):
        weights = np.array([[1.0, -2], [3, 0.5]])
        array_values = np.array([[2.0, 4], [-3, 1]])
        for scalar_first in (False, True):
            with self.subTest(scalar_first=scalar_first):
                array, scalar = Tensor(array_values), Tensor(2.0)
                a, b = (scalar, array) if scalar_first else (array, scalar)
                av, bv = a.value.copy(), b.value.copy()

                result = a / b
                backward((result * Tensor(weights)).sum())

                full_a, full_b = weights / bv, -weights * av / bv**2
                scalar_expected = full_a.sum() if scalar_first else full_b.sum()
                array_expected = full_b if scalar_first else full_a
                self.assertEqual(scalar.gradient.shape, ())
                self.assertAlmostEqual(scalar.gradient.item(), scalar_expected)
                np.testing.assert_allclose(array.gradient, array_expected)

    def test_broadcast_zero_denominators_raise_without_mutating_inputs(self):
        for denominator in (0.0, [1.0, 0.0, 2.0]):
            with self.subTest(denominator=denominator):
                a = Tensor(np.ones((2, 3)), gradient=np.full((2, 3), 7))
                b = Tensor(denominator, gradient=np.full(np.shape(denominator), 9))

                with self.assertRaises(ZeroDivisionError):
                    _ = a / b

                np.testing.assert_array_equal(a.gradient, np.full((2, 3), 7))
                np.testing.assert_array_equal(b.gradient, np.full(b.value.shape, 9))


if __name__ == "__main__":
    unittest.main(verbosity=2)
