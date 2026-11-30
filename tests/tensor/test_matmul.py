"""Two-dimensional matrix products, graph links, and gradient contributions."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorMatmulForwardTests(unittest.TestCase):
    def test_rectangular_product_values_shape_and_parent_order(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])
        b = Tensor([[7, 8], [9, 10], [11, 12]])

        result = a @ b

        self.assertIsInstance(result, Tensor)
        self.assertEqual(result.value.shape, (2, 2))
        self.assertEqual(result.value.dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(result.value, [[58, 64], [139, 154]])
        self.assertEqual(len(result.parents), 2)
        self.assertIs(result.parents[0], a)
        self.assertIs(result.parents[1], b)
        np.testing.assert_array_equal(result.gradient, np.zeros((2, 2)))

    def test_single_row_and_single_column_matrix_products(self):
        cases = (
            ([[1, -2, 3]], [[4], [-5], [6]], [[32]]),
            ([[2], [-1]], [[3, -4, 5]], [[6, -8, 10], [-3, 4, -5]]),
        )
        for left, right, expected in cases:
            with self.subTest(left=np.shape(left), right=np.shape(right)):
                result = Tensor(left) @ Tensor(right)
                self.assertEqual(result.value.shape, np.shape(expected))
                np.testing.assert_array_equal(result.value, expected)

    def test_forward_preserves_inputs_and_existing_gradients(self):
        av = np.arange(6).reshape(2, 3)
        bv = np.arange(6).reshape(3, 2)
        a = Tensor(av, gradient=np.full((2, 3), 7))
        b = Tensor(bv, gradient=np.full((3, 2), -4))

        result = a @ b

        np.testing.assert_array_equal(a.value, av)
        np.testing.assert_array_equal(b.value, bv)
        np.testing.assert_array_equal(a.gradient, np.full((2, 3), 7))
        np.testing.assert_array_equal(b.gradient, np.full((3, 2), -4))
        self.assertFalse(np.shares_memory(result.value, a.value))
        self.assertFalse(np.shares_memory(result.value, b.value))

    def test_mismatched_inner_dimensions_raise(self):
        a, b = Tensor(np.ones((2, 3))), Tensor(np.ones((2, 3)))

        with self.assertRaises(ValueError):
            _ = a @ b

        np.testing.assert_array_equal(a.gradient, np.zeros((2, 3)))
        np.testing.assert_array_equal(b.gradient, np.zeros((2, 3)))


class TensorMatmulBackwardTests(unittest.TestCase):
    def test_weighted_rectangular_product_accumulates_both_contributions(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]], gradient=np.ones((2, 3)))
        b = Tensor([[7, 8], [9, 10], [11, 12]], gradient=-np.ones((3, 2)))
        result = a @ b
        weights = Tensor([[1, 2], [3, 4]])

        backward((result * weights).sum())

        np.testing.assert_array_equal(result.gradient, [[1, 2], [3, 4]])
        np.testing.assert_array_equal(a.gradient, [[24, 30, 36], [54, 68, 82]])
        np.testing.assert_array_equal(b.gradient, [[12, 17], [16, 23], [20, 29]])
        self.assertEqual(a.gradient.shape, a.value.shape)
        self.assertEqual(b.gradient.shape, b.value.shape)
        np.testing.assert_array_equal(a.value, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(b.value, [[7, 8], [9, 10], [11, 12]])

    def test_both_operand_gradients_match_finite_differences(self):
        av = np.array([[0.5, -2, 3], [1.5, 0, -0.25]])
        bv = np.array([[2.0, -1], [3, 4], [-2, 0.5]])
        weights = np.array([[1.0, -3], [0.5, 2]])
        a, b = Tensor(av), Tensor(bv)

        backward(((a @ b) * Tensor(weights)).sum())

        epsilon = 1e-6
        for operand, values, node in ((0, av, a), (1, bv, b)):
            expected = np.empty_like(values)
            for index in np.ndindex(values.shape):
                plus, minus = [av, bv], [av, bv]
                offset = np.zeros_like(values)
                offset[index] = epsilon
                plus[operand], minus[operand] = values + offset, values - offset
                expected[index] = (
                    np.sum(weights * (plus[0] @ plus[1]))
                    - np.sum(weights * (minus[0] @ minus[1]))
                ) / (2 * epsilon)
            self.assertEqual(node.gradient.shape, values.shape)
            np.testing.assert_allclose(node.gradient, expected, rtol=1e-6, atol=1e-8)

    def test_repeated_operand_receives_both_matrix_contributions(self):
        source = Tensor([[1, 2], [3, 4]])

        backward(((source @ source) * Tensor([[1, 2], [3, 4]])).sum())

        np.testing.assert_array_equal(source.gradient, [[15, 25], [25, 45]])


class TensorMatmulInputTests(unittest.TestCase):
    def test_only_two_dimensional_operands_are_accepted(self):
        cases = (
            ((), (2, 2)),
            ((2, 2), ()),
            ((2,), (2, 2)),
            ((2, 2), (2,)),
            ((2,), (2,)),
            ((1, 2, 2), (1, 2, 2)),
            ((1, 2, 2), (2, 2)),
            ((2, 2), (1, 2, 2)),
        )
        for left_shape, right_shape in cases:
            with self.subTest(left=left_shape, right=right_shape):
                left = Tensor(np.ones(left_shape))
                right = Tensor(np.ones(right_shape))
                with self.assertRaises(ValueError):
                    _ = left @ right


if __name__ == "__main__":
    unittest.main(verbosity=2)
