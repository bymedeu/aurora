"""Verify broadcast subtraction values and signed gradient reduction."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorBroadcastSubtractionTests(unittest.TestCase):
    def test_matrix_vector_operand_orders_keep_the_correct_signs(self):
        for vector_first in (False, True):
            with self.subTest(vector_first=vector_first):
                matrix = Tensor([[1, 2], [3, 4]])
                vector = Tensor([10, 20])
                weights = Tensor([[1, 2], [3, 4]])
                result = vector - matrix if vector_first else matrix - vector

                backward((result * weights).sum())

                if vector_first:
                    expected_value = [[9, 18], [7, 16]]
                    matrix_gradient, vector_gradient = [[-1, -2], [-3, -4]], [4, 6]
                else:
                    expected_value = [[-9, -18], [-7, -16]]
                    matrix_gradient, vector_gradient = [[1, 2], [3, 4]], [-4, -6]
                np.testing.assert_array_equal(result.value, expected_value)
                np.testing.assert_array_equal(matrix.gradient, matrix_gradient)
                np.testing.assert_array_equal(vector.gradient, vector_gradient)

    def test_both_operands_reduce_and_accumulate_with_original_shapes(self):
        a = Tensor(np.arange(8).reshape(2, 1, 4), gradient=np.ones((2, 1, 4)))
        b = Tensor([[10], [20], [30]], gradient=[[10], [20], [30]])
        weights = Tensor(np.arange(1, 25).reshape(2, 3, 4))
        before_a, before_b = a.value.copy(), b.value.copy()

        result = a - b
        backward((result * weights).sum())

        self.assertEqual(a.gradient.shape, (2, 1, 4))
        self.assertEqual(b.gradient.shape, (3, 1))
        np.testing.assert_array_equal(result.value, before_a - before_b)
        np.testing.assert_array_equal(
            a.gradient, [[[16, 19, 22, 25]], [[52, 55, 58, 61]]]
        )
        np.testing.assert_array_equal(b.gradient, [[-58], [-80], [-102]])
        np.testing.assert_array_equal(a.value, before_a)
        np.testing.assert_array_equal(b.value, before_b)

    def test_scalar_tensor_on_either_side_collects_all_contributions(self):
        for scalar_first in (False, True):
            with self.subTest(scalar_first=scalar_first):
                array = Tensor([[1, 2], [3, 4]])
                scalar = Tensor(5, gradient=10)
                weights = Tensor([[1, -2], [3, 4]])
                result = scalar - array if scalar_first else array - scalar

                backward((result * weights).sum())

                sign = -1 if scalar_first else 1
                np.testing.assert_array_equal(array.gradient, sign * weights.value)
                self.assertEqual(scalar.gradient.shape, ())
                self.assertEqual(scalar.gradient.item(), 10 - sign * 6)

    def test_incompatible_shapes_raise_before_changing_existing_gradients(self):
        a = Tensor(np.ones((2, 3)), gradient=np.full((2, 3), 7))
        b = Tensor(np.ones((3, 2)), gradient=np.full((3, 2), 9))

        with self.assertRaises(ValueError):
            _ = a - b

        np.testing.assert_array_equal(a.gradient, np.full((2, 3), 7))
        np.testing.assert_array_equal(b.gradient, np.full((3, 2), 9))


if __name__ == "__main__":
    unittest.main(verbosity=2)
