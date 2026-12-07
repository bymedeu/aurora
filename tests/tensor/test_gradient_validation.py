"""Check exact gradient shapes, independent storage, and rejected assignments."""

import unittest

import numpy as np

from aurora.tensor import Tensor

MISMATCHED_SHAPES = (
    ((2, 3), (3,)),
    ((2, 3), (1, 3)),
    ((2, 3), (3, 2)),
    ((2, 3), ()),
    ((), (1,)),
    ((1,), ()),
    ((2, 1, 3), (2, 3)),
    ((0, 3), (0,)),
)


class GradientValidationTests(unittest.TestCase):
    def test_constructor_rejects_mismatched_gradient_shapes(self):
        for value_shape, gradient_shape in MISMATCHED_SHAPES:
            with (
                self.subTest(value=value_shape, gradient=gradient_shape),
                self.assertRaises(ValueError),
            ):
                Tensor(np.zeros(value_shape), gradient=np.ones(gradient_shape))

    def test_rejected_assignment_preserves_the_previous_gradient_and_value(self):
        for value_shape, gradient_shape in MISMATCHED_SHAPES:
            with self.subTest(value=value_shape, gradient=gradient_shape):
                values = np.ones(value_shape)
                previous = np.full(value_shape, 7.0)
                tensor = Tensor(values, gradient=previous)
                original_gradient = tensor.gradient

                with self.assertRaises(ValueError):
                    tensor.gradient = np.ones(gradient_shape)

                self.assertIs(tensor.gradient, original_gradient)
                np.testing.assert_array_equal(tensor.gradient, previous)
                np.testing.assert_array_equal(tensor.value, values)

    def test_matching_assignments_are_normalized_and_copied_for_each_rank(self):
        for shape in ((), (3,), (2, 3), (2, 1, 3), (0, 3)):
            with self.subTest(shape=shape):
                tensor = Tensor(np.zeros(shape))
                supplied = np.full(shape, 2, dtype=np.int32)

                tensor.gradient = supplied
                supplied[...] = 99

                self.assertEqual(tensor.gradient.shape, shape)
                self.assertEqual(tensor.gradient.dtype, np.dtype(np.float64))
                np.testing.assert_array_equal(tensor.gradient, np.full(shape, 2.0))
                np.testing.assert_array_equal(tensor.value, np.zeros(shape))
                self.assertFalse(np.shares_memory(tensor.gradient, supplied))

    def test_matching_noncontiguous_assignment_preserves_entry_order_and_ownership(
        self,
    ):
        source = np.arange(24, dtype=np.float64).reshape(4, 6)
        supplied = source[::2, 1::2].T
        expected = supplied.copy()
        tensor = Tensor(np.zeros(supplied.shape))

        tensor.gradient = supplied
        source[...] = -1

        np.testing.assert_array_equal(tensor.gradient, expected)
        self.assertEqual(tensor.gradient.shape, tensor.value.shape)
        self.assertFalse(np.shares_memory(tensor.gradient, source))
