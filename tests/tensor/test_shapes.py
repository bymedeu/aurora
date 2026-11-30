"""Verify all binary arithmetic rejects incompatible broadcast shapes."""

import operator
import unittest

import numpy as np

from aurora.tensor import Tensor


class TensorArithmeticShapeTests(unittest.TestCase):
    def test_arithmetic_rejects_incompatible_broadcast_shapes(self):
        cases = (((2, 3), (3, 2)), ((2,), (3,)), ((2, 3, 4), (2, 4, 3)))
        for operation in (operator.add, operator.sub, operator.mul, operator.truediv):
            for left_shape, right_shape in cases:
                a, b = Tensor(np.ones(left_shape)), Tensor(np.ones(right_shape))
                with (
                    self.subTest(
                        operation=operation.__name__, left=left_shape, right=right_shape
                    ),
                    self.assertRaises(ValueError),
                ):
                    operation(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
