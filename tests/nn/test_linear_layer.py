"""Check supplied parameter ownership and Linear constructor shapes."""

import unittest

import numpy as np

from aurora.tensor import Tensor


class LinearConstructionTests(unittest.TestCase):
    def setUp(self):
        from aurora.nn.layers import Linear

        self.layer_type = Linear

    def test_constructor_retains_the_supplied_parameter_objects_and_state(self):
        weights = Tensor([[1, 2, 3], [4, 5, 6]], gradient=np.full((2, 3), 7))
        bias = Tensor([0.5, -1, 2], gradient=[3, 4, 5])

        layer = self.layer_type(weights, bias)

        self.assertIs(layer.weights, weights)
        self.assertIs(layer.bias, bias)
        np.testing.assert_array_equal(weights.value, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(bias.value, [0.5, -1, 2])
        np.testing.assert_array_equal(weights.gradient, np.full((2, 3), 7))
        np.testing.assert_array_equal(bias.gradient, [3, 4, 5])
        self.assertEqual(weights.parents, ())
        self.assertEqual(bias.parents, ())

    def test_weights_must_be_a_matrix(self):
        for shape in ((), (3,), (1, 2, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.layer_type(Tensor(np.ones(shape)), Tensor(np.zeros(3)))

    def test_bias_must_be_a_vector_with_one_entry_per_output(self):
        for shape in ((), (1,), (2,), (1, 3), (3, 1)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.layer_type(Tensor(np.ones((2, 3))), Tensor(np.zeros(shape)))
