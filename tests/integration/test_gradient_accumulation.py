"""Accumulating weighted batch losses before one parameter update."""

import unittest

import numpy as np

from aurora.autograd import backward, clear_gradients
from aurora.nn import mean_squared_error
from aurora.optim import gradient_descent_step
from aurora.tensor import Tensor


class GradientAccumulationTests(unittest.TestCase):
    def test_two_weighted_batches_match_one_full_batch_gradient_and_update(self):
        weights, bias = Tensor([[0.0]]), Tensor([0.0])
        inputs = Tensor([[1], [2], [3], [4]])
        targets = Tensor([[3], [5], [7], [9]])
        full_loss = mean_squared_error(inputs @ weights + bias, targets)
        backward(full_loss)
        expected_gradients = [weights.gradient.copy(), bias.gradient.copy()]
        expected_update = gradient_descent_step([weights, bias], 0.1)

        clear_gradients(full_loss)
        for start, stop in ((0, 1), (1, 4)):
            batch_inputs = Tensor(inputs.value[start:stop])
            batch_targets = Tensor(targets.value[start:stop])
            batch_loss = mean_squared_error(
                batch_inputs @ weights + bias, batch_targets
            )
            weighted_loss = batch_loss * Tensor((stop - start) / 4)
            backward(weighted_loss)

        for parameter, expected in zip((weights, bias), expected_gradients):
            np.testing.assert_allclose(parameter.gradient, expected)
        np.testing.assert_array_equal(weights.value, [[0.0]])
        np.testing.assert_array_equal(bias.value, [0.0])
        actual_update = gradient_descent_step([weights, bias], 0.1)
        for actual, expected in zip(actual_update, expected_update):
            np.testing.assert_allclose(actual.value, expected.value)
            np.testing.assert_array_equal(actual.gradient, np.zeros(actual.value.shape))
