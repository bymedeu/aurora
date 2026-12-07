"""Reproducible tensor linear-regression training and reported losses."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path

import numpy as np

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/linear_regression/tensor_train.py"
)


class TensorTrainingExampleTests(unittest.TestCase):
    def test_example_learns_the_line_and_reports_loss_for_final_parameters(self):
        with contextlib.redirect_stdout(io.StringIO()):
            state = runpy.run_path(str(EXAMPLE))

        weights, bias = state["weights"], state["bias"]
        inputs, targets = state["inputs"], state["targets"]
        initial_loss, final_loss = state["initial_loss"], state["final_loss"]
        self.assertEqual(weights.value.shape, (1, 1))
        self.assertEqual(bias.value.shape, (1,))
        np.testing.assert_allclose(weights.value, [[2.0]], rtol=0, atol=1e-8)
        np.testing.assert_allclose(bias.value, [1.0], rtol=0, atol=1e-8)
        np.testing.assert_array_equal(inputs.value, [[1], [2], [3], [4]])
        np.testing.assert_array_equal(targets.value, [[3], [5], [7], [9]])
        expected_loss = np.mean(
            (inputs.value @ weights.value + bias.value - targets.value) ** 2
        )
        self.assertEqual(initial_loss.value.shape, ())
        self.assertEqual(final_loss.value.shape, ())
        self.assertEqual(initial_loss.value.item(), 41.0)
        self.assertLess(final_loss.value.item(), 1e-12)
        np.testing.assert_allclose(final_loss.value, expected_loss, rtol=1e-12, atol=0)
