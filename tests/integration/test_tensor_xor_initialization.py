"""Reproducible, independent XOR initialization without a fixed bias policy."""

import contextlib
import io
import runpy
import unittest
from pathlib import Path

import numpy as np

from aurora.nn import Linear

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/xor/tensor_train.py"


class TensorXorInitializationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        with contextlib.redirect_stdout(io.StringIO()):
            self.make_layers = runpy.run_path(str(EXAMPLE))["make_layers"]

    def test_layers_have_the_expected_shapes_and_fresh_nonsymmetric_parameters(self):
        hidden, output = self.make_layers(0)

        self.assertIsInstance(hidden, Linear)
        self.assertIsInstance(output, Linear)
        parameters = hidden.parameters() + output.parameters()
        for parameter, shape in zip(parameters, ((2, 3), (3,), (3, 1), (1,))):
            self.assertEqual(parameter.value.shape, shape)
            self.assertTrue(np.all(np.isfinite(parameter.value)))
            self.assertEqual(parameter.parents, ())
            np.testing.assert_array_equal(parameter.gradient, np.zeros(shape))
        self.assertFalse(
            np.array_equal(hidden.weights.value[:, 0], hidden.weights.value[:, 1])
        )
        self.assertTrue(np.any(output.weights.value != 0))

    def test_seed_controls_values_while_separate_calls_own_separate_tensors(self):
        first_hidden, first_output = self.make_layers(0)
        repeat_hidden, repeat_output = self.make_layers(0)
        other_hidden, other_output = self.make_layers(1)
        first = first_hidden.parameters() + first_output.parameters()
        repeated = repeat_hidden.parameters() + repeat_output.parameters()
        different = other_hidden.parameters() + other_output.parameters()

        for left, right in zip(first, repeated):
            self.assertIsNot(left, right)
            np.testing.assert_array_equal(left.value, right.value)
            self.assertFalse(np.shares_memory(left.value, right.value))
        self.assertTrue(
            any(not np.array_equal(a.value, b.value) for a, b in zip(first, different))
        )

    def test_construction_does_not_change_numpy_global_random_state(self):
        before = np.random.get_state()

        self.make_layers(7)

        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
