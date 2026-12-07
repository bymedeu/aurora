"""NumPy-backed graph nodes and their local array derivative rules."""

import numpy as np
from numpy.typing import NDArray


def _reduce_to_shape(new_grad: NDArray[np.float64], original_shape: tuple[int, ...]):
    """Combine broadcast gradient contributions into the original parent shape.

    Parameters:

    - `new_grad`: Incoming float64 gradient from a valid broadcast operation.
    - `original_shape`: The parent's shape before broadcasting. Compatibility
      with the incoming gradient is assumed.

    Extra leading axes are summed away. Expanded size-one axes are summed while
    retaining those axes. Returns the reduced array; if no reduction is needed,
    the original array is returned. This helper does not accumulate into parents.
    """
    v = new_grad
    while v.ndim > len(original_shape):
        v = v.sum(axis=0)
    for i, pos in enumerate(original_shape):
        if pos == 1 and pos != v.shape[i]:
            v = v.sum(axis=i, keepdims=True)

    return v


def op_addition(node):
    """Accumulate the incoming array gradient into both addition parents.

    Each parent receives the incoming gradient reduced to its original shape.
    Contributions from reused entries are summed before accumulation.
    """
    assert len(node.parents) == 2
    left = node.parents[0]
    right = node.parents[1]
    incoming_grad = node.gradient
    left.gradient += _reduce_to_shape(incoming_grad, left.value.shape)
    right.gradient += _reduce_to_shape(incoming_grad, right.value.shape)


def op_substraction(node):
    """Reduce signed incoming gradients to the subtraction parents' shapes.

    The left parent receives the positive contribution and the right parent the
    negative contribution. Reused entries receive summed contributions.
    """
    assert len(node.parents) == 2
    left = node.parents[0]
    right = node.parents[1]
    incoming_grad = node.gradient
    left.gradient += _reduce_to_shape(incoming_grad, left.value.shape)
    right.gradient += _reduce_to_shape(-incoming_grad, right.value.shape)


def op_division(node):
    """Accumulate quotient derivatives reduced to each operand's original shape.

    Contributions use the incoming gradient and saved forward values. They are
    evaluated at the broadcast output shape before reduction and accumulation.
    """
    assert len(node.parents) == 2
    left = node.parents[0]
    right = node.parents[1]
    incoming_grad = node.gradient
    left.gradient += _reduce_to_shape(incoming_grad / right.value, left.value.shape)
    right.gradient += _reduce_to_shape(
        -incoming_grad * left.value / (right.value) ** 2, right.value.shape
    )


def op_multiplication(node):
    """Accumulate elementwise product derivatives into both parents.

    Each contribution multiplies the incoming gradient by the other parent value.
    Repeated operands retain both contributions. Each complete contribution is
    reduced to the corresponding parent's original shape before accumulation.
    """
    assert len(node.parents) == 2
    left = node.parents[0]
    right = node.parents[1]
    incoming_grad = node.gradient
    left.gradient += _reduce_to_shape(incoming_grad * right.value, left.value.shape)
    right.gradient += _reduce_to_shape(incoming_grad * left.value, right.value.shape)


def op_matmul(node):
    """Accumulate two-dimensional matrix-product gradient contributions.

    The left contribution is the incoming gradient multiplied by the transposed
    right value. The right contribution uses the transposed left value multiplied
    by the incoming gradient. Both preserve their original operand shapes.
    """
    assert len(node.parents) == 2
    left = node.parents[0]
    right = node.parents[1]
    incoming_grad = node.gradient
    left.gradient += incoming_grad @ right.value.T
    right.gradient += left.value.T @ incoming_grad


def op_sum(node):
    """Accumulate a full-array sum result gradient into every parent element.

    The result has one parent and a scalar incoming gradient. NumPy broadcasts
    that contribution across the parent gradient array without changing its shape.
    """
    assert len(node.parents) == 1
    parent = node.parents[0]
    incoming_grad = node.gradient
    parent.gradient += incoming_grad


def op_sigmoid(node):
    """Accumulate elementwise sigmoid derivatives using the saved output values.

    Each input receives incoming_gradient * output * (1 - output), preserving
    the input shape and adding to its existing gradient.
    """
    assert len(node.parents) == 1
    parent = node.parents[0]
    incoming_grad = node.gradient
    parent.gradient += incoming_grad * node.value * (1 - node.value)


def op_mean(node):
    """Accumulate the incoming mean gradient divided by the input element count.

    The single parent contains a non-empty array. Every element receives the
    scalar incoming gradient divided by the total element count, preserving the
    parent gradient shape and accumulating onto its existing entries.
    """
    assert len(node.parents) == 1
    parent = node.parents[0]
    incoming_grad = node.gradient
    parent.gradient += incoming_grad / np.size(node.parents[0].value)


def op_reshape(node):
    """Restore incoming gradient layout before accumulating into the reshape parent.

    Gradient entries retain their values and order. The reshaped contribution
    matches the parent's value shape; the result node's gradient is preserved.
    """
    assert len(node.parents) == 1
    parent = node.parents[0]
    incoming_grad = node.gradient
    contribution = incoming_grad.reshape(parent.value.shape)
    parent.gradient += contribution


def op_transpose(node):
    """Reverse incoming gradient axes before accumulating into the transpose parent.

    Default axis reversal is its own inverse. A local contribution preserves the
    result node's gradient and is added to the parent's existing gradient.
    """
    assert len(node.parents) == 1
    parent = node.parents[0]
    incoming_grad = node.gradient
    contribution = incoming_grad.transpose()
    parent.gradient += contribution


def op_none(node):
    """Leave gradients unchanged for a tensor leaf without an operation."""
    return


class Tensor:
    """Store an owned float64 array together with its autograd graph state.

    Scalar inputs become zero-dimensional arrays. Arithmetic records parents and
    local backward callbacks; the shared autograd engine performs traversal.
    NumPy storage does not itself record Aurora graph dependencies.

    Attributes:

    - `value`: Owned array. The property has no assignment setter, but its
      contents remain writable; this is not a general immutability guarantee.
    - `gradient`: Independently stored, writable float64 array. Construction and
      property assignment require its shape to match the value shape. Direct
      NumPy mutations through the exposed arrays are not intercepted.
    - `parents`: Immediate input nodes, empty for a directly constructed leaf.
    - `operation`: Local backward callback accepting this result node and
      returning None. Leaf tensors use a no-op callback.

    Binary arithmetic supports NumPy-compatible broadcasting and gradient reduction.
    """

    def __init__(self, value, parents=(), operation=op_none, gradient=None) -> None:
        """Copy numerical inputs into owned float64 array storage.

        Parameters:

        - `value`: Numerical scalar, sequence, or array, preserving its input
          shape.
        - `parents`: Immediate dependencies; empty for a directly constructed
          leaf.
        - `operation`: Local backward callback accepting this result tensor.
        - `gradient`: Initial gradient data copied independently. None creates
          zeros matching the value shape. Supplied gradients must have exactly
          the same shape as the value, including for scalar and empty arrays.

        Raises:

        - `ValueError`: A supplied gradient shape differs from the value shape.
        """
        self._value = np.array(value, dtype=np.float64, copy=True)
        self.parents = parents
        self.operation = operation
        if gradient is None:
            self._gradient = np.zeros(self.value.shape)
        else:
            self._gradient = np.array(gradient, dtype=np.float64, copy=True)
            if self.value.shape != self.gradient.shape:
                raise ValueError("Gradient and value shapes must be indentical")

    @property
    def value(self):
        """The owned numerical array, whose contents remain writable."""
        return self._value

    @property
    def gradient(self):
        """The independently stored array of accumulated gradient contributions."""
        return self._gradient

    @gradient.setter
    def gradient(self, new_grad):
        """Copy an assigned gradient into owned float64 storage of matching shape.

        Raises:

        - `ValueError`: The proposed gradient shape differs from the value shape.
          Rejection restores the original gradient array before raising.
        """
        old = self.gradient
        self._gradient = np.array(new_grad, dtype=np.float64, copy=True)
        if self.value.shape != self.gradient.shape:
            self._gradient = old
            raise ValueError("Gradient and value shapes must be indentical")

    def __add__(self, other):
        """Return a connected NumPy sum of this tensor and another Tensor.

        NumPy handles broadcasting and raises ValueError for incompatible shapes.
        Backward reduces each contribution to the corresponding parent's shape.
        """
        return Tensor(self.value + other.value, (self, other), op_addition)

    def __sub__(self, other):
        """Subtract elementwise using NumPy-compatible broadcasting.

        NumPy raises ValueError for incompatible shapes. Backward reduces signed
        contributions to each parent's original shape before accumulation.
        """
        return Tensor(self.value - other.value, (self, other), op_substraction)

    def __mul__(self, other):
        """Multiply elementwise using NumPy-compatible broadcasting.

        NumPy raises ValueError for incompatible shapes. Backward reduces each
        complete product-rule contribution to its parent's original shape.
        """
        return Tensor(self.value * other.value, (self, other), op_multiplication)

    def __truediv__(self, other):
        """Divide elementwise and record both operand tensors as parents.

        Parameters:

        - `other`: Denominator tensor.

        Raises:

        - `ValueError`: The operand shapes are incompatible for broadcasting.
        - `ZeroDivisionError`: Any denominator element equals zero.
        """
        if 0 in other.value:
            raise ZeroDivisionError
        return Tensor(self.value / other.value, (self, other), op_division)

    def __pow__(self, exp: int):
        """Build a non-negative integer power from connected multiplications.

        Parameters:

        - `exp`: Integer exponent. Zero returns a constant tensor of ones
          with the same shape as the input.

        Raises:

        - `TypeError`: The exponent is not an integer.
        - `ValueError`: The exponent is negative.
        """
        if not isinstance(exp, int):
            raise TypeError("Exponent must be an integer")
        if exp < 0:
            raise ValueError("Exponent must be non-negative")
        par = Tensor(np.ones(self.value.shape))
        b = self
        while exp > 0:
            if exp & 1:
                par = par * b
            b = b * b
            exp >>= 1
        return par

    def __matmul__(self, other):
        """Return a connected matrix product of two two-dimensional tensors.

        Each output entry is a row/column dot product. The output has the left
        operand's row count and the right operand's column count.

        Raises:

        - `ValueError`: Either operand is not two-dimensional, or NumPy rejects
          incompatible inner dimensions.
        """
        if self.value.ndim != 2 or other.value.ndim != 2:
            raise ValueError("Expected values to have 2 dimensions for matmul")
        return Tensor(
            self.value @ other.value, parents=(self, other), operation=op_matmul
        )

    def sigmoid(self):
        """Return a connected elementwise sigmoid with the input shape preserved.

        Boolean masks select nonnegative and negative inputs before exponential
        evaluation, avoiding overflow for large finite values. Output values are
        independently stored; input values and existing gradients are preserved.
        The result records this tensor as its sole parent and uses the elementwise
        sigmoid backward rule.
        """
        mask = self.value >= 0
        new_value = np.zeros(shape=self.value.shape)
        new_value[mask] = 1.0 / (1.0 + np.exp(-self.value[mask]))
        exponential = np.exp(self.value[~mask])
        new_value[~mask] = exponential / (1.0 + exponential)

        return Tensor(new_value, (self,), op_sigmoid)

    def sum(self):
        """Sum all array elements while preserving the graph connection.

        Returns:

        - A scalar Tensor with shape (), this tensor as its sole parent, and the
          full-array sum backward rule. Axis selection is not supported.

        Backward accumulates the scalar incoming gradient into every parent element.
        The forward calculation leaves input values and existing gradients unchanged.
        """
        return Tensor(self.value.sum(), parents=(self,), operation=op_sum)

    def clear_gradient(self):
        """Reset this tensor gradient to an independently stored zero array.

        The current gradient shape is preserved; a valid gradient already matches the
        value shape. Values and graph metadata are unchanged, and parents are not
        traversed by this method.
        """
        self.gradient = np.zeros(self.gradient.shape)

    def mean(self):
        """Average all elements of a non-empty array, preserving its graph connection.

        Returns:

        - A scalar Tensor with shape (), this tensor as its sole parent, and a
          backward rule that contributes the incoming gradient divided by the
          total input element count to every parent element.

        Axis selection and an empty-input policy are outside the supported contract.
        Input values and existing gradients are unchanged by the forward calculation.
        """
        return Tensor(
            self.sum().value / np.size(self.value), parents=(self,), operation=op_mean
        )

    def reshape(self, new_shape):
        """Return a connected tensor with the same entries grouped into a new shape.

        Parameters:

        - `new_shape`: Target shape accepted by NumPy's default reshape operation.

        Returns:

        - A Tensor with independently owned storage and this tensor as its parent.

        Raises:

        - `ValueError`: NumPy cannot form the requested shape from these entries.

        Backward restores the incoming gradient to the original parent shape
        before accumulation. Forward preserves input values and existing gradients.
        """
        return Tensor(
            self._value.reshape(new_shape), parents=(self,), operation=op_reshape
        )

    def transpose(self):
        """Return a connected tensor with its axes in reverse order.

        For a matrix, rows become columns. Scalars and one-dimensional arrays
        retain their shapes. NumPy performs the permutation; the returned Tensor
        owns independent storage and records this tensor as its sole parent.
        Backward reverses gradient axes before accumulation into the parent.
        """
        return Tensor(self._value.transpose(), parents=(self,), operation=op_transpose)
