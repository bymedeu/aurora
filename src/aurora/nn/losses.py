"""Connected loss functions for scalar nodes and NumPy tensors."""

from typing import overload

from aurora.autograd import AutoNode
from aurora.tensor import Tensor


@overload
def mean_squared_error(pred: list[AutoNode], trgt: list[AutoNode]) -> AutoNode: ...


@overload
def mean_squared_error(pred: Tensor, trgt: Tensor) -> Tensor: ...


def mean_squared_error(
    pred: list[AutoNode] | Tensor, trgt: list[AutoNode] | Tensor
) -> AutoNode | Tensor:
    """Return connected MSE for two tensors or two lists of scalar nodes.

    Tensor inputs must have equal, non-empty shapes; all entries are averaged.
    Scalar lists retain the existing equal-length assertion and averaging rule.
    Forward preserves input values and gradients; backward reaches both inputs.

    Raises:

    - `TypeError`: Arguments do not use the same supported representation.
    - `ValueError`: Tensor shapes differ or tensors contain no entries.
    """
    if isinstance(pred, Tensor) and isinstance(trgt, Tensor):
        if pred.value.shape != trgt.value.shape:
            raise ValueError("Prediction and target shape must match")
        if pred.value.size == 0:
            raise ValueError("Pred must have at least one value")
        tot_loss = pred - trgt
        return (tot_loss**2).mean()
    if isinstance(pred, list) and isinstance(trgt, list):
        tot_loss = AutoNode(value=0)
        assert len(pred) == len(trgt)
        for p, t in zip(pred, trgt):
            loss = (p - t) ** 2
            tot_loss += loss
        return tot_loss / AutoNode(value=len(pred))
    raise TypeError("Use two Tensors or two lists of AutoNodes")
