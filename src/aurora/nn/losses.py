from aurora.autograd import AutoNode
from aurora.tensor import Tensor


def mean_squared_error(pred: list[AutoNode], trgt: list[AutoNode]) -> AutoNode:
    tot_loss = AutoNode(value=0)
    assert len(pred) == len(trgt)
    for p, t in zip(pred, trgt):
        loss = (p - t) ** 2
        tot_loss += loss
    return tot_loss / AutoNode(value=len(pred))


def tensor_mean_squared_error(pred: Tensor, trgt: Tensor) -> Tensor:
    """Return the connected scalar average of squared tensor prediction errors.

    Parameters:

    - `pred`: Non-empty prediction tensor.
    - `trgt`: Target tensor with exactly the same shape as the predictions.

    Returns:

    - A scalar Tensor averaging over every entry. Backward reaches both input
      tensors through the recorded arithmetic and mean operations.

    Raises:

    - `ValueError`: Input shapes differ or the tensors contain no entries.

    Forward preserves input values and existing gradients.
    """
    if pred.value.shape != trgt.value.shape:
        raise ValueError("Prediction and target shape must match")
    if pred.value.size == 0:
        raise ValueError("Pred must have at least one value")
    tot_loss = pred - trgt
    return (tot_loss**2).mean()
