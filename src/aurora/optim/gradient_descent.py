"""Gradient-descent updates for scalar and tensor parameters."""

from typing import TypeVar, overload

from aurora.autograd import AutoNode
from aurora.tensor import Tensor

_Node = TypeVar("_Node", AutoNode, Tensor)


@overload
def gradient_descent_step(
    parameters: list[AutoNode], learning_rate: float
) -> list[AutoNode]: ...


@overload
def gradient_descent_step(
    parameters: list[Tensor], learning_rate: float
) -> list[Tensor]: ...


def gradient_descent_step(parameters: list[_Node], learning_rate: float) -> list[_Node]:
    """Return fresh leaves updated using supplied parameter gradients.

    Parameters:

    - `parameters`: A list of AutoNodes or a list of Tensors. Tensor gradients
      must match their value shapes; parameter shapes may differ from each other.
    - `learning_rate`: Multiplier for the subtracted gradient contribution.

    Returns:

    - A new list of the same node type, with value - learning_rate * gradient.
      Each node has zero gradients and no parents. Original state is preserved.

    NumPy performs the arithmetic within each tensor parameter array; the Python
    loop visits parameter objects. Backward calculates gradients separately.
    """
    res: list[_Node] = []
    for parameter in parameters:
        res.append(
            type(parameter)(parameter.value - learning_rate * parameter.gradient)
        )
    return res
