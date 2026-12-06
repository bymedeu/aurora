from aurora.autograd import AutoNode
from aurora.tensor import Tensor


def gradient_descent_step(
    parameters: list[AutoNode], learning_rate: float
) -> list[AutoNode]:
    """Return fresh scalar leaves updated using supplied parameter gradients.

    Original parameter values, gradients, and graph metadata are preserved.
    Each returned AutoNode has zero gradient and no parents.
    """
    res = []
    for parameter in parameters:
        res.append(AutoNode(parameter.value - learning_rate * parameter.gradient))
    return res


def tensor_gradient_descent_step(
    parameters: list[Tensor], learning_rate: float
) -> list[Tensor]:
    """Return fresh tensor leaves after an elementwise gradient-descent update.

    Parameters:

    - `parameters`: Tensor parameters with supplied gradients matching their value
      shapes. Parameters can have different shapes from one another.
    - `learning_rate`: Multiplier for the subtracted gradient contribution.

    Returns:

    - A new list of Tensor leaves containing value - learning_rate * gradient.
      Each has independently owned storage, zero gradients, and no parents.

    NumPy performs the numerical arithmetic across each parameter array. The
    Python loop visits parameter objects. Originals and their graph metadata are
    preserved; gradient calculation is performed separately by backward.
    """
    res = []
    for parameter in parameters:
        res.append(Tensor(parameter.value - learning_rate * parameter.gradient))
    return res
