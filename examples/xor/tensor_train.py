import numpy as np

from aurora.nn import Linear
from aurora.tensor import Tensor

X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = Tensor([[0], [1], [1], [0]])
learning_rate = 0.1
epochs = 50001
seed = 0
np.random.seed(seed)


def forward(inputs: Tensor, hidden_layer: Linear, output_layer: Linear) -> Tensor:
    """Return connected batch predictions through two sigmoid-activated layers.

    Parameters:

    - `inputs`: Tensor shaped (batch_size, input_features).
    - `hidden_layer`: Linear producing the hidden features.
    - `output_layer`: Linear consuming those hidden features.

    Returns:

    - A Tensor shaped (batch_size, output_features), connected to the inputs and
      both layers' current parameters. Values and existing gradients are preserved.
    """
    mid = hidden_layer.forward(inputs).sigmoid()
    return output_layer.forward(mid).sigmoid()


def make_layers(seed) -> list[Linear]:
    """Return independently initialized hidden and output layers for XOR.

    Parameters:

    - `seed`: Seed passed to a local NumPy generator for repeatable parameters.

    Returns:

    - Hidden and output Linear layers, in that order. Their weight shapes are
      (2, 3) and (3, 1); their bias shapes are (3,) and (1,). Parameter Tensors
      are independent leaves with zero gradients. Weight values are sampled
      from a standard normal distribution using the local generator.

    Construction does not change NumPy's global random state.
    """
    rng = np.random.default_rng(seed)
    hidden_w = rng.standard_normal((2, 3))
    hidden_b = np.zeros((3,))
    output_w = rng.standard_normal((3, 1))
    output_b = rng.standard_normal((1,))

    return [
        Linear(Tensor(hidden_w), Tensor(hidden_b)),
        Linear(Tensor(output_w), Tensor(output_b)),
    ]
