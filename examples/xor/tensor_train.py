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
