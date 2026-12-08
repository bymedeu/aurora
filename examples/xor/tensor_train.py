import numpy as np

from aurora.autograd import backward, clear_gradients
from aurora.nn import Linear
from aurora.nn.losses import mean_squared_error
from aurora.optim import gradient_descent_step
from aurora.tensor import Tensor

X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = Tensor([[0], [1], [1], [0]])
learning_rate = 0.1
epochs = 50000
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


def train(epochs: int, learning_rate: float, seed) -> list[Linear]:
    """Return the seeded layers after full-batch MSE gradient-descent updates.

    Parameters:

    - `epochs`: Number of updates; zero returns the initialized layers.
    - `learning_rate`: Multiplier used by gradient_descent_step.
    - `seed`: Seed passed to make_layers once at the start of this run.

    Each update builds a fresh prediction graph, clears its gradients, runs
    backward, and installs fresh weight and bias leaves in both layers.
    X and Y values are preserved; their gradient buffers participate in backward.
    The returned list contains the hidden layer, then the output layer.
    """
    layers = make_layers(seed)
    for epoch in range(epochs):
        pred = forward(X, layers[0], layers[1])
        loss = mean_squared_error(pred, Y)
        clear_gradients(loss)
        backward(loss)
        hidden_new_params = gradient_descent_step(layers[0].parameters(), learning_rate)
        output_new_params = gradient_descent_step(layers[1].parameters(), learning_rate)
        layers[0].weights = hidden_new_params[0]
        layers[0].bias = hidden_new_params[1]
        layers[1].weights = output_new_params[0]
        layers[1].bias = output_new_params[1]

    return layers


if __name__ == "__main__":
    final_linear = train(epochs, learning_rate, seed)
    pred = forward(X, final_linear[0], final_linear[1])
    loss = mean_squared_error(pred, Y)

    print("Targets:\n", Y.value)
    print("Predictions:\n", pred.value)
    print("Final MSE:", loss.value)
