"""Small tensor layers with explicitly supplied parameter objects."""

from aurora.tensor import Tensor


class Linear:
    """Apply a batched affine transformation with explicit Tensor parameters.

    Weight axes are input features, then output features. Supplied Tensor objects
    are retained by identity; construction preserves their values and gradients.
    """

    def __init__(self, weights: Tensor, bias: Tensor) -> None:
        """Validate parameter shapes and retain the supplied tensors.

        Parameters:

        - `weights`: Tensor shaped (input_features, output_features).
        - `bias`: Tensor shaped (output_features,).

        Raises:

        - `ValueError`: Weights are not two-dimensional, or bias is not a vector
          with one entry per output feature.
        """
        if weights.value.ndim != 2:
            raise ValueError("Weights must be of 2 dimensions")
        if bias.value.ndim != 1 or bias.value.shape[0] != weights.value.shape[1]:
            raise ValueError(
                "Bias must have only 1 dimension, and inputs must be matched with weights output"
            )
        self.weights = weights
        self.bias = bias

    def forward(self, inputs: Tensor) -> Tensor:
        """Return connected outputs shaped (batch_size, output_features).

        Inputs must have shape (batch_size, input_features). Existing Tensor
        operations perform matrix multiplication and bias broadcasting, reject
        incompatible ranks or shapes, and record the backward connections.
        Input and parameter values and existing gradients are preserved.
        """
        return inputs @ self.weights + self.bias

    def parameters(self) -> list[Tensor]:
        """Return current weight and bias objects in that order, without copying.

        Each call returns a new list referring to the current attributes. After
        an optimizer update, the caller assigns its fresh leaves to the layer.
        """
        return [self.weights, self.bias]
