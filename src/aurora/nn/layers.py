"""Small tensor layers with explicitly supplied parameter objects."""

from aurora.tensor import Tensor


class Linear:
    """Store a weight matrix and one bias entry for each output feature.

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
