from aurora.autograd import clear_gradients
from aurora.autograd.engine import backward
from aurora.nn import mean_squared_error
from aurora.optim.gradient_descent import gradient_descent_step
from aurora.tensor import Tensor

inputs = Tensor([[1], [2], [3], [4]])
targets = Tensor([[3], [5], [7], [9]])

weights = Tensor([[0.0]])
bias = Tensor([0.0])

learning_rate = 0.1
epochs = 2000
initial_loss = None

pred: Tensor
pred = inputs @ weights + bias
assert pred.value.shape == (4, 1), f"Epoch 1, shape: {pred.value.shape}"
loss = mean_squared_error(pred, targets)
initial_loss = loss
clear_gradients(loss)
backward(loss)
[weights, bias] = gradient_descent_step([weights, bias], learning_rate=learning_rate)
for epoch in range(epochs - 1):
    pred = inputs @ weights + bias
    assert pred.value.shape == (4, 1), f"Epoch {epoch + 2}, shape: {pred.value.shape}"
    loss = mean_squared_error(pred, targets)
    clear_gradients(loss)
    backward(loss)
    [weights, bias] = gradient_descent_step(
        [weights, bias], learning_rate=learning_rate
    )

final_loss = mean_squared_error(inputs @ weights + bias, targets)
print(f"Final formula: y = {weights.value} * x + {bias.value}")
print(f"Initial loss: {initial_loss.value}\nFinal Loss: {final_loss.value}")
