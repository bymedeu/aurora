Milestone: M4 — NumPy Tensors and Autograd

Status: COMPLETE — bounded NumPy tensor autograd and batched nonlinear
network training verified.
Closed: 2026-12-08.
Updated: 2026-12-08.

M3 is complete, with implementation delivered on 2026-10-17 and milestone closure
confirmed on 2026-11-04. No additional M3 entry review blocks M4.

Goal:
- Train a small array-based neural network using Aurora's own differentiation,
  loss, and parameter updates, with Python and NumPy. PyTorch and external
  automatic differentiation engines are not dependencies or requirements.

Verified implementation evidence:
- Tensor is exported from aurora.tensor. Scalars, sequences, and arrays become
  independently owned float64 arrays with their numerical shapes preserved.
- Default gradients are zero arrays matching the value shape. Valid supplied
  gradients are copied into independent float64 storage.
- Supplied and assigned gradients must exactly match the tensor value shape.
  Four tests cover constructor rejection, rejected assignments preserving the
  original gradient object and values, valid assignments across ranks including
  empty arrays, and noncontiguous inputs with independent float64 storage.
  Broadcastable and equal-element-count mismatches are rejected with ValueError.
- Directly constructed leaves have no parents and a no-op backward callback.
- Equal-shape addition and elementwise multiplication retain parent identity,
  preserve input state, accumulate nonuniform incoming gradients, and account
  for repeated operands. Distinct multiplication operand gradients agree with
  finite differences of a weighted scalar objective.
- Full-array sum returns a scalar Tensor connected to its input and distributes
  arbitrary scalar incoming gradients across the parent array. Tests cover
  composed graphs and gradient flow through earlier operations.
- Non-empty full-array mean returns a connected scalar average and accumulates
  incoming_gradient / total_element_count into each input gradient entry. Seven
  tests cover input ranks and preservation, nonunit gradients, earlier operations,
  repeated operands, and composed gradients against finite differences.
- Subtraction supports broadcast operands, preserves operand order, and reduces
  signed gradients to the original shapes. Four broadcast tests cover both operand
  orders, leading and size-one axes, accumulation, scalar tensors, and invalid shapes.
  Repeated equal-shape operand contributions cancel.
- Multiplication and division support NumPy-compatible broadcast shapes. Complete
  local derivative contributions are reduced to each parent's original shape.
  Seven tests cover operand order, scalar tensors, leading and size-one axes,
  existing-gradient accumulation, and both operand gradients against finite
  differences. Division rejects any zero denominator element.
- Addition supports NumPy-compatible broadcasting and reduces contributions to
  each parent's original shape. Four tests cover matrix/vector operand order,
  size-one and leading axes, scalar accumulation, and incompatible shapes.
- Binary arithmetic rejects incompatible broadcast shapes. Integer powers
  preserve input shape and compose connected products. Zero exponent produces
  a constant tensor of ones.
- Reshape preserves element order, records its parent, and restores each incoming
  gradient to the parent's original shape before accumulation. Five tests cover
  forward ranks and storage, existing gradients, repeated operands, result-gradient
  preservation, and incompatible element counts.
- Default transpose reverses axes and records one parent. Backward reverses the
  incoming gradient's axes before accumulation. Four tests cover matrix values,
  graph connection, input preservation, accumulation, result-gradient preservation,
  scalar/vector and higher-rank values, and composed higher-rank backward mapping.
- Two-dimensional matrix multiplication records ordered operands and accumulates
  the incoming gradient times the transposed right value into the left operand,
  and the transposed left value times incoming gradient into the right operand.
  Eight tests cover forward values and state, incompatible shapes and ranks,
  nonuniform gradients, accumulation, repeated operands, and finite differences.
- Elementwise sigmoid preserves input shape and graph connection. Separate masked
  evaluations avoid exponential overflow for large finite inputs. Six tests cover
  numerical values, independent storage and input preservation, nonuniform gradient
  accumulation, repeated output paths, and finite differences after matrix
  multiplication.
- Tensor MSE accepts equal-shaped non-empty tensors, composes squared errors and
  full-array mean into a connected scalar, and is exported from aurora.nn. Seven
  tests cover scalar and array losses, input preservation, gradient accumulation,
  nonsquare finite differences, perfect predictions, validation, and the export.
- Tensor gradient descent updates whole parameter arrays using supplied gradients
  and returns fresh Tensor leaves with zero gradients. Five tests cover mixed
  parameter shapes, independent storage and preserved graph state, zero-gradient
  and zero-rate behavior, the public export, and a complete batched learning step
  whose MSE decreases from 2.5 to 1.305 after an update.
- Graph clearing delegates to each node's clear_gradient method, preserving
  valid gradient shapes, values and graph metadata. Unrelated nodes are untouched;
  repeated clearing and backward reproduce nonuniform array gradients.
- Engine annotations accept AutoNode or Tensor. Current output seeding is
  class-specific: scalar one for AutoNode, or ones matching the current Tensor
  gradient shape. For valid shapes and supported operations, a non-scalar seed
  differentiates the sum of output elements.
- Docstrings describe current behavior using Markdown-friendly sections and
  bullet lists. Actual Pyright Markdown and plaintext hover responses were checked.
- Scalar and tensor callers share mean_squared_error and gradient_descent_step.
  Overload annotations retain the corresponding scalar/tensor return types;
  MSE selects its calculation by input representation and updates preserve node
  type. Tensor-prefixed helper names have been removed from the public exports.
- Gradient accumulation across two separately constructed, unequally sized
  batches matches the full-batch parameter gradients and update when each batch
  mean is weighted by its share of examples. Parameters stay fixed until the
  accumulated update, and clearing occurs once before the group of backward calls.
- A reproducible batched linear-regression example trains on four examples with
  shapes (4, 1), a weight shaped (1, 1), and a broadcast bias shaped (1,).
  It reuses the first training loss as its initial measurement and evaluates the
  final parameters once after all 2,000 updates. Learning rate 0.1 takes MSE from
  41 to approximately 1.77e-30, with weight 2 and bias 1. An integration regression
  checks convergence, preserved data, and the reported final loss against the
  numerical MSE of the final parameters.
- A minimal Linear constructor in aurora.nn.layers retains supplied weight and
  bias Tensor objects by identity. Three tests check preserved parameter state,
  two-dimensional weights, and one-dimensional bias matching the output count.
- Linear.forward composes connected Tensor matrix multiplication and bias
  broadcasting. Linear.parameters returns the current weight and bias objects,
  and Linear is exported from aurora.nn. Six tests cover forward values and
  preserved state, nonuniform backward gradients to inputs and parameters,
  invalid input ranks/features, parameter identity and order, replacement
  parameter leaves after an update, and the public export.
- A tensor XOR forward example composes two Linear layers with sigmoid after
  each layer. The tested batch maps (4, 2) -> (4, 3) -> (4, 1). Two integration
  checks compare predictions with a NumPy reference and all 13 parameter
  gradients with finite differences of a nonuniform weighted output sum.
- make_layers(seed) constructs independent hidden and output Linear layers with
  weight shapes (2, 3) and (3, 1), and bias shapes (3,) and (1,). A local NumPy
  generator makes parameter values repeatable without changing global random
  state. Three tests check dimensions, finite values, zero initial gradients,
  distinct hidden weights, seed-controlled values, and independent storage.
  Bias values may be zero or randomly initialized; zero bias is an initialization
  choice, not a correctness requirement. Tests do not prescribe bias values.
- train(epochs, learning_rate, seed) initializes once, rebuilds the full-batch
  forward graph per update, computes MSE, clears gradients, runs backward once,
  and installs fresh weight and bias leaves in both layers. The example's main
  guard keeps helper imports from starting its demonstration run.
- Six training tests verify zero epochs, one/two updates against independent
  numerical gradients, zero learning rate, seeded independent runs, short-run
  loss reduction with preserved data, and actual seeded XOR convergence.
- All 193 tests pass: the existing 61 scalar/model checks, 97 tensor primitive
  checks, eight tensor-loss checks, five tensor-update checks, and one additional
  integration check for weighted batch accumulation, plus one tensor-training
  example regression, nine Linear layer checks, and two tensor XOR forward
  checks, three tensor XOR initialization checks, and six tensor XOR training
  checks. Pyright also verifies the
  inferred return types for both public helper names and both input types.

Known boundaries:
- The reduction helper assumes valid broadcast inputs and original parent shapes.
- Matrix multiplication accepts two-dimensional operands. Vector and batched
  matrix products are outside its current contract.
- Public sum and mean reduce full arrays. Selected-axis reduction APIs are
  deferred until a consumer requires them; the demonstrated M4 network uses
  full-array MSE and does not require that extension. Mean is verified for
  non-empty inputs; its empty-input policy remains outside the contract.
- Construction and property assignment enforce matching gradient/value shapes.
  Exposed NumPy arrays remain writable; direct array mutations are not intercepted.
  Callers must preserve saved forward values and matching gradient shapes until
  backward completes. Parameter updates return fresh leaves for the next graph.
- Basic Pyright checks accept both current node classes, but traversal containers
  and callbacks still contain inferred Unknown types. A Protocol or file-layout
  refactor is optional and does not block the next numerical implementation step.
- Tests establish the documented numerical and state contracts, rather than
  general framework completeness. No competency percentage is assigned.

Reproducible XOR evidence:
- Command from the repository root:
  PYTHONPATH=src python3 -B examples/xor/tensor_train.py
- Seed: 0. Learning rate: 0.1. Full-batch updates: 50,000.
- Initial MSE: 0.2734148372483933.
- Final MSE, evaluated after the final update: 0.000666258007486289.
- Predictions in input order (0,0), (0,1), (1,0), (1,1):
  0.0263659658, 0.9726762659, 0.9776946931, 0.0269398351.
- Thresholding at 0.5 gives 0, 1, 1, 0, matching all XOR targets.
- The convergence regression requires correct classifications and MSE below 0.01;
  it does not require identical floating-point predictions on every machine.
- The full suite, changed Python files' Ruff check/format checks, Pyright for the
  training example, and git diff --check pass. The configured commit/push hooks
  provide the final repository quality checks.

Mechanism summary:
- An example is one input row and its target. X is one Tensor shaped (4,2),
  containing all four XOR input pairs; Y is one Tensor shaped (4,1).
- Four parameter Tensors contain 13 learnable numbers: hidden weights (2,3),
  hidden bias (3,), output weights (3,1), and output bias (1,).
- The hidden Linear produces (4,3), sigmoid preserves that shape, and the output
  Linear plus sigmoid produces predictions (4,1). The hidden nonlinearity lets
  the network represent XOR; two directly composed affine transforms collapse
  to one affine transform.
- MSE averages four squared errors. Its mean contributes the 1/4 scaling during
  backward. Each shared bias receives a sum of the incoming contributions from
  the batch rows: (4,3) per-example contributions reduce to stored gradient (3,).
  The mean's scaling is already present; the bias reduction does not divide again.
- The fixed input and target values are reused. Backward computes sensitivities
  of the scalar loss and accumulates local contributions; it does not change
  parameter values. Clearing resets gradient buffers. Gradient descent subtracts
  learning_rate * gradient and returns new leaves, which replace the layer's
  current parameters before the next prediction graph is built.

Proportional cost summary:
- For batch size B, input width D, hidden width H and output width O, the two
  forward matrix products cost O(B*D*H + B*H*O). Backward has the same asymptotic
  order, with additional matrix products and elementwise work.
- Parameter storage is O(D*H + H + H*O + O), independent of B: 13 values here,
  plus their gradients. Saved batch arrays grow with B, approximately
  O(B*D + B*H + B*O), with further gradient/storage-copy constant factors.
- Doubling B at fixed layer widths roughly doubles array arithmetic and batch
  storage, while parameter and parameter-gradient shapes stay fixed. These are
  structural estimates, not measured speedup or peak-memory claims.

Closure and future scope:
- M4 is closed against its revised goal: Python/NumPy array-valued autograd,
  broadcast-aware gradients, a minimal layer structure, and a reproducible
  trainable nonlinear batch model using Aurora's own loss and updates.
- Full-array reductions and 2D matmul are sufficient for this delivered scope.
  Selected-axis reductions, vector/batched matmul variants and broader framework
  abstractions remain future work when an actual consumer needs them.
- No required M4 implementation work remains. Future Aurora roadmap work starts
  with M5 attention; closure does not claim that M5 has started.
- The former February 28, 2027 target is historical; M4 closed on December 8, 2026.
