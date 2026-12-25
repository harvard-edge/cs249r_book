"""How much arithmetic and memory a dense network needs for inference and training.

Start with ``calc_dense_weights``. Each adjacent pair of widths describes a layer.
Every output takes a weighted sum of all the inputs. The same weights serve every
example in a batch, but each example needs its own sums and its own output values.

Follow those values through a network with widths ``[8, 16, 4]`` for one example.

- ``calc_dense_traffic_values`` counts 44 transfers. The hidden values travel twice,
  once when the first layer writes them and again when the next layer reads them.
- ``calc_dense_saved_activations`` counts 28 values kept for training.
- ``calc_dense_inference_activations`` needs room for at most 24 values at once.
  The first layer can release its input once it has written the hidden values.

The FLOP counts describe arithmetic. The launch count depends on which operations
share a kernel. For training storage, supply the precision and the space the optimizer
uses per parameter. The scalar functions at the end show what an activation or loss
computes on a single input.
"""

from __future__ import annotations

import math

from mlsysim.core._validation import validate_at_least


def _pairs(widths):
    widths = list(widths)
    validate_at_least(len(widths), 2, "number of layer widths")
    return list(zip(widths[:-1], widths[1:]))


def calc_dense_weights(widths) -> list[int]:
    """Count the dense weight matrix entries in each layer.

    Each output needs a separate weight for every input. Widening a hidden layer adds weights on
    both sides because its outputs feed the next layer.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.

    Returns
    -------
    list of int
        Weight counts, one per layer.

    Notes
    -----
    Equation: W_l = n_(l-1) n_l.

    Assumptions: Every input connects to every output in each layer.

    Excludes: Biases, sparsity, shared parameters, and convolutional structure.

    References
    ----------
    Derivation: A fully connected mapping from n_in inputs to n_out outputs has one
    independently stored weight for every input-output pair, giving n_in times n_out
    entries.

    Goodfellow, Bengio, and Courville (2016), Deep Learning, MIT Press, Sec. 6.3.3,
    pp. 191-192: a layer with n inputs and p outputs has a weight matrix with np
    parameters. https://www.deeplearningbook.org/contents/mlp.html
    (bibliography key: goodfellow2016deep).

    Examples
    --------
    >>> calc_dense_weights([2, 3]) == [2 * 3]
    True
    """
    return [a * b for a, b in _pairs(widths)]


def calc_dense_biases(widths) -> list[int]:
    """Count one bias for each output unit in every layer.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.

    Returns
    -------
    list of int
        Bias parameter counts, one per layer.

    Notes
    -----
    Equation: b_l = n_l.

    Assumptions: Every dense layer has a bias.

    Excludes: Bias-free layers, normalization, and weight matrices.

    References
    ----------
    Derivation: Each output unit adds one independently stored scalar bias; therefore a
    layer with n_out units contains n_out bias parameters.

    Goodfellow, Bengio, and Courville (2016), Deep Learning, MIT Press, Sec. 6.3.3,
    pp. 191-192, define the layer with a bias vector for its p outputs; the count p is
    implied there, not printed. https://www.deeplearningbook.org/contents/mlp.html
    (bibliography key: goodfellow2016deep).

    Examples
    --------
    >>> calc_dense_biases([2, 3, 1])
    [3, 1]
    """
    return [b for _, b in _pairs(widths)]


def calc_dense_params(widths) -> int:
    """Count weights and biases in a dense network.

    Each output learns an offset as well as a weight for every input. The offset shifts the sum
    even when all inputs vanish.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.

    Returns
    -------
    int
        Total trainable parameter count.

    Notes
    -----
    Equation: P = sum_l (n_(l-1) + 1) n_l.

    Assumptions: Every dense connection has a weight and every output has a bias.

    Excludes: Normalization parameters, shared weights, and sparsity.

    References
    ----------
    Derivation: Each output unit stores a weight for each input and a bias.

    Goodfellow, Bengio, and Courville (2016), Deep Learning, MIT Press, Sec. 6.3.3,
    pp. 191-192: a layer with n inputs and p outputs has a weight matrix with np
    parameters. https://www.deeplearningbook.org/contents/mlp.html
    (bibliography key: goodfellow2016deep).

    Examples
    --------
    >>> calc_dense_params([2, 3]) == (2 + 1) * 3
    True
    """
    return sum(calc_dense_weights(widths)) + sum(calc_dense_biases(widths))


def calc_dense_macs(widths) -> int:
    """Count dense multiply-accumulates for one example.

    Each weight multiplies one input and contributes the product to one running sum. Reusing the
    matrix across examples saves storage but repeats that arithmetic.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.

    Returns
    -------
    int
        Multiply-accumulate count per example.

    Notes
    -----
    Equation: MACs = sum_l n_(l-1) n_l.

    Assumptions: One matrix-vector product is evaluated per layer.

    Excludes: Bias additions, nonlinearities, and backward computation.

    References
    ----------
    Derivation: Evaluating a dense layer uses each weight once in a multiply-accumulate for
    one example; summing the matrix entry counts gives the network MAC count.

    Examples
    --------
    >>> calc_dense_macs([2, 3]) == 2 * 3
    True
    """
    return sum(calc_dense_weights(widths))


def calc_dense_forward_flops(widths, batch: int = 1):
    """Count forward matrix and elementwise work by layer.

    A multiply and an addition contribute to each term of a dot product. The bias and activation
    run once per output per example, so their cost grows with both batch size and output width.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.
    batch : int, optional
        Positive number of examples processed together; default 1.

    Returns
    -------
    tuple of list of int
        Matrix FLOPs and elementwise FLOPs, each indexed by layer.

    Notes
    -----
    Equation: F_matrix,l = 2 B n_(l-1) n_l; F_element,l = 2 B n_l.

    Assumptions: A multiply-accumulate counts as two FLOPs; bias and activation cost one
    operation each.

    Excludes: Architecture-specific activation costs, fused-kernel savings, and backward
    work.

    References
    ----------
    Derivation: Each weight contributes a multiply and an add per example. Each output
    also needs a bias addition and an activation.

    Examples
    --------
    >>> calc_dense_forward_flops([2, 3], batch=2) == ([2 * 2 * 2 * 3], [2 * 2 * 3])
    True
    """
    validate_at_least(batch, 1, "batch")
    matmul = [2 * batch * a * b for a, b in _pairs(widths)]
    elementwise = [2 * batch * b for _, b in _pairs(widths)]
    return matmul, elementwise


def calc_dense_backward_flops(widths, batch: int = 1):
    """Count dense weight-gradient and input-gradient matrix work.

    Training uses the incoming gradient twice. Combining it with the saved inputs gives the
    weight gradient. Multiplying it by the transposed weights sends a gradient to the preceding
    layer, a step the first layer can skip.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.
    batch : int, optional
        Positive number of examples processed together; default 1.

    Returns
    -------
    tuple of int
        Total weight-gradient FLOPs and total input-gradient FLOPs.

    Notes
    -----
    Equation: F_weight = sum_l 2 B n_(l-1) n_l; F_input sums the same work except the first
    layer.

    Assumptions: Training does not request a gradient with respect to the original network
    input.

    Excludes: Activation derivatives, bias gradients, loss work, and optimizer updates.

    References
    ----------
    Derivation: Each input-output pair contributes a multiply and an add per example
    to the weight gradient. The input gradient uses the same pairs but accumulates
    over outputs instead of examples. The first layer skips that product.

    Examples
    --------
    >>> calc_dense_backward_flops([2, 3], batch=2) == (2 * 2 * 2 * 3, 0)
    True
    """
    matmul, _ = calc_dense_forward_flops(widths, batch)
    return sum(matmul), sum(matmul[1:])


def calc_dense_traffic_values(widths, batch: int = 1) -> int:
    """Count activation values transferred by unfused dense layers.

    A hidden value crosses the memory interface on both a write and a read. The network input
    enters only on a read and the final output leaves only on a write.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.
    batch : int, optional
        Positive number of examples processed together; default 1.

    Returns
    -------
    int
        Activation values moved per forward pass, not bytes.

    Notes
    -----
    Equation: V = B [n_0 + 2 sum(hidden widths) + n_L].

    Assumptions: Each layer reads its input and writes its output to main memory.

    Excludes: Weight reads, cache reuse, fusion, and conversion from values to bytes.

    References
    ----------
    Derivation: Each hidden value crosses the layer boundary twice, on write and on read.

    Examples
    --------
    >>> calc_dense_traffic_values([2, 3, 1]) == 2 + 2 * 3 + 1
    True
    """
    widths = list(widths)
    return batch * (widths[0] + 2 * sum(widths[1:-1]) + widths[-1])


def calc_dense_saved_activations(widths, batch: int = 1) -> int:
    """Count input and layer-output values retained for backward work.

    To find how much a weight affected the loss, the backward pass needs the input that weight
    multiplied. Keeping each layer output supplies the next layer with that input.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.
    batch : int, optional
        Positive number of examples processed together; default 1.

    Returns
    -------
    int
        Saved activation value count.

    Notes
    -----
    Equation: V = B sum_l n_l, including input width.

    Assumptions: Every layer output and the original input remain resident.

    Excludes: Recomputation, masks, workspace, and weight or optimizer storage.

    References
    ----------
    Derivation: Each layer needs its input for the weight gradient. A hidden output
    is already the next input, so only the final output adds another buffer.

    Examples
    --------
    >>> calc_dense_saved_activations([2, 3, 1], batch=2) == 2 * (2 + 3 + 1)
    True
    """
    return batch * sum(widths)


def calc_dense_inference_activations(widths, batch: int = 1) -> int:
    """Count peak activation values using adjacent rolling buffers.

    A layer reads its input while it builds its output. Once it finishes, the next layer can
    reuse the old input space. The widest adjacent pair therefore sets the peak.

    Parameters
    ----------
    widths : sequence of int
        Positive layer widths [input, hidden..., output]; at least two entries. Counts are
        dimensionless.
    batch : int, optional
        Positive number of examples processed together; default 1.

    Returns
    -------
    int
        Peak simultaneously resident activation values.

    Notes
    -----
    Equation: V_peak = B max_l(n_(l-1) + n_l).

    Assumptions: Layers execute serially; consumed buffers can be reused.

    Excludes: Skip connections, concurrent execution, weights, and runtime workspace.

    References
    ----------
    Derivation: The output must fit before the layer can release its input. Once it
    does, that space can be reused, so the largest adjacent pair sets the peak.

    Examples
    --------
    >>> calc_dense_inference_activations([2, 3, 1]) == 2 + 3
    True
    """
    return batch * max(a + b for a, b in _pairs(widths))


def calc_training_step_ops(layers: int) -> int:
    """Count launches in the assumed dense ReLU training schedule.

    A launch starts a kernel on the device. The count groups launches by task,
    including the matrix products and ReLU derivatives that alternate during backpropagation.

    Parameters
    ----------
    layers : int
        Positive number of dense layers.

    Returns
    -------
    int
        Operation-launch count per training step, not FLOPs.

    Notes
    -----
    Equation: N = L + 1 + (2L - 1) + (L - 1) + 1 = 4L.

    Assumptions: Forward kernels include bias and apply ReLU in hidden layers.
    The output is linear. Loss and optimizer each use one launch. Backward computes
    all weight gradients and all but the first input gradient.

    Excludes: Compiler fusion across layers, communication, and optimizer implementations
    with multiple launches.

    References
    ----------
    Derivation: Each layer launches a forward product and a weight gradient.
    Each hidden layer also needs a gradient from the next layer and a ReLU derivative.
    The loss and update supply the remaining launches.

    Examples
    --------
    >>> calc_training_step_ops(3) == 4 * 3
    True
    """
    validate_at_least(layers, 1, "layers")
    return layers + 1 + (2 * layers - 1) + (layers - 1) + 1


def calc_training_state(parameters: int, bytes_per_value, optimizer_bytes_per_parameter):
    """Separate weight, gradient, and optimizer storage.

    Each parameter has a gradient of the same size here. The optimizer may also keep a running
    history of updates, so its storage depends on the chosen update rule.

    Parameters
    ----------
    parameters : int
        Nonnegative trainable parameter count.
    bytes_per_value : float or Quantity
        Bytes per weight and gradient; use matching storage units across both storage
        inputs.
    optimizer_bytes_per_parameter : float or Quantity
        Additional optimizer bytes per parameter, supplied explicitly.

    Returns
    -------
    tuple
        Weights, gradients, and optimizer storage; unit-bearing inputs retain their units.

    Notes
    -----
    Equation: M_weights = M_gradients = P b; M_optimizer = P o.

    Assumptions: One common weight/gradient precision; optimizer storage is supplied
    separately.

    Excludes: Activation memory, runtime buffers, and any master weights not included in the
    optimizer input.

    References
    ----------
    Derivation: Each parameter has a weight and gradient at the same precision.
    The optimizer keeps its own state across steps.

    This function combines byte counting with the optimizer state a published optimizer
    stores; the combination is this package's. Kingma and Ba (2014), "Adam: A Method for
    Stochastic Optimization." https://arxiv.org/abs/1412.6980, Algorithm 1, keeps a
    first-moment and a second-moment value per parameter, so Adam at the weight precision
    has optimizer bytes equal to twice the weight bytes
    (bibliography key: kingma2014adam).

    Examples
    --------
    >>> calc_training_state(3, 2, 8) == (3 * 2, 3 * 2, 3 * 8)
    True
    """
    weights = parameters * bytes_per_value
    return weights, parameters * bytes_per_value, parameters * optimizer_bytes_per_parameter


def calc_sigmoid(x: float) -> float:
    """Evaluate the logistic sigmoid.

    For a negative input, multiplying the numerator and denominator by the exponential of the
    input keeps the exponent nonpositive. Neither branch needs to form a huge exponential.

    Parameters
    ----------
    x : float
        Dimensionless finite activation.

    Returns
    -------
    float
        Dimensionless activation between zero and one, including rounded endpoints.

    Notes
    -----
    Equation: s(x) = 1 / (1 + exp(-x)).

    Assumptions: Scalar arithmetic using the standard exponential implementation.

    Excludes: Vectorized evaluation and protection against underflow.

    References
    ----------
    Derivation: Set the odds s/(1-s) equal to exp(x) and solve for s.

    Examples
    --------
    >>> calc_sigmoid(0.0)
    0.5
    """
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def calc_sigmoid_slope(x: float) -> float:
    """Evaluate the derivative of the logistic sigmoid.

    Near either end of the sigmoid, one factor in the slope approaches zero. A gradient passing
    through several such units can shrink at every layer.

    Parameters
    ----------
    x : float
        Dimensionless finite activation; inherits sigmoid exponential limits.

    Returns
    -------
    float
        Dimensionless local derivative.

    Notes
    -----
    Equation: s_prime(x) = s(x) [1 - s(x)].

    Assumptions: The derivative is evaluated at a single scalar activation.

    Excludes: Products across layers and compensation for rounding near saturation.

    References
    ----------
    Derivation: Differentiate s(x) = 1 / (1 + exp(-x)) by the chain rule.

    Examples
    --------
    >>> calc_sigmoid_slope(0.0) == 0.5 * (1 - 0.5)
    True
    """
    s = calc_sigmoid(x)
    return s * (1.0 - s)


def calc_cross_entropy(p_correct: float) -> float:
    """Evaluate scalar one-hot cross-entropy in natural-log units.

    Only the correct class has a nonzero target weight. The negative logarithm makes a confident
    mistake expensive because the loss grows without bound as the assigned probability
    approaches zero.

    Parameters
    ----------
    p_correct : float
        Probability assigned to the correct class, in (0, 1].

    Returns
    -------
    float
        Loss in nats.

    Notes
    -----
    Equation: H = -ln(p_correct).

    Assumptions: One-hot target with the correct-class probability already normalized.

    Excludes: Label smoothing, class weights, batch reduction, and softmax normalization.

    References
    ----------
    Derivation: In -sum_i y_i ln(p_i), a one-hot target leaves only the correct-class term.

    Examples
    --------
    >>> calc_cross_entropy(1.0) == 0.0
    True
    """
    if not 0 < p_correct <= 1:
        raise ValueError(f"p_correct must lie in (0, 1], got {p_correct}")
    return -math.log(p_correct)


def calc_relu(x: float) -> float:
    """Apply the scalar rectified linear activation.

    Parameters
    ----------
    x : float
        Dimensionless scalar activation.

    Returns
    -------
    float
        Zero for a negative input; otherwise the unchanged input.

    Notes
    -----
    Equation: ReLU(x) = max(0, x).

    Assumptions: Scalar input.

    Excludes: Leaky variants, derivatives, and tensor execution costs.

    References
    ----------
    Derivation: Rectification preserves a nonnegative scalar and replaces a negative scalar
    with zero; the maximum with zero implements this piecewise definition.

    Examples
    --------
    >>> calc_relu(-2.0)
    0.0
    """
    return max(0.0, x)
