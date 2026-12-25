"""How does the design of a layer change what a network sees and how much work it does?

Start with ``calc_receptive_field``. It traces an output back to the pixels that can affect it.
A stack of 5 stride-one convolutions with kernels 3 pixels wide spans 11 input pixels along
each axis. ``calc_layers_for_receptive_field`` works backward from a desired span.

A wider view costs arithmetic. Use ``calc_separable_cost_fraction`` to see how much work remains
when a layer filters each channel separately before mixing channels. For a whole network,
``calc_resnet_bottleneck_macs`` counts multiply-adds as the image shrinks and channels widen.
``calc_gradient_product`` follows a different consequence of depth, the change in a gradient
as it travels back through successive layers.

For individual layer dimensions and byte counts, see ``DenseLayerScenario``,
``ConvLayerScenario`` and ``RecurrentStepScenario`` in ``engine/scenario_types.py``.
"""

import math


def calc_receptive_field(layers: int, kernel: int) -> int:
    """Calculate receptive-field width for stride-one convolutions.

    Neighboring outputs look at overlapping patches of input. Moving over by a pixel adds just a
    strip of new pixels, so each layer extends the span by the kernel width minus one.

    Parameters
    ----------
    layers : int
        Nonnegative convolution layer count.
    kernel : int
        Positive kernel width in pixels.

    Returns
    -------
    int
        Receptive-field width in input pixels.

    Notes
    -----
    Equation: R = 1 + L (K - 1).

    Assumptions: Every convolution has the same kernel width, unit stride, and unit
    dilation.

    Excludes: Pooling, strided layers, dilation, and boundary clipping.

    References
    ----------
    Derivation: Adjacent outputs look at windows offset by one pixel. Combining K
    such windows adds K - 1 pixels to the span at each layer.

    Examples
    --------
    >>> calc_receptive_field(3, 3) == 1 + 3 * (3 - 1)
    True
    """
    return 1 + layers * (kernel - 1)


def calc_layers_for_receptive_field(field: int, kernel: int) -> int:
    """Find the layer count needed to reach a receptive-field width.

    The output already covers its own position before any layer runs. Only the remaining span
    needs to be covered, and even a partly needed layer must run in full.

    Parameters
    ----------
    field : int
        Target width in input pixels, at least one.
    kernel : int
        Kernel width in pixels, greater than one.

    Returns
    -------
    int
        Minimum nonnegative count of stride-one convolution layers.

    Notes
    -----
    Equation: L = ceil((R - 1) / (K - 1)).

    Assumptions: Each layer increases receptive-field width by K - 1.

    Excludes: Strides, dilation, and a kernel of width one, which cannot enlarge the field.

    References
    ----------
    Derivation: Solve R = 1 + L(K - 1) for L and round upward to a whole layer.

    Examples
    --------
    >>> calc_layers_for_receptive_field(7, 3) == 3
    True
    """
    return math.ceil((field - 1) / (kernel - 1))


def calc_separable_cost_fraction(kernel: int, out_channels: int) -> float:
    """Compare depthwise-separable and dense convolution work.

    A dense filter repeats spatial work for every output channel. A depthwise filter does that
    work once per input channel. The remaining pointwise operation mixes channels at each pixel
    without looking at neighboring pixels. The depthwise pass costs the reciprocal of
    the output channel count as a fraction of dense work. The pointwise pass costs the
    reciprocal of the kernel area. If those fractions sum to more than one, separating
    the passes adds work.

    Parameters
    ----------
    kernel : int
        Positive square kernel width.
    out_channels : int
        Positive output channel count.

    Returns
    -------
    float
        Separable-to-dense MAC or weight-count ratio.

    Notes
    -----
    Equation: rho = 1 / C_out + 1 / ``K**2``.

    Assumptions: A depthwise K-by-K convolution is followed by a dense pointwise
    convolution; spatial shape is identical.

    Excludes: Biases, nonlinearities, memory movement, and achieved kernel speed.

    References
    ----------
    Derivation: Divide ``K**2`` C_in + C_in C_out by the dense cost ``K**2`` C_in C_out. This is the
    counting argument used for depthwise-separable convolutions.

    Examples
    --------
    >>> calc_separable_cost_fraction(3, 8) == 1 / 8 + 1 / 3**2
    True
    """
    return 1 / out_channels + 1 / kernel**2


def calc_gradient_product(gain: float, depth: int) -> float:
    """Multiply equal gradient gains through a plain layer stack.

    Each layer scales the gradient it receives from the next. Even a slight loss at each layer
    compounds with depth, while a skip connection can carry a gradient around those losses.

    Parameters
    ----------
    gain : float
        Dimensionless per-layer scalar derivative factor.
    depth : int
        Nonnegative number of multiplied factors.

    Returns
    -------
    float
        Dimensionless product of local derivative factors.

    Notes
    -----
    Equation: g_total = ``gain**depth``.

    Assumptions: All scalar gains are identical and the computation follows one serial path.

    Excludes: Residual paths, Jacobian spectra, and variation among layers.

    References
    ----------
    Derivation: Apply the scalar chain rule repeatedly across depth layers.

    Examples
    --------
    >>> calc_gradient_product(0.5, 3) == 0.5**3
    True
    """
    return gain**depth


def calc_resnet_bottleneck_macs(
    stages=((64, 3), (128, 4), (256, 6), (512, 3)),
    input_size: int = 224,
    num_classes: int = 1000,
    stride_on_3x3: bool = False,
) -> dict:
    """Count convolution and classifier MACs in a bottleneck ResNet.

    Each output pixel needs a dot product for every output channel. In blocks that
    downsample, moving the stride to the spatial filter makes the first channel
    reduction run on the larger image. Blocks that preserve resolution cost the same.

    Parameters
    ----------
    stages : sequence of tuple of int, optional
        Positive (bottleneck width, block count) pairs; default describes ResNet-50.
    input_size : int, optional
        Square image side in pixels; default 224. Spatial downsampling uses integer
        division.
    num_classes : int, optional
        Positive classifier output width; default 1000.
    stride_on_3x3 : bool, optional
        Put downsampling stride on the 3-by-3 convolution for v1.5; default False puts it on
        the first 1-by-1.

    Returns
    -------
    dict
        MAC counts under keys 7x7, 3x3, 1x1, fc, and total, per image.

    Notes
    -----
    Equation: MAC_conv = ``H_out**2`` C_in C_out ``K**2``; MAC_fc = C_in C_out; total sums all
    counted layers.

    Assumptions: A 7-by-7 stride-two stem, stride-two pooling, bottleneck expansion by four,
    and projection at each stage's first block.

    Excludes: Bias, batch normalization, pooling, nonlinearities, and residual-add
    operations.

    References
    ----------
    Derivation: Enumerate the stem, three convolutions per bottleneck, stage-entry projection, and
    classifier; multiply each output element by its convolution reduction length. The architecture
    follows He et al. (2016), "Deep Residual Learning for Image Recognition," Table 1 (50-layer
    column) and Section 3.3, https://arxiv.org/abs/1512.03385 (bibliography key: he2016).
    The layer-by-layer count is this package's. Its default total of 3,857,973,248
    multiply-adds is 1.5 percent above the 3.8 billion that Table 1 prints.

    Examples
    --------
    >>> work = calc_resnet_bottleneck_macs(stages=((4, 1),), input_size=32, num_classes=2)
    >>> work["total"] == sum(work[k] for k in ("7x7", "3x3", "1x1", "fc"))
    True
    """

    def conv(h, cin, cout, k, s):
        ho = h // s
        return ho, ho * ho * cout * cin * k * k

    macs = {"7x7": 0, "3x3": 0, "1x1": 0, "fc": 0}
    h, m = conv(input_size, 3, 64, 7, 2)
    macs["7x7"] += m
    # Pooling shrinks the next feature map without adding convolution work.
    h //= 2
    cin = 64
    for i, (width, blocks) in enumerate(stages):
        for b in range(blocks):
            s = 2 if (b == 0 and i > 0) else 1
            h1, m = conv(h, cin, width, 1, 1 if stride_on_3x3 else s)
            macs["1x1"] += m
            h2, m = conv(h1, width, width, 3, s if stride_on_3x3 else 1)
            macs["3x3"] += m
            _, m = conv(h2, width, 4 * width, 1, 1)
            macs["1x1"] += m
            # The shortcut must match the new stage width and spatial resolution.
            if b == 0:
                _, m = conv(h, cin, 4 * width, 1, s)
                macs["1x1"] += m
            h, cin = h2, 4 * width
    macs["fc"] = cin * num_classes
    macs["total"] = sum(macs.values())
    return macs
