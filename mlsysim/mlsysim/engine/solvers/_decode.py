"""How long a batch waits for a decode step on one device.

Start with decode_step. It times arithmetic and memory reads separately. Each request brings
its own cached keys and values, but the batch shares a read of the weights. Checking several
speculative tokens together also shares that read.

DecodeStep keeps the times separate so callers can see which limits the step. With perfect
overlap the slower one sets the time, then each layer adds its own overhead. The estimate
omits scheduling and communication between devices.
"""

from dataclasses import dataclass

from ...core._validation import validate_positive
from ...core.units import Q_
from ...core.types import Quantity
from ...hardware.types import HardwareNode
from ...models.types import TransformerWorkload
from ..calibration import FRAMEWORK_LAYER_TAX_MS


def validate_decoder(model: TransformerWorkload) -> None:
    """Decode needs a transformer whose work is measured per token."""
    if not isinstance(model, TransformerWorkload):
        raise TypeError("model must be a TransformerWorkload for autoregressive serving")
    if model.inference_flops_tokens != 1:
        raise ValueError(f"{model.name}: autoregressive serving requires per-token inference_flops")


@dataclass(frozen=True)
class DecodeStep:
    """Arithmetic, memory, and overhead times for a batch of decode queries.

    The bottleneck compares only work that can overlap. A tie goes to compute. Layer overhead adds
    to latency regardless of which resource finishes first.
    """

    compute: Quantity
    memory: Quantity
    overhead: Quantity

    @property
    def latency(self) -> Quantity:
        return max(self.compute, self.memory) + self.overhead

    @property
    def bottleneck(self) -> str:
        return "Compute" if self.compute >= self.memory else "Memory"


def decode_step(
    model: TransformerWorkload,
    hardware: HardwareNode,
    *,
    batch_size: int,
    context_tokens: float,
    precision: str,
    bytes_per_element: Quantity,
    kv_bytes: Quantity,
    efficiency: float,
    query_tokens: int = 1,
    layer_overhead_ms: float = FRAMEWORK_LAYER_TAX_MS,
) -> DecodeStep:
    """One step, optionally verifying several speculative query tokens at once.

    KV bytes cover all requests; weights are charged once. MoE weight traffic
    conservatively reads all resident weights, while compute uses active work.
    Workspace, activation traffic, and inter-device collectives are excluded.

    Notes
    -----
    Equation: T = max(F / (eta * peak), (W + KV) / BW) + layers * layer_overhead_ms.
    Express both roofline terms in milliseconds before adding the overhead.
    F adds linear work and both attention products over the supplied context.
    The layer tax defaults to zero, a lower bound even for graph-captured execution.

    References
    ----------
    Williams et al. (2009), Roofline (bibliography key: williams2009),
    https://doi.org/10.1145/1498765.1498785.
    Pope et al. (2023), Efficiently Scaling Transformer Inference
    (bibliography key: pope2023efficiently), https://arxiv.org/abs/2211.05102.
    See ServingModel.solve for the public contract and executable example.
    """
    peak = hardware.peak_for_precision(precision)
    validate_positive(peak, "decode peak FLOP/s")
    validate_positive(hardware.memory.bandwidth, "decode memory bandwidth")
    linear = model.lower(bytes_per_element).total_ops * batch_size * query_tokens
    # Each query scores the cached keys and then mixes the corresponding values.
    attention = model.attention_matmul_flops(query_tokens, context_tokens, batch_size)
    compute = ((linear + attention) / (peak * efficiency)).to("ms")
    memory = ((model.size_in_bytes(bytes_per_element) + kv_bytes) / hardware.memory.bandwidth).to("ms")
    return DecodeStep(compute, memory, Q_(model.layers * layer_overhead_ms, "ms"))
