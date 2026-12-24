"""How many active requests fit alongside a model's weights in accelerator memory.

Start with ``KvAdmissionModel``. Each request keeps keys and values from earlier tokens so the
accelerator can attend to them again. This is the KV cache. The weights are shared, but every
additional request needs room for its own cache.

Read ``PrecisionDividendModel`` next to see how storing smaller numbers changes that limit. It
splits memory evenly across devices and uses no runtime reserve. Both models count resident
requests. Neither predicts how quickly they finish.
"""

from __future__ import annotations

from ..results import (
    KvAdmissionResult,
    PrecisionDividendResult,
)
from ...core.types import Quantity
from ...core.units import Q_
from ...physics.memory import _storage_bytes, calc_kv_cache_size, calc_kv_resident_fit
from .base import ForwardModel


class KvAdmissionModel(ForwardModel):
    """
    How many requests of one context length fit after reserving runtime memory.

    **The question.** Once the weights are loaded, how many complete caches can the replica hold?

    **The method.** Pool the devices' high-bandwidth memory, subtract the weights and reserve
    once, and divide by the cache size for a full request. Round down because a partial cache
    cannot hold the promised context.

    **A worked case.** In the example below the weights occupy 16.06 GB. After the reserve, 59.94
    GB remains for caches. Each takes about 0.134 GB. Using the full byte counts gives 446
    requests.

    Uneven placement can fill a device while others have space. Partly filled cache pages also
    consume memory. Both effects can lower the count.
    """
    requires = ("workload",)
    produces = KvAdmissionResult

    def solve(self, model, accelerators: int, hbm_per_accelerator: Quantity,
              weight_bytes_per_param: Quantity, reserve: Quantity, context_tokens: int,
              kv_bytes_per_elem: Quantity) -> KvAdmissionResult:
        """Divide a replica's available KV memory by one request's KV footprint.

        Parameters
        ----------
        model : TransformerWorkload
            Transformer dimensions, cache geometry, and parameter count.
        accelerators : int
            Positive number of devices whose HBM is pooled into the replica.
        hbm_per_accelerator : Quantity
            Positive memory capacity per accelerator, convertible to bytes.
        weight_bytes_per_param : Quantity
            Positive bytes stored per weight element, expressed as a byte quantity.
        reserve : Quantity
            Nonnegative total replica memory reserved for other runtime state.
        context_tokens : int
            Positive resident context tokens per request.
        kv_bytes_per_elem : Quantity
            Positive bytes stored per key or value element.

        Returns
        -------
        KvAdmissionResult
            Weights and KV budget in GB, cache per token and per request, and whole requests that
            fit. A negative budget shows how much memory is missing before admitting any requests.
            Capacity is zero whenever the budget falls short of a single request.

        See Also
        --------
        TransformerWorkload.get_kv_cache_size : Model-specific resident cache footprint.

        Notes
        -----
        Equation: KV_request = model cache bytes per token times context_tokens;
        budget = ``accelerators*HBM`` - weights - reserve;
        max_requests = max(0, floor(budget / KV_request)).

        Assumptions: uniform request lengths and a perfectly pooled replica budget.
        The registered model supplies its cache layout. Expanded attention
        stores keys and values for each KV head. Latent attention stores the
        shared latent and rotary-key elements declared by the model.

        Excludes: per-device imbalance, communication, block fragmentation, and
        workspace beyond the explicitly supplied reserve.

        References
        ----------
        Derivation: subtract weights and the shared reserve from replica HBM
        in bytes. Count whole request footprints in the remaining space.

        Examples
        --------
        >>> from mlsysim import Models, Q_
        >>> result = KvAdmissionModel().solve(Models.Language.Llama3_8B, 1,
        ...     Q_("80 GB"), Q_("2 byte"), Q_("4 GB"), 1024, Q_("2 byte"))
        >>> result.max_requests > 0
        True
        """
        head_dim = model.head_width
        per_token = model.get_kv_cache_size(1, 1, kv_bytes_per_elem)
        per_request = model.get_kv_cache_size(context_tokens, 1, kv_bytes_per_elem)
        weights = model.size_in_bytes(weight_bytes_per_param)
        total_bytes = accelerators * _storage_bytes(hbm_per_accelerator)
        budget = Q_(total_bytes - _storage_bytes(weights) - _storage_bytes(reserve), "byte")
        total = accelerators * hbm_per_accelerator
        max_req = calc_kv_resident_fit(budget, per_request) if budget.magnitude > 0 else 0
        return KvAdmissionResult(
            head_dim=head_dim, weights=weights.to("GB"), hbm_total=total, kv_budget=budget.to("GB"),
            kv_per_token=per_token, kv_per_request=per_request.to("GB"),
            max_requests=max_req,
        )


class PrecisionDividendModel(ForwardModel):
    """
    The batch sizes that fit before and after reducing weight and cache precision.

    **The question.** How much more room does a smaller representation buy?

    **The method.** Smaller weights free space once per replica. Smaller keys and values save
    space for every token of every request. Compute the number of whole requests that fit at each
    precision, then divide the new count by the original.

    **A worked case.** In the example below the cache budget grows from 63.94 GB to 71.97 GB per
    device. Each cache also shrinks by half. Together these changes raise the batch from 476 to
    1072 requests, a factor of 2.25.

    The calculation assumes evenly split attention heads and no workspace. It cannot tell whether
    converting the smaller values slows decoding or changes answer quality.
    """
    requires = ("workload",)
    produces = PrecisionDividendResult

    def solve(self, model, tp_size: int, hbm_per_accelerator: Quantity, context_tokens: int,
              kv_heads: int, weight_bytes: Quantity, weight_bytes_low: Quantity,
              kv_bytes: Quantity, kv_bytes_low: Quantity) -> PrecisionDividendResult:
        """Compare KV admission limits before and after reducing storage precision.

        Parameters
        ----------
        model : TransformerWorkload
            Transformer dimensions and weight count. Each KV head stores a key and a value per
            token per layer. The key uses ``qk_head_dim`` when supplied and otherwise shares the
            value width ``head_width``.
        tp_size : int
            Positive tensor-parallel degree for even weight and KV sharding.
        hbm_per_accelerator : Quantity
            Positive device capacity, convertible to bytes.
        context_tokens : int
            Positive resident tokens per request.
        kv_heads : int
            Positive key/value-head count in the modeled attention layout.
            This explicit head-count model requires expanded key/value tensors.
            Use KvAdmissionModel for a registered compressed MLA cache.
        weight_bytes : Quantity
            Positive baseline bytes per weight element.
        weight_bytes_low : Quantity
            Positive alternative bytes per weight element.
        kv_bytes : Quantity
            Positive baseline bytes per key/value element.
        kv_bytes_low : Quantity
            Positive alternative bytes per key/value element.

        Returns
        -------
        PrecisionDividendResult
            Per-device weight and cache budgets and whole-request capacities. Divide alternative
            by baseline for each comparison. ``budget_gain`` compares cache space and ``dividend``
            compares request counts after rounding down.

        See Also
        --------
        mlsysim.physics.memory.calc_kv_cache_size : KV tensor footprint.

        Notes
        -----
        Equation: for each precision, replica_budget = tp_size * HBM - weights
        and batch = max(0, floor(replica_budget / KV_request)). With even
        sharding this gives the same count as dividing per-device quantities.
        The dividend is batch_low / batch. If the baseline fits zero requests,
        the dividend is infinite when the alternative fits and zero otherwise.
        For a zero or negative baseline budget, ``budget_gain`` is infinite if the
        alternative budget is positive and zero otherwise.

        Assumptions: even sharding and identical devices; usable HBM is devoted only
        to weights and KV. Integer truncation is a floor only for nonnegative budgets.

        Excludes: quantization accuracy, dequantization cost, workspace, allocator
        reserve, and communication. A memory dividend is not a throughput prediction.

        References
        ----------
        Derivation: divide per-device free bytes by the per-device request footprint
        for each representation, then compare the integer capacities.

        Examples
        --------
        >>> from mlsysim import Models, Q_
        >>> result = PrecisionDividendModel().solve(Models.Language.Llama3_8B, 1,
        ...     Q_("80 GB"), 1024, 8, Q_("2 byte"), Q_("1 byte"), Q_("2 byte"), Q_("1 byte"))
        >>> result.max_batch_low >= result.max_batch
        True
        """
        head_dim = model.head_width
        if model.kv_lora_rank is not None:
            raise ValueError("PrecisionDividendModel requires an expanded KV layout. Use KvAdmissionModel for MLA.")
        weights = model.size_in_bytes(weight_bytes)
        weights_low = model.size_in_bytes(weight_bytes_low)
        kv = calc_kv_cache_size(model.layers, kv_heads, head_dim, context_tokens, 1, kv_bytes, key_head_dim=model.qk_head_dim)
        kv_low = calc_kv_cache_size(model.layers, kv_heads, head_dim, context_tokens, 1, kv_bytes_low, key_head_dim=model.qk_head_dim)
        # Compare whole-replica counts before dividing into equal TP shards.
        # An individual shard can contain a fractional modeled byte.
        total_bytes = tp_size * _storage_bytes(hbm_per_accelerator)
        pool = Q_(total_bytes - _storage_bytes(weights), "byte")
        pool_low = Q_(total_bytes - _storage_bytes(weights_low), "byte")
        b = calc_kv_resident_fit(pool, kv) if pool.magnitude > 0 else 0
        b_low = calc_kv_resident_fit(pool_low, kv_low) if pool_low.magnitude > 0 else 0
        dividend = (b_low / b) if b > 0 else (float("inf") if b_low > 0 else 0.0)
        if pool.magnitude > 0:
            budget_gain = pool_low.magnitude / pool.magnitude
        else:
            budget_gain = float("inf") if pool_low.magnitude > 0 else 0.0
        return PrecisionDividendResult(
            weights_per_device=weights / tp_size, weights_per_device_low=weights_low / tp_size,
            kv_budget_per_device=(pool / tp_size).to(hbm_per_accelerator.units),
            kv_budget_per_device_low=(pool_low / tp_size).to(hbm_per_accelerator.units),
            kv_per_request=kv, kv_per_request_low=kv_low,
            kv_per_request_per_device=kv / tp_size, kv_per_request_per_device_low=kv_low / tp_size,
            max_batch=b, max_batch_low=b_low, dividend=dividend,
            budget_gain=budget_gain,
        )


