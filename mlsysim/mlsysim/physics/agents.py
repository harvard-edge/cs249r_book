"""How much work an agent does to finish a task and how often the result passes a check.

Start with ``calc_append_only_context``. Over 4 calls, a prompt that starts at 100 tokens
and grows by 20 tokens between calls reaches 160 tokens. Sending the whole prompt each
time puts 520 tokens on the wire. With full prefix reuse, the server needs to compute
keys and values for only 160 prompt tokens in all. The client can still send every token.

Follow the task from there.

- Each unchecked step can spoil the result. Start with ``calc_unchecked_success``.
- With a retry limit, ``calc_independent_success`` gives the chance of at least one success.
  For independent retries until acceptance, ``calc_cost_per_accepted`` gives the mean bill.
- A checker can accept a defective answer. Use ``calc_pass_posterior`` to see how often
  that happens among the answers the user receives.

The remaining functions cover token sampling, search, exposure to untrusted text,
spending limits, recovery, and the selection of runs for training.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from mlsysim.core._validation import (
    validate_at_least,
    validate_count,
    validate_nonnegative,
    validate_positive,
    validate_range,
)
from mlsysim.core._rounding import at_most, exceeds, floor_count


def calc_kv_cache_bytes_per_token(
    model=None,
    *,
    n_layers: int | None = None,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    bytes_per_elem=2,
):
    """Calculate the key/value cache footprint per token.

    Each attention layer saves a key to match against future queries and a value to read on a
    match. Heads that share this pair need only one copy. With no dimension overrides, a model
    can supply its own storage rule for compressed state.

    Parameters
    ----------
    model : TransformerWorkload or AgentArchitecture, optional
        Architecture supplying the resident cache geometry. Agent architectures
        are unwrapped through reference_model. Explicit geometry overrides request
        an expanded cache with separate key and value tensors.
    n_layers : int, optional
        Positive layer count; required when model is absent.
    n_kv_heads : int, optional
        Positive key/value head count. If the model omits it, use all attention heads.
        Supply this count when there is no model.
    head_dim : int, optional
        Elements per head. An explicit width overrides the model's width. If the model
        omits it, use ``hidden_dim // heads`` when available and 128 otherwise.
        Supply the width when there is no model.
    bytes_per_elem : Quantity or int, optional
        Bytes per stored cache element; default 2 represents FP16/BF16 storage.

    Returns
    -------
    Quantity
        Bytes stored for one sequence token across all layers.

    Notes
    -----
    Equation: m_token = 2 L H_kv d_head b for expanded K/V, or
    L (kv_lora_rank + qk_rope_head_dim) b for latent attention.

    Assumptions: Every layer uses the same cache layout and element precision.

    Excludes: Allocator metadata, padding and fragmentation.

    References
    ----------
    Derivation: Count L H_kv d_head elements separately in keys and values, then
    multiply by element width. For latent attention count the shared latent
    vector and rotary key per layer.

    DeepSeek-AI (2024), "DeepSeek-V2: A Strong, Economical, and Efficient
    Mixture-of-Experts Language Model." https://arxiv.org/abs/2405.04434, Sec. 2.1.4,
    Table 1, "KV Cache per Token (# Element)" (bibliography key: deepseek2024v2). The
    table counts cached elements per token for multi-head, grouped-query, multi-query,
    and latent attention; this function multiplies those counts by bytes per element.
    Ainslie et al. (2023), "GQA." https://arxiv.org/abs/2305.13245, is the source of
    the reduced key-value head count (bibliography key: ainslie2023gqa).

    Examples
    --------
    >>> from mlsysim.core.units import ureg
    >>> result = calc_kv_cache_bytes_per_token(n_layers=2, n_kv_heads=3, head_dim=4)
    >>> result == 2 * 2 * 3 * 4 * 2 * ureg.byte
    True
    """
    if model is not None:
        if hasattr(model, "reference_model"):
            model = model.reference_model
        if n_layers is None and n_kv_heads is None and head_dim is None and hasattr(model, "get_kv_cache_size"):
            return model.get_kv_cache_size(1, 1, bytes_per_elem)
        layers = model.layers if n_layers is None else n_layers
        kv_heads = n_kv_heads if n_kv_heads is not None else getattr(model, "kv_heads", None)
        if kv_heads is None:
            kv_heads = model.heads
        if head_dim is not None:
            d_head = head_dim
        elif getattr(model, "head_dim", None) is not None:
            d_head = model.head_dim
        elif hasattr(model, "hidden_dim") and hasattr(model, "heads") and model.heads > 0:
            d_head = model.hidden_dim // model.heads
        else:
            d_head = 128
    else:
        layers = n_layers
        kv_heads = n_kv_heads
        d_head = head_dim

    if layers is None or kv_heads is None or d_head is None:
        raise ValueError("Must provide model or all of (n_layers, n_kv_heads, head_dim).")

    validate_at_least(layers, 1, "n_layers")
    validate_at_least(kv_heads, 1, "n_kv_heads")
    validate_at_least(d_head, 1, "head_dim")

    from .memory import calc_kv_cache_size

    return calc_kv_cache_size(layers, kv_heads, d_head, 1, 1, bytes_per_elem)


# Trajectory reliability and cost per accepted task


def calc_unchecked_success(step_success: float, horizon: float) -> float:
    """Calculate unchecked task success from per-step success.

    A task survives only if every step succeeds. Each new step keeps the same fraction of the
    tasks that survived the last one.

    Parameters
    ----------
    step_success : float
        Independent per-step success probability in [0, 1].
    horizon : float
        Nonnegative number of steps; whole counts describe discrete tasks.

    Returns
    -------
    float
        Dimensionless probability that every step succeeds.

    Notes
    -----
    Equation: P_task = p_step ** H.

    Assumptions: The same success probability applies independently to each unchecked
    step.

    Excludes: Correlated errors, checks, recovery, and changing difficulty. Ord (2025)
    fits this constant-hazard form to agent data and reports that it under-predicts human
    success on long tasks, so treat it as a fitted model and not as a law.

    References
    ----------
    Derivation: The intersection probability of independent step successes is their
    product.

    This function combines the product rule for independent events with the assumption
    that agent steps share one success rate; the combination is this package's.
    Ord (2025), "Is there a half-life for the success rates of AI agents?"
    https://arxiv.org/abs/2505.05115, section "Explaining these results via a constant
    hazard rate", states the same product for equal subtasks with a constant and
    independent chance of failure.

    Examples
    --------
    >>> calc_unchecked_success(0.5, 3) == 0.5 ** 3
    True
    """
    validate_range(step_success, 0, 1, "step_success")
    return step_success**horizon


def calc_step_error_for_target(target_success: float, horizon: float) -> float:
    """Find the per-step error rate allowed by a task success target.

    The task target sets a lower bound on the product of the step success rates. Taking the root
    spreads that requirement evenly across the steps.

    Parameters
    ----------
    target_success : float
        Target task success probability in [0, 1].
    horizon : float
        Positive number of unchecked steps.

    Returns
    -------
    float
        Dimensionless maximum per-step error under the independent-step model.

    Notes
    -----
    Equation: epsilon = 1 - target_success ** (1 / horizon).

    Assumptions: Each step has an identical, independent error probability.

    Excludes: Error dependence, checking, and recovery.

    References
    ----------
    Derivation: invert target = (1 - epsilon) ** H. Evaluating the difference
    with expm1 preserves small per-step error budgets over long horizons.
    This helper inverts the independent-steps product of ``calc_unchecked_success``; the
    inversion is this package's and no published source states it.

    Examples
    --------
    >>> error = calc_step_error_for_target(0.5 ** 3, 3)
    >>> error == 0.5
    True
    """
    if target_success in (0, 1):
        return 1.0 - target_success
    # expm1 preserves small error rates when the step success rounds to unity.
    return -math.expm1(math.log(target_success) / horizon)


def calc_first_horizon_below(step_success: float, threshold: float) -> int:
    """Find the first whole horizon below a success threshold.

    Taking logs turns repeated multiplication into a count of steps. A task that lands on the
    threshold still meets it, so the count must advance past a tie.

    Parameters
    ----------
    step_success : float
        Per-step success probability in the open interval (0, 1).
    threshold : float
        Task success threshold in the open interval (0, 1).

    Returns
    -------
    int
        First positive whole-step horizon with task success below threshold.

    Notes
    -----
    Equation: n = floor(log(threshold) / log(step_success)) + 1.

    Assumptions: Steps succeed independently at the same rate. The comparison treats
    differences within rounding tolerance as ties.

    Excludes: Step-to-step error correlations and adaptive recovery.

    References
    ----------
    Derivation: Solve ``p**n < threshold`` for n; log(p) is negative, so n must exceed the
    log ratio.
    This helper inverts the independent-steps product of ``calc_unchecked_success``; the
    inversion is this package's and no published source states it.

    Examples
    --------
    >>> n = calc_first_horizon_below(0.5, 0.3)
    >>> 0.5 ** n < 0.3 <= 0.5 ** (n - 1)
    True
    """
    if not (0.0 < step_success < 1.0):
        raise ValueError(f"step_success must be in (0, 1), got {step_success}")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    n = max(1, math.floor(math.log(threshold) / math.log(step_success)) + 1)
    # Treat a rounded power as a tie when it falls just below the threshold.
    while n > 1 and exceeds(threshold, step_success ** (n - 1)):
        n -= 1
    while at_most(threshold, step_success**n):
        n += 1
    return n


def calc_cost_per_accepted(attempt_cost, acceptance_probability: float):
    """Calculate expected cost per accepted task.

    Rejected attempts still use the device. Divide the bill for all attempts by the number that
    pass to see what each accepted result costs.

    Parameters
    ----------
    attempt_cost : Quantity or float
        Expected cost of one attempt; retain the chosen unit, such as seconds or
        dollars.
    acceptance_probability : float
        Independent per-attempt acceptance probability in (0, 1].

    Returns
    -------
    Quantity or float
        Expected cost per accepted task, in the attempt-cost unit.

    Notes
    -----
    Equation: C_accepted = C_attempt / p_accept.

    Assumptions: Attempts repeat until acceptance with constant expected cost and success
    probability. The cost of an attempt does not depend on whether it is accepted or on
    when the attempts stop.

    Excludes: Retry limits, dependencies between attempts, and changes in cost after
    failure.

    References
    ----------
    Derivation: A geometric number of attempts has mean 1 / p_accept.

    This function combines the mean of the geometric distribution with a constant expected
    cost per attempt; the combination is this package's.
    OpenStax, Introductory Statistics 2e, Sec. 4.4, "Geometric Distribution" (mean 1/p).
    https://openstax.org/books/introductory-statistics-2e/pages/4-4-geometric-distribution

    Examples
    --------
    >>> from mlsysim.core.units import ureg
    >>> calc_cost_per_accepted(2 * ureg.second, 0.5) == 4 * ureg.second
    True
    """
    if not 0 < acceptance_probability <= 1:
        raise ValueError("acceptance_probability must be in (0, 1]; at 0 nothing is ever accepted.")
    return attempt_cost / acceptance_probability


def calc_break_even_acceptance(acceptance_probability: float, cut: float, share: float) -> float:
    """Find the acceptance rate equivalent to a component price cut.

    A cheaper component saves only its share of the bill times the price cut. Better acceptance
    saves the cost of whole retries, including the parts whose prices stayed the same.

    Parameters
    ----------
    acceptance_probability : float
        Current acceptance probability in (0, 1]. At zero, retries never succeed.
    cut : float
        Fractional reduction of the selected cost component in [0, 1].
    share : float
        Selected component share of total attempt cost in [0, 1]; cut * share must be
        below 1.

    Returns
    -------
    float
        Required acceptance probability; a value above 1 means the target is
        unattainable.

    Notes
    -----
    Equation: p_new = p_accept / (1 - cut * share).

    Assumptions: The price cut changes cost but not acceptance; raising acceptance
    leaves attempt cost unchanged.

    Excludes: Interactions between quality and price, and clipping an unattainable
    target to 1.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: Equate C / p_new with C (1 - cut share) / p_accept and cancel C.

    Examples
    --------
    >>> calc_break_even_acceptance(0.5, cut=0.5, share=0.5) == 0.5 / 0.75
    True
    """
    validate_range(acceptance_probability, 0, 1, "acceptance_probability")
    validate_positive(acceptance_probability, "acceptance_probability")
    return acceptance_probability / (1 - cut * share)


def _log_independent_miss(acceptance_probability: float, attempts: int) -> float:
    """Return the log probability of zero successes in independent attempts."""
    # With zero attempts the miss probability is one, even for a certain success
    # on each attempt. Handle that case before computing log(1 - p).
    if attempts == 0 or acceptance_probability == 0:
        return -0.0
    if acceptance_probability == 1:
        return -math.inf
    return attempts * math.log1p(-acceptance_probability)


def calc_independent_miss(acceptance_probability: float, attempts: int) -> float:
    """Calculate the probability that every independent attempt misses.

    Every attempt must fail for the pool to miss. Multiplying the failure probabilities counts
    just that outcome.

    Parameters
    ----------
    acceptance_probability : float
        Acceptance probability of each attempt in [0, 1].
    attempts : int
        Nonnegative count of independent attempts.

    Returns
    -------
    float
        Probability of observing zero acceptances.

    Notes
    -----
    Equation: P_none = (1 - acceptance_probability) ** attempts.

    Assumptions: Identical, independent attempts.

    Excludes: Correlated outcomes and changes in acceptance probability.

    References
    ----------
    Derivation: Multiply the per-attempt miss probabilities. Evaluate the
    logarithm of this product directly to retain small, representable tails.

    Examples
    --------
    >>> calc_independent_miss(0.5, 2)
    0.25
    """
    return math.exp(_log_independent_miss(acceptance_probability, attempts))


def calc_independent_success(acceptance_probability: float, attempts: int) -> float:
    """Calculate the chance that at least one independent attempt passes.

    Adding the success probabilities would count a pool with several passes several times.
    Subtracting the chance of no passes counts each successful pool once.

    Parameters
    ----------
    acceptance_probability : float
        Acceptance probability of each attempt in [0, 1].
    attempts : int
        Nonnegative count of independent attempts.

    Returns
    -------
    float
        Probability of at least one accepted attempt.

    Notes
    -----
    Equation: P_any = 1 - (1 - p_accept) ** k.

    Assumptions: Identical independent attempts.

    Excludes: Shared failure causes, search adaptation, and dependence among attempts.
    The formula is exact for a known per-attempt probability. It is not the pass@k
    estimator: Chen et al. (2021), Sec. 2.1, warn that inserting an empirical pass rate
    into this formula gives a biased estimate of pass@k.

    References
    ----------
    Derivation: Subtract the probability that every attempt fails from one.

    This function combines the complement rule for independent trials with the pass@k
    reading used for code generation; the combination is this package's.
    Chen et al. (2021), "Evaluating Large Language Models Trained on Code."
    https://arxiv.org/abs/2107.03374, Sec. 2.1, Eq. (1) and the sentence after it
    (bibliography key: chen2021evaluating).

    Examples
    --------
    >>> calc_independent_success(0.5, 2) == 1 - 0.5 ** 2
    True
    """
    return -math.expm1(_log_independent_miss(acceptance_probability, attempts))


def calc_append_only_context(initial_tokens, tokens_per_turn, turns: int):
    """Count final and cumulative input tokens in an append-only trajectory.

    The first prompt travels on every call. The first addition travels on every call after the
    first, and each later addition appears in fewer calls. That shrinking count gives the triangular
    term in the total.

    Parameters
    ----------
    initial_tokens : Quantity or int
        Nonnegative tokens in the first request.
    tokens_per_turn : Quantity or int
        Nonnegative tokens appended between successive requests, using the same units as
        initial_tokens.
    turns : int
        Positive number of requests in the trajectory.

    Returns
    -------
    tuple
        Last-request token count and cumulative input-token count, retaining input
        units.

    Notes
    -----
    Equation: last = s0 + delta (H - 1); total = H s0 + delta H (H - 1) / 2.

    Assumptions: Every request resends the full earlier context; append size is
    constant.

    Excludes: Prefix caching, compaction, request-window limits, and output-token
    billing.

    References
    ----------
    Derivation: Sum the arithmetic progression s0, s0 + delta, ..., s0 + (H - 1) delta.

    This function combines the arithmetic series sum with the choice that every request
    resends the whole context with a constant append; the combination is this package's
    model of an agent loop, not a published result.
    OpenStax, College Algebra 2e, Sec. 9.4, "Formula for the Sum of the First n Terms of
    an Arithmetic Series."
    https://openstax.org/books/college-algebra-2e/pages/9-4-series-and-their-notations

    Examples
    --------
    >>> last, total = calc_append_only_context(10, 2, 3)
    >>> (last, total) == (10 + 2 * 2, sum([10, 12, 14]))
    True
    """
    last_call = initial_tokens + tokens_per_turn * (turns - 1)
    cumulative = turns * initial_tokens + tokens_per_turn * (turns * (turns - 1) // 2)
    return last_call, cumulative


# Model calls and agent trajectories

import math as _math


def _scaled_logit_gap(value, peak, temperature):
    gap = value - peak
    if math.isfinite(gap):
        return gap / temperature
    # Opposite-sign logits can overflow on subtraction even when divided
    # by a sufficiently large temperature their difference is small.
    return value / temperature - peak / temperature


def calc_tempered_softmax(logits, temperature: float = 1.0) -> list:
    """Normalize temperature-scaled logits into sampling probabilities.

    A logit is a score for a possible next token. Dividing by a low temperature widens score
    gaps, so the leading token gets a larger share. Subtracting the largest score keeps the
    exponentials finite without changing their ratios.

    Parameters
    ----------
    logits : iterable of float
        Nonempty sequence of finite dimensionless scores.
    temperature : float, optional
        Positive dimensionless softmax temperature; default 1 leaves the scores
        unchanged.

    Returns
    -------
    list of float
        Probabilities in input order, normalized to sum to one.

    Notes
    -----
    Equation: p_i = exp(z_i / T) / sum_j exp(z_j / T).

    Assumptions: Finite real logits and a positive softmax temperature; shifted by the maximum
    scaled score to prevent overflow.

    Excludes: Top-p truncation and predictions of output quality.

    References
    ----------
    Derivation: Subtract the highest score before exponentiating the scaled differences.
    The common factor cancels, and the largest weight is one even if others round to zero.

    Examples
    --------
    >>> calc_tempered_softmax([0.0, 0.0]) == [0.5, 0.5]
    True
    """
    if temperature <= 0 or not _math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    vals = [float(z) for z in logits]
    if not vals:
        raise ValueError("logits must be nonempty")
    if not all(_math.isfinite(z) for z in vals):
        raise ValueError("logits must contain finite numbers")
    peak = max(vals)
    exps = [_math.exp(_scaled_logit_gap(z, peak, temperature)) for z in vals]
    total = _math.fsum(exps)
    return [e / total for e in exps]


def calc_nucleus(probabilities, top_p: float):
    """Select and renormalize the top-p probability nucleus.

    A confident model can reach the target mass with very few tokens. When many tokens look
    equally likely, the sampler needs a longer list. Dividing by the mass kept makes the
    remaining probabilities sum to one.

    Parameters
    ----------
    probabilities : iterable of float
        Nonnegative normalized token probabilities with positive total mass.
    top_p : float
        Target retained mass in (0, 1].

    Returns
    -------
    tuple
        Retained count, original retained mass, and normalized probabilities sorted from
        largest to smallest.

    Notes
    -----
    Equation: Keep the smallest prefix k with sum_{i=1}^k p_sorted_i >= top_p; return
    p_i / retained_mass. Below full mass, the comparison allows for rounding in the
    inputs. At full mass the sampler keeps every positive probability.

    Assumptions: The input is a probability distribution and highest-probability tokens
    are retained first.

    Excludes: Token identities, tie-breaking identities, temperature scaling, and
    quality guarantees.

    References
    ----------
    Derivation: A descending cumulative sum finds the shortest prefix reaching the
    threshold; division renormalizes it.

    Examples
    --------
    >>> kept, mass, probs = calc_nucleus([0.5, 0.25, 0.25], 0.5)
    >>> (kept, mass, probs) == (1, 0.5, [1.0])
    True
    """
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    vals = [float(p) for p in probabilities]
    if not vals:
        raise ValueError("probabilities must be nonempty")
    if any(p < 0.0 or not _math.isfinite(p) for p in vals):
        raise ValueError("probabilities must be finite and >= 0")
    ordered = sorted((p for p in vals if p > 0), reverse=True)
    if not ordered or ordered[0] > 1.0 or not math.isclose(math.fsum(ordered), 1.0, rel_tol=1e-12):
        raise ValueError("probabilities must sum to one")
    kept = len(ordered)
    if top_p < 1.0:
        # Every binary float has a power-of-two denominator. Carry the exact
        # remaining mass across the prefix so that small tokens cannot vanish
        # near a threshold of one. Each retained token is visited once.
        remaining, denominator = float(top_p).as_integer_ratio()
        for kept, probability in enumerate(ordered, 1):
            numerator, token_denominator = probability.as_integer_ratio()
            if token_denominator > denominator:
                remaining *= token_denominator // denominator
                denominator = token_denominator
            else:
                numerator *= denominator // token_denominator
            remaining -= numerator
            # Three tokens of probability 1/6 hold half the mass, but their floats
            # add up to a hair less. Forgive the rounding of the inputs.
            if remaining <= 4 * sys.float_info.epsilon * top_p * denominator:
                break
    mass = math.fsum(ordered[:kept])
    return kept, mass, [p / mass for p in ordered[:kept]]


def calc_pass_posterior(defect_rate: float, false_accept_rate: float, valid_accept_rate: float) -> float:
    """Calculate the defective share of passing candidates.

    Both good and defective answers can pass. The denominator counts both routes into the
    accepted pool, so even a small false acceptance rate can matter when most candidates are
    defective.

    Parameters
    ----------
    defect_rate : float
        Prior defective fraction in [0, 1].
    false_accept_rate : float
        Probability of passing conditional on defect, in [0, 1].
    valid_accept_rate : float
        Probability of passing conditional on validity, in [0, 1]; total pass
        probability must be positive.

    Returns
    -------
    float
        Defective share among passing candidates.

    Notes
    -----
    Equation: P(defect | pass) = q f / (q f + (1 - q) v).

    Assumptions: Binary validity and constant conditional checker rates.

    Excludes: Distribution shift, uncertainty in checker estimates, and zero-pass
    populations.

    References
    ----------
    Derivation: Bayes rule divides the joint defect-and-pass probability by total pass
    probability.

    Examples
    --------
    >>> calc_pass_posterior(0.5, 0.25, 0.75) == 0.25
    True
    """
    defective_pass = false_accept_rate * defect_rate
    return defective_pass / (defective_pass + valid_accept_rate * (1 - defect_rate))


def calc_reused_prefix_prompt_tokens(turns: int, first_prompt: int, appended: int) -> int:
    """Count prompt tokens that need prefill with full prefix reuse.

    The server computes the opening prompt once. Later calls add keys and values only for the
    new suffix, even if the client sends the whole conversation again.

    Parameters
    ----------
    turns : int
        Positive number of requests.
    first_prompt : int
        Nonnegative input-token count of the cold first request.
    appended : int
        Nonnegative fresh tokens appended on each later request.

    Returns
    -------
    int
        Total prompt tokens that need prefill across requests.

    Notes
    -----
    Equation: S_fresh = S0 + (H - 1) D.

    Assumptions: All earlier prefix KV state remains compatible and available at every
    subsequent call.

    Excludes: Cache eviction, prefix edits, lookup overhead, and generated output
    tokens.

    References
    ----------
    Derivation: Charge the initial prompt once and only the appended suffix on each
    remaining request.

    Examples
    --------
    >>> calc_reused_prefix_prompt_tokens(3, 10, 2) == 10 + 2 * 2
    True
    """
    return first_prompt + (turns - 1) * appended


# Test-time deliberation: pools, checks, and search


def calc_pass_at_k_unbiased(samples: int, passing: int, k: int) -> float:
    """Estimate the probability that a size-k sample contains a pass.

    Draw a subset from the recorded runs without replacement. Only subsets drawn entirely from
    failures miss, so counting those subsets avoids guessing a success rate for the next run.

    Parameters
    ----------
    samples : int
        Positive count n of graded samples.
    passing : int
        Passing sample count c in [0, n].
    k : int
        Subset size in [1, n].

    Returns
    -------
    float
        Unbiased estimate of the probability at least one of k draws passes.

    Notes
    -----
    Equation: pass_at_k = 1 - C(n - c, k) / C(n, k), or 1 if n - c < k.

    Assumptions: Exchangeable independent draws from an unchanging task distribution.

    Excludes: Dependence among samples, uncertainty intervals, and changing graders.

    References
    ----------
    Derivation: Count all-failing subsets among all size-k subsets and subtract their
    fraction from one; this is the combinatorial estimator described by Chen et al.
    (2021).

    Chen et al. (2021), "Evaluating Large Language Models Trained on Code."
    https://arxiv.org/abs/2107.03374 (bibliography key: chen2021evaluating).

    Examples
    --------
    >>> calc_pass_at_k_unbiased(4, 2, 1) == 0.5
    True
    """
    if not 0 <= passing <= samples or not 1 <= k <= samples:
        raise ValueError(
            f"need 0 <= passing <= samples and 1 <= k <= samples; got samples={samples}, passing={passing}, k={k}"
        )
    if samples - passing < k:
        return 1.0
    total, all_fail = _math.comb(samples, k), _math.comb(samples - passing, k)
    return (total - all_fail) / total  # exact integers until the last step


def calc_expected_max_std_normal(n: int, lo: float = -10.0, hi: float = 10.0, steps: int = 40_000) -> float:
    """Integrate the expected maximum of independent standard normals.

    For a particular score to win at x, it must fall near x while every other score falls below
    it. The power of the cumulative probability accounts for those other scores. Any candidate
    can be the winner.

    Parameters
    ----------
    n : int
        Positive number of independent standard-normal draws.
    lo : float, optional
        Lower integration limit in standard deviations; default -10.
    hi : float, optional
        Upper integration limit greater than lo; default 10.
    steps : int, optional
        Positive trapezoid count; default 40000.

    Returns
    -------
    float
        Approximate expected maximum, in units of the normal standard deviation.

    Notes
    -----
    Equation: Approximate E[max] by the integral of ``x n phi(x) Phi(x) ** (n - 1)``
    from lo to hi. Here phi is the normal density and Phi is its cumulative probability.

    Assumptions: Independent standard-normal score errors and a finite uniform
    integration grid.

    Excludes: Tail mass outside the bounds, correlated errors, and unequal candidate means.
    A coarse grid can miss the peak of the integrand.

    References
    ----------
    Derivation: The maximum CDF is Phi(x) ** n; differentiating gives n phi(x) Phi(x) **
    (n - 1).

    Examples
    --------
    >>> abs(calc_expected_max_std_normal(1, steps=1000)) < 1e-10
    True
    """
    dx = (hi - lo) / steps
    total = 0.0
    for i in range(steps + 1):
        x = lo + i * dx
        pdf = _math.exp(-0.5 * x * x) / _math.sqrt(2 * _math.pi)
        cdf = 0.5 * (1 + _math.erf(x / _math.sqrt(2)))
        weight = 0.5 if i in (0, steps) else 1.0
        total += weight * x * n * pdf * cdf ** (n - 1)
    return total * dx


def calc_pruned_tree_nodes(branching: int, rejection_rate: float, depth: int):
    """Count proposed search nodes with and without independent pruning.

    The model has already generated a node when the checker rejects it. Pruning saves the work
    of generating its descendants, so only earlier levels contribute survival factors.

    Parameters
    ----------
    branching : int
        Nonnegative child count proposed per retained node.
    rejection_rate : float
        Independent rejection probability in [0, 1].
    depth : int
        Nonnegative number of child levels, excluding the root.

    Returns
    -------
    tuple
        Unpruned node count and expected proposed node count with pruning; neither
        includes the root.

    Notes
    -----
    Equation: unpruned = sum_d b ** d; pruned = sum_d b [b (1 - r)] ** (d - 1).

    Assumptions: Constant branching, independent rejection, and no expansion of rejected
    nodes.

    Excludes: Checker execution cost, adaptive branching, and variance in realized tree
    size.

    References
    ----------
    Derivation: At each level the expected retained-parent count grows by b (1 - r),
    then each parent proposes b children.

    Examples
    --------
    >>> full, pruned = calc_pruned_tree_nodes(2, 0.0, 3)
    >>> full == pruned
    True
    """
    surviving = branching * (1 - rejection_rate)
    unpruned, pruned = 0, 0.0
    for d in range(1, depth + 1):
        unpruned += branching**d
        pruned += branching * surviving ** (d - 1)
    return unpruned, pruned


def calc_setup_share(setup, work):
    """Find the fraction of a call spent getting ready for useful work.

    Parameters
    ----------
    setup : Quantity
        Nonnegative setup time, in any time unit.
    work : Quantity
        Nonnegative useful-work time; setup + work must be positive.

    Returns
    -------
    float
        Dimensionless share of elapsed time consumed by setup.

    Notes
    -----
    Equation: share = T_setup / (T_setup + T_work).

    Assumptions: Setup and useful work execute serially with no overlap.

    Excludes: Pipelining, shared setup across calls, and concurrent execution.

    This ratio is a definition and a modeling choice of this package, not a published
    result. It has the form of a serial fraction but is not Amdahl's law.

    References
    ----------
    Derivation: Partition total serial elapsed time into setup and useful-work
    components.

    Examples
    --------
    >>> from mlsysim.core.units import ureg
    >>> calc_setup_share(1 * ureg.second, 3 * ureg.second) == 0.25
    True
    """
    return float((setup / (setup + work)).to("").magnitude)


def calc_work_for_setup_cap(setup, cap: float):
    """Find useful work needed to cap the setup share.

    A longer call spreads the same setup time over more useful work. The cap applies to the
    whole call, which includes setup itself.

    Parameters
    ----------
    setup : Quantity or float
        Nonnegative setup duration or cost.
    cap : float
        Maximum allowed setup share in (0, 1].

    Returns
    -------
    Quantity or float
        Minimum useful work in the units of setup. With no setup the result is zero,
        though the share itself requires positive total time.

    Notes
    -----
    Equation: W_min = T_setup (1 - phi) / phi.

    Assumptions: Setup and work add in the same accounting dimension.

    Excludes: Overlap, discrete work-item rounding, and changing setup cost.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: Solve T_setup / (T_setup + W) <= phi for W.

    Examples
    --------
    >>> from mlsysim.core.units import ureg
    >>> calc_work_for_setup_cap(1 * ureg.second, 0.25) == 3 * ureg.second
    True
    """
    return setup * (1 - cap) / cap


# Injection exposure


def calc_injection_exposure(payload_fraction: float, reads: float) -> float:
    """Calculate exposure probability across independent untrusted reads.

    A single item carrying a payload exposes the task. Counting the chance that every read
    avoids a payload also handles tasks that encounter several copies.

    Parameters
    ----------
    payload_fraction : float or array
        Fraction of independently read items carrying a payload, in [0, 1].
    reads : float or array
        Nonnegative number of reads; whole counts describe discrete items.

    Returns
    -------
    float or array
        Probability of encountering at least one payload, not probability of compromise.

    Notes
    -----
    Equation: P_exposure = 1 - (1 - q) ** n.

    Assumptions: Identically distributed independent reads; q may include a specified
    screening miss fraction.

    Excludes: Attack success conditional on exposure, correlated items, and adaptive
    attackers.

    References
    ----------
    Derivation: Exposure is the complement of all n reads being payload-free.
    The law is the complement rule for independent trials. Treating untrusted reads as
    independent draws with a fixed payload fraction is this package's modeling choice; no
    published source states it for prompt injection.

    Examples
    --------
    >>> calc_injection_exposure(0.5, 2) == 1 - 0.5 ** 2
    True
    """
    if not (np.all(np.greater_equal(payload_fraction, 0)) and np.all(np.less_equal(payload_fraction, 1))):
        raise ValueError(f"payload_fraction must lie in [0, 1], got {payload_fraction}")
    if not np.all(np.greater_equal(reads, 0)):
        raise ValueError(f"reads must be nonnegative, got {reads}")
    if np.ndim(payload_fraction) or np.ndim(reads):
        q, n = np.asarray(payload_fraction, dtype=float), np.asarray(reads, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):  # log(0) when every item carries one
            return np.where(n == 0, 0.0, -np.expm1(n * np.log1p(-q)))
    # log1p preserves small probabilities that subtraction from one can obscure.
    return calc_independent_success(payload_fraction, reads)


def calc_injection_read_budget(payload_fraction: float, target_exposure: float) -> int:
    """Find the largest read budget within an exposure limit.

    Each read multiplies the chance of avoiding a payload by the same factor. Logs turn that
    product into a count. Rounding near a whole count can admit an extra read.

    Parameters
    ----------
    payload_fraction : float
        Per-read payload probability in the open interval (0, 1).
    target_exposure : float
        Maximum exposure probability in [0, 1).

    Returns
    -------
    int
        Estimated whole read limit, subject to floating-point tolerance.

    Notes
    -----
    Equation: n_max = floor(log(1 - target) / log(1 - q)).

    Assumptions: Independent identically distributed payload presence on each read.

    Excludes: Correlated exposure and compromise probability.

    References
    ----------
    Derivation: Invert 1 - (1 - q) ** n <= target and take the integer floor.

    Examples
    --------
    >>> n = calc_injection_read_budget(0.5, 0.6)
    >>> calc_injection_exposure(0.5, n) <= 0.6 < calc_injection_exposure(0.5, n + 1)
    True
    """
    if target_exposure == 0:
        return 0  # any read at all carries some exposure
    # Snap a ratio just below a whole count when the shortfall is rounding noise.
    reads = floor_count(_math.log1p(-target_exposure) / _math.log1p(-payload_fraction))
    # Check the next count directly in case the log ratio rounded down.
    if calc_injection_exposure(payload_fraction, reads + 1) <= target_exposure * (1 + sys.float_info.epsilon):
        return reads + 1
    return reads


# The agent harness: admission, fair share, and the budget meter


def calc_bounded_liability(input_tokens, output_allowance, input_price, output_price):
    """Calculate the largest token bill allowed for one model call.

    The prompt length is known before generation starts. Reserving enough to pay for the entire
    output allowance covers even a call that runs to its limit.

    Parameters
    ----------
    input_tokens : Quantity or int
        Nonnegative number of input tokens to charge.
    output_allowance : Quantity or int
        Nonnegative maximum permitted output-token count.
    input_price : Quantity or float
        Undiscounted input price per token in the chosen currency.
    output_price : Quantity or float
        Output price per token in the same currency.

    Returns
    -------
    Quantity or float
        Maximum token bill under the stated rates and allowance.

    Notes
    -----
    Equation: L = n_input p_input + K_output p_output.

    Assumptions: Every input token is billed at its listed rate and output remains
    within its allowance.

    Excludes: Tool charges, taxes, dynamic pricing, and guaranteed cache discounts.

    References
    ----------
    Derivation: Add the input invoice and the largest permitted output invoice.

    Examples
    --------
    >>> calc_bounded_liability(10, 5, 2, 3) == 10 * 2 + 5 * 3
    True
    """
    return input_tokens * input_price + output_allowance * output_price


def calc_drr_calls_per_round(weight: float, quantum: float, charge: float) -> float:
    """Calculate the long-run call rate under deficit round-robin credit.

    The scheduler carries unused credit into the next round. A class that earns less than the
    cost of a call can still run after saving enough credit, which explains a fractional rate.

    Parameters
    ----------
    weight : float
        Nonnegative dimensionless class weight.
    quantum : float
        Nonnegative credit allocated per round, in charge units.
    charge : float
        Positive credit consumed by one call, in the same units as quantum.

    Returns
    -------
    float
        Long-run average admitted calls per scheduling round.

    Notes
    -----
    Equation: calls_per_round = weight * quantum / charge.

    Assumptions: A continuously backlogged class, constant per-call charge, and unspent
    credit carried across rounds.

    Excludes: Transient integer admissions, variable call sizes, and latency guarantees.

    References
    ----------
    Derivation: Conservation of scheduler credit equates long-run credit earned and
    credit spent; this is weighted deficit-round-robin accounting.

    Shreedhar and Varghese (1995), "Efficient Fair Queuing Using Deficit Round Robin."
    https://doi.org/10.1145/217382.217453 (bibliography key: shreedhar1995efficient).
    The journal version (IEEE/ACM Transactions on Networking 4(3), 1996) gives each flow
    its own quantum Q_i in Sec. III and bounds the service of a backlogged flow in
    Sec. IV, Lemma 2. The paper has no separate weight symbol; this function writes Q_i as
    weight times quantum.

    Examples
    --------
    >>> calc_drr_calls_per_round(2, 3, 4) == 2 * 3 / 4
    True
    """
    return weight * quantum / charge


def calc_used_fraction(used, allowance) -> float:
    """Find how much of a resource allowance the task has spent.

    Parameters
    ----------
    used : Quantity or float
        Nonnegative consumed amount.
    allowance : Quantity or float
        Positive budget in units compatible with used.

    Returns
    -------
    float
        Dimensionless consumed fraction; may exceed one when over budget.

    Notes
    -----
    Equation: rho = used / allowance.

    Assumptions: The two inputs refer to the same additive budget dimension.

    Excludes: Budget renewal, refunds, and enforcing an admission policy.

    References
    ----------
    Derivation: Normalize the consumed amount by its allowance.

    Examples
    --------
    >>> from mlsysim.core.units import ureg
    >>> calc_used_fraction(2 * ureg.second, 4 * ureg.second) == 0.5
    True
    """
    ratio = used / allowance
    return float(ratio.to("").magnitude) if hasattr(ratio, "to") else float(ratio)


# Failure recovery: repair, irreversible loss, cleanup order


def calc_repair_break_even(repair_cost, fallback_cost):
    """Find the repair success rate that breaks even with fallback.

    A successful repair saves the fallback cost. The expected saving must cover the repair bill,
    which the caller pays even when the repair fails.

    Parameters
    ----------
    repair_cost : Quantity or float
        Nonnegative cost of one repair attempt.
    fallback_cost : Quantity or float
        Positive fallback cost in the same units as repair_cost.

    Returns
    -------
    float
        Repair success probability at equal expected cost; above one means repair cannot
        win on this axis.

    Notes
    -----
    Equation: p_star = C_repair / C_fallback.

    Assumptions: A failed repair leaves the fallback available at unchanged cost.

    Excludes: Irreversible damage, repair repetitions, and joint optimization across
    unlike units.

    References
    ----------
    Derivation: Equate C_repair + (1 - p) C_fallback with C_fallback, then solve for p.

    Examples
    --------
    >>> from mlsysim.core.units import ureg
    >>> calc_repair_break_even(1 * ureg.second, 4 * ureg.second) == 0.25
    True
    """
    ratio = repair_cost / fallback_cost
    return float(ratio.to("").magnitude) if hasattr(ratio, "to") else float(ratio)


def calc_repair_first_expected_cost(repair_cost, fallback_cost, success_probability: float):
    """Estimate the cost of trying a repair and paying for fallback only if it fails.

    Parameters
    ----------
    repair_cost : Quantity or float
        Nonnegative cost paid for the single repair attempt.
    fallback_cost : Quantity or float
        Nonnegative fallback cost in units compatible with repair_cost.
    success_probability : float
        Repair success probability in [0, 1].

    Returns
    -------
    Quantity or float
        Expected total cost, in the shared input-cost unit.

    Notes
    -----
    Equation: E[C] = C_repair + (1 - p) C_fallback.

    Assumptions: Every attempt pays repair cost; only repair failure incurs fallback.

    Excludes: Repeated repairs, changed fallback cost, and consequences outside the
    chosen cost dimension.

    References
    ----------
    Derivation: Weight the successful and unsuccessful branches by p and 1 - p.

    Examples
    --------
    >>> calc_repair_first_expected_cost(1, 4, 0.5) == 1 + 0.5 * 4
    True
    """
    return repair_cost + (1 - success_probability) * fallback_cost


def calc_expected_irreversible_loss(defect_probability: float, consequence, recoverable_fraction: float):
    """Calculate expected loss remaining after recovery.

    Recovery reduces the damage when a defect occurs. Weight the part that remains by the chance
    of the defect.

    Parameters
    ----------
    defect_probability : float
        Probability of a consequential defect in [0, 1].
    consequence : Quantity or float
        Nonnegative loss conditional on defect, in the chosen cost unit.
    recoverable_fraction : float
        Fraction of consequence avoided by recovery, in [0, 1].

    Returns
    -------
    Quantity or float
        Expected residual loss, in the consequence unit.

    Notes
    -----
    Equation: L = P_defect * consequence * (1 - r).

    Assumptions: For a defect of given cost, multiply the chance of detecting it by
    the mean fraction of damage undone given detection. If costs vary, weight the
    recovered fractions by the loss each defect would cause.

    Excludes: Tail-risk bounds, repeated defects, and proof of recovery effectiveness.

    References
    ----------
    Derivation: Multiply the event probability by the unrecoverable portion of its
    conditional loss.

    Examples
    --------
    >>> calc_expected_irreversible_loss(0.5, 8, 0.25) == 0.5 * 8 * 0.75
    True
    """
    return defect_probability * consequence * (1 - recoverable_fraction)


def calc_cleanup_critical_path(durations, depends_on):
    """Calculate elapsed cleanup time under unlimited parallelism.

    Independent cleanup operations can run together. A dependent operation waits for its last
    prerequisite, so only the longest chain sets the elapsed time.

    Parameters
    ----------
    durations : mapping
        Nonempty operation-to-duration mapping with nonnegative values in compatible
        units.
    depends_on : mapping
        Operation-to-prerequisite iterable mapping; every prerequisite must occur in
        durations and the graph must be acyclic.

    Returns
    -------
    Quantity or float
        Longest-path elapsed time, retaining the duration unit.

    Notes
    -----
    Equation: finish(v) = duration(v) + max_{u in parents(v)} finish(u); elapsed = max_v
    finish(v).

    Assumptions: Unlimited parallel execution of ready operations; prerequisite
    settlement is mandatory.

    Excludes: Resource contention, scheduling overhead, retries, and cyclic dependency
    resolution.

    References
    ----------
    Derivation: A topological earliest-finish recurrence yields the critical path;
    serial rollback instead sums all durations.

    Examples
    --------
    >>> calc_cleanup_critical_path({'a': 2, 'b': 3, 'c': 1}, {'c': ['a', 'b']}) == max(2, 3) + 1
    True
    """
    finish = {}

    def _finish(op, trail=()):
        if op in trail:
            raise ValueError(f"cleanup graph has a cycle through {op!r}")
        if op not in finish:
            start = max((_finish(d, trail + (op,)) for d in depends_on.get(op, ())), default=0 * durations[op])
            finish[op] = start + durations[op]
        return finish[op]

    return max(_finish(op) for op in durations)


def calc_pass_pow_k_unbiased(samples: int, passing: int, k: int) -> float:
    """Estimate the chance that every run in a size-k sample passes.

    Here a single failure spoils the group. Count subsets drawn entirely from the passing runs
    and divide by the number of possible subsets.

    Parameters
    ----------
    samples : int
        Positive count n of graded runs.
    passing : int
        Passing run count c in [0, n].
    k : int
        Subset size in [1, n].

    Returns
    -------
    float
        Unbiased estimate of the probability that all k draws pass.

    Notes
    -----
    Equation: pass_pow_k = C(c, k) / C(n, k), or 0 if c < k.

    Assumptions: Exchangeable independent draws from an unchanging task distribution.

    Excludes: Sample dependence, grader uncertainty, and confidence intervals.

    References
    ----------
    Derivation: Count all-passing subsets among all size-k subsets; its expectation
    under independent draws is p ** k.

    Yao et al. (2024), "tau-bench: A Benchmark for Tool-Agent-User Interaction in
    Real-World Domains."
    https://arxiv.org/abs/2406.12045 (bibliography key: yao2024taubench).

    Examples
    --------
    >>> calc_pass_pow_k_unbiased(4, 2, 1) == 0.5
    True
    """
    validate_count(samples, "samples")
    validate_count(passing, "passing", minimum=0)
    validate_count(k, "k")
    if passing > samples or k > samples:
        raise ValueError(f"passing and k cannot exceed samples={samples}, got passing={passing}, k={k}")
    return _math.comb(passing, k) / _math.comb(samples, k)


# Trajectory curation: split leakage, attempt-group contrast, ordered checks


def calc_split_straddle(train_fraction: float, attempts: int) -> float:
    """Calculate the chance that repeated task runs straddle a split.

    A task leaks across the split unless all its runs land in training or all land outside it.
    Splitting by task keeps those runs together.

    Parameters
    ----------
    train_fraction : float
        Independent probability that each run enters training, in [0, 1].
    attempts : int
        Positive number of runs of the same task.

    Returns
    -------
    float
        Probability that the task appears on both sides of the run-level split.

    Notes
    -----
    Equation: P_straddle = 1 - f ** k - (1 - f) ** k.

    Assumptions: Runs are split independently; task identity is shared across the runs.

    Excludes: Task-grouped splitting, stratification, and estimates of downstream
    evaluation bias.

    References
    ----------
    Derivation: The disjoint alternatives to straddling are all-training and
    all-held-out assignments.

    Examples
    --------
    >>> calc_split_straddle(0.5, 2) == 1 - 0.5 ** 2 - 0.5 ** 2
    True
    """
    f = train_fraction
    return 1 - f**attempts - (1 - f) ** attempts


def calc_mixed_outcome_fraction(pass_probability: float, attempts: int) -> float:
    """Calculate the probability that a group contains both outcomes.

    A group offers a pass and a failure to compare unless every attempt passes or every attempt
    fails. Those cases are disjoint for a nonempty group.

    Parameters
    ----------
    pass_probability : float
        Per-attempt success probability in [0, 1].
    attempts : int
        Positive number of attempts.

    Returns
    -------
    float
        Probability of observing both a success and a failure.

    Notes
    -----
    Equation: P_mixed = 1 - (1 - p) ** k - p ** k.

    Assumptions: Independent attempts with identical pass probability.

    Excludes: Correlated attempts, reward magnitudes, and usefulness of the resulting
    training signal.

    References
    ----------
    Derivation: Exclude the disjoint all-failure and all-success groups from the full
    outcome space.

    This function combines the two binomial end points for independent trials; the
    combination is this package's and no published source states it as a named result.
    Its use follows from Shao et al. (2024), "DeepSeekMath: Pushing the Limits of
    Mathematical Reasoning in Open Language Models." https://arxiv.org/abs/2402.03300,
    Sec. 4.1.2, where a group with all-equal rewards gives zero advantage
    (bibliography key: shao2024deepseekmath).

    Examples
    --------
    >>> calc_mixed_outcome_fraction(0.5, 2) == 0.5
    True
    """
    p = pass_probability
    return 1 - (1 - p) ** attempts - p**attempts


def calc_cost_per_rejection(check_cost, pass_probability: float):
    """Calculate checking cost per rejected record.

    The checker spends time on records it keeps as well as records it discards. When almost
    everything passes, many checks pay for each rejection.

    Parameters
    ----------
    check_cost : Quantity or float
        Nonnegative per-record checking cost in any additive resource unit.
    pass_probability : float
        Check pass probability in [0, 1); rejection must have positive probability.

    Returns
    -------
    Quantity or float
        Expected checking cost per rejected record, in check_cost units.

    Notes
    -----
    Equation: C_rejection = C_check / (1 - p_pass).

    Assumptions: Identically distributed records and constant per-record check cost.

    Excludes: Dependence between checks and selectivity changes after earlier checks.

    References
    ----------
    Derivation: A geometric number of checked records is required for each rejection;
    adjacent independent checks favor lower cost per rejection.

    Examples
    --------
    >>> calc_cost_per_rejection(2, 0.5) == 4
    True
    """
    return check_cost / (1 - pass_probability)


def calc_short_circuit_cost(pass_probabilities, check_costs):
    """Calculate the cost and survival share of ordered checks.

    A record reaches a check only if it passed every earlier check. Weight each cost by that
    chance before applying the current check's pass rate.

    Parameters
    ----------
    pass_probabilities : sequence of float
        Pass probabilities in [0, 1], ordered by execution.
    check_costs : sequence of Quantity or float
        Nonempty nonnegative finite costs in compatible units, with the same
        length as pass_probabilities.

    Returns
    -------
    tuple
        Expected checking cost in the shared cost unit and dimensionless all-pass
        probability.

    Notes
    -----
    Equation: E[C] = sum_i c_i product_{j<i} p_j; P_pass = product_i p_i.

    Assumptions: Each check has constant conditional pass probability given earlier passes;
    independent checks may use their marginal probabilities.

    Excludes: Reordering optimization and input-dependent costs. Inputs must
    contain the same nonzero number of checks.

    References
    ----------
    Derivation: A check incurs cost only on the fraction of records reaching it, found
    by multiplying preceding conditional pass rates.

    Hellerstein and Stonebraker (1993), "Predicate Migration: Optimizing Queries with
    Expensive Predicates." https://doi.org/10.1145/170035.170078, Sec. 3.1, "Optimal
    Predicate Ordering in Table Accesses" (bibliography key: hellerstein1993predicate).
    The paper states the same expected-cost sum per tuple under independent predicates,
    with selectivity in place of pass probability.

    Examples
    --------
    >>> cost, passing = calc_short_circuit_cost([0.5, 0.5], [2, 4])
    >>> (cost, passing) == (2 + 0.5 * 4, 0.5 * 0.5)
    True
    """
    if len(pass_probabilities) != len(check_costs):
        raise ValueError("pass_probabilities and check_costs must have the same length")
    if len(check_costs) == 0:
        raise ValueError("at least one check is required")
    for index, (probability, check_cost) in enumerate(zip(pass_probabilities, check_costs)):
        validate_range(probability, 0, 1, f"pass_probabilities[{index}]")
        validate_nonnegative(check_cost, f"check_costs[{index}]")
    reach = 1.0
    cost = 0 * check_costs[0]
    for p, t in zip(pass_probabilities, check_costs):
        cost = cost + reach * t
        reach *= p
    return cost, reach
