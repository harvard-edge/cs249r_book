"""How much of an agent's history fits in a request and how much needs fresh prefill.

Start with ``calc_observation_budget``. A negative balance means the reservations already exceed
the window. Otherwise pass the balance to ``calc_turns_that_fit``. A cached prefix occupies window
space even when ``calc_zoned_prefill_tokens`` skips it for fresh prefill. Use
``calc_compaction_cycle`` to estimate the turns between summaries.

The attention functions ask a separate question. A fact can fit in the window and still receive
little weight when many other keys compete with it.
"""

import math as _math
from mlsysim.core._rounding import ceil_count


def calc_observation_budget(window: int, output_reserve: int, fixed_tokens: int) -> int:
    """Return the token budget remaining for observations.

    The reply needs space even before the model generates it. A negative balance means the
    request is already too large without any observations.

    Parameters
    ----------
    window : int
        Total context-window capacity in tokens; nonnegative.
    output_reserve : int
        Tokens reserved for the generated reply; nonnegative.
    fixed_tokens : int
        Serialized system, tool, and persistent-state tokens; nonnegative.

    Returns
    -------
    int
        Available observation tokens; a negative result denotes overcommitment.

    Notes
    -----
    Equation: S_obs = window - output_reserve - fixed_tokens.

    Assumptions: All three counts refer to the same tokenizer and request.

    Excludes: Tokenizer estimation, KV capacity, and truncation; negative budgets are not clamped.

    References
    ----------
    Derivation: Subtract disjoint reservations from a finite token capacity.

    Examples
    --------
    >>> calc_observation_budget(100, 20, 30) == 100 - 20 - 30
    True
    """
    return window - output_reserve - fixed_tokens


def calc_turns_that_fit(observation_budget: int, tokens_per_turn: int) -> int:
    """Return the number of complete observation turns that fit.

    Any space left after the last complete turn is too small for the next observation.

    Parameters
    ----------
    observation_budget : int
        Available observation capacity in tokens; nonnegative.
    tokens_per_turn : int
        Fixed serialized tokens appended per turn; positive.

    Returns
    -------
    int
        Number of whole turns admitted by the token budget.

    Notes
    -----
    Equation: turns = floor(observation_budget / tokens_per_turn).

    Assumptions: Every turn contributes the same token count and existing state stays fixed.

    Excludes: Partial turns, variable-length observations, and context compaction.

    References
    ----------
    Derivation: Integer division counts complete equal-sized groups within a capacity.

    Examples
    --------
    >>> calc_turns_that_fit(100, 30) == 100 // 30
    True
    """
    return observation_budget // tokens_per_turn


def calc_softmax_target_weight(target_logit: float, competitors) -> float:
    """Return a target key's softmax weight against grouped competitors.

    Each key adds its own exponential to the denominator. Many weak matches can draw as much
    attention away from the target as a single strong match. With a target logit of 1000 and
    3 competing keys at the same score, the target gets 0.25 of the attention.

    Parameters
    ----------
    target_logit : float
        Finite dimensionless target score.
    competitors : iterable of tuple
        Pairs of nonnegative key counts and dimensionless logits.

    Returns
    -------
    float
        Normalized target weight, between zero and one for valid inputs.

    Notes
    -----
    Equation: a = exp(z_t) / (exp(z_t) + sum_j n_j exp(z_j)).

    Assumptions: Competitor keys in each group share a fixed logit; there is one target key, and
    logits are shifted by the maximum score to prevent overflow.

    Excludes: Learned changes to logits and multihead aggregation.

    Adding keys at fixed logits increases the normalizer and reduces target weight.

    References
    ----------
    Derivation: Expand the softmax denominator by repeated equal-logit terms; each group
    contributes n_j exp(z_j).

    Examples
    --------
    >>> calc_softmax_target_weight(0.0, [(1, 0.0)]) == 0.5
    True
    """
    groups = [(n, float(z)) for n, z in competitors]
    if any(n < 0 for n, _ in groups):
        raise ValueError("competitor key counts must be nonnegative")
    t_val = float(target_logit)
    # An empty group must not shift every active exponential down to zero.
    active_logits = [t_val] + [z for n, z in groups if n > 0]
    max_logit = max(active_logits)
    target = _math.exp(t_val - max_logit)
    comp_sum = sum(n * _math.exp(z - max_logit) for n, z in groups if n > 0)
    return target / (target + comp_sum)


def calc_equivalent_key_count(count: int, logit: float, reference_logit: float) -> float:
    """Return an equal-normalizer count at a reference logit.

    Imagine replacing a group of keys with keys that all have the reference score. The
    replacement must contribute the same total weight before normalization.

    Parameters
    ----------
    count : int
        Number of original keys; nonnegative.
    logit : float
        Dimensionless score shared by the original keys.
    reference_logit : float
        Dimensionless score assigned to equivalent keys.

    Returns
    -------
    float
        Equivalent key count; fractional counts represent normalizer mass.

    Notes
    -----
    Equation: n_equivalent = count * exp(logit - reference_logit).

    Assumptions: Logits are fixed and their exponential difference is representable.

    Excludes: Integer rounding and changes in attention scores induced by the input.

    References
    ----------
    Derivation: Solve n_equivalent exp(reference_logit) = count exp(logit) for the equivalent count.

    Examples
    --------
    >>> calc_equivalent_key_count(4, 2.0, 2.0) == 4
    True
    """
    return count * _math.exp(logit - reference_logit)


def calc_zoned_prefill_tokens(turns: int, root: int, trunk: int, leaf: int, trunk_rewrites: int) -> int:
    """Count uncached input tokens in a root-trunk-leaf trajectory.

    The cache matches tokens from the start of the request. Changing the middle (the trunk)
    forces the device to process everything after it (the leaf) again, even if the leaf text
    stays the same.

    Parameters
    ----------
    turns : int
        Number of calls in the trajectory; at least one.
    root : int
        Invariant leading-prefix size in tokens; nonnegative.
    trunk : int
        Less frequently changed middle-prefix size in tokens; nonnegative.
    leaf : int
        Per-call changing suffix size in tokens; nonnegative.
    trunk_rewrites : int
        Calls after the first that rewrite the trunk; from zero to turns - 1.

    Returns
    -------
    int
        Total tokens prefilling uncached input across all calls.

    Notes
    -----
    Equation: total = ``root + trunk + leaf + R*(trunk + leaf) + (H - 1 - R)*leaf``.

    Assumptions: The first call is cold; matching root and trunk prefixes remain cached for
    subsequent calls.

    Excludes: Eviction, cache lookup overhead, output tokens, and partial trunk-prefix reuse.

    References
    ----------
    Derivation: Partition calls into one cold call, R trunk rewrites, and H - 1 - R leaf-only
    updates.

    Examples
    --------
    >>> calc_zoned_prefill_tokens(3, 10, 20, 5, 1) == (10 + 20 + 5) + (20 + 5) + 5
    True
    """
    warm = turns - 1 - trunk_rewrites
    return (root + trunk + leaf) + trunk_rewrites * (trunk + leaf) + warm * leaf


def calc_compaction_cycle(trigger: int, target: int, tokens_per_turn: int) -> int:
    """Return turns between two context-compaction watermarks.

    Compaction runs after a turn. The turn that takes the history past the trigger counts toward
    the cycle.

    Parameters
    ----------
    trigger : int
        Token count at which compaction fires; greater than target.
    target : int
        Token count immediately after compaction; nonnegative.
    tokens_per_turn : int
        Fixed tokens appended per turn; positive.

    Returns
    -------
    int
        Turns until the first request reaches or exceeds the trigger.

    Notes
    -----
    Equation: n_cycle = ceil((trigger - target) / tokens_per_turn).

    Assumptions: Compaction resets exactly to target and observations append at a fixed rate.

    Excludes: Compaction latency, information loss, and variable-size observations.

    References
    ----------
    Derivation: Solve target + ``n*tokens_per_turn`` >= trigger for the smallest integer n.

    Examples
    --------
    >>> calc_compaction_cycle(100, 40, 20) == 3
    True
    """
    return ceil_count((trigger - target) / tokens_per_turn)
