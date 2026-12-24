"""How sampled replies turn into a training signal and what the samples cost.

Start with ``calc_group_relative_coefficients``. A checker scores replies to the same prompt,
and each reply earns credit relative to its peers. ``calc_ratio_clip_room`` translates a
relative change into probability units.

To study a decision partway through a reply, sample different endings.
``calc_continuation_fork_tokens`` counts the extra generation work.
``calc_binary_mean_se_bound`` describes the sampling error when each ending passes or fails.
"""

from __future__ import annotations

import math

from mlsysim.core._validation import validate_at_least, validate_nonnegative


def calc_group_relative_coefficients(rewards, stabilizer: float = 0.0, bessel: bool = False):
    """Normalize rollout rewards by their within-group dispersion.

    Subtracting the group mean rewards replies that did better than their peers. Dividing by the
    spread makes the same score difference count less in a group with widely scattered rewards.

    Parameters
    ----------
    rewards : iterable of float
        Dimensionless scalar rewards for one group; at least one value.
    stabilizer : float, optional
        Nonnegative denominator offset in reward units; defaults to zero.
    bessel : bool, optional
        Use the sample standard deviation with divisor G - 1; requires G >= 2.

    Returns
    -------
    tuple
        Mean reward, standard deviation, and list of dimensionless normalized coefficients.

    Notes
    -----
    Equation: A_i = (r_i - mean(r)) / (std(r) + stabilizer).

    Assumptions: Rewards share one scale; the population divisor is G unless bessel is true.
    Shao et al. (2024) do not say which standard deviation they use and have no stabilizer.
    The Hugging Face TRL trainer (``grpo_trainer.py``) uses the sample divisor G - 1 and adds
    1e-4. The two conventions differ by a factor sqrt(G/(G-1)), which is 1.069 at G = 8.

    Excludes: Policy updates, clipping, learning dynamics, and any claim that reward
    normalization improves quality.

    Tied rewards have zero dispersion. With zero stabilizer the division is undefined and raises
    ZeroDivisionError; a positive stabilizer produces zero coefficients.

    References
    ----------
    Derivation: Center each reward and divide by its group dispersion; the sample variant
    replaces G with G - 1 in the variance denominator.

    Shao et al. (2024), "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open
    Language Models." https://arxiv.org/abs/2402.03300, Sec. 4.1.2, "Outcome Supervision RL
    with GRPO" (bibliography key: shao2024deepseekmath). The function matches the paper's
    group-relative advantage exactly when the stabilizer is zero.

    Examples
    --------
    >>> mean, std, coefficients = calc_group_relative_coefficients([0, 1])
    >>> coefficients == [-1.0, 1.0]
    True
    >>> calc_group_relative_coefficients([1, 1], stabilizer=1)[2] == [0.0, 0.0]
    True
    """
    validate_nonnegative(stabilizer, "stabilizer")
    values = [float(r) for r in rewards]
    group = len(values)
    validate_at_least(group, 2 if bessel else 1, "rollouts in the group")
    # Averaging identical decimal rewards can round the mean away from every reward.
    if all(r == values[0] for r in values):
        if stabilizer == 0:
            raise ZeroDivisionError("tied rewards require a positive stabilizer")
        return values[0], 0.0, [0.0] * group
    mean = sum(values) / group
    divisor = group - 1 if bessel else group
    std = math.sqrt(sum((r - mean) ** 2 for r in values) / divisor)
    return mean, std, [(r - mean) / (std + stabilizer) for r in values]


def calc_continuation_fork_tokens(turns: int, tokens_per_turn: int, branches: int, boundaries=None):
    """Count generated tokens for independent continuation forks.

    A branch reuses every turn up to its starting point. Earlier forks cost more because each
    continuation has more turns left to generate.

    Parameters
    ----------
    turns : int
        Turns in the base trajectory; at least two.
    tokens_per_turn : int
        Generated tokens per turn, assumed fixed and nonnegative.
    branches : int
        Continuations sampled at each selected boundary; nonnegative.
    boundaries : iterable of int or None, optional
        Distinct interior turn indices between 1 and ``turns - 1`` inclusive; None selects every
        interior boundary.

    Returns
    -------
    tuple
        Base generated-token count, total fork count, and total generated-token count.

    Notes
    -----
    Equation: total = ``H*T + m*T*sum_k(H - k)``. With every boundary,
    total = ``H*T*(1 + m*(H - 1)/2)``.

    Assumptions: Each branch independently generates every remaining turn, and all turns have
    the same token cost.

    Excludes: Shared generated suffixes, early termination, input prefill, and caching.

    This counting model is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: Add the ``H*T`` base trajectory to m continuations of length H - k at every
    selected boundary k.

    Examples
    --------
    >>> base, forks, total = calc_continuation_fork_tokens(3, 10, 2)
    >>> (base, forks, total) == (3 * 10, 2 * 2, 3 * 10 + 2 * 10 * (2 + 1))
    True
    """
    validate_at_least(turns, 2, "turns")
    validate_nonnegative(tokens_per_turn, "tokens_per_turn")
    validate_nonnegative(branches, "branches")
    ks = list(range(1, turns)) if boundaries is None else list(boundaries)
    if any(not 0 < k < turns for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("fork boundaries must be distinct interior turn indices (1 <= k < turns)")
    base = turns * tokens_per_turn
    remaining = sum(turns - k for k in ks)
    return base, branches * len(ks), base + branches * tokens_per_turn * remaining


def calc_binary_mean_se_bound(samples: int) -> float:
    """Bound the standard error of an independent binary sample mean.

    Pass rates fluctuate most when passing and failing are equally likely. Using that case gives
    a bound before the pass rate is known.

    Parameters
    ----------
    samples : int
        Number of independent Bernoulli samples; at least one.

    Returns
    -------
    float
        Maximum standard error in probability units.

    Notes
    -----
    Equation: SE <= 1 / ``(2*sqrt(samples))``.

    Assumptions: Samples are independent and identically distributed Bernoulli outcomes.

    Excludes: Dependence, selection bias, confidence-interval coverage, and finite-population
    correction.

    The difference of two independent means with equal sample counts has a standard-error bound
    sqrt(2) times this value.

    References
    ----------
    Derivation: Bernoulli variance ``p*(1 - p)`` is maximized at p = 1/2, then divide that
    variance by the sample count and take the square root for standard error.

    This function combines the binomial standard deviation with its largest value at
    p = 1/2; the combination is this package's.
    OpenStax, Introductory Statistics 2e, Sec. 7.3 (binomial mean np and standard deviation
    sqrt(npq)).
    https://openstax.org/books/introductory-statistics-2e/pages/7-3-using-the-central-limit-theorem

    Examples
    --------
    >>> calc_binary_mean_se_bound(4) == calc_binary_mean_se_bound(1) / 2
    True
    """
    validate_at_least(samples, 1, "binary samples")
    return 1 / (2 * math.sqrt(samples))


def calc_ratio_clip_room(probability: float, epsilon: float):
    """Return the probability at the upper ratio clip and its increase over the old value.

    The ratio compares a token's new probability with its old one. The same ratio allows a
    smaller absolute increase for a rare token.

    Parameters
    ----------
    probability : float
        Old token probability between zero and one.
    epsilon : float
        Nonnegative dimensionless upper-ratio allowance.

    Returns
    -------
    tuple
        Unclamped probability threshold (1 + epsilon)*p and increment epsilon*p.

    Notes
    -----
    Equation: ceiling = ``(1 + epsilon)*probability``; rise = ``epsilon*probability``.

    Assumptions: The upper ratio threshold is supplied as a hypothetical bound on a probability
    update.

    Excludes: Renormalization, clipping at probability one, and a guarantee that PPO clipping
    constrains actual updates.

    Clipping changes the objective without enforcing a hard limit on the update.
    The implied probability threshold can exceed one.

    References
    ----------
    Derivation: Multiply the old probability by an allowed ratio and subtract the old value to
    express the increment.

    This function combines the clip interval of the PPO objective with a reading of the upper
    ratio as a probability ceiling; the paper states the clip on the ratio, and the ceiling
    reading is this package's illustration.
    Schulman et al. (2017), "Proximal Policy Optimization Algorithms."
    https://arxiv.org/abs/1707.06347, Sec. 3, "Clipped Surrogate Objective", Eq. (7)
    (bibliography key: schulman2017proximal).

    Examples
    --------
    >>> ceiling, rise = calc_ratio_clip_room(0.5, 0.25)
    >>> ceiling - 0.5 == rise
    True
    """
    return (1 + epsilon) * probability, epsilon * probability
