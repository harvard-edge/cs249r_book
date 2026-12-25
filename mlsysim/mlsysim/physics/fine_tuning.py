"""How much each training record contributes to the loss and how much buffer space it takes.

Compare the token and example averages first. A prompt can fill most of a buffer even when only
the reply contributes to the loss. Give ``calc_first_fit_decreasing`` the full lengths. For
training on pairs, ``calc_preference_pair`` compares how the policy and a reference model score
the same replies.
"""

from __future__ import annotations

import math

from mlsysim.core._validation import validate_at_least


def calc_token_average_shares(target_counts) -> list[float]:
    """Calculate each example's share of a token-averaged loss.

    A long reply gets more weight because each selected token contributes a loss. Masked prompt
    tokens take up space but contribute nothing to this average.

    Parameters
    ----------
    target_counts : iterable of int
        Selected target-token counts per example, nonnegative with positive sum.

    Returns
    -------
    list of float
        Dimensionless loss weights in input order; they sum to one for
        nonnegative counts.

    Notes
    -----
    Equation: weight_i = target_counts[i] / sum(target_counts).

    Assumptions: Every selected target token contributes equally to the loss.

    Excludes: Token-level masking decisions and differences in individual token losses.

    References
    ----------
    Derivation: divide each example's number of selected loss terms by the
        total number of selected terms.

    Examples
    --------
    >>> calc_token_average_shares([1, 3])
    [0.25, 0.75]
    """
    counts = list(target_counts)
    total = sum(counts)
    validate_at_least(total, 1, "total target tokens")
    return [n / total for n in counts]


def calc_example_average_share(group_examples: int, total_examples: int) -> float:
    """Calculate a group's share of an example-averaged loss.

    Averaging inside each record first gives a short reply the same weight as a long one.

    Parameters
    ----------
    group_examples : int
        Number of records in the group, between zero and total_examples.
    total_examples : int
        Positive total number of records.

    Returns
    -------
    float
        Dimensionless fraction of equal-weight example losses assigned to
        the group.

    Notes
    -----
    Equation: share = group_examples / total_examples.

    Assumptions: Each record contributes one mean loss, irrespective of its token count.

    Excludes: Within-record loss variation and validation of group membership.

    Splitting a trajectory into k records gives it k times the weight of one
    unsplit record when all record means receive equal weight.

    References
    ----------
    Derivation: a group of k equal-weight records contributes k of N terms
        to the example average.

    Examples
    --------
    >>> calc_example_average_share(2, 8)
    0.25
    """
    validate_at_least(total_examples, 1, "total examples")
    return group_examples / total_examples


def calc_first_fit_decreasing(lengths, capacity: int) -> list[int]:
    """Pack example lengths using the first-fit-decreasing heuristic.

    Long examples have fewer places to fit. Placing them first leaves gaps that short examples
    can fill later.

    Parameters
    ----------
    lengths : iterable of int
        Nonnegative example lengths in tokens, each no larger than capacity.
    capacity : int
        Positive token capacity of each buffer.

    Returns
    -------
    list of int
        Token load of each allocated buffer, in buffer-creation order.

    Notes
    -----
    Equation: Sort lengths in descending order; place each length n in the first
        buffer whose current load plus n does not exceed capacity.

    Assumptions: Examples cannot be split and buffer capacities are identical.

    Excludes: Optimal bin packing, sequence-boundary overhead, and attention masking.

    References
    ----------
    Dósa (2007), ESCAPE 2007, LNCS 4614, abstract. The abstract gives FFD(I) <= (11/9) OPT(I) +
    6/9. Full proof not opened.
    https://link.springer.com/chapter/10.1007/978-3-540-74450-4_1

    Johnson (1973), Near-optimal bin packing algorithms, Sections 2.1 and 3.1, pp. 40 and 106,
    gives first fit and decreasing order.
    https://dspace.mit.edu/server/api/core/bitstreams/95b8e569-bf5a-40ac-a6f8-018bf98eb76c/content

    Examples
    --------
    >>> calc_first_fit_decreasing([6, 4, 3, 3], 10)
    [10, 6]
    """
    loads: list[int] = []
    for n in sorted(lengths, reverse=True):
        if n > capacity:
            raise ValueError("an example is longer than the buffer")
        for i, load in enumerate(loads):
            if load + n <= capacity:
                loads[i] = load + n
                break
        else:
            loads.append(n)
    return loads


def calc_preference_pair(
    policy_preferred: float,
    reference_preferred: float,
    policy_dispreferred: float,
    reference_dispreferred: float,
    beta: float,
):
    """Evaluate the DPO loss and coefficients for one preference pair.

    Direct preference optimization compares the policy's preference for the winning reply with
    the reference model's preference. The gradient fades when the advantage
    in log odds multiplied by ``beta`` becomes large and positive.

    Parameters
    ----------
    policy_preferred : float
        Policy log-probability sum for the preferred record, in natural-log units.
    reference_preferred : float
        Reference log-probability sum for the preferred record.
    policy_dispreferred : float
        Policy log-probability sum for the dispreferred record.
    reference_dispreferred : float
        Reference log-probability sum for the dispreferred record.
    beta : float
        Positive dimensionless scale of the preference margin.

    Returns
    -------
    tuple of float
        Preferred score, dispreferred score, scaled margin, logistic preference
        score, loss, saturation factor, and beta-scaled coefficient, in order.
        Scores and loss use natural-log conventions; all entries are dimensionless.

    Notes
    -----
    Equation: z_w = policy_preferred-reference_preferred and
        z_l = policy_dispreferred-reference_dispreferred. With m=``beta*(z_w-z_l)``,
        preference_score=sigmoid(m), loss=log(1+exp(-m)), saturation=sigmoid(-m),
        and coefficient=``beta*saturation``.

    Assumptions: Inputs are log-probability sums for the same pair under policy and
        reference models, with a supplied preference ordering.

    Excludes: Model training, preference-label validity, and sequence-length normalization.

    References
    ----------
    Rafailov et al. (2023), "Direct Preference Optimization: Your Language
    Model is Secretly a Reward Model."
    https://arxiv.org/abs/2305.18290, Section 4, Eq. (7) and the gradient shown after it
    (bibliography key: rafailov2023dpo).

    Examples
    --------
    >>> pair = calc_preference_pair(-2, -2, -3, -3, 1)
    >>> pair[3], round(pair[4], 6), pair[6]
    (0.5, 0.693147, 0.5)
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    score_w = policy_preferred - reference_preferred
    score_l = policy_dispreferred - reference_dispreferred
    margin = beta * (score_w - score_l)
    # Exponentiate only the nonpositive sign of the margin to avoid overflow.
    if margin >= 0.0:
        exp_neg = math.exp(-margin)
        preference_score = 1.0 / (1.0 + exp_neg)
        saturation = exp_neg / (1.0 + exp_neg)
        loss = math.log1p(exp_neg)
    else:
        exp_pos = math.exp(margin)
        preference_score = exp_pos / (1.0 + exp_pos)
        saturation = 1.0 / (1.0 + exp_pos)
        loss = -margin + math.log1p(exp_pos)
    return score_w, score_l, margin, preference_score, loss, saturation, beta * saturation
