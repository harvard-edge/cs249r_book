"""How a privacy budget limits noise choices and membership tests.

Start with ``calc_laplace_scale`` for a single release. Use ``calc_basic_composition`` for
repeated releases and pass the combined budget to ``calc_membership_tpr_ceiling`` to bound how
often a test can detect a member at a chosen false alarm rate.

``calc_level_bits`` counts the information in a reported choice. Bits alone do not tell you
whether that choice reveals anyone's membership.
"""

from __future__ import annotations

import math


def calc_laplace_scale(sensitivity, epsilon):
    """Calculate the noise scale for a scalar Laplace mechanism.

    Neighboring datasets differ by one protected change, such as adding a person's record.
    The more that change shifts the answer, the easier the datasets are to distinguish.
    Spreading the noise over a wider range makes their output distributions overlap more.

    Parameters
    ----------
    sensitivity : float or Quantity
        Nonnegative global L1 sensitivity of the query, in its output units.
    epsilon : float
        Positive dimensionless pure-differential-privacy budget.

    Returns
    -------
    float or Quantity
        Laplace scale b in the same units as sensitivity; also the expected
        absolute error of one Laplace(0, b) draw.

    Notes
    -----
    Equation: b = sensitivity / epsilon.

    Assumptions: Sensitivity bounds every allowed neighboring-dataset change and
        the mechanism uses independent Laplace noise with this scale.

    Excludes: Sensitivity estimation, noise sampling, and approximate-DP accounting.

    References
    ----------
    Derivation: With zero sensitivity, changing a protected record cannot change the answer, so no
    noise is needed. For positive sensitivity the Laplace density ratio is bounded by
    ``exp(sensitivity/b)``. Setting ``b = sensitivity/epsilon`` bounds it by ``exp(epsilon)``.

    Examples
    --------
    >>> calc_laplace_scale(2, 1)
    2.0
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    return sensitivity / epsilon


def calc_basic_composition(epsilons):
    """Sum pure-DP budgets for sequential releases on the same data.

    An observer can combine evidence across releases. The bounds on likelihood ratios multiply,
    so their logarithms add.

    Parameters
    ----------
    epsilons : iterable of float
        Nonnegative dimensionless privacy budgets for individual releases.

    Returns
    -------
    float
        Dimensionless basic sequential-composition budget; an empty iterable
        returns the additive identity zero.

    Notes
    -----
    Equation: epsilon_total = sum(epsilons).

    Assumptions: Each release satisfies its stated pure-DP guarantee under the same
        neighboring-dataset definition. For adaptive releases, the guarantee must hold for every
        possible history of earlier outputs.

    Excludes: Advanced composition, disjoint-data parallel composition, and delta terms.

    References
    ----------
    Derivation: conditional density-ratio bounds multiply across releases;
        their logarithmic epsilon bounds therefore add.

    Dwork and Roth (2014), "The Algorithmic Foundations of Differential Privacy," Foundations
    and Trends in Theoretical Computer Science 9(3-4),
    https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf, Corollary 3.15; Theorem 3.16 gives
    the form with delta terms (bibliography key: dwork2014).

    Examples
    --------
    >>> round(calc_basic_composition([0.1, 0.2]), 2)
    0.3
    """
    return sum(epsilons)


def calc_membership_tpr_ceiling(fpr, epsilon):
    """Bound membership-test sensitivity under pure differential privacy.

    Privacy limits how much more often a test can say “member” when a record is present. It also
    limits how much more often the test can say “absent” when the record is missing. The tighter
    bound depends on the false alarm rate.

    Parameters
    ----------
    fpr : float
        Membership-test false-positive rate, dimensionless, in [0, 1].
    epsilon : float
        Nonnegative dimensionless pure-DP budget, with delta equal to zero.

    Returns
    -------
    float
        Upper bound on the membership-test true-positive rate, as a fraction.

    Notes
    -----
    Equation: TPR <= ``min(exp(epsilon)*FPR, 1-exp(-epsilon)*(1-FPR))``.

    Assumptions: The member/nonmember hypotheses are neighboring datasets under
        the release's pure-DP definition.

    Excludes: Approximate-DP delta, prior membership probability, and construction
        of an attack achieving the ceiling.

    References
    ----------
    Derivation: apply the DP inequality to the event that a test flags a
        member, then apply the reverse inequality to its complement.

    Examples
    --------
    >>> round(calc_membership_tpr_ceiling(0.1, 0), 2)
    0.1
    """
    # Beyond 700 the first bound is far above 1, and exp would soon overflow.
    return min(math.exp(min(epsilon, 700.0)) * fpr, 1 - math.exp(-epsilon) * (1 - fpr))


def calc_level_bits(levels):
    """Calculate the information in an equiprobable finite choice.

    Each extra bit can double the number of distinguishable choices. The logarithm reverses that
    count.

    Parameters
    ----------
    levels : int
        Positive number of equally likely distinguishable values.

    Returns
    -------
    float
        Shannon information in bits.

    Notes
    -----
    Equation: bits = log2(levels).

    Assumptions: Each level is equally probable and observable without ambiguity.

    Excludes: Nonuniform distributions, side information, and measurement noise.

    References
    ----------
    Derivation: entropy of L equiprobable values is
        ``-sum((1/L)*log2(1/L))`` = log2(L).

    Examples
    --------
    >>> calc_level_bits(8)
    3.0
    """
    return math.log2(levels)
