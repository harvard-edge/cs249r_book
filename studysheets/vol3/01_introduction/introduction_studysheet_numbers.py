"""Numbers for the Introduction study sheet (Volume III, Chapter 1).

Every value the sheet prints is computed here from mlsysim and the chapter's recorded repair run, as in
the chapter's LEGO cells (HorizonCompounding, CostPerAccepted, RepairTrajectoryContext), and written as
\\setnum{key}{value} to introduction_studysheet_numbers.tex next to this file.
Inputs the sheet chooses for its own questions are marked ASSUMED.
A printed result is computed from the rounded values the sheet prints beside it, and checked
against the unrounded model value.
"""
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from mlsysim import Scenarios as SC
from mlsysim import load_series
from mlsysim.fmt import check


def fx(x, nd):
    """Round half up, as a reader would, and format with nd decimals."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(round(x, 9))).quantize(q, rounding=ROUND_HALF_UP))   # round(.., 9) drops float noise


def r(x, nd):
    return float(fx(x, nd))


def pct(x, nd=0):
    return fx(x * 100, nd)


def near(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


def numbers() -> dict:
    n = {}

    # ---- Front: horizon compounding (chapter: HorizonCompounding, Scenarios.UncheckedRepairHorizon)
    hz = SC.UncheckedRepairHorizon
    check(hz.extended_horizon == 200, "The study sheet plots the horizon through 200 turns")
    hres = hz.result
    step_ok, h_short, h_long = hz.step_success, hz.short_horizon, hz.long_horizon
    p_short, p_long = hres.success[h_short], hres.success[h_long]
    near(p_short, step_ok ** h_short, 1e-12)
    near(p_long, step_ok ** h_long, 1e-12)
    n.update(stepok=pct(step_ok), hshort=f"{h_short}", hlong=f"{h_long}",
             pshort=pct(p_short, 1), plong=pct(p_long, 1),
             lnstep=f"{math.log(step_ok):.7f}")                       # for the plotted curve only

    # ---- Worked example: cheaper tokens or more acceptances (chapter: CostPerAccepted, nbk-01-cost-per-accepted)
    cs = SC.RepairAttemptCostLevers
    cres = cs.result
    c_model = cs.model_cost.to("USD").magnitude
    c_other = cs.other_cost.to("USD").magnitude
    p_acc, cut, p_better = cs.acceptance, cs.token_price_cut, cs.improved_acceptance
    c_attempt = r(c_model + c_other, 2)
    near(c_attempt, cres.attempt_cost, 1e-9)
    attempts = 1 / p_acc
    c_eff = c_attempt / p_acc
    near(c_eff, cres.cost_per_accepted, 1e-9)
    check(cut == 0.5, "The study sheet describes half-price tokens")
    c_cheap = r(c_model * (1 - cut) + c_other, 2)
    near(c_cheap, cres.cheaper_attempt_cost, 1e-9)
    c_eff_cheap = c_cheap / p_acc
    near(c_eff_cheap, cres.cost_per_accepted_cheaper_tokens, 1e-9)
    c_eff_better = c_attempt / p_better
    near(c_eff_better, cres.cost_per_accepted_improved, 1e-9)
    share = r(c_model / c_attempt, 2)                                # printed tokens' share, 2 places
    p_be = p_acc / (1 - cut * share)
    near(p_be, cres.break_even_acceptance, 0.001)
    p_be = c_attempt / r(c_eff_cheap, 2)                             # as the sheet computes it: printed $2.10 / $3.63
    near(p_be, cres.break_even_acceptance, 0.005)
    assert c_eff_better < c_eff_cheap < c_eff
    n.update(cmodel=fx(c_model, 2), cother=fx(c_other, 2), cattempt=fx(c_attempt, 2), pacc=pct(p_acc),
             paccfrac=fx(p_acc, 2), attempts=fx(attempts, 1), ceff=fx(c_eff, 2),
             cheapmodel=fx(c_model * (1 - cut), 2), ccheap=fx(c_cheap, 2), ceffcheap=fx(c_eff_cheap, 2),
             pbetter=pct(p_better), pbetterfrac=fx(p_better, 2), ceffbetter=fx(c_eff_better, 2),
             pbreakeven=pct(p_be))

    # ---- Your turn. ASSUMED: a sealed-test stage adds $0.60 per attempt and raises acceptance to 50 percent
    add, p_mech = 0.60, 0.50
    c_mech = r(c_attempt + add, 2)
    c_eff_mech = c_mech / p_mech
    p_need = c_mech / r(c_eff, 2)                                    # acceptance at which C'/p' equals C/p
    assert c_eff_mech > c_eff and p_need > p_mech
    n.update(mechadd=fx(add, 2), pmech=pct(p_mech), pmechfrac=fx(p_mech, 2), cmech=fx(c_mech, 2),
             ceffmech=fx(c_eff_mech, 2), pneedfrac=fx(p_need, 3))

    # ---- Mistakes: trusting the model's report (chapter's fallacy)
    n.update(wrongshare=pct(1 - r(p_long, 3)))                       # share of trusted acceptances that are wrong

    # ---- Mistake: a larger window (chapter: RepairTrajectoryContext, one recorded repair run)
    rows = load_series("vol3/01_introduction/data/swe_bench_verified_mini_v1_sonnet4_django_12050_calls.csv").entries
    sent, distinct = int(rows[-1]["cum_sent_chars"]), int(rows[-1]["cum_new_chars"])
    check(sent == sum(int(row["context_chars"]) for row in rows), "The total sent sums the context of every call")
    n.update(reccalls=f"{len(rows)}", recsent=f"{sent:,}", recdistinct=f"{distinct:,}", recratio=fx(sent / distinct, 1))

    # ---- Check yourself
    # Q1 ASSUMED: 97 percent per step, horizons of 25 and 50 turns, a target of 80 percent at 25 turns
    q_ok, q_h, q_h2, q_target = 0.97, 25, 50, 0.80
    q_p = q_ok ** q_h
    q_p2 = q_ok ** q_h2
    near(q_p2, q_p ** 2, 1e-12)
    q_eps = 1 - q_target ** (1 / q_h)
    n.update(qok=pct(q_ok), qokfrac=fx(q_ok, 2), qh=f"{q_h}", qhtwo=f"{q_h2}", qtarget=pct(q_target),
             qtargetfrac=fx(q_target, 1), qp=pct(q_p), qpfrac=fx(q_p, 3), qptwo=pct(q_p2),
             qeps=pct(q_eps, 2), qepsh=fx(-math.log(q_target), 3))

    # Q2: exposure levels, as the chapter assigns them to the support agent (lhs-vol3-support-agent); labels, not results
    n.update(alookup="0", ahold="2", arefund="3", schat="1", srecords="3")

    # Q4 ASSUMED: acceptance 30 percent per attempt, a budget of 4 attempts
    q_pa, q_k = 0.30, 4
    q_any = 1 - (1 - q_pa) ** q_k
    n.update(qpa=pct(q_pa), qmiss=fx(1 - q_pa, 1), qk=f"{q_k}", qallfail=fx((1 - q_pa) ** q_k, 2), qany=pct(q_any))
    return n


if __name__ == "__main__":
    out = Path(__file__).with_suffix(".tex")
    out.write_text("% generated by " + Path(__file__).name + "; do not edit\n"
                   + "".join(f"\\setnum{{{k}}}{{{v}}}\n" for k, v in numbers().items()))
    print(out)
