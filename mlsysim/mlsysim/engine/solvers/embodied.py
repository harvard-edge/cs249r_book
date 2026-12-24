"""How far a moving machine travels before it stops and how long its controls need power.

Start with ``StoppingBudgetModel``. A machine keeps moving while its controller decides to
brake. The brakes then need distance to bring it to rest.

- ``TractionLossModel`` checks whether the floor can supply the assumed braking force.
- ``TakeoverBudgetModel`` spends part of the remaining distance waiting for an operator.
- ``OnsetTrialModel`` compares a trial with time and distance limits.
- ``RailHoldUpModel`` checks whether power lasts until the holding brake engages.
- ``ShieldCoverageBillModel`` estimates the testing needed to support a hazard rate claim.

Import the models from ``mlsysim.solvers``. These calculations test stated assumptions. They
cannot certify a machine.
"""

from __future__ import annotations

import math
from typing import Optional

from ..results import StoppingBudgetResult, TakeoverBudgetResult, TractionLossResult
from ..results import ShieldCoverageBillResult
from ..results import OnsetTrialResult, RailHoldUpResult
from ...core._validation import validate_nonnegative, validate_positive
from ...core.types import Quantity, require_dimensionality
from ...core.units import ureg
from ...physics.drivetrain import calc_required_friction, calc_traction_deceleration_limit
from ...physics.robotics.control import calc_watchdog_lease_bound
from ...physics.robotics.stopping import (
    calc_braking_time,
    calc_max_permitted_velocity,
    calc_scurve_max_permitted_velocity,
    calc_scurve_stop_distance,
    calc_scurve_stop_time,
    calc_stopping_crossover_speed,
    calc_travel_between_speeds,
)
from .base import ForwardModel
from .utils import _time_fraction_seconds
from mlsysim.core._rounding import at_most, same


def _ratio(a, b) -> float:
    return float((a / b).to("").magnitude)


class StoppingBudgetModel(ForwardModel):
    """Stopping distance and the speed or delay that fits the available clearance.

    **The question.** When a hazard appears, is there enough room to stop?

    **The tension.** At constant speed, travel before braking grows in proportion to speed.
    Braking distance grows with its square because the brakes must remove the machine's kinetic
    energy. The crossover speed marks equal distances for constant deceleration.

    **The method.** Speed changes linearly during the delay, so multiply its average by
    the delay. Braking starts at the entry speed even if the recorded speed rose during
    the delay. In that case the model understates braking distance. Constant deceleration
    gives ``v^2 / (2 a)``. Jerk limits how fast acceleration changes. The brakes build
    up and taper off, adding distance. At low speed they start tapering before they
    reach full strength.

    **A worked case.** At 2 m/s the machine travels 0.5 m during a 0.25 s delay. Braking at 2 m/s²
    takes 1 m if it starts at full strength. Limiting jerk to 4 m/s³ adds 0.5 m, bringing the stop
    to 2 m.

    **Clearance.** Add localization, protective and tracking margins. An approaching person also
    closes distance throughout the delay and stop. ``added_delay`` reports extra travel
    separately.

    To find a ceiling, supply clearance and omit the recorded endpoint. For the delay
    ceiling, omit ``approach_speed`` even for a stationary obstacle. Divide the room left
    after margins and braking by speed. A negative result means even immediate braking
    needs too much room. The constant-deceleration speed ceiling also requires positive
    delay. The jerk-limited speed ceiling allows zero delay and an approaching obstacle.
    Check the assumed braking force with ``TractionLossModel``.
    """
    requires = ("speed", "delay", "deceleration")
    produces = StoppingBudgetResult

    def solve(self, speed: Quantity, delay: Quantity, deceleration: Quantity,
              clear_distance: Optional[Quantity] = None,
              speed_at_delay_end: Optional[Quantity] = None,
              loc_margin: Optional[Quantity] = None,
              physical_margin: Optional[Quantity] = None,
              added_delay: Optional[Quantity] = None,
              jerk: Optional[Quantity] = None,
              tracking_bound: Optional[Quantity] = None,
              approach_speed: Optional[Quantity] = None) -> StoppingBudgetResult:
        """Compose delay, braking, and clearance budgets.

        Parameters
        ----------
        speed : Quantity
            Nonnegative entry speed in m/s. At rest the travel ratios and the delay ceiling are None.
        delay : Quantity
            Pre-braking latency in seconds; nonnegative.
        deceleration : Quantity
            Available braking magnitude in m/s**2; positive.
        clear_distance : Optional[Quantity]
            Available clearance in meters; None omits clearance checks.
        speed_at_delay_end : Optional[Quantity]
            Recorded terminal delay speed in m/s. This selects trapezoidal
            travel and omits the constant-speed inverses. None uses entry speed.
        loc_margin : Optional[Quantity]
            Localization allowance in meters; None contributes zero.
        physical_margin : Optional[Quantity]
            Protective allowance in meters; None contributes zero.
        added_delay : Optional[Quantity]
            Extra delay to price as travel, in seconds; None omits that output.
        jerk : Optional[Quantity]
            Positive acceleration slew limit in m/s**3; None uses constant deceleration.
        tracking_bound : Optional[Quantity]
            Tracking inset in meters; None contributes zero.
        approach_speed : Optional[Quantity]
            Closing speed of the other body in m/s; None contributes zero.

        Returns
        -------
        StoppingBudgetResult
            Distances in meters and speed ceilings in m/s. Inputs retain their units.
            ``braking_time`` always assumes constant deceleration. With a jerk limit,
            ``stop_time`` gives the braking duration in milliseconds. With clearance,
            ``fits`` says whether the required distance fits.

        Notes
        -----
        Equation: d_required = (v + v_end) tau / 2 + d_brake + margins + v_approach (tau + t_stop).

        Assumptions: Both profiles brake from entry speed even when the delay endpoint differs.
        Optional jerk selects the S-curve branch.

        Excludes: Terrain changes, controller transients outside the stated delay, and safety
        certification.

        References
        ----------
        Derivation: Distances are integrated over the stated delay and braking profile; inverse
        budgets solve the same distance inequality.

        Examples
        --------
        >>> from mlsysim.engine.solvers.embodied import StoppingBudgetModel
        >>> from mlsysim.core.units import ureg
        >>> r = StoppingBudgetModel().solve(ureg('1 m/s'), ureg('0.1 s'), ureg('1 m/s**2'))
        >>> round(r.stop_distance.m_as('m'), 2)
        0.6
        """
        m = ureg.meter
        end = speed if speed_at_delay_end is None else speed_at_delay_end
        delay_travel = calc_travel_between_speeds(speed, end, delay).to(m)
        braking = (speed ** 2 / (2 * deceleration)).to(m)
        if jerk is None:
            ramp = 0 * m
            stop_time = calc_braking_time(speed, deceleration)
        else:
            ramp = (calc_scurve_stop_distance(speed, deceleration, jerk) - braking).to(m)
            stop_time = calc_scurve_stop_time(speed, deceleration, jerk).to(ureg.millisecond)
        stop = (delay_travel + braking + ramp).to(m)
        loc = 0 * m if loc_margin is None else loc_margin.to(m)
        margin = 0 * m if physical_margin is None else physical_margin.to(m)
        inset = 0 * m if tracking_bound is None else tracking_bound.to(m)
        overhead = (loc + margin).to(m)
        approach = (0 * m if approach_speed is None
                    else (approach_speed * (delay + stop_time)).to(m))
        required = (stop + overhead + inset + approach).to(m)
        delay_positive = delay.to(ureg.second).magnitude > 0
        # A machine at rest needs no distance, and ratios of its two travels are undefined.
        moving = speed.magnitude > 0
        out = dict(
            speed=speed, delay=delay, deceleration=deceleration,
            delay_travel=delay_travel, braking_travel=braking, stop_distance=stop,
            overhead=overhead, required_distance=required,
            braking_time=calc_braking_time(speed, deceleration),
            crossover_speed=calc_stopping_crossover_speed(delay, deceleration),
        )
        if jerk is not None:
            out.update(jerk=jerk, jerk_ramp_travel=ramp, stop_time=stop_time, scurve_travel=(braking + ramp).to(m),
                       jerk_plateau_speed=(deceleration ** 2 / jerk).to(m / ureg.second),
                       ramp_delay=(ramp / speed).to(ureg.millisecond) if moving else None)
        if tracking_bound is not None:
            out["tracking_inset"] = inset
        if approach_speed is not None:
            out["approach_travel"] = approach
        if delay_positive and moving:
            out["braking_over_delay"] = _ratio(braking, delay_travel)
            out["delay_share_of_braking"] = _ratio(delay_travel, braking)
        if clear_distance is not None:
            spare = (clear_distance - required).to(m)
            out.update(clear_distance=clear_distance, spare=spare,
                       fits=at_most(required, clear_distance),
                       clear_over_stop=_ratio(clear_distance, required) if required.magnitude > 0 else None)
        # A recorded endpoint fixes travel along one observed trajectory.
        # Constant-speed inverses solve a different distance equation.
        if clear_distance is not None and speed_at_delay_end is None:
            if jerk is not None:
                out["speed_ceiling"] = calc_scurve_max_permitted_velocity(
                    clear_distance, delay, deceleration, jerk, loc_margin=loc,
                    physical_margin=margin + inset, approach_velocity=approach_speed,
                ).to(m / ureg.second)
            elif delay_positive and approach_speed is None:
                out["speed_ceiling"] = calc_max_permitted_velocity(clear_distance, delay, deceleration,
                                                                   loc_margin=loc,
                                                                   physical_margin=margin + inset)
            room = (clear_distance - overhead - inset).to(m)
            if delay_positive and approach_speed is None:
                out["rigid_speed_ceiling"] = (room / delay).to(m / ureg.second)
            if jerk is not None and approach_speed is None:
                # Above a^2/j the S-curve root solves v^2/(2a) + b v - room = 0 with
                # b = delay + a/(2j): v = a (sqrt(b^2 + 2 room / a) - b).
                if at_most(out["jerk_plateau_speed"], out["speed_ceiling"]):
                    lead = (delay + deceleration / (2 * jerk)).to(ureg.second)
                    out.update(ceiling_lead_time=lead,
                               ceiling_root=((lead ** 2 + 2 * room / deceleration) ** 0.5).to(ureg.second))
            # At rest any delay fits and no braking is needed, so neither limit exists.
            if jerk is not None and approach_speed is None and moving:
                ceiling = ((room - braking - ramp) / speed).to(ureg.millisecond)
                out.update(delay_ceiling=ceiling, delay_spare=(ceiling - delay).to(ureg.millisecond))
            elif jerk is None and approach_speed is None and moving:
                if room > braking:
                    ceiling = calc_watchdog_lease_bound(room, speed, deceleration)["t_total_delay_max"].to(ureg.millisecond)
                else:
                    ceiling = ((room - braking) / speed).to(ureg.millisecond)
                out.update(delay_ceiling=ceiling,
                           delay_spare=(ceiling - delay).to(ureg.millisecond))
            if jerk is not None and approach_speed is None and moving:
                # Weakest deceleration whose S-curve stop still fits, jerk
                # fixed: on the trapezoidal branch v^2/(2a) + v a/(2j) = room - delay travel,
                # i.e. (v/(2j)) a^2 - R a + v^2/2 = 0; the smaller root is the branch where
                # distance falls as a rises. Set only when that root stays trapezoidal (v >= a^2/j).
                brake_room = (room - delay_travel).to(m)
                qa = (speed / (2 * jerk)).to(ureg.second ** 2)
                disc = (brake_room ** 2 - 2 * qa * speed ** 2).to(m ** 2)
                # At the transition the two roots meet; rounding must not lose or split them.
                if same(brake_room ** 2, 2 * qa * speed ** 2):
                    disc = 0 * disc
                if brake_room.magnitude > 0 and disc.magnitude >= 0:
                    a_min = ((brake_room - disc ** 0.5) / (2 * qa)).to(m / ureg.second ** 2)
                    if at_most((a_min ** 2 / jerk).to(m / ureg.second), speed):
                        out.update(braking_room=brake_room, min_deceleration=a_min,
                                   deceleration_shortfall=_ratio(deceleration - a_min, deceleration))
        if added_delay is not None:
            out["added_delay_travel"] = (speed * added_delay).to(m)
        return StoppingBudgetResult(**out)


class TractionLossModel(ForwardModel):
    """The braking limit after a change in floor friction.

    **The question.** Can the wheels still deliver the deceleration used to plan the stop?

    Only the load on the driven wheels contributes to the modeled grip. Multiply that load
    fraction by gravity and the new friction coefficient to get the deceleration ceiling. Compare
    the friction needed for the planned stop with what remains.

    At the grip limit, braking distance grows in inverse proportion to friction. The distance
    ratio applies at that limit on both surfaces. A gentler commanded stop can stay unchanged. The
    calculation leaves out slopes and wheel slip dynamics.
    """
    requires = ("mu_before", "mu_after", "deceleration")
    produces = TractionLossResult

    def solve(self, mu_before: float, mu_after: float, deceleration: Quantity,
              drive_load_share: float = 1.0) -> TractionLossResult:
        """Compare a friction change with required deceleration.

        Parameters
        ----------
        mu_before : float
            Positive dimensionless friction coefficient before the change.
        mu_after : float
            Positive dimensionless friction coefficient after the change.
        deceleration : Quantity
            Available braking magnitude in m/s**2; positive.
        drive_load_share : float
            Fraction of normal load on driven wheels, in (0, 1].

        Returns
        -------
        TractionLossResult
            Dimensionless braking-distance ratio and required friction, acceleration
            ceiling in m/s**2, and a friction-premise comparison.

        Notes
        -----
        Equation: d_after / d_before = mu_before / mu_after; a_max = mu_after g drive_load_share.

        Assumptions: Coulomb friction and unchanged speed and load distribution.

        Excludes: Slip dynamics, slope, tire deformation, and safety certification.

        References
        ----------
        Derivation: The constant-deceleration distance ``v**2/(2 a)`` is inversely proportional to
        friction-limited acceleration.

        Examples
        --------
        >>> from mlsysim.engine.solvers.embodied import TractionLossModel
        >>> from mlsysim.core.units import ureg
        >>> r = TractionLossModel().solve(0.8, 0.4, ureg('1 m/s**2'))
        >>> r.braking_distance_ratio
        2.0
        """
        required = calc_required_friction(deceleration, drive_load_share)
        return TractionLossResult(
            braking_distance_ratio=mu_before / mu_after,
            traction_ceiling=calc_traction_deceleration_limit(mu_after, drive_load_share),
            required_friction=required,
            premise_holds=at_most(required, mu_after),
        )


class TakeoverBudgetModel(ForwardModel):
    """How long a machine can wait for an operator before starting its own stop.

    **The question.** Can the operator respond before the machine uses up its spare clearance?

    The machine keeps moving while the console carries the request and the person responds.
    ``StoppingBudgetModel`` first reserves the machine's own delay, braking distance and margins.
    Divide spare distance by speed to get the latest fallback time. Repeat with the delay from
    dispatch to admission, then compare both stops with and without the operator wait.

    With a timeout and tick supplied, the machine waits at most the available time.
    Only the tick counts round down. Even a zero timeout cannot recover a negative
    margin. A longer manual lease consumes extra distance at the current speed.
    A shorter lease gives that distance back.

    The response time is an input. A typical response cannot establish that slower operators will
    finish in time.
    """
    requires = ("speed", "delay", "deceleration", "clear_distance", "takeover")
    produces = TakeoverBudgetResult

    def solve(self, speed: Quantity, delay: Quantity, deceleration: Quantity, clear_distance: Quantity,
              takeover: Quantity, loc_margin: Optional[Quantity] = None,
              physical_margin: Optional[Quantity] = None, jerk: Optional[Quantity] = None,
              tracking_bound: Optional[Quantity] = None,
              dispatch_to_admission: Optional[Quantity] = None,
              configured_timeout: Optional[Quantity] = None, tick: Optional[Quantity] = None,
              manual_lease: Optional[Quantity] = None,
              chunk_lease: Optional[Quantity] = None) -> TakeoverBudgetResult:
        """Charge takeover latency against the machine stopping reserve.

        Parameters
        ----------
        speed : Quantity
            Entry speed in m/s; positive for inverse budgets.
        delay : Quantity
            Pre-braking latency in seconds; nonnegative.
        deceleration : Quantity
            Available braking magnitude in m/s**2; positive.
        clear_distance : Quantity
            Available clearance in meters.
        takeover : Quantity
            Human response and transport duration in seconds; nonnegative.
        loc_margin : Optional[Quantity]
            Localization allowance in meters; None contributes zero.
        physical_margin : Optional[Quantity]
            Protective allowance in meters; None contributes zero.
        jerk : Optional[Quantity]
            Positive acceleration slew limit in m/s**3; None uses constant deceleration.
        tracking_bound : Optional[Quantity]
            Tracking inset in meters; None contributes zero.
        dispatch_to_admission : Optional[Quantity]
            Additional admission delay in seconds; None contributes zero.
        configured_timeout : Optional[Quantity]
            Nonnegative timeout in seconds. Supply tick with this argument.
        tick : Optional[Quantity]
            Permission tick period in seconds; positive when timeout is supplied.
        manual_lease : Optional[Quantity]
            Nonnegative command lease in seconds. Supply chunk_lease with this argument.
        chunk_lease : Optional[Quantity]
            Nonnegative reference command lease in seconds.

        Returns
        -------
        TakeoverBudgetResult
            Stopping budgets, travel in millimeters, and deadlines, timeouts, and
            time reserves in milliseconds; permission counts are dimensionless.
            A travel-to-spare ratio is None when its denominator is zero.

        Notes
        -----
        Equation: T_latest = (D_clear - overhead - tracking_bound - d_brake) / v - tau; timeout =
        max(0, min(T_configured, T_latest)).

        Assumptions: The same speed, braking profile, and margins apply to all four compared
        budgets. Inputs must leave an available delay_spare on the underlying stopping result.

        Excludes: Human-response distributions, changing approach speed, and safety certification.

        References
        ----------
        Derivation: Subtract the common stopping budget from clearance and convert remaining travel
        into waiting time at entry speed.

        Examples
        --------
        >>> from mlsysim.engine.solvers.embodied import TakeoverBudgetModel
        >>> from mlsysim.core.units import ureg
        >>> r = TakeoverBudgetModel().solve(
        ...     ureg('1 m/s'), ureg('0.1 s'), ureg('1 m/s**2'), ureg('2 m'), ureg('0.2 s'))
        >>> round(r.takeover_travel.m_as('m'), 2)
        0.2
        """
        ms, mm = ureg.millisecond, ureg.millimeter
        da = 0 * ms if dispatch_to_admission is None else dispatch_to_admission.to(ms)
        validate_nonnegative(takeover, "takeover")
        validate_nonnegative(da, "dispatch_to_admission")
        if configured_timeout is not None and tick is None:
            raise ValueError("configured_timeout requires a positive tick")
        if manual_lease is not None and chunk_lease is None:
            raise ValueError("manual_lease requires a reference chunk_lease")
        if tick is not None:
            tick = require_dimensionality(tick, ms, "tick")
            validate_positive(tick, "tick")
        for name, duration in (("configured_timeout", configured_timeout),
                               ("manual_lease", manual_lease), ("chunk_lease", chunk_lease)):
            if duration is not None:
                require_dimensionality(duration, ms, name)
                validate_nonnegative(duration, name)
        stop = StoppingBudgetModel()

        def budget(d):
            return stop.solve(speed, d.to(ms), deceleration, clear_distance, loc_margin=loc_margin,
                              physical_margin=physical_margin, jerk=jerk, tracking_bound=tracking_bound)

        machine = budget(delay)
        machine_da = budget(delay + da)
        with_takeover = budget(delay + takeover)
        with_both = budget(delay + da + takeover)
        deadline = machine.delay_spare.to(ms)
        deadline_da = machine_da.delay_spare.to(ms)
        travel = (speed * takeover).to(mm)
        admission = (speed * da).to(mm)
        after_takeover = (machine.spare - travel).to(mm)
        after_admission = (after_takeover - admission).to(mm)
        out = dict(
            speed=speed, takeover=takeover.to(ms), dispatch_to_admission=da,
            machine=machine, machine_with_dispatch=machine_da,
            with_takeover=with_takeover, with_takeover_and_dispatch=with_both,
            deadline=deadline, deadline_after_admission=deadline_da,
            takeover_travel=travel, admission_travel=admission,
            time_left=(deadline - takeover).to(ms), time_left_after_admission=(deadline_da - takeover).to(ms),
            spare_after_takeover=after_takeover, spare_after_admission=after_admission,
            takeover_over_spare=_ratio(travel, machine.spare) if machine.spare.magnitude else None,
            takeover_over_spare_after_admission=_ratio(travel, machine_da.spare) if machine_da.spare.magnitude else None,
        )
        if manual_lease is not None and chunk_lease is not None:
            extension = (manual_lease - chunk_lease).to(ms)
            extension_travel = (speed * extension).to(mm)
            out.update(lease_extension=extension, lease_extension_travel=extension_travel,
                       spare_after_lease=(after_admission - extension_travel).to(mm))
        if configured_timeout is not None and tick is not None:
            zero = 0 * ms

            def clip(limit):
                t = min(configured_timeout.to(ms), limit)
                return max(zero, t).to(ms)

            def ticks(t):
                return _time_fraction_seconds(t) // _time_fraction_seconds(tick)

            t_cfg, t_cfg_da = clip(deadline), clip(deadline_da)
            out.update(configured_timeout=configured_timeout.to(ms), timeout=t_cfg, timeout_ticks=ticks(t_cfg),
                       timeout_after_admission=t_cfg_da, timeout_ticks_after_admission=ticks(t_cfg_da))
        return TakeoverBudgetResult(**out)


class OnsetTrialModel(ForwardModel):
    """Time and distance margins for a single braking trial.

    **The question.** Did braking begin on time and did the machine stop within the travel limit?

    Multiply the observed delay by speed and add the supplied braking distance. Subtract onset and
    total travel from their respective limits. Divide each margin by its own limit to compare them
    without mixing seconds and meters. Both tests must pass.

    The braking distance stays the same as onset changes. If a late start also changes speed,
    supply a braking profile appropriate to the trial. One pass gives no failure rate.
    """
    requires = ("onset",)
    produces = OnsetTrialResult

    def solve(self, onset_bound: Quantity, onset: Quantity, speed: Quantity, resident_stop: Quantity,
              travel_bound: Quantity, stop_time: Quantity) -> OnsetTrialResult:
        """Score one observed onset against precommitted bounds.

        Parameters
        ----------
        onset_bound : Quantity
            Positive permitted onset delay in seconds, fixed before scoring.
        onset : Quantity
            Observed powered-braking onset in seconds after the reference event.
        speed : Quantity
            Speed in m/s, held constant from the reference event until braking starts.
        resident_stop : Quantity
            Braking travel after onset in meters; nonnegative.
        travel_bound : Quantity
            Positive allowed total travel in meters, fixed before scoring.
        stop_time : Quantity
            Braking duration after onset in seconds; nonnegative.

        Returns
        -------
        OnsetTrialResult
            Onset/time margins in milliseconds, travel margins in millimeters,
            normalized margins, and the conjunction of the two bound checks.

        Notes
        -----
        Equation: travel = speed onset + resident_stop; passes = (onset <= onset_bound) and (travel
        <= travel_bound).

        Assumptions: The observed and reference cases share the resident braking profile; the two
        bounds are fixed externally.

        Excludes: Statistical confidence across trials and any inference of certified safety.

        References
        ----------
        Derivation: Each signed margin subtracts the observed quantity from its precommitted bound;
        normalized margins divide by that same bound.

        Examples
        --------
        >>> from mlsysim.engine.solvers.embodied import OnsetTrialModel
        >>> from mlsysim.core.units import ureg
        >>> r = OnsetTrialModel().solve(
        ...     ureg('0.2 s'), ureg('0.1 s'), ureg('1 m/s'), ureg('0.5 m'),
        ...     ureg('1 m'), ureg('1 s'))
        >>> r.passes
        True
        """
        ms, mm = ureg.millisecond, ureg.millimeter
        onset_margin = (onset_bound - onset).to(ms)
        travel = (speed * onset + resident_stop).to(mm)
        distance_margin = (travel_bound - travel).to(mm)
        return OnsetTrialResult(
            onset_bound=onset_bound.to(ms), onset=onset.to(ms), onset_margin=onset_margin,
            extra_travel=(speed * (onset - onset_bound)).to(mm), travel=travel,
            travel_bound=travel_bound.to(mm), distance_margin=distance_margin,
            onset_margin_normalized=_ratio(onset_margin, onset_bound),
            distance_margin_normalized=_ratio(distance_margin, travel_bound),
            rest_time=(onset + stop_time).to(ms), rest_time_bound=(onset_bound + stop_time).to(ms),
            passes=at_most(onset, onset_bound) and at_most(travel, travel_bound),
        )


class RailHoldUpModel(ForwardModel):
    """How long backup power lasts beyond holding brake engagement.

    **The question.** Will the power rail stay live until the machine can hold still without
    power?

    After the loss of power is signaled, the controller needs time to start powered braking. Add
    the S-curve stop and the time for the holding brake to engage. Subtract that sum from the time
    the capacitor can keep the rail live.

    The terms ``v/a`` and ``a/j`` sum to the braking time only when the machine reaches the
    requested deceleration. At low speed it starts easing off sooner. Use ``stop_time`` for either
    case. The caller supplies the available time, so a change in electrical load needs a new
    estimate.
    """
    requires = ("holdup",)
    produces = RailHoldUpResult

    def solve(self, flag_path: Quantity, speed: Quantity, deceleration: Quantity, jerk: Quantity,
              engage: Quantity, holdup: Quantity) -> RailHoldUpResult:
        """Compare rail hold-up time with the protective stop duration.

        Parameters
        ----------
        flag_path : Quantity
            Loss-of-feed flag to brake-onset latency in seconds.
        speed : Quantity
            Speed in m/s when powered braking begins.
        deceleration : Quantity
            Available braking magnitude in m/s**2; positive.
        jerk : Quantity
            Positive acceleration slew limit in m/s**3; required.
        engage : Quantity
            Holding-brake engagement duration in seconds.
        holdup : Quantity
            Available rail hold-up duration in seconds.

        Returns
        -------
        RailHoldUpResult
            Computed times and margin in milliseconds. The input holdup keeps its units.
            A negative margin means the stated supply duration is insufficient.

        Notes
        -----
        Equation: t_set = flag_path + t_scurve + engage; margin = holdup - t_set.

        Assumptions: Serial flag, stopping, and engagement phases; the supplied jerk and
        deceleration remain available during hold-up.

        Excludes: Rail voltage trajectories, capacitor sizing, and safety certification.

        References
        ----------
        Derivation: Serial response durations add; the S-curve stopping helper supplies the
        powered-stop duration.

        Examples
        --------
        >>> from mlsysim.engine.solvers.embodied import RailHoldUpModel
        >>> from mlsysim.core.units import ureg
        >>> r = RailHoldUpModel().solve(
        ...     ureg('0.1 s'), ureg('1 m/s'), ureg('1 m/s**2'), ureg('2 m/s**3'),
        ...     ureg('0.1 s'), ureg('3 s'))
        >>> r.margin.m_as('s') > 0
        True
        """
        ms = ureg.millisecond
        stop = calc_scurve_stop_time(speed, deceleration, jerk).to(ms)
        t_set = (flag_path + stop + engage).to(ms)
        return RailHoldUpResult(
            flag_path=flag_path.to(ms), speed=speed, velocity_term=(speed / deceleration).to(ms),
            jerk_term=(deceleration / jerk).to(ms), stop_time=stop, engage=engage.to(ms),
            flag_to_set=t_set, holdup=holdup, margin=(holdup - t_set).to(ms),
        )


class ShieldCoverageBillModel(ForwardModel):
    """Fleet hours and shield trials needed to support a target hazard rate.

    **The question.** If the fleet records no hazardous proposals, how much risk could remain?

    A shield checks proposed actions before they reach the machine. More operating hours tighten
    the upper bound on the proposal rate. Greater coverage lets fewer hazardous actions through.
    Neither reduces the supplied rate of failures that defeat both systems.

    **The method.** Under a constant Poisson rate, the probability of seeing no events falls
    exponentially with exposure. Solve for the rate where that probability equals the allowed
    error. Multiply by the fraction the shield misses and add the common cause rate. Working
    backward from the target gives the coverage or fleet days needed.

    Separate trials present known hazards to the shield and require no misses. For a joint claim
    the model splits the allowed error equally between the fleet and shield tests. If the trials
    omit a class of hazards the fleet encounters, their coverage may overstate protection.

    **A worked case.** Use the example below with a target of 0.00014 hazards per hour.
    Taking coverage as given, the upper bound is 0.000125 per hour, so ``meets_target``
    is true. The joint bound is 0.000154 per hour and misses the target. The tighter
    shield test also needs 36 trials without a miss instead of 29.
    """
    requires = ("fleet_units", "cycle_days", "coverage", "target_rate")
    produces = ShieldCoverageBillResult

    def solve(self, fleet_units: int, cycle_days: Quantity, hours_per_day: Quantity, coverage: float,
              common_cause_rate: Quantity, target_rate: Quantity, confidence: float) -> ShieldCoverageBillResult:
        """Compute exposure and coverage requirements for a hazard-rate bound.

        Parameters
        ----------
        fleet_units : int
            Positive number of machines contributing exposure.
        cycle_days : Quantity
            Release-cycle duration in days; positive.
        hours_per_day : Quantity
            Logging rate in hours/day; positive.
        coverage : float
            Hazard rejection fraction in the open interval (0, 1).
        common_cause_rate : Quantity
            Nonnegative common-cause hazard rate in 1/hour.
        target_rate : Quantity
            Target hazard rate in 1/hour, above the common-cause rate.
        confidence : float
            One-sided confidence in (0, 1).

        Returns
        -------
        ShieldCoverageBillResult
            Exposure in hours, rates per hour, campaign days and trial counts.
            ``meets_target`` takes shield coverage as given. For a joint claim, compare
            ``residual_rate_joint`` with ``target_rate``. Each test uses ``joint_confidence``.

        Notes
        -----
        Equation: T = fleet_units cycle_days hours_per_day; lambda_upper = -log(1-confidence)/T;
        lambda_residual = (1-coverage) lambda_upper + common_cause_rate.

        Assumptions: Zero observed hazardous proposals under a stationary Poisson process and
        representative seeded coverage trials. Joint bounds split the error budget equally.

        Excludes: Nonstationary hazards, unmodeled dependence, experimental evidence collection, and
        safety certification.

        References
        ----------
        Derivation: Set the Poisson probability of no proposals, exp(-lambda T), equal
        to the allowed error. Multiply the rate bound by the missed fraction and add
        the common cause rate. At the claimed coverage, the chance of catching every
        independent trial is coverage raised to the trial count. Take the smallest count
        that brings this chance down to the allowed error or below. For the joint bound,
        give each test half the error budget.

        Examples
        --------
        >>> from mlsysim.engine.solvers.embodied import ShieldCoverageBillModel
        >>> from mlsysim.core.units import ureg
        >>> r = ShieldCoverageBillModel().solve(
        ...     10, ureg('30 day'), ureg('8 hour/day'), 0.9, ureg('0 / hour'),
        ...     ureg('0.001 / hour'), 0.95)
        >>> r.exposure.m_as('hour')
        2400.0
        """
        from ...physics.robotics.assurance import (
            calc_empirical_testing_exposure,
            calc_shielded_system_hazard_rate,
            calc_zero_failure_sample_size,
        )
        per_hour = 1 / ureg.hour
        validate_positive(fleet_units, "fleet_units")
        validate_positive(cycle_days, "cycle_days")
        validate_positive(hours_per_day, "hours_per_day")
        validate_nonnegative(common_cause_rate, "common_cause_rate")
        if not 0 < coverage < 1:
            raise ValueError("coverage must be in (0, 1)")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        alpha = 1.0 - confidence
        exposure = (fleet_units * cycle_days * hours_per_day).to(ureg.hour)
        ln_inv = -math.log1p(-confidence)
        upper = (ln_inv / exposure).to(per_hour)
        cc = common_cause_rate.to(per_hour)
        target = target_rate.to(per_hour)
        if target <= cc:
            raise ValueError("target_rate must exceed common_cause_rate")
        # The unmodified proposal bound may already meet the target.
        required_coverage = max(0.0, 1.0 - ((target - cc) / upper).to("").magnitude)
        residual = calc_shielded_system_hazard_rate(upper, coverage, cc)
        limit = ((target - cc) / (1.0 - coverage)).to(per_hour)
        needed = calc_empirical_testing_exposure(limit, confidence=confidence).to(ureg.hour)
        fleet_rate = (fleet_units * hours_per_day).to(ureg.hour / ureg.day)
        days = (needed / fleet_rate).to(ureg.day)
        # Split the allowed error between the fleet bound and the shield trials.
        joint = 1.0 - alpha / 2.0
        ln_inv_half = -math.log(alpha / 2.0)
        upper_joint = (ln_inv_half / exposure).to(per_hour)
        return ShieldCoverageBillResult(
            exposure=exposure, ln_inv_alpha=ln_inv, proposal_rate_upper=upper, residual_rate=residual,
            meets_target=at_most(residual, target), required_coverage=required_coverage,
            proposal_rate_limit=limit, exposure_needed=needed, days_needed=days,
            days_beyond_cycle=(days - cycle_days).to(ureg.day),
            coverage_trials=calc_zero_failure_sample_size(coverage, confidence=confidence),
            joint_confidence=joint,
            coverage_trials_joint=calc_zero_failure_sample_size(coverage, confidence=joint),
            ln_inv_half_alpha=ln_inv_half, proposal_rate_upper_joint=upper_joint,
            residual_rate_joint=calc_shielded_system_hazard_rate(upper_joint, coverage, cc),
        )
