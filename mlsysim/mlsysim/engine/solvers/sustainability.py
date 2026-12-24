"""How much energy, carbon, and water an ML workload costs, and which choices change them.

Start with FacilityPowerModel. The accelerators draw part of the power that feeds the
computing equipment. Cooling and power delivery add to what the facility draws from the
grid. RunFootprintModel follows those same boundaries over time. Use average device
power for a typical run or rated power to explore a design load.

WaterUseModel and PueRetrofitModel isolate cooling and facility overhead.
EmbodiedPaybackModel and ServiceLifeExtensionModel compare the consequences of replacing
equipment or keeping it longer.

GridPlacementModel compares sites. CarbonPricedPlacementModel asks whether paying for
emissions changes the cheapest site. TemporalShiftModel keeps the site and moves the
start time.

The remaining models explain how much work the fleet does and what each operation costs.
They cover repeated training, development runs, serving traffic, demand growth, and the
energy spent moving data or running parts of a device.
"""

from __future__ import annotations

import math

from typing import Dict, List, Optional

from ..results import (
    CarbonPricedPlacementResult,
    CascadeEnergyResult,
    DataMovementEnergyResult,
    DemandReboundResult,
    DevelopmentSweepResult,
    DutyCycledPowerResult,
    EmbodiedPaybackResult,
    FacilityPowerResult,
    GridPlacementResult,
    PueRetrofitResult,
    RepeatedWorkEnergyResult,
    RunFootprintResult,
    ServiceLifeExtensionResult,
    ServingCrossoverResult,
    TemporalShiftResult,
    WaterUseResult,
)
from ...core._validation import validate_at_least, validate_nonnegative, validate_positive
from ...core.types import Quantity
from ...core.units import Q_ as _Q
from ...physics.quantities import carbon_from_energy
from .base import ForwardModel


_DAY = _Q(1, "day")


def _ratio(a, b) -> float:
    return (a / b).to("").magnitude


def _whole_steps(span, step_h: float, name: str) -> int:
    count = span.m_as("hour") / step_h
    if not math.isfinite(count):
        raise ValueError(f"{name} must be finite")
    if count < -1e-9 or abs(count - round(count)) > 1e-9:
        raise ValueError(f"{name} must be a nonnegative whole number of steps")
    return int(round(count))


class FacilityPowerModel(ForwardModel):
    """Power drawn by accelerators, all IT equipment, and the whole facility.

    **The question.** How much power reaches the facility meter for a given accelerator
    load?

    Multiply the device count by power per device. The IT ratio adds hosts, networking, and
    losses inside the equipment. Power usage effectiveness (PUE) is total facility power
    divided by IT power. Apply it to the entire IT load so cooling also covers the hosts.

    **A worked case.** At 500 W each, 100 devices draw 50 kW. An IT ratio of 1.2 brings the
    load to 60 kW. At a PUE of 1.1 the meter reads 66 kW. This describes one operating
    point. Sizing a connection also requires peak loads and reserve capacity.
    """

    requires = ()
    produces = FacilityPowerResult

    def solve(self, devices: float, device_power: Quantity, it_ratio: float, pue: float) -> FacilityPowerResult:
        """Power drawn by accelerators, all IT equipment, and the whole facility.

        Parameters
        ----------
        devices : float
            Accelerator count, positive and dimensionless.
        device_power : Quantity
            Power per accelerator in watts; nonnegative rated or supplied measured power.
        it_ratio : float
            Dimensionless IT-to-accelerator power ratio, at least one for this boundary.
        pue : float
            Dimensionless facility-to-IT energy ratio, at least one.

        Returns
        -------
        FacilityPowerResult
            Accelerator, IT, facility, support, and facility-overhead powers in MW.

        Notes
        -----
        Equation: P_acc = devices * device_power; P_IT = P_acc * it_ratio; P_facility
        = P_IT * PUE.

        Assumptions: All devices draw the same supplied power; ratios describe nested
        boundaries.
        Excludes: Transient peaks, redundancy margins, and capacity admission.

        References
        ----------
        Derivation: Apply each boundary ratio once; subtract accelerator from IT and
        IT from facility to isolate overhead.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = FacilityPowerModel().solve(2, Q_("100 W"), 1.2, 1.1)
        >>> result.facility_power > result.it_power
        True
        """
        validate_positive(devices, "devices")
        validate_nonnegative(device_power, "device_power")
        validate_at_least(it_ratio, 1.0, "it_ratio")
        validate_at_least(pue, 1.0, "pue")
        acc = (devices * device_power).to("MW")
        it = (acc * it_ratio).to("MW")
        fac = (it * pue).to("MW")
        return FacilityPowerResult(
            accelerator_power=acc,
            it_power=it,
            facility_power=fac,
            support_power=(it - acc).to("MW"),
            overhead_power=(fac - it).to("MW"),
        )


class WaterUseModel(ForwardModel):
    """Liters of water consumed at each site for the same IT energy.

    **The question.** How much water does a run use under different cooling arrangements?

    Water usage effectiveness (WUE) here means liters consumed per unit of IT energy.
    Multiply by the energy used by the computing equipment. Using facility energy would
    count the electricity for cooling in the denominator as well. Check the site's
    definition before comparing it with another site.
    """

    requires = ()
    produces = WaterUseResult

    def solve(self, it_energy: Quantity, wue: Dict[str, Quantity]) -> WaterUseResult:
        """Estimate water consumption at each site for the same IT energy.

        Parameters
        ----------
        it_energy : Quantity
            IT energy in kWh or compatible units; nonnegative.
        wue : Dict[str, Quantity]
            Named water-use factors in liters per kWh of IT energy; nonnegative.

        Returns
        -------
        WaterUseResult
            Mapping of site names to water quantities in liters.

        Notes
        -----
        Equation: water[site] = IT_energy * WUE[site], converted to liters.

        Assumptions: Every WUE uses IT energy as its denominator and remains constant.
        Excludes: Supply-chain water and facility-energy WUE conventions.

        References
        ----------
        Derivation: Multiply liters per IT kWh by IT kWh; the energy unit cancels.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = WaterUseModel().solve(Q_("1 kWh"), {"site": Q_("1 liter/kWh")})
        >>> result.water["site"] == Q_("1 liter")
        True
        """
        return WaterUseResult(water={k: (it_energy * w).to("liter") for k, w in wue.items()})


class RunFootprintModel(ForwardModel):
    """Energy, operational emissions, manufacturing emissions, and water for a training run.

    **The question.** How much of the fleet's environmental cost belongs to this run?

    Device-hours add up the time each accelerator works. Multiply by device power to get
    energy. Apply the IT ratio to include supporting equipment and PUE to include facility
    overhead. The grid supplies the whole facility, while the water rate uses IT energy
    alone.

    Manufacturing emits carbon before training starts. The model spreads that cost evenly
    over each device's service life. It reports both the fleet total and the portion
    assigned to the run. Only that portion enters the run's embodied share.

    **A worked case.** Run the fleet in FacilityPowerModel for 20 hours. Its 2,000
    device-hours use 1.2 MWh of IT energy and 1.32 MWh at the meter. At 300 g/kWh the grid
    accounts for 396 kg of emissions. At 1 liter/kWh the site uses 1,200 liters.
    Manufacturing at 400 kg per device spread over 40,000 hours adds 20 kg to the run.

    A constant grid intensity hides changes during the day. Use TemporalShiftModel when the
    start time matters.
    """

    requires = ()
    produces = RunFootprintResult

    def solve(
        self,
        device_hours: Quantity,
        devices: float,
        device_power: Quantity,
        it_ratio: float,
        pue: float,
        intensities: Dict[str, Quantity],
        embodied_per_device: Quantity,
        service_life: Quantity,
        wue: Optional[Dict[str, Quantity]] = None,
    ) -> RunFootprintResult:
        """Energy, operational emissions, manufacturing emissions, and water for a training run.

        Parameters
        ----------
        device_hours : Quantity
            Nonnegative aggregate accelerator operating time in hours.
        devices : float
            Accelerator count, positive and dimensionless.
        device_power : Quantity
            Power per accelerator in watts; nonnegative rated or supplied measured power.
        it_ratio : float
            Dimensionless IT-to-accelerator power ratio, at least one for this boundary.
        pue : float
            Dimensionless facility-to-IT energy ratio, at least one.
        intensities : Dict[str, Quantity]
            Nonempty mapping of grid names to positive carbon intensities in g/kWh.
        embodied_per_device : Quantity
            Manufacturing carbon per accelerator in kg CO2e; nonnegative.
        service_life : Quantity
            Positive service lifetime in hours or compatible time units.
        wue : Optional[Dict[str, Quantity]]
            Named water-use factors in liters per kWh of IT energy; nonnegative.

        Returns
        -------
        RunFootprintResult
            Power breakdown, duration in hours, energy in MWh, operational and embodied
            carbon in metric tons, embodied fractions, and optional water in liters.
            The embodied fraction is None where total allocated and operational
            carbon are both zero.

        Notes
        -----
        Equation: E_acc = device_hours * device_power; E_IT = E_acc * it_ratio;
        E_facility = E_IT * PUE. Allocated embodied carbon = device_hours *
        embodied_per_device / service_life.

        Assumptions: Device-hours aggregate equal-power accelerators; embodied carbon
        is allocated uniformly over the supplied service life.
        Excludes: Manufacturing timing, retirement credits, and variation of grid
        intensity within the run.

        References
        ----------
        Derivation: Integrate device power over aggregate hours, apply the two
        overhead ratios, and charge manufacturing carbon in proportion to consumed
        service hours.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = RunFootprintModel().solve(Q_("2 hour"),
        ...     2, Q_("100 W"), 1.2, 1.1, {"site": Q_("100 g/kWh")}, Q_("1 kg"), Q_("1 year"))
        >>> result.facility_energy > result.it_energy
        True
        """
        validate_nonnegative(device_hours, "device_hours")
        validate_positive(service_life, "service_life")
        validate_nonnegative(embodied_per_device, "embodied_per_device")
        power = FacilityPowerModel().solve(devices, device_power, it_ratio, pue)
        acc_e = (device_hours * device_power).to("MWh")
        it_e = (acc_e * it_ratio).to("MWh")
        fac_e = (it_e * pue).to("MWh")
        carbon = {k: carbon_from_energy(fac_e, g).to("metric_ton") for k, g in intensities.items()}
        made = (devices * embodied_per_device).to("metric_ton")
        allocated = (device_hours * embodied_per_device / service_life).to("metric_ton")
        share = {k: _ratio(allocated, c + allocated) if c + allocated else None for k, c in carbon.items()}
        water = WaterUseModel().solve(it_e, wue).water if wue else {}
        return RunFootprintResult(
            power=power,
            duration=(device_hours / devices).to("hour"),
            accelerator_energy=acc_e,
            it_energy=it_e,
            facility_energy=fac_e,
            carbon=carbon,
            embodied_manufactured=made,
            embodied_allocated=allocated,
            embodied_share=share,
            water=water,
        )


class PueRetrofitModel(ForwardModel):
    """Facility energy and electricity costs saved by lowering PUE.

    **The question.** How much electricity would better cooling save at the same IT load?

    The IT equipment keeps drawing the same power. Multiply that load by the drop in PUE to
    find the power freed outside the equipment. Over the operating period this gives energy
    saved. Multiply by the electricity price for the bill reduction. Retrofit costs and
    downtime still matter when deciding whether to invest.
    """

    requires = ()
    produces = PueRetrofitResult

    def solve(
        self, it_power: Quantity, pue_before: float, pue_after: float, period: Quantity, electricity_price: Quantity
    ) -> PueRetrofitResult:
        """Facility energy and electricity costs saved by lowering PUE.

        Parameters
        ----------
        it_power : Quantity
            Constant IT load in watts; nonnegative.
        pue_before : float
            Initial dimensionless PUE, at least one.
        pue_after : float
            Replacement dimensionless PUE, at least one.
        period : Quantity
            Duration in hours or compatible time units; nonnegative.
        electricity_price : Quantity
            Energy price in USD/kWh; nonnegative.

        Returns
        -------
        PueRetrofitResult
            Before/after facility powers and saved power in MW, saved energy in MWh, and
            saved electricity cost in USD.

        Notes
        -----
        Equation: saved_power = IT_power * (PUE_before - PUE_after); saved_energy =
        saved_power * period; saved_cost = saved_energy * price.

        Assumptions: IT load and electricity price stay fixed across both PUE cases.
        Excludes: Retrofit capital cost, downtime, and changes in IT demand.

        References
        ----------
        Derivation: Subtract the facility-power products before integrating over the
        period; price only the energy difference.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = PueRetrofitModel().solve(Q_("1 kW"), 1.4, 1.2, Q_("1 day"), Q_("0.1 USD/kWh"))
        >>> result.saved_energy > Q_("0 kWh")
        True
        """
        before = (it_power * pue_before).to("MW")
        after = (it_power * pue_after).to("MW")
        saved = (before - after).to("MW")
        energy = (saved * period).to("MWh")
        return PueRetrofitResult(
            facility_power_before=before,
            facility_power_after=after,
            saved_power=saved,
            saved_energy=energy,
            saved_cost=(energy * electricity_price).to("USD"),
        )


class GridPlacementModel(ForwardModel):
    """Grid emissions before and after a reduction in energy use.

    **The question.** Would moving the run save more carbon than reducing its energy demand?

    Multiply the same facility energy by each grid's emissions per unit of electricity. Then
    reduce each result by the requested fraction. The ratio of highest to lowest intensity
    describes the range of site choices. It assumes the same cooling needs everywhere, which
    can mislead when climates differ.
    """

    requires = ()
    produces = GridPlacementResult

    def solve(self, energy: Quantity, intensities: Dict[str, Quantity], energy_cut: float = 0.0) -> GridPlacementResult:
        """Grid emissions before and after a reduction in energy use.

        Parameters
        ----------
        energy : Quantity
            Facility energy in kWh; nonnegative.
        intensities : Dict[str, Quantity]
            Nonempty mapping of grid names to positive carbon intensities in g/kWh.
        energy_cut : float
            Fractional energy reduction in [0, 1]; default zero.

        Returns
        -------
        GridPlacementResult
            Emissions before and after the cut in metric tons, lowest/highest intensity
            grid names, and their dimensionless intensity ratio.

        Notes
        -----
        Equation: emissions[grid] = energy * intensity[grid]; reduced_emissions =
        emissions * (1 - energy_cut).

        Assumptions: All regions serve identical energy demand and all intensities are
        positive.
        Excludes: Regional latency, electricity cost, marginal dispatch, and placement
        feasibility.

        References
        ----------
        Derivation: Multiplying by the same positive energy preserves the grid ranking. When
        energy use drops to zero, all grids emit equally little even though their intensities
        differ.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = GridPlacementModel().solve(Q_("1 kWh"),
        ...     {"low": Q_("10 g/kWh"), "high": Q_("100 g/kWh")})
        >>> result.lowest == "low"
        True
        """
        emissions = {k: carbon_from_energy(energy, g).to("metric_ton") for k, g in intensities.items()}
        cut = {k: (e * (1 - energy_cut)).to("metric_ton") for k, e in emissions.items()}
        lowest = min(intensities, key=lambda k: intensities[k].to("g/kWh").magnitude)
        highest = max(intensities, key=lambda k: intensities[k].to("g/kWh").magnitude)
        return GridPlacementResult(
            emissions=emissions,
            emissions_after_cut=cut,
            lowest=lowest,
            highest=highest,
            spread=_ratio(intensities[highest], intensities[lowest]),
        )


class EmbodiedPaybackModel(ForwardModel):
    """Time for electricity savings to offset a replacement device's manufacturing emissions.

    **The question.** Will replacing a working device avoid enough emissions before the new
    device retires?

    The old device runs continuously. For the same useful work, the replacement saves a
    fraction of that power on average. Multiply a day's saved energy by grid intensity and
    divide manufacturing emissions by the daily saving.

    A cleaner grid stretches payback because each saved unit of electricity avoids less
    carbon. Idle periods can stretch it further. With no daily saving, a positive
    manufacturing cost never pays back.
    """

    requires = ()
    produces = EmbodiedPaybackResult

    def solve(
        self, embodied: Quantity, device_power: Quantity, saved_fraction: float, intensities: Dict[str, Quantity]
    ) -> EmbodiedPaybackResult:
        """Time for electricity savings to offset a replacement device's manufacturing emissions.

        Parameters
        ----------
        embodied : Quantity
            Replacement manufacturing carbon in kg CO2e; nonnegative.
        device_power : Quantity
            Power per accelerator in watts; nonnegative rated or supplied measured power.
        saved_fraction : float
            Fraction of baseline power avoided, in (0, 1].
        intensities : Dict[str, Quantity]
            Nonempty mapping of grid names to positive carbon intensities in g/kWh.

        Returns
        -------
        EmbodiedPaybackResult
            Saved power in kW, daily energy in kWh, daily avoided carbon in kg, and per-
            grid payback times in days. A zero manufacturing charge is
            recovered immediately. Positive manufacturing carbon with zero
            avoided emissions has infinite payback time.

        Notes
        -----
        Equation: saved_power = device_power * saved_fraction; avoided_carbon_per_day
        = saved_power * one_day * intensity; payback = embodied /
        avoided_carbon_per_day.

        Assumptions: Replacement provides equal useful work continuously; power saving
        and positive grid intensities stay fixed.
        Excludes: Idle periods, changing demand, old-device disposal, and discounting
        future emissions.

        References
        ----------
        Derivation: Divide the one-time manufacturing carbon by avoided carbon per day
        to obtain a carbon-balance time.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = EmbodiedPaybackModel().solve(Q_("1 kg"),
        ...     Q_("1 kW"), 0.5, {"site": Q_("100 g/kWh")})
        >>> result.payback["site"] > Q_("0 day")
        True
        """
        saved_power = (device_power * saved_fraction).to("kW")
        per_day = (saved_power * _DAY).to("kWh")
        avoided = {k: (per_day * g).to("kg") for k, g in intensities.items()}
        embodied_kg = embodied.m_as("kg")
        validate_nonnegative(embodied_kg, "embodied")
        validate_nonnegative(device_power, "device_power")
        payback = {}
        for grid, daily_saving in avoided.items():
            if daily_saving:
                payback[grid] = (embodied / daily_saving * _DAY).to("day")
            else:
                payback[grid] = _Q(0.0 if embodied_kg == 0 else math.inf, "day")
        return EmbodiedPaybackResult(
            saved_power=saved_power, saved_energy_per_day=per_day, avoided_per_day=avoided, payback=payback
        )


class ServiceLifeExtensionModel(ForwardModel):
    """The fractional drop in annual manufacturing emissions allocated to a device.

    **The question.** How does keeping a device longer change its annual carbon charge?

    Spread the same manufacturing emissions over each proposed lifetime. The old lifetime
    divided by the new gives the fraction of the annual charge that remains. Extending service
    from 3 to 4 years cuts the annual charge by 25%. The device still cost the same carbon to
    make, and an older device may use more electricity.
    """

    requires = ()
    produces = ServiceLifeExtensionResult

    def solve(self, short_life: Quantity, long_life: Quantity) -> ServiceLifeExtensionResult:
        """The fractional drop in annual manufacturing emissions allocated to a device.

        Parameters
        ----------
        short_life : Quantity
            Positive original service life in time units.
        long_life : Quantity
            Positive extended service life in compatible time units.

        Returns
        -------
        ServiceLifeExtensionResult
            Dimensionless reduction in annual embodied-carbon allocation.

        Notes
        -----
        Equation: annual_charge_reduction = 1 - short_life / long_life.

        Assumptions: Identical embodied carbon is spread uniformly over either
        positive lifetime.
        Excludes: Replacement operating energy and changes in useful work.

        References
        ----------
        Derivation: Annual charges are C/short and C/long; their relative reduction
        cancels C and equals 1-short/long.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = ServiceLifeExtensionModel().solve(Q_("1 year"), Q_("2 year"))
        >>> result.annual_charge_reduction > 0
        True
        """
        return ServiceLifeExtensionResult(annual_charge_reduction=1 - _ratio(short_life, long_life))


class RepeatedWorkEnergyModel(ForwardModel):
    """Accelerator energy spent repeating work after a rollback.

    **The question.** How much energy does a failure cost if training resumes from an
    earlier checkpoint?

    The fleet repeats the steps since the last usable save. Multiply the time lost by the
    combined device power for each possible rollback. Saving more often shortens that
    interval but also takes time and energy. The estimate omits checkpoint writes and
    recovery reads.
    """

    requires = ()
    produces = RepeatedWorkEnergyResult

    def solve(self, devices: float, device_power: Quantity, rollbacks: Dict[str, Quantity]) -> RepeatedWorkEnergyResult:
        """Accelerator energy spent repeating work after a rollback.

        Parameters
        ----------
        devices : float
            Accelerator count, positive and dimensionless.
        device_power : Quantity
            Power per accelerator in watts; nonnegative rated or supplied measured power.
        rollbacks : Dict[str, Quantity]
            Named nonnegative rollback intervals in time units.

        Returns
        -------
        RepeatedWorkEnergyResult
            Named rollback energy expenditures in MWh.

        Notes
        -----
        Equation: energy[interval] = devices * device_power * rollback_time[interval].

        Assumptions: All devices repeat work at constant supplied power for each
        interval.
        Excludes: Recovery I/O, idle power, and facility overhead.

        References
        ----------
        Derivation: Integrate fleet accelerator power over each repeated-work
        interval.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = RepeatedWorkEnergyModel().solve(2,
        ...     Q_("100 W"), {"short": Q_("1 hour"), "long": Q_("2 hour")})
        >>> result.energy["long"] == 2 * result.energy["short"]
        True
        """
        return RepeatedWorkEnergyResult(
            energy={k: (devices * device_power * t).to("MWh") for k, t in rollbacks.items()}
        )


class ServingCrossoverModel(ForwardModel):
    """Days of serving needed to match a one-time energy cost.

    **The question.** When will answering requests consume as much energy as training?

    Multiply daily requests by energy per request. Divide training energy by that daily
    total. Compare energies that include the same equipment. If servers stay powered between
    requests, counting only active computation can push the estimated crossover too far into
    the future.
    """

    requires = ()
    produces = ServingCrossoverResult

    def solve(
        self, one_time_energy: Quantity, requests_per_day: float, energy_per_request: Quantity
    ) -> ServingCrossoverResult:
        """Find when cumulative serving energy matches a one-time cost.

        Parameters
        ----------
        one_time_energy : Quantity
            One-time energy expenditure in joules or compatible units.
        requests_per_day : float
            Positive request count per calendar day, supplied as a scalar.
        energy_per_request : Quantity
            Positive energy per request in joules; request count is dimensionless.

        Returns
        -------
        ServingCrossoverResult
            Daily serving energy in MWh and dimensionless elapsed day count at
            crossover.

        Notes
        -----
        Equation: daily_energy = requests_per_day * energy_per_request; crossover_days
        = one_time_energy / daily_energy.

        Assumptions: Positive constant daily request volume and per-request energy.
        Excludes: Load growth, idle infrastructure, and latency constraints.

        References
        ----------
        Derivation: Divide one-time energy by daily serving energy; each quotient unit
        denotes one day of demand.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = ServingCrossoverModel().solve(Q_("1 kWh"), 100, Q_("1 J"))
        >>> result.crossover_days > 0
        True
        """
        daily = (requests_per_day * energy_per_request).to("MWh")
        return ServingCrossoverResult(daily_energy=daily, crossover_days=_ratio(one_time_energy, daily))


class CascadeEnergyModel(ForwardModel):
    """Mean energy per input and savings from trying a local model first.

    **The question.** How often can the local model ask the cloud for help and still save
    energy?

    Every input runs locally. Only those sent on to the cloud pay for transmission and the
    larger model. To save energy, the fraction handled entirely on the device must exceed local
    energy divided by the cost of a cloud trip (transmission plus processing). That trip must
    cost positive energy for relative savings to be defined. The model cannot tell whether local
    answers meet an accuracy target.
    """

    requires = ()
    produces = CascadeEnergyResult

    def solve(
        self, edge_energy: Quantity, transmit_energy: Quantity, cloud_energy: Quantity, escalation: float
    ) -> CascadeEnergyResult:
        """Mean energy per input and savings from trying a local model first.

        Parameters
        ----------
        edge_energy : Quantity
            Energy spent locally on every input, in joules.
        transmit_energy : Quantity
            Transmission energy for an escalated input, in joules.
        cloud_energy : Quantity
            Cloud processing energy for an escalated input, in joules.
        escalation : float
            Fraction of inputs sent to the cloud, in [0, 1].

        Returns
        -------
        CascadeEnergyResult
            Energy per input in mJ and fractional savings. ``escalated_energy`` averages
            transmission and cloud work over all inputs, including those handled locally.

        Notes
        -----
        Equation: cloud_only = transmit_energy + cloud_energy; mean = edge_energy +
        escalation * cloud_only; saving = 1 - mean / cloud_only.

        Assumptions: Every input pays edge cost; a fixed fraction also pays
        transmission and cloud costs.
        Excludes: Accuracy changes, queueing, retries, and load-dependent power.

        References
        ----------
        Derivation: Use the expectation of a two-branch decision: fixed edge cost plus
        escalation probability times remote cost.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = CascadeEnergyModel().solve(Q_("1 mJ"), Q_("1 mJ"), Q_("10 mJ"), 0.1)
        >>> result.mean_energy < result.cloud_only_energy
        True
        """
        cloud_only = (transmit_energy + cloud_energy).to("mJ")
        escalated = (escalation * cloud_only).to("mJ")
        mean = (edge_energy + escalated).to("mJ")
        return CascadeEnergyResult(
            escalated_energy=escalated,
            mean_energy=mean,
            cloud_only_energy=cloud_only,
            saving=1 - _ratio(mean, cloud_only),
        )


class DutyCycledPowerModel(ForwardModel):
    """Average power of intermittently active stages and the reduction factor.

    **The question.** How much does it help to wake an expensive stage only when needed?

    Each stage contributes its active power times the fraction of time awake. Add those
    contributions and divide the always-on reference power by the sum to get the reduction
    factor. Frequent wakeups can consume enough energy to matter even when active time is
    short. The estimate omits those transitions and power drawn in sleep.
    """

    requires = ()
    produces = DutyCycledPowerResult

    def solve(
        self, powers: Dict[str, Quantity], duty_cycles: Dict[str, float], reference_power: Quantity
    ) -> DutyCycledPowerResult:
        """Average power of intermittently active stages and the reduction factor.

        Parameters
        ----------
        powers : Dict[str, Quantity]
            Nonempty mapping of stage names to nonnegative power quantities.
        duty_cycles : Dict[str, float]
            Active fractions in [0, 1] for every stage. At least one stage must draw power for a
            nonzero fraction of the time or the reduction factor divides by zero.
        reference_power : Quantity
            Positive always-on comparison power in watts.

        Returns
        -------
        DutyCycledPowerResult
            Stage contributions and average power in microwatts, and reference-to-
            average power ratio.

        Notes
        -----
        Equation: average_power = sum(stage_power * stage_duty); reduction =
        reference_power / average_power.

        Assumptions: Stage powers are additive; duty fractions describe the same
        observation window.
        Excludes: Sleep leakage, switching energy, and correlated peak-power
        constraints.

        References
        ----------
        Derivation: Time-averaging each rectangular active-power contribution gives
        power times duty fraction; add the contributions.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = DutyCycledPowerModel().solve({"stage": Q_("10 W")}, {"stage": 0.5}, Q_("10 W"))
        >>> result.average_power == Q_("5 W")
        True
        """
        contributions = {k: (p * duty_cycles[k]).to("uW") for k, p in powers.items()}
        avg = sum(contributions.values(), 0 * contributions[next(iter(contributions))])
        return DutyCycledPowerResult(
            contributions=contributions, average_power=avg.to("uW"),
            # Stages that never run draw nothing.
            reduction=_ratio(reference_power, avg) if avg.magnitude else float("inf"),
        )


class DataMovementEnergyModel(ForwardModel):
    """Energy to fetch a weight and the arithmetic needed to match that cost.

    **The question.** How often must a processor reuse a weight before arithmetic costs as
    much as fetching it?

    Multiply bytes read by energy per byte and operations by energy per floating-point
    operation. Dividing the cost of a byte by the cost of an operation gives the number of
    operations per byte that would spend as much energy as the read.

    Divide that threshold by the current operations per byte to get the batch size at
    balance. This assumes the batch shares a single read. If the weight leaves fast memory
    between uses, the processor pays to fetch it again.
    """

    requires = ()
    produces = DataMovementEnergyResult

    def solve(
        self,
        energy_per_flop: Quantity,
        energy_per_byte: Quantity,
        flops_per_param: float,
        bytes_per_param: Quantity,
        operand_bytes: Quantity,
    ) -> DataMovementEnergyResult:
        """Energy to fetch a weight and the arithmetic needed to match that cost.

        Parameters
        ----------
        energy_per_flop : Quantity
            Positive dynamic arithmetic energy in pJ/flop.
        energy_per_byte : Quantity
            Positive transfer energy in pJ/byte.
        flops_per_param : float
            Positive arithmetic operation count per weight use.
        bytes_per_param : Quantity
            Positive bytes transferred for one weight.
        operand_bytes : Quantity
            Positive bytes transferred for one operand fetch.

        Returns
        -------
        DataMovementEnergyResult
            Compute, transfer, and operand energies in pJ; dimensionless energy ratios;
            arithmetic intensities in FLOP per byte; and a dimensionless balance batch.

        Notes
        -----
        Equation: compute_energy = flops_per_param * energy_per_flop; movement_energy
        = bytes_per_param * energy_per_byte; crossover_intensity = energy_per_byte /
        energy_per_flop.

        Assumptions: The batch shares a single weight read. If each example fetches its own
        copy, batching cannot spread the transfer cost across examples. Energy per operation and
        per byte stays constant.
        Excludes: Caches, static power, communication protocols, and precision-
        dependent kernel effects.

        References
        ----------
        Derivation: Price the operation and byte counts separately; equating their
        energies gives the energy ridge point E_byte/E_flop.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = DataMovementEnergyModel().solve(Q_("1 pJ/flop"),
        ...     Q_("10 pJ/byte"), 2, Q_("2 byte"), Q_("2 byte"))
        >>> result.movement_energy > result.compute_energy
        True
        """
        e_flop = energy_per_flop.to("pJ/flop").magnitude
        e_byte = energy_per_byte.to("pJ/byte").magnitude
        nbytes = bytes_per_param.to("byte").magnitude
        compute = flops_per_param * e_flop
        move = nbytes * e_byte
        operand = operand_bytes.to("byte").magnitude * e_byte
        crossover = e_byte / e_flop
        intensity = flops_per_param / nbytes
        return DataMovementEnergyResult(
            compute_energy=_Q(compute, "pJ"),
            movement_energy=_Q(move, "pJ"),
            movement_share=move / (move + compute),
            movement_over_compute=move / compute,
            intensity=intensity,
            crossover_intensity=crossover,
            balance_batch=crossover / intensity,
            operand_energy=_Q(operand, "pJ"),
            operand_over_flop=operand / e_flop,
        )


class DemandReboundModel(ForwardModel):
    """Change in fleet energy when efficiency and demand change together.

    **The question.** Can more requests erase the savings from a cheaper inference?

    Total energy is energy per request times request count. Multiply the new-to-old ratios
    for those quantities. If the product exceeds unity, the fleet consumes more energy even
    if each request costs less. Supply the traffic change separately. The model cannot
    predict how users respond to lower prices.
    """

    requires = ()
    produces = DemandReboundResult

    def solve(self, per_unit_factor: float, volume_factor: float) -> DemandReboundResult:
        """Change in fleet energy when efficiency and demand change together.

        Parameters
        ----------
        per_unit_factor : float
            Nonnegative new-to-old energy ratio per unit of work.
        volume_factor : float
            Nonnegative new-to-old workload volume ratio.

        Returns
        -------
        DemandReboundResult
            Dimensionless total-energy ratio after both changes.

        Notes
        -----
        Equation: net_factor = per_unit_factor * volume_factor.

        Assumptions: The energy factor describes average energy per unit of work at the new
        volume. Demand can respond to the efficiency gain.
        Excludes: Causal prediction of induced demand and changes in workload mix.

        References
        ----------
        Derivation: Total energy is energy per unit times unit count; dividing new by
        old cancels the baseline units.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = DemandReboundModel().solve(0.5, 2)
        >>> result.net_factor == 1
        True
        """
        return DemandReboundResult(net_factor=per_unit_factor * volume_factor)


class DevelopmentSweepModel(ForwardModel):
    """The cost of a development sweep in units of the final training run.

    **The question.** How much training happens before the final configuration is chosen?

    Express each trial's cost as a fraction of a final run and multiply by the candidate
    count. Many short trials can outweigh the final run, which is outside this total. If
    trials stop at different times, use their mean relative cost.
    """

    requires = ()
    produces = DevelopmentSweepResult

    def solve(self, candidates: float, relative_cost: float) -> DevelopmentSweepResult:
        """The cost of a development sweep in units of the final training run.

        Parameters
        ----------
        candidates : float
            Nonnegative number of development candidates.
        relative_cost : float
            Nonnegative cost per candidate relative to a final run.

        Returns
        -------
        DevelopmentSweepResult
            Dimensionless development cost measured in final-run equivalents.

        Notes
        -----
        Equation: final_run_equivalents = candidates * relative_cost.

        Assumptions: The supplied cost is the mean across the candidates counted.
        Excludes: Shared preprocessing and failed runs omitted from that count.

        References
        ----------
        Derivation: Sum equal candidate costs after normalizing each by final-run
        cost.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = DevelopmentSweepModel().solve(4, 0.5)
        >>> result.final_run_equivalents == 2
        True
        """
        return DevelopmentSweepResult(final_run_equivalents=candidates * relative_cost)


class CarbonPricedPlacementModel(ForwardModel):
    """The cheapest region for a run with and without a price on carbon.

    **The question.** Would charging for emissions change where the fleet should run?

    A region with cheap electricity can lose its advantage if generating that electricity
    emits more carbon. EconomicsModel gives daily IT energy at the supplied fraction of peak
    arithmetic throughput. Divide the run's IT energy by that daily amount to get its
    duration.

    PlacementOptimizer ranks the same regions for that duration with and without the charge.
    This holds throughput constant across sites. Time and money spent relocating data could
    change the winner.
    """

    requires = ("fleet",)
    produces = CarbonPricedPlacementResult

    def solve(
        self, fleet, it_energy: Quantity, regions: List[str], carbon_price_per_ton: float, mfu: float, reference_grid
    ) -> CarbonPricedPlacementResult:
        """The cheapest region for a run with and without a price on carbon.

        Parameters
        ----------
        fleet : object
            Fleet supplying accelerator count, power, price, and environment defaults.
        it_energy : Quantity
            IT energy in kWh or compatible units; nonnegative.
        regions : List[str]
            Nonempty list of registered grid names. An unregistered name raises ``ValueError``.
        carbon_price_per_ton : float
            Nonnegative carbon price in USD per metric ton CO2e.
        mfu : float
            Dimensionless model FLOPs utilization in [0, 1].
        reference_grid : object
            Grid profile used to determine the region-independent IT energy per day.

        Returns
        -------
        CarbonPricedPlacementResult
            Duration in days, chosen regions, and taxed/untaxed objective mappings in
            USD.

        Notes
        -----
        Equation: duration_days = IT_energy / modeled_IT_energy_per_day;
        objective[region] = TCO[region] + carbon_tonnes[region] *
        carbon_price_per_ton.

        Assumptions: EconomicsModel gives region-independent IT energy per day;
        candidates share fleet and MFU.
        Excludes: Region-specific runtime changes, data-transfer bills, and deployment
        eligibility.

        References
        ----------
        Derivation: Convert the fixed IT-energy budget to duration, then enumerate
        EconomicsModel totals with and without the carbon charge.

        Examples
        --------
        >>> from mlsysim import Q_, Systems, Infrastructure
        >>> result = CarbonPricedPlacementModel().solve(Systems.Clusters.Research_256,
        ...     Q_("1 MWh"), ["Quebec"], 100, 0.5, Infrastructure.Grids.Quebec)
        >>> result.best_region == "Quebec"
        True
        """
        from .economics import EconomicsModel, PlacementOptimizer

        validate_nonnegative(it_energy, "it_energy")
        per_day = EconomicsModel().solve(fleet, duration_days=1, grid=reference_grid, mfu=mfu).it_energy_kwh.to("MWh")
        if not per_day and it_energy:
            raise ValueError("A positive IT energy budget requires positive fleet power")
        days = _ratio(it_energy, per_day) if per_day else 0.0
        opt = PlacementOptimizer()
        taxed = opt.solve(fleet, duration_days=days, regions=regions, carbon_tax_per_ton=carbon_price_per_ton, mfu=mfu)
        untaxed = opt.solve(fleet, duration_days=days, regions=regions, carbon_tax_per_ton=0.0, mfu=mfu)
        return CarbonPricedPlacementResult(
            duration_days=days,
            best_region=taxed.best_region,
            best_region_untaxed=untaxed.best_region,
            objective_value=taxed.objective_value,
            objective={c["region"]: c["objective"] for c in taxed.top_candidates},
            objective_untaxed={c["region"]: c["objective"] for c in untaxed.top_candidates},
        )


class TemporalShiftModel(ForwardModel):
    """The start time that minimizes a run's emissions while meeting its deadline.

    **The question.** Is it worth waiting for cleaner electricity if the machines draw power
    while they wait?

    Try every start the deadline allows. The fleet needs capacity throughout the run.
    Multiply energy in each time step by that step's grid intensity and add the emissions. A
    delayed start also pays for standby during the wait and any energy spent arranging the
    delay at release. The earliest feasible start wins a tie.

    **A worked case.** A 10 kW job needs 1 hour. Grid intensity stays at 500 g/kWh for 2
    hours and then falls to 100 g/kWh. Starting now emits 5 kg. Waiting 2 hours at 1 kW
    emits 1 kg on standby and the run emits another 1 kg. With no other delay cost, waiting
    saves 3 kg.

    The calculation takes the forecast as given. If the fleet cannot start now, the
    immediate run is only a comparison and the best available start can emit more.
    """

    requires = ()
    produces = TemporalShiftResult

    def solve(
        self,
        intensities: List[Quantity],
        power: Quantity,
        duration: Quantity,
        slack: Quantity,
        step: Optional[Quantity] = None,
        deferral_energy: Optional[Quantity] = None,
        standby_power: Optional[Quantity] = None,
        capacity_available: Optional[List[bool]] = None,
    ) -> TemporalShiftResult:
        """The start time that minimizes a run's emissions while meeting its deadline.

        Parameters
        ----------
        intensities : List[Quantity]
            Carbon intensity per step, in g/kWh or compatible units, starting at the
            run's release; finite and nonnegative; must cover ``duration + slack``.
            Average or marginal intensity is the caller's choice.
        power : Quantity
            Facility power while the run executes (IT power times PUE), in kW or
            compatible units; finite and nonnegative.
        duration : Quantity
            Run duration; a positive whole number of steps.
        slack : Quantity
            The run must finish by release + duration + slack; a nonnegative whole
            number of steps. Zero forces an immediate start.
        step : Quantity, optional
            Length of one signal step; default one hour.
        deferral_energy : Quantity, optional
            One-time extra energy caused by deferring, such as restaging input data, in
            kWh or compatible units; finite and nonnegative; default zero.
        standby_power : Quantity, optional
            Extra power drawn while waiting, such as reserved capacity kept powered, in kW
            or compatible units; finite and nonnegative; default zero. Use zero if the
            hardware draws that power either way.
        capacity_available : List[bool], optional
            Per-step bool: True if capacity is free. A start is feasible only if every
            step it occupies is free. Non-bool values are rejected. Default: all free.

        Returns
        -------
        TemporalShiftResult
            Chosen start and completion time; start-now, run, overhead, and net emissions
            in kg CO2e; net saving and saving fraction (None if start-now emits nothing);
            net emissions per candidate start (None if infeasible); and the shortest
            wait that saves carbon (None if none does).

        Notes
        -----
        Equation: with n run steps, step energy E = power * step, and candidate wait k
        in {0, ..., slack/step}, run(k) = sum over t from k to k+n-1 of E * CI[t];
        overhead(0) = 0 and, for k > 0, overhead(k) = deferral_energy * CI[0] + sum
        over t from 0 to k-1 of standby_power * step * CI[t]; net(k) = run(k) +
        overhead(k). Among starts with capacity in steps k to k+n-1, the chosen wait
        minimizes net(k), taking the earliest wait on ties, and net_saving = net(0) -
        min net(k). If start-now has no capacity, net(0) is hypothetical
        (immediate_feasible is False) and net_saving can be negative.

        Assumptions: The run is non-preemptive and contiguous; power is constant;
        intensity is uniform within each step; deferral energy is drawn at release.
        Excludes: Pausing or migrating a started run, partial capacity, forecast
        error, runtime changes from moving the run, failures, and penalties other
        than the hard deadline.

        References
        ----------
        Derivation: Emissions are energy times intensity summed per step; checking every
        feasible start gives the exact minimum. Related work: Radovanovic et al.,
        Carbon-Aware Computing for Datacenters, https://arxiv.org/abs/2106.11750.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> signal = [Q_(500, "g/kWh"), Q_(500, "g/kWh"), Q_(100, "g/kWh")]
        >>> result = TemporalShiftModel().solve(signal, Q_("10 kW"), Q_("1 hour"), Q_("2 hour"))
        >>> result.best_start.m_as("hour"), result.net_saving.m_as("kg")
        (2.0, 4.0)
        """
        step = _Q(1, "hour") if step is None else step
        deferral_energy = _Q(0, "kWh") if deferral_energy is None else deferral_energy
        standby_power = _Q(0, "kW") if standby_power is None else standby_power

        step_h = step.m_as("hour")
        if not math.isfinite(step_h) or step_h <= 0:
            raise ValueError("step must be finite and positive")
        n = _whole_steps(duration, step_h, "duration")
        max_wait = _whole_steps(slack, step_h, "slack")
        if n == 0:
            raise ValueError("duration must be at least one step")

        run_kwh = power.m_as("kW") * step_h
        standby_kwh = standby_power.m_as("kW") * step_h
        deferral_kwh = deferral_energy.m_as("kWh")
        if not all(math.isfinite(v) and v >= 0 for v in (run_kwh, standby_kwh, deferral_kwh)):
            raise ValueError("power, deferral_energy, and standby_power must be finite and nonnegative")

        ci = [x.m_as("g/kWh") for x in intensities]
        if not all(math.isfinite(c) and c >= 0 for c in ci):
            raise ValueError("carbon intensities must be finite and nonnegative")
        if len(ci) < n + max_wait:
            raise ValueError("intensity signal must cover duration + slack")

        free = [True] * len(ci) if capacity_available is None else list(capacity_available)
        if len(free) < n + max_wait:
            raise ValueError("capacity_available must cover duration + slack")
        if not all(type(f) is bool for f in free[: n + max_wait]):
            raise ValueError("capacity_available entries must be bool (True or False)")

        # Charge standby only for steps before k. The device starts working in step k.
        run_g, wait_g, ok = [], [], []
        waited = 0.0  # sum of intensities over the steps spent waiting
        for k in range(max_wait + 1):
            run_g.append(run_kwh * sum(ci[k : k + n]))
            wait_g.append(0.0 if k == 0 else deferral_kwh * ci[0] + standby_kwh * waited)
            ok.append(all(free[k : k + n]))
            waited += ci[k]
        net_g = [r + w for r, w in zip(run_g, wait_g)]

        if not any(ok):
            raise ValueError("no start within the deadline has capacity available for the whole run")
        if not all(math.isfinite(v) for v in net_g):
            raise ValueError("emissions overflowed; inputs are outside the supported numeric range")

        now = net_g[0]
        best = min((k for k in range(max_wait + 1) if ok[k]), key=lambda k: (net_g[k], k))
        first_gain = next((k for k in range(1, max_wait + 1) if ok[k] and net_g[k] < now), None)
        best_start = (float(best) * step).to("hour")

        return TemporalShiftResult(
            immediate_emissions=_Q(now, "g").to("kg"),
            immediate_feasible=ok[0],
            best_start=best_start,
            expected_completion=(best_start + duration).to("hour"),
            best_run_emissions=_Q(run_g[best], "g").to("kg"),
            shift_overhead_emissions=_Q(wait_g[best], "g").to("kg"),
            best_net_emissions=_Q(net_g[best], "g").to("kg"),
            net_saving=_Q(now - net_g[best], "g").to("kg"),
            saving_fraction=(now - net_g[best]) / now if now > 0 else None,
            shifted=best > 0,
            candidate_starts=sum(ok),
            net_emissions_by_start=[_Q(v, "g").to("kg") if f else None for v, f in zip(net_g, ok)],
            min_beneficial_wait=None if first_gain is None else (float(first_gain) * step).to("hour"),
        )
