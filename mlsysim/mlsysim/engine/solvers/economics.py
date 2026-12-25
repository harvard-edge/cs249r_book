"""What a fleet run consumes, what it costs and where to run it.

Start with ``SustainabilityModel``. It follows electricity from the chips to the
facility meter. ``EconomicsModel`` prices that electricity and adds the equipment
and maintenance charges for the run. ``PlacementOptimizer`` repeats the calculation
across grids and adds a price for emissions.

``ResponsibleEngineeringModel`` answers a separate planning question. It estimates
how clipping gradients changes training time. To price that time, convert the result
to days and pass the duration to ``EconomicsModel``.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, List, Optional

from ..results import (
    SustainabilityResult,
    EconomicsResult,
    ResponsibleEngineeringResult,
    PlacementOptimizerResult,
)
from ...core.units import Q_, second
from ...infrastructure.registry import Infrastructure
from .. import calibration as cal
from ...core.types import Quantity, require_dimensionality
from ...systems.types import Fleet
from ...infrastructure.types import Datacenter
from .base import BaseOptimizer, ForwardModel


class SustainabilityModel(ForwardModel):
    """
    Electricity, emissions and on-site water use for a fleet run.

    **The question.** How much electricity does the facility buy to run the chips?

    **The method.** Even an idle chip draws power. Add the part that rises with
    compute utilization, then multiply by chip count and time. Power usage effectiveness
    (PUE) tells how much electricity the facility draws per unit used by IT equipment.
    The grid supplies both the chips and their cooling, so both contribute to emissions.

    **A worked case.** Run the research cluster with 256 accelerators for 1 day at full
    utilization. The chips use 4,300.8 kWh. At a PUE of 1.12 the facility buys
    4,816.9 kWh. The on-site water rate uses the smaller figure because it is quoted
    per unit of IT energy.

    **What it leaves out.** Host processors can draw substantial power while feeding
    the chips. They have no separate term here. The model charges any manufacturing
    emissions supplied in full, so counting them again for each job would overstate
    the fleet footprint.

    Literature Source:

    1. Patterson et al. (2021), "Carbon Emissions and Large Neural Network
       Training."
    2. Belkhir & Elmeligi (2018), "Assessing ICT Global Emissions Footprint."
    3. Wu et al. (2022), "Sustainable AI: Environmental Implications,
       Challenges and Opportunities."

    Formula contract:

    - per-device power = idle_fraction * TDP + dynamic_fraction * TDP * MFU.
    - IT energy = device power * accelerator count * duration.
    - facility energy applies PUE; operational carbon applies grid carbon
      intensity to facility energy; water applies on-site WUE to IT energy.
    - IT energy counts the accelerators only. Host processors, memory, storage,
      fans, and network switches are excluded, so a fleet whose servers draw
      well above their accelerators' TDP uses more than this estimate. Compare
      ``fleet.node.max_power`` with the accelerator total to size the gap.
    """

    requires = ("fleet",)
    produces = SustainabilityResult

    def solve(
        self,
        fleet: Fleet,
        duration_days: float,
        datacenter: Optional[Datacenter] = None,
        mfu: float = 1.0,
        embodied_carbon_per_device: float = 0.0,
    ) -> SustainabilityResult:
        """Calculate energy, carbon, and water footprint for a fleet operation.

        Implements the formula contract in the class docstring: per-device
        power is an energy-proportionality model
        (``idle_fraction * TDP + dynamic_fraction * TDP * MFU``), scaled to
        the fleet, integrated over the duration, then taxed by PUE for
        facility energy. Operational carbon applies the regional grid's carbon
        intensity to facility (post-PUE) energy, whereas water applies on-site
        WUE (L / kWh_IT) to pre-PUE IT equipment energy.

        Parameters
        ----------
        fleet : Fleet
            The cluster; supplies accelerator count, per-device TDP, and the
            default datacenter/region when ``datacenter`` is not given. The
            accelerator profile must specify its TDP to estimate energy.
        duration_days : float
            Nonnegative duration in days. Zero days accrues zero operational
            energy. Any supplied embodied carbon is still charged.
        datacenter : Datacenter, optional
            Override for the fleet's datacenter (or a bare GridProfile);
            supplies PUE, carbon intensity, and WUE. Falls back to the fleet
            region and finally to the US average grid.
        mfu : float
            Model FLOPs Utilization in [0, 1]; drives the dynamic-power term.
        embodied_carbon_per_device : float
            Manufacturing/shipping carbon per accelerator in kg CO2e
            (default 0 = operational carbon only).

        Returns
        -------
        SustainabilityResult
            IT and facility energy (kWh), total carbon (kg CO2e, operational
            plus embodied), water usage (liters), and the PUE applied.

        Raises
        ------
        ValueError
            If the accelerator has no TDP, or if duration, power, utilization,
            embodied carbon, or PUE is outside its physical range. An explicit
            zero-watt rating yields zero operational energy.

        Notes
        -----
        Equation: P = TDP * (idle_fraction + dynamic_fraction * MFU); E_IT = P * devices * duration;
        E_facility = PUE * E_IT. Carbon is E_facility * grid intensity plus the full supplied
        embodied amount. Water is ``E_IT * WUE`` (The Green Grid standard: liters per kWh of IT
        equipment energy, matching ``WaterUseModel``).

        Assumptions: Constant utilization, PUE, and regional intensities over the run. Embodied
        carbon is charged fully rather than amortized.
        Excludes: Measured power traces, host power beyond the assumed accelerator-based account,
        off-site source-electricity water (EWIF), and lifetime allocation of embodied carbon.

        References
        ----------
        Derivation: Integrate the assumed idle-plus-utilization power over the fleet
        duration, apply PUE to facility electricity/carbon, and multiply IT energy by
        the regional on-site WUE (L / kWh_IT).

        Examples
        --------
        >>> from mlsysim import Q_, Systems
        >>> result = SustainabilityModel().solve(Systems.Clusters.Research_256, duration_days=1)
        >>> result.total_energy_kwh >= result.it_energy_kwh
        True
        """
        dc = datacenter or fleet.datacenter

        if hasattr(dc, "grid"):
            region = dc.grid
        else:
            region = dc or fleet.region

        if not region:
            from ...infrastructure.registry import Grids

            region = Grids.US_Avg

        from ...core._validation import validate_at_least, validate_nonnegative, validate_range

        validate_nonnegative(duration_days, "duration_days")
        validate_range(mfu, 0.0, 1.0, "mfu")
        validate_nonnegative(embodied_carbon_per_device, "embodied_carbon_per_device")

        duration_hours = duration_days * 24

        base_tdp = fleet.node.accelerator.tdp
        if base_tdp is None:
            raise ValueError(f"Energy estimation requires a TDP for {fleet.node.accelerator.name}")
        validate_nonnegative(base_tdp, "tdp")
        # Only the dynamic portion falls as the chip does less work.
        idle_power = base_tdp * cal.ENERGY_IDLE_FRACTION
        dynamic_power = base_tdp * cal.ENERGY_DYNAMIC_FRACTION * mfu
        effective_power_per_chip = idle_power + dynamic_power
        it_power_w = effective_power_per_chip * fleet.total_accelerators

        it_energy_kwh = (it_power_w * Q_(duration_hours, "hour")).to("kWh")

        pue = getattr(dc, "pue", fleet.effective_pue)
        validate_at_least(pue, 1.0, "pue")
        total_energy_kwh = it_energy_kwh * pue

        # Prefer the grid's own carbon_kg() helper; otherwise apply the raw
        # intensity, with /1000 converting gCO2e/kWh to kgCO2e/kWh.
        carbon_kg = (
            region.carbon_kg(total_energy_kwh.magnitude)
            if hasattr(region, "carbon_kg")
            else total_energy_kwh.magnitude * (region.carbon_intensity_g_kwh / 1000.0)
        )

        if hasattr(dc, "grid") and dc.grid:
            wue = dc.grid.wue
        elif hasattr(dc, "wue"):
            wue = dc.wue
        else:
            wue = region.wue

        # On-site WUE already accounts for cooling per kWh of IT energy.
        water_liters = it_energy_kwh.magnitude * wue

        # Source: Gupta et al. (2022), "ACT: Designing Sustainable Computer Systems
        #         with an Architectural Carbon Modeling Tool"
        n_devices = fleet.total_accelerators
        embodied_kg = embodied_carbon_per_device * n_devices
        total_carbon_kg = carbon_kg + embodied_kg

        return SustainabilityResult(
            it_energy_kwh=it_energy_kwh,
            total_energy_kwh=total_energy_kwh,
            carbon_footprint_kg=total_carbon_kg,
            water_usage_liters=water_liters,
            pue=pue,
            region_name=region.name,
            embodied_carbon_kg=embodied_kg,
        )


class EconomicsModel(ForwardModel):
    """
    The share of equipment cost, maintenance and electricity charged to a run.

    **The question.** What does a short run cost on equipment that lasts for years?

    **The method.** Spread the purchase over its useful life and charge the run for
    the time it occupies the fleet. The annual maintenance rate applies to the full
    purchase price. Both charges continue while the chips sit idle. Electricity follows
    the energy the facility uses.

    **A worked case.** For 1 day at full utilization on the research cluster with
    256 accelerators, the default rates give $5,844.75 for equipment, $876.71 for
    maintenance and $578.03 for power. The total is $7,299.49. Extending the assumed
    equipment life reduces only the first charge.

    **When to check the result.** If the accelerator price is missing, the solver
    warns and counts only electricity. That can make an unpriced fleet look cheaper
    than a priced one.

    Literature Source:

    1. Barroso et al. (2018), "The Datacenter as a Computer: An Introduction
       to the Design of Warehouse-Scale Machines."
    2. Patterson (2004), "Latent Bugs in Common-Case Software." (TCO Foundations)
    3. Meta (2024), "Sustainable AI Infrastructure at Meta Scale."

    Formula contract:

    - energy OpEx delegates to SustainabilityModel so cost, carbon, and water
      share the same PUE and grid assumptions.
    - hardware CapEx = unit cost * accelerator count * infrastructure multiplier.
    - period CapEx uses the amortization window. Maintenance uses the annual rate
      on the full purchase price times the fraction of a year in service.
    """

    requires = ("fleet",)
    produces = EconomicsResult
    _fallacies = {
        "Cheaper hardware is always more cost-effective": "Reality: slower hardware may cost more in electricity and total time than expensive hardware. TCO = CapEx + OpEx; a 2x cheaper GPU that takes 3x longer has higher TCO.",
        "GPU cost is the dominant expense": "Reality: networking, cooling, facility, and staff costs are 50-150% of GPU CapEx. Use infrastructure_multiplier=2.0-2.5 for realistic TCO.",
        "Cloud is always more expensive than on-prem": "Reality: for bursty or short-duration workloads, cloud spot instances can be 3-10x cheaper than amortized on-prem hardware sitting idle.",
    }

    def solve(
        self,
        fleet: Fleet,
        duration_days: float,
        kwh_price: Optional[float] = None,
        datacenter: Optional[Any] = None,
        grid: Optional[Any] = None,
        mfu: float = 1.0,
        amortization_years: float = 3.0,
        infrastructure_multiplier: float = cal.DEFAULT_INFRASTRUCTURE_MULTIPLIER,
    ) -> EconomicsResult:
        """Calculate the TCO for a fleet over a specified duration.

        Parameters
        ----------
        fleet : Fleet
            The hardware cluster configuration.
        duration_days : float
            Operation duration in days.
        kwh_price : float, optional
            Price of electricity per facility kWh, in USD; None uses the registry's
            single default price for every region.
        datacenter : Datacenter, optional
            A specific datacenter profile.
        grid : GridProfile, optional
            A specific grid profile.
        mfu : float, optional
            Model FLOPs Utilization (0.0 to 1.0) impacting energy footprint.
        amortization_years : float, optional
            Straight-line CapEx depreciation horizon (default 3 years). The
            period is charged ``total_capex / amortization_years *
            duration_days / 365``.
        infrastructure_multiplier : float, optional
            Multiplier on accelerator purchases to include other capital costs. It raises both
            depreciation and maintenance. Budget recurring payroll separately.

        Returns
        -------
        EconomicsResult
            Financial metrics including CapEx, OpEx, and total TCO. Energy
            OpEx applies PUE to accelerator power only (see SustainabilityModel);
            host, storage, and network power are excluded.
            Maintenance accrues on FULL CapEx, not the amortized slice.

        Notes
        -----
        Equation: TCO = amortized CapEx + energy OpEx + maintenance. Period CapEx = unit_cost *
        accelerator_count * infrastructure_multiplier * duration_days / (365 * amortization_years).
        Maintenance uses full CapEx; energy uses SustainabilityModel.

        Assumptions: Constant prices and straight-line amortization over a positive horizon;
        missing accelerator price is treated as zero, with a warning and a constraint_trace entry.
        Excludes: Financing, resale, tax, demand charges, and measured fleet billing.

        References
        ----------
        Derivation: Allocate purchase cost uniformly over the amortization horizon,
        charge maintenance on the full asset value, and add energy purchased during
        the period. All cost fields are in USD.

        Examples
        --------
        >>> from mlsysim import Q_, Systems
        >>> result = EconomicsModel().solve(Systems.Clusters.Research_256, duration_days=1)
        >>> result.tco_usd >= result.opex_energy_usd
        True
        """
        from ...core._validation import validate_nonnegative, validate_positive

        validate_positive(amortization_years, "amortization_years")
        validate_nonnegative(infrastructure_multiplier, "infrastructure_multiplier")
        sust_model = SustainabilityModel()
        energy_result = sust_model.solve(fleet, duration_days, datacenter=datacenter or grid, mfu=mfu)

        price = kwh_price
        if price is None:
            # Grid and datacenter profiles carry no electricity price, so every
            # region is billed the registry default unless the caller sets one.
            price = Infrastructure.Pricing.Cloud.ElectricityPerKwh.rate.to("USD/kWh").magnitude
        price_val = price.to("USD/kWh").magnitude if hasattr(price, "to") else float(price)

        opex_energy = energy_result.total_energy_kwh.to("kWh").magnitude * price_val

        trace = None
        unit_cost = fleet.node.accelerator.unit_cost
        if unit_cost is None:
            # Unknown hardware price should not silently inherit an H100 cost.
            # Registries with sourced pricing populate unit_cost explicitly.
            unit_cost = Q_("0 USD")
            missing_price = (
                f"CapEx and maintenance excluded: {fleet.node.accelerator.name} has no unit_cost in the registry."
            )
            trace = [missing_price]
            warnings.warn(f"{missing_price} Set unit_cost to compare its TCO with priced hardware.", stacklevel=2)
        total_capex_hardware = unit_cost.to("USD").magnitude * fleet.total_accelerators
        total_capex = total_capex_hardware * infrastructure_multiplier
        # Amortize CapEx over deployment period (default 3-year depreciation
        # schedule): annual share of the purchase, prorated to the run's days.
        capex_for_period = (total_capex / amortization_years) * (duration_days / 365.0)

        # Maintenance scales with the FULL CapEx (you maintain the whole asset,
        # not the amortized slice), prorated to the period.
        annual_maintenance_ratio = Infrastructure.Pricing.Capital.AnnualMaintenanceRatio.rate
        opex_maintenance = total_capex * annual_maintenance_ratio * (duration_days / 365.0)

        return EconomicsResult(
            constraint_trace=trace,
            capex_usd=capex_for_period,
            opex_energy_usd=opex_energy,
            opex_maintenance_usd=opex_maintenance,
            total_opex_usd=opex_energy + opex_maintenance,
            tco_usd=capex_for_period + opex_energy + opex_maintenance,
            it_energy_kwh=energy_result.it_energy_kwh,
            total_energy_kwh=energy_result.total_energy_kwh,
            carbon_footprint_kg=energy_result.carbon_footprint_kg,
            water_usage_liters=energy_result.water_usage_liters,
            pue=energy_result.pue,
            region_name=energy_result.region_name,
        )


class ResponsibleEngineeringModel(ForwardModel):
    """
    Noise scale, training time with gradient clipping and sampling needs for a rare group.

    **The question.** Which parts of private training change the time per step?

    **The method.** Clipping limits how much each example can change an update.
    The extra work increases step time by the fraction you supply. A tighter privacy
    budget calls for more noise, but the solver holds the step count constant.
    If noise slows learning, reaching the same accuracy may take longer.

    **Sampling is separate.** The reciprocal of a group's share gives the expected
    number of random draws per member of that group. It does not multiply training
    time here. This estimate cannot establish fairness, and the noise approximation
    cannot certify a privacy guarantee.

    Literature Source:

    1. Abadi et al. (2016), "Deep Learning with Differential Privacy."
    2. Anil et al. (2022), "Large-Scale Differentially Private BERT."
    """

    requires = ("base_training_time",)
    produces = ResponsibleEngineeringResult

    def solve(
        self,
        base_training_time: Quantity,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        min_subgroup_prevalence: float = 0.01,
        sample_rate: float = 0.001,
        steps: int = 10000,
        clipping_step_overhead: float = 0.0,
    ) -> ResponsibleEngineeringResult:
        """Calculate DP-SGD Gaussian noise scale, step overhead, and subgroup sampling multiplier.

        Parameters
        ----------
        base_training_time : Quantity
            Positive training duration without DP-SGD per-example clipping (any time unit;
            the returned ``effective_training_time`` preserves this unit).
        epsilon : float, default: 1.0
            Positive differential-privacy budget ``epsilon``; smaller values require a
            larger Gaussian noise multiplier ``sigma``.
        delta : float, default: 1e-5
            Additive allowance in the differential privacy probability bound, strictly between
            zero and one.
        min_subgroup_prevalence : float, default: 0.01
            Population prevalence ``p`` in ``(0, 1]`` of the rarest subgroup.
        sample_rate : float, default: 0.001
            Poisson subsampling rate ``q = L / N`` in ``(0, 1]`` per DP-SGD step.
        steps : int, default: 10000
            Positive count ``T`` of DP-SGD optimization steps.
        clipping_step_overhead : float, default: 0.0
            Nonnegative fractional per-step compute/memory overhead from per-example
            gradient clipping (e.g., ``0.25`` for a 1.25x step-time multiplier; ``0.0``
            when unmeasured). Note that privacy budget ``epsilon`` governs ``sigma``,
            whereas per-step wall-clock overhead comes from per-example clipping kernels.

        Returns
        -------
        ResponsibleEngineeringResult
            Gaussian mechanism noise multiplier ``noise_multiplier``, step-time multiplier
            ``dp_slowdown_factor``, ``effective_training_time``, and subgroup sampling
            multiplier ``additional_data_requirement``.

        Notes
        -----
        Equation: ``sigma = q * sqrt(2 * T * ln(1.25 / delta)) / epsilon``;
        ``dp_slowdown_factor = 1 + clipping_step_overhead``;
        ``effective_training_time = base_training_time * dp_slowdown_factor``;
        ``additional_data_requirement = 1 / min_subgroup_prevalence``.

        Assumptions: The estimate scales Gaussian noise by the sampling fraction and the square
        root of the step count. Use a privacy accountant to check a proposed run. The separate
        sampling estimate assumes independent draws at the given subgroup prevalence.

        Excludes: Tight numerical Renyi-DP / PRV accountant constants, convergence-step
        increases needed to recover utility at high ``sigma``, and measured kernel traces.

        References
        ----------
        Dwork and Roth (2014), "The Algorithmic Foundations of Differential Privacy,"
        Theorem A.1. https://doi.org/10.1561/0400000042 (bibliography key: dwork2014).
        Abadi et al. (2016), "Deep Learning with Differential Privacy," Theorem 1.
        https://doi.org/10.1145/2976749.2978318 (bibliography key: abadi2016).

        Examples
        --------
        >>> from mlsysim import Q_
        >>> result = ResponsibleEngineeringModel().solve(
        ...     Q_("1 hour"), epsilon=1.0, clipping_step_overhead=0.25
        ... )
        >>> result.effective_training_time > Q_("1 hour") and result.noise_multiplier > 0
        True
        """
        from ...core._validation import (
            validate_at_least,
            validate_nonnegative,
            validate_positive,
            validate_range,
        )

        base_training_time = require_dimensionality(
            base_training_time, second, "base_training_time", match_root_units=True
        )
        validate_positive(base_training_time, "base_training_time")
        validate_positive(epsilon, "epsilon")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if not (0.0 < min_subgroup_prevalence <= 1.0):
            raise ValueError(
                f"min_subgroup_prevalence must be in (0, 1], got {min_subgroup_prevalence}"
            )
        if not (0.0 < sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate}")
        validate_at_least(steps, 1, "steps")
        validate_nonnegative(clipping_step_overhead, "clipping_step_overhead")
        validate_range(sample_rate, 1e-12, 1.0, "sample_rate")

        # The approximation scales noise with the square root of the step count.
        noise_multiplier = (
            sample_rate * math.sqrt(2.0 * steps * math.log(1.25 / delta)) / epsilon
        )
        dp_slowdown = 1.0 + clipping_step_overhead
        additional_data_factor = 1.0 / min_subgroup_prevalence
        effective_time = base_training_time * dp_slowdown

        return ResponsibleEngineeringResult(
            dp_slowdown_factor=dp_slowdown,
            effective_training_time=effective_time.to(base_training_time.units),
            additional_data_requirement=additional_data_factor,
            epsilon=epsilon,
            delta=delta,
            min_subgroup_prevalence=min_subgroup_prevalence,
            privacy_cost_ratio=dp_slowdown,
            fairness_data_ratio=additional_data_factor,
            noise_multiplier=noise_multiplier,
        )


class PlacementOptimizer(BaseOptimizer):
    """
    The region with the lowest combined operating, equipment and carbon cost.

    **The question.** Can a cleaner grid justify a higher electricity bill?

    **The method.** Run the same fleet for the same time on each grid. A facility
    that spends more energy on cooling buys more electricity. A cleaner grid emits
    less per unit purchased. Multiply emissions in metric tons by the carbon price
    and add that charge to total ownership cost. The smallest sum wins.

    Every candidate pays the same rate per unit of electricity. Local tariffs could
    reverse the ranking. Check capacity and network latency before moving a job.
    """

    requires = ("fleet", "duration_days")
    produces = PlacementOptimizerResult

    def solve(
        self,
        fleet: Fleet,
        duration_days: float,
        regions: Optional[List[str]] = None,
        carbon_tax_per_ton: float = 100.0,
        mfu: float = 1.0,
    ) -> PlacementOptimizerResult:
        """Determine the datacenter region minimizing TCO plus carbon tax.

        Parameters
        ----------
        fleet : Fleet
            The cluster to place.
        duration_days : float
            Operation duration in days.
        regions : List[str]
            Candidate grid names looked up on ``Infrastructure.Grids``; an
            unknown name raises ValueError. ``None`` tries every registered grid.
        carbon_tax_per_ton : float
            Assumed price in USD per metric ton of CO2e. Set this to the price you want to test.
        mfu : float
            Model FLOPs Utilization in [0, 1]; passed through to the
            energy model.

        Returns
        -------
        PlacementOptimizerResult
            Best region with its TCO (USD), carbon footprint (metric tons),
            PUE, and the full ranked candidate list.

        Notes
        -----
        Equation: objective = TCO_USD + carbon_kg / 1000 * carbon_tax_per_ton. Evaluate
        EconomicsModel independently for each candidate and return the minimum.

        Assumptions: Identical fleet, duration, and MFU across candidates. The candidate list
        defines the search space.
        Excludes: Network latency, data sovereignty, capacity availability, and
        provisioning constraints.

        References
        ----------
        Derivation: Enumerate the supplied regions and minimize the sum of their
        modeled financial cost and carbon mass priced in USD per metric ton. This is
        finite candidate search, not a continuous geographic optimum.

        Examples
        --------
        >>> from mlsysim import Q_, Systems
        >>> result = PlacementOptimizer().solve(
        ...     Systems.Clusters.Research_256, duration_days=1, regions=["Quebec"])
        >>> result.best_region == "Quebec"
        True
        """
        from ...infrastructure.registry import Infrastructure

        if regions is None:
            regions = [name for name in dir(Infrastructure.Grids)
                       if hasattr(getattr(Infrastructure.Grids, name), "carbon_intensity_g_kwh")]
        econ_model = EconomicsModel()

        candidates = []

        for region_name in regions:
            grid = getattr(Infrastructure.Grids, region_name, None)
            if grid is None:
                raise ValueError(f"Unknown region {region_name!r}: not in Infrastructure.Grids.")

            res = econ_model.solve(fleet, duration_days=duration_days, grid=grid, mfu=mfu)

            # The carbon price is per metric ton, while the fleet reports kilograms.
            carbon_tons = res.carbon_footprint_kg / 1000.0  # kg -> metric tons
            total_cost = res.tco_usd + (carbon_tons * carbon_tax_per_ton)

            candidates.append(
                {
                    "region": region_name,
                    "tco": res.tco_usd,
                    "carbon": carbon_tons,
                    "pue": res.pue,
                    "objective": total_cost,
                }
            )

        if not candidates:
            raise ValueError("No valid regions found for optimization.")

        best = min(candidates, key=lambda x: x["objective"])
        top_n = sorted(candidates, key=lambda x: x["objective"])

        return PlacementOptimizerResult(
            objective_value=best["objective"],
            best_config={"region": best["region"]},
            best_region=best["region"],
            lowest_tco=best["tco"],
            carbon_footprint=best["carbon"],
            pue=best["pue"],
            total_searched=len(candidates),
            top_candidates=top_n,
        )


__all__ = [
    "SustainabilityModel",
    "EconomicsModel",
    "ResponsibleEngineeringModel",
    "PlacementOptimizer",
]
