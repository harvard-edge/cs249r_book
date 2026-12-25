"""What an ML system draws from its battery, its rack and its grid.

Start with ``BatteryBudgetScenario`` to see how time turns power into energy. The inference cases
divide energy among inputs or tokens and compare local work with a radio upload.

The facility cases follow power through racks and cooling to water use and emissions. Other cases
ask how much work failures, development and demand add, and when to move a job or replace hardware.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from ...core._rounding import exceeds
from ...core.types import Quantity
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...systems.types import Fleet
from .base import BaseScenario
from .optimization import SingleNodeInferenceScenario


class PowerTransientScenario(BaseScenario):
    """Accelerators finish communicating and start computing together.

    A quicker rise demands the same extra current in less time. In ``result``, that deepens the
    voltage dip on each board even when the fleet ramp window stays unchanged.

    Notes
    -----
    Equation: ``PowerTransientModel`` computes rail droop in volts and fleet ramp in GW/s. Droop =
    loop inductance × current step / rise time.

    Assumptions: Each board rises linearly to rated power.

    Excludes: Local energy storage and regulator response.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PowerTransientModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.H100BarrierLoadStep
    >>> type(case.result).__name__
    'PowerTransientResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    hardware: HardwareNode
    low_power: Quantity  # communication-phase power per device
    rail_voltage: Quantity  # V
    loop_inductance: Quantity  # pH
    rise_times: Dict[str, Quantity]  # current rise time by case
    n_devices: int  # boards switching together
    ramp_window: Quantity  # μs

    @property
    def result(self):
        """Rail droop in volts and fleet ramp in GW/s.

        Equation: droop = loop inductance × current step / rise time.
        """
        from ..solvers import PowerTransientModel

        return PowerTransientModel().solve(
            self.hardware.tdp,
            self.low_power,
            self.rail_voltage,
            self.loop_inductance,
            self.rise_times,
            self.n_devices,
            self.ramp_window,
        )


class CoolingScenario(BaseScenario):
    """A coolant stream carries heat away from a rack.

    Letting the fluid leave hotter reduces the flow needed for the same load. Compare mass and
    volume flow in ``result`` because the pump moves volume and the heat capacity applies per unit
    mass.

    Notes
    -----
    Equation: ``CoolantFlowModel`` computes coolant demand in kg/s and L/s. Mass flow = heat load /
    (specific heat × temperature rise).

    Assumptions: Fluid properties stay constant.

    Excludes: Boiling and pump losses.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CoolantFlowModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AiRackAirCooling
    >>> type(case.result).__name__
    'CoolantFlowResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    heat_load: Quantity  # kW
    temperature_rise: Quantity  # K
    coolant: str = "air"

    @property
    def result(self):
        """Coolant demand in kg/s and L/s.

        Equation: mass flow = heat load / (specific heat × temperature rise).
        """
        from ..solvers import CoolantFlowModel

        return CoolantFlowModel().solve(self.heat_load, self.temperature_rise, self.coolant)


class OutageScenario(BaseScenario):
    """A rack failure stops a distributed job.

    Only some devices need repairs, but the others wait on the same job. In ``result``, the job cost
    includes that wait. The rollback cases also charge for repeating lost work.

    Notes
    -----
    Equation: ``OutageCostModel`` computes direct and job costs in dollars. Job cost = fleet size ×
    hourly device rate × (repair time + replay time).

    Assumptions: The whole job waits at the same rental rate.

    Excludes: Spare capacity and partial progress.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.OutageCostModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CduOutageTraining10K
    >>> type(case.result).__name__
    'OutageCostResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    failed_devices: int
    fleet: Fleet
    repair_time: Quantity  # h
    device_hour_rate: Quantity  # dollar/h
    rollback_times: Dict[str, Quantity] = {}

    @property
    def result(self):
        """Direct and job costs in dollars.

        Equation: job cost = fleet size × hourly device rate × (repair time + replay time).
        """
        from ..solvers import OutageCostModel

        return OutageCostModel().solve(
            self.failed_devices,
            self.fleet.total_accelerators,
            self.repair_time,
            self.device_hour_rate,
            self.rollback_times,
        )


class BatteryBudgetScenario(BaseScenario):
    """A battery must keep a device running through a shift.

    Higher draw shortens ``runtime`` in inverse proportion. A ``budget_ratio`` above one tells how
    much larger the battery would have to be at that draw.

    Notes
    -----
    Equation: runtime = stored energy / power draw.

    Assumptions: All stored energy is usable at constant power.

    Excludes: Conversion losses and aging.

    References
    ----------
    Derivation: A constant draw consumes the same energy each hour. Divide watt-hours by watts to
    get hours.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.AlwaysOnObjectDetectorPhone
    >>> str(case.runtime)
    '6.35 h'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    battery_energy: Quantity  # Wh
    power_draw: Quantity  # W
    required_runtime: Quantity  # h

    @property
    def runtime(self) -> Quantity:
        """Hours before the battery empties.

        Equation: battery energy / power draw.
        """
        return (self.battery_energy / self.power_draw).to("hour")

    @property
    def required_energy(self) -> Quantity:
        """Energy needed in Wh.

        Equation: power draw × required hours.
        """
        return (self.power_draw * self.required_runtime).to("Wh")

    @property
    def budget_ratio(self) -> float:
        """Required energy as a multiple of stored energy.

        Equation: required energy / stored energy.
        """
        return (self.required_energy / self.battery_energy).to("").magnitude


class ThermalCeilingScenario(BaseScenario):
    """A passively cooled device must sustain a workload after it warms up.

    The device can sustain the reduced draw when ``headroom`` is zero or positive. The time to
    throttle has no bearing on this steady limit.

    Notes
    -----
    Equation: headroom = sustained limit − original power / reduction factor.

    Assumptions: The reduction divides power at the same operating point.

    Excludes: Transient heating and the resulting frame rate.

    References
    ----------
    Derivation: Subtract the reduced load from the power the device can dissipate continuously.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.UnoptimizedVisionModelPhone
    >>> str(case.reduced_power)
    '3.0 W'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    power: Quantity  # W
    reduction_factor: float
    sustained_limit: Quantity  # W
    heating_rate: Quantity  # junction temperature rise at ``power``
    trip_time: Quantity  # s, for comparison only
    trip_temperature: Quantity  # °C, for comparison only
    burst_rate: float  # frames per second before throttling
    throttled_rate: float  # frames per second after

    @property
    def reduced_power(self) -> Quantity:
        """Power after the reduction in watts.

        Equation: original power / reduction factor.
        """
        return (self.power / self.reduction_factor).to("watt")

    @property
    def headroom(self) -> Quantity:
        """Spare cooling capacity in watts, negative for an overload.

        Equation: sustained limit − reduced power.
        """
        return (self.sustained_limit - self.reduced_power).to("watt")


def _energy_per_inference(run: SingleNodeInferenceScenario) -> Quantity:
    """Share the device's batch energy equally among the inferences in that batch."""
    return run.result.energy.to("joule") / run.batch_size


class EnergyPerInferenceScenario(BaseScenario):
    """A batch shares the energy of a device run among its inputs.

    Larger batches spread that bill further, but the batch energy can change too. Use ``span`` to
    compare entries in ``energies`` after checking which components each includes.

    Notes
    -----
    Equation: energy per modeled input = batch energy / batch size.

    Assumptions: Each input receives an equal share of batch energy. A run replaces a supplied value
    with the same name.

    Excludes: Any adjustment for differences in measurement boundaries.

    References
    ----------
    Derivation: Equal shares of the batch energy must add back to the total.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.EnergyPerInferenceTiers
    >>> print(f"{next(iter(case.energies.values())).m_as('microjoule'):.1f} microjoule")
    10.0 microjoule
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    anchors: Dict[str, Quantity]  # supplied energies per input
    runs: Dict[str, SingleNodeInferenceScenario]  # batch runs by device name

    @property
    def energies(self) -> Dict[str, Quantity]:
        """Energy per input in joules for runs and in the supplied units for anchors.

        Equation: start with the supplied entries and replace each modeled entry with batch energy /
        batch size.
        """
        out = dict(self.anchors)  # stated units kept, so ratios stay exact
        out.update({k: _energy_per_inference(s) for k, s in self.runs.items()})
        return out

    def span(self, low: str, high: str) -> float:
        """Energy of the high entry relative to the low entry.

        Equation: high energy / low energy.
        """
        e = self.energies
        return (e[high] / e[low]).to("").magnitude


class OffloadEnergyScenario(BaseScenario):
    """A device can run a model locally or send the input by radio.

    Larger inputs cost more to transmit even when inference costs the same. Compare radio energy
    with the workload’s own estimate in ``ratio_accelerator``. For ``ratio_device``, the engine
    estimates energy from rated power, arithmetic utilization and run time. That rating may cover
    only part of the device.

    Notes
    -----
    Equation: radio energy = payload bytes × energy per byte.

    Assumptions: Each byte costs the same to send.

    Excludes: Radio startup, replies and remote computation.

    References
    ----------
    Derivation: Each additional byte adds its radio cost. Divide the sum by the energy of the local
    alternative.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RadioUploadVsMobileNetV2
    >>> str(case.transmit_energy)
    '100.0 mJ'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    payload: Quantity  # MB
    transmit_energy_per_byte: Quantity  # mJ/MB
    local_run: SingleNodeInferenceScenario

    @property
    def transmit_energy(self) -> Quantity:
        """Energy to send the input in mJ.

        Equation: payload bytes × energy per byte.
        """
        return (self.payload * self.transmit_energy_per_byte).to("mJ")

    @property
    def accelerator_energy(self) -> Quantity:
        """Accelerator energy per input in mJ for this workload.

        Equation: use the workload’s inference energy.
        """
        return self.local_run.workload.inference_energy

    @property
    def device_energy(self) -> Quantity:
        """Modeled hardware energy per input in joules.

        Equation: batch energy / batch size.
        """
        return _energy_per_inference(self.local_run)

    @property
    def ratio_accelerator(self) -> float:
        """Radio cost in equivalent accelerator inferences.

        Equation: radio energy / accelerator energy.
        """
        return (self.transmit_energy / self.accelerator_energy).to("").magnitude

    @property
    def ratio_device(self) -> float:
        """Radio cost in equivalent modeled inferences.

        Equation: radio energy / modeled hardware energy.
        """
        return (self.transmit_energy / self.device_energy).to("").magnitude


def _rack_it_ratio(rack) -> float:
    """IT load over accelerator power for a rack profile (hosts, switches, conversion inside IT)."""
    return (rack.it_power / rack.accelerator_power).to("").magnitude


class FacilityPowerScenario(BaseScenario):
    """A facility supplies more than the accelerators in its racks.

    Hosts and switches add to the IT load before cooling consumes any power. In ``result``, power
    usage effectiveness (PUE) multiplies that entire IT load, including support equipment.

    Notes
    -----
    Equation: ``FacilityPowerModel`` computes accelerator, IT and facility loads in MW. Facility
    power = device count × device power × IT ratio × PUE.

    Assumptions: Each rack has the same mix of equipment.

    Excludes: Load-dependent cooling efficiency.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.FacilityPowerModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Mega100KFacilityPower
    >>> round(float(scenario.it_ratio), 4)
    1.8214
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    devices: float  # accelerator count
    device_power: Quantity  # W
    rack: Any  # a Systems.Racks profile: supplies the IT-to-accelerator ratio
    pue: float  # facility power divided by IT power

    @property
    def it_ratio(self) -> float:
        """Rack power per watt drawn by accelerators.

        Equation: rack IT power / rack accelerator power.
        """
        return _rack_it_ratio(self.rack)

    @property
    def result(self):
        """Accelerator, IT and facility loads in MW.

        Equation: facility power = device count × device power × IT ratio × PUE.
        """
        from ..solvers import FacilityPowerModel

        return FacilityPowerModel().solve(self.devices, self.device_power, self.it_ratio, self.pue)


class RunFootprintScenario(BaseScenario):
    """A training job occupies a fleet for a known number of device-hours.

    Spreading the work across more devices shortens the run but leaves its energy unchanged at
    constant device-hours. Read ``result`` to separate electricity emissions from the share of
    manufacturing charged to the run.

    Notes
    -----
    Equation: ``RunFootprintModel`` computes run duration in hours, energy in MWh and emissions in
    metric tons by grid. Facility energy = device-hours × rated power × IT ratio × PUE.

    Assumptions: Manufacturing emissions accrue evenly over service life.

    Excludes: Scaling losses and changing grid intensity.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RunFootprintModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Lab64A100TrainingFootprint
    >>> round(float(scenario.it_ratio), 4)
    1.8214
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    device_hours: Quantity  # h
    devices: float  # accelerator count
    device: HardwareNode  # rated power (TDP) and embodied carbon per device
    rack: Any  # a Systems.Racks profile (IT-to-accelerator ratio)
    pue: float  # facility power divided by IT power
    grids: Dict[str, Any]  # named Infrastructure.Grids profiles
    service_life: Quantity  # h
    wue: Dict[str, Quantity] = {}  # liters of water per kWh of IT energy by site

    @property
    def it_ratio(self) -> float:
        """Rack power per watt drawn by accelerators.

        Equation: rack IT power / rack accelerator power.
        """
        return _rack_it_ratio(self.rack)

    @property
    def result(self):
        """Run duration in hours, energy in MWh and emissions in metric tons by grid.

        Equation: facility energy = device-hours × rated power × IT ratio × PUE.
        """
        from ..solvers import RunFootprintModel

        return RunFootprintModel().solve(
            self.device_hours,
            self.devices,
            self.device.tdp,
            self.it_ratio,
            self.pue,
            {k: g.carbon_intensity for k, g in self.grids.items()},
            self.device.embodied_carbon,
            self.service_life,
            self.wue,
        )


class WaterUseScenario(BaseScenario):
    """A data center cools the same IT load at different sites.

    Water usage effectiveness (WUE) gives liters per unit of IT energy. The water totals in
    ``result`` therefore use the servers’ consumption directly, without multiplying by facility
    overhead.

    Notes
    -----
    Equation: ``WaterUseModel`` computes water use by site in liters. Water = IT power × time × WUE.

    Assumptions: Each site keeps its stated WUE throughout the period.

    Excludes: Seasonal variation and water scarcity.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.WaterUseModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ReferenceItLoadAnnualWater
    >>> round(float(scenario.it_energy.magnitude), 4)
    87600000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    it_power: Quantity  # MW
    period: Quantity  # h
    wue: Dict[str, Quantity]  # liters of water per kWh of IT energy by site

    @property
    def it_energy(self) -> Quantity:
        """Electricity used by IT equipment in kWh.

        Equation: IT power × elapsed time.
        """
        return (self.it_power * self.period).to("kWh")

    @property
    def result(self):
        """Water use by site in liters.

        Equation: water = IT power × time × WUE.
        """
        from ..solvers import WaterUseModel

        return WaterUseModel().solve(self.it_energy, self.wue)


class PueRetrofitScenario(BaseScenario):
    """A cooling retrofit lowers the electricity bill for the same servers.

    A small drop in power usage effectiveness (PUE) applies to every hour of operation. The savings
    in ``result`` grow with run time even though the power reduction stays constant.

    Notes
    -----
    Equation: ``PueRetrofitModel`` computes electricity and money saved in MWh and USD. Saved energy
    = IT load × (old PUE − new PUE) × time.

    Assumptions: The electricity price stays constant.

    Excludes: Installation cost and downtime.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PueRetrofitModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PueRetrofit2MW
    >>> round(float(scenario.result.facility_power_before.magnitude), 4)
    3.16
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    it_power: Quantity  # MW
    pue_before: float
    pue_after: float
    period: Quantity  # h
    electricity_price: Quantity  # dollar/kWh

    @property
    def result(self):
        """Electricity and money saved in MWh and USD.

        Equation: saved energy = IT load × (old PUE − new PUE) × time.
        """
        from ..solvers import PueRetrofitModel

        return PueRetrofitModel().solve(
            self.it_power, self.pue_before, self.pue_after, self.period, self.electricity_price
        )


class GridPlacementScenario(BaseScenario):
    """A job can move to a cleaner grid or consume less electricity.

    The same energy cut avoids more emissions where electricity is dirtier. Compare the emissions in
    ``result`` before and after the cut across grids.

    Notes
    -----
    Equation: ``GridPlacementModel`` computes emissions by grid in metric tons. Emissions after the
    cut = energy × remaining fraction × grid intensity.

    Assumptions: Moving leaves facility energy unchanged.

    Excludes: Data transfer and hourly grid variation.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.GridPlacementModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.QuebecVersusPolandPlacement
    >>> round(float(scenario.intensities['Quebec'].magnitude), 4)
    20.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    energy: Quantity  # MWh
    grids: Dict[str, Any]  # electricity sources by name
    energy_cut: float = 0.0  # fraction of facility energy saved

    @property
    def intensities(self) -> Dict[str, Quantity]:
        """Emissions per unit of electricity for each grid, in its native units.

        Equation: take each grid’s carbon intensity under its supplied name.
        """
        return {k: g.carbon_intensity for k, g in self.grids.items()}

    @property
    def result(self):
        """Emissions by grid in metric tons.

        Equation: emissions after the cut = energy × remaining fraction × grid intensity.
        """
        from ..solvers import GridPlacementModel

        return GridPlacementModel().solve(self.energy, self.intensities, self.energy_cut)


class EmbodiedPaybackScenario(BaseScenario):
    """Replacing an accelerator costs carbon before it saves electricity.

    On a cleaner grid, each saved unit of energy avoids fewer emissions. The payback time in
    ``result`` can therefore be longest where running the device emits least.

    Notes
    -----
    Equation: ``EmbodiedPaybackModel`` computes operating days to offset manufacturing emissions.
    Payback time = embodied emissions / (rated power × saved fraction × grid intensity).

    Assumptions: The existing device supplies the manufacturing estimate and runs continuously.

    Excludes: Disposal and changes in workload.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EmbodiedPaybackModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.H100ReplacementPayback
    >>> round(float(scenario.result.saved_power.magnitude), 4)
    0.35
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    device: HardwareNode
    saved_fraction: float  # fraction of operating energy avoided
    grids: Dict[str, Any]  # electricity sources by name

    @property
    def result(self):
        """Operating days to offset manufacturing emissions.

        Equation: payback time = embodied emissions / (rated power × saved fraction × grid
        intensity).
        """
        from ..solvers import EmbodiedPaybackModel

        return EmbodiedPaybackModel().solve(
            self.device.embodied_carbon,
            self.device.tdp,
            self.saved_fraction,
            {k: g.carbon_intensity for k, g in self.grids.items()},
        )


class ServiceLifeExtensionScenario(BaseScenario):
    """A fleet keeps its hardware in service longer.

    Each year then bears a smaller share of manufacturing emissions. The reduction in ``result``
    changes the annual charge even though the factory emitted the same total.

    Notes
    -----
    Equation: ``ServiceLifeExtensionModel`` computes fractional reduction in the annual charge.
    Fraction saved = one minus short life / long life.

    Assumptions: Each year receives an equal share.

    Excludes: Repairs and efficiency gains from replacement.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ServiceLifeExtensionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AcceleratorLifeExtension
    >>> round(float(scenario.result.annual_charge_reduction), 4)
    0.4
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    short_life: Quantity  # years
    long_life: Quantity  # years

    @property
    def result(self):
        """Fractional reduction in the annual charge.

        Equation: fraction saved = one minus short life / long life.
        """
        from ..solvers import ServiceLifeExtensionModel

        return ServiceLifeExtensionModel().solve(self.short_life, self.long_life)


class RepeatedWorkEnergyScenario(BaseScenario):
    """Training restarts from a checkpoint after a failure.

    Older checkpoints make every accelerator repeat more work. In ``result``, even a short rollback
    can cost substantial energy because the whole fleet repeats it.

    Notes
    -----
    Equation: ``RepeatedWorkEnergyModel`` computes repeated accelerator work in MWh. Energy = fleet
    size × rated device power × rollback time.

    Assumptions: All accelerators repeat the same interval at rated power.

    Excludes: Idle time during repair and checkpoint writes.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RepeatedWorkEnergyModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Training10KCoolingRollback
    >>> round(float(scenario.result.energy['low'].magnitude), 4)
    3.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    rollbacks: Dict[str, Quantity]  # lost training time by checkpoint case

    @property
    def result(self):
        """Repeated accelerator work in MWh.

        Equation: energy = fleet size × rated device power × rollback time.
        """
        from ..solvers import RepeatedWorkEnergyModel

        return RepeatedWorkEnergyModel().solve(
            self.fleet.total_accelerators, self.fleet.node.accelerator.tdp, self.rollbacks
        )


class ServingCrossoverScenario(BaseScenario):
    """A deployed model answers requests every day after a one-time investment in training.

    Using less energy per request delays the day serving matches training energy. The time in
    ``result`` varies inversely with daily traffic.

    Notes
    -----
    Equation: ``ServingCrossoverModel`` computes days until serving matches the initial energy. Days
    = initial energy / (daily requests × energy per request).

    Assumptions: Traffic and cost per request stay steady.

    Excludes: Retraining and idle capacity.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ServingCrossoverModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TenMillionQueriesAgainstLab64Training
    >>> round(float(scenario.result.daily_energy.magnitude), 4)
    10.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    one_time_energy: Quantity  # MWh
    requests_per_day: float
    energy_per_request: Quantity  # kWh

    @property
    def result(self):
        """Days until serving matches the initial energy.

        Equation: days = initial energy / (daily requests × energy per request).
        """
        from ..solvers import ServingCrossoverModel

        return ServingCrossoverModel().solve(self.one_time_energy, self.requests_per_day, self.energy_per_request)


class CascadeEnergyScenario(BaseScenario):
    """A small local model sends difficult inputs to the cloud.

    Every input pays for the local pass, including those that still need a remote answer. The
    saving in ``result`` is relative to paying for transmission and cloud computation on every
    input. Frequent uploads can make the cascade cost more.

    Notes
    -----
    Equation: ``CascadeEnergyModel`` computes mean energy in mJ per input and fractional saving.
    Mean energy = local energy + escalation fraction × (radio energy + cloud energy).

    Assumptions: Every escalation sends the same payload.

    Excludes: Differences in accuracy and response time.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CascadeEnergyModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.EdgeFirstImageCascade
    >>> round(float(scenario.result.escalated_energy.magnitude), 4)
    6.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    edge_energy: Quantity  # mJ
    transmit_energy: Quantity  # mJ
    cloud_energy: Quantity  # mJ
    escalation: float  # fraction of inputs sent to the cloud

    @property
    def result(self):
        """Mean energy in mJ per input and fractional saving.

        Equation: mean energy = local energy + escalation fraction × (radio energy + cloud energy).
        """
        from ..solvers import CascadeEnergyModel

        return CascadeEnergyModel().solve(self.edge_energy, self.transmit_energy, self.cloud_energy, self.escalation)


class DutyCycledPowerScenario(BaseScenario):
    """A detector wakes a larger model when an event arrives.

    Short events can make a powerful model cheap on average. In ``result``, the small detector still
    draws power throughout the wait and during each event.

    Notes
    -----
    Equation: ``DutyCycledPowerModel`` computes average draw by stage and in total in microwatts.
    Average power = sum of each stage’s power times its active fraction.

    Assumptions: Stage draws add and each event runs to completion.

    Excludes: Wake-up energy and merged events.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DutyCycledPowerModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WakeWordHierarchyPower
    >>> round(float(scenario.full_duty), 4)
    0.0001
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    always_on_power: Quantity  # mW
    stage_power: Quantity  # mW
    stage_activity: float  # fraction of time awake
    full_power: Quantity  # mW
    event_rate: Quantity  # 1/s
    full_duration: Quantity  # s

    @property
    def full_duty(self) -> float:
        """Fraction of time the full model runs.

        Equation: event rate × time per event.
        """
        return (self.event_rate * self.full_duration).to("").magnitude

    @property
    def result(self):
        """Average draw by stage and in total in microwatts.

        Equation: average power = sum of each stage’s power times its active fraction.
        """
        from ..solvers import DutyCycledPowerModel

        return DutyCycledPowerModel().solve(
            {"always_on": self.always_on_power, "stage": self.stage_power, "full": self.full_power},
            {"always_on": 1.0, "stage": self.stage_activity, "full": self.full_duty},
            self.full_power,
        )


class DataMovementEnergyScenario(BaseScenario):
    """A processor fetches a weight and uses it in arithmetic.

    Reusing that weight spreads the read energy over more operations. The crossover intensity in
    ``result`` tells how much arithmetic per byte would cost as much as fetching it.

    Notes
    -----
    Equation: ``DataMovementEnergyModel`` computes read and arithmetic costs in pJ and crossover in
    FLOPs per byte. Crossover intensity = energy per byte / energy per FLOP.

    Assumptions: Each operation and byte has a constant cost.

    Excludes: Cache evictions and changes in memory technology.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DataMovementEnergyModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.BatchOneDecodeWeightEnergy
    >>> round(float(scenario.result.compute_energy.magnitude), 4)
    20.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    energy_per_flop: Quantity  # pJ/flop
    energy_per_byte: Quantity  # pJ/B
    flops_per_param: float
    bytes_per_param: Quantity  # B
    operand_bytes: Quantity  # B

    @property
    def result(self):
        """Read and arithmetic costs in pJ and crossover in FLOPs per byte.

        Equation: crossover intensity = energy per byte / energy per FLOP.
        """
        from ..solvers import DataMovementEnergyModel

        return DataMovementEnergyModel().solve(
            self.energy_per_flop, self.energy_per_byte, self.flops_per_param, self.bytes_per_param, self.operand_bytes
        )


class DemandReboundScenario(BaseScenario):
    """A service makes each request cheaper and attracts more traffic.

    Lower energy per request can still raise total consumption. The net factor in ``result`` crosses
    one when demand grows faster than efficiency improves.

    Notes
    -----
    Equation: ``DemandReboundModel`` computes total energy relative to the original workload. Net
    factor = per-request energy factor × volume factor.

    Assumptions: Without an energy factor, energy changes in proportion to price.

    Excludes: A prediction of demand from price.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DemandReboundModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TokenPriceRebound
    >>> round(float(scenario.unit_factor), 4)
    0.0333
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    volume_factor: float  # new request count divided by old count
    per_unit_factor: Optional[float] = None  # new energy per request divided by old
    unit_price_before: Optional[float] = None  # energy tracks price without an explicit factor
    unit_price_after: Optional[float] = None  # new price in the original currency

    @property
    def unit_factor(self) -> float:
        """Energy per request relative to the original.

        Equation: use the supplied factor if present, otherwise new price / old price.
        """
        if self.per_unit_factor is not None:
            return self.per_unit_factor
        return self.unit_price_after / self.unit_price_before

    @property
    def result(self):
        """Total energy relative to the original workload.

        Equation: net factor = per-request energy factor × volume factor.
        """
        from ..solvers import DemandReboundModel

        return DemandReboundModel().solve(self.unit_factor, self.volume_factor)


class DevelopmentSweepScenario(BaseScenario):
    """A team tries many training configurations before choosing a final run.

    Short trials save work individually but their costs add up. The count in ``result`` expresses
    the search alone in final runs, so the chosen run still needs its own budget.

    Notes
    -----
    Equation: ``DevelopmentSweepModel`` computes search cost in equivalent final runs. Equivalent
    runs = candidate count × relative cost per candidate.

    Assumptions: All trials cost the same fraction of a final run.

    Excludes: The final run and early stopping.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DevelopmentSweepModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CandidateSweep50
    >>> round(float(scenario.result.final_run_equivalents), 4)
    5.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    candidates: float
    relative_cost: float  # cost per trial in final runs

    @property
    def result(self):
        """Search cost in equivalent final runs.

        Equation: equivalent runs = candidate count × relative cost per candidate.
        """
        from ..solvers import DevelopmentSweepModel

        return DevelopmentSweepModel().solve(self.candidates, self.relative_cost)


class CarbonPricedPlacementScenario(BaseScenario):
    """A fleet chooses where to train when emissions carry a price.

    Cheap electricity can lose its advantage on a carbon-intensive grid. Compare the winning regions
    in ``result`` with and without the charge for the same run duration.

    Notes
    -----
    Equation: ``CarbonPricedPlacementModel`` computes lowest-cost regions and costs in dollars.
    Carbon charge = emitted metric tons × price per ton.

    Assumptions: The fleet sustains the same fraction of peak throughput everywhere.

    Excludes: Moving the data and changing throughput across sites.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.CarbonPricedPlacementModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CarbonPricedRegionPlacement
    >>> value = case.result
    >>> value.best_region
    'Quebec'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    it_energy: Quantity  # MWh
    regions: List[str]
    carbon_price_per_ton: float  # dollars per tonne CO2
    mfu: float  # sustained fraction of peak model FLOPs per second
    reference_grid: Any  # grid used to estimate daily IT energy

    @property
    def result(self):
        """Lowest-cost regions and costs in dollars.

        Equation: carbon charge = emitted metric tons × price per ton.
        """
        from ..solvers import CarbonPricedPlacementModel

        return CarbonPricedPlacementModel().solve(
            self.fleet, self.it_energy, self.regions, self.carbon_price_per_ton, self.mfu, self.reference_grid
        )


class TemporalShiftScenario(BaseScenario):
    """A job can wait for cleaner electricity.

    Starting in a low-emissions hour helps little if later hours or standby power erase the savings.
    The best start in ``result`` minimizes emissions over the run and the wait together.

    Notes
    -----
    Equation: ``TemporalShiftModel`` computes start time in hours and net emissions in kg. Net
    emissions = sum of energy × grid intensity over running and standby intervals. A delay also
    incurs a one-time cost of ``deferral_energy`` × grid intensity at release.

    Assumptions: The whole run must fit in an available window.

    Excludes: Interrupting a run or predicting future intensity.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.TemporalShiftModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.EveningReleaseTimeShift
    >>> case.result.shifted
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    intensities: List[Quantity]  # grid emissions per kWh in time order
    power: Quantity  # MW
    duration: Quantity  # h
    slack: Quantity  # h
    step: Optional[Quantity] = None  # duration of each grid interval
    deferral_energy: Optional[Quantity] = None  # extra energy charged for delaying the run
    standby_power: Optional[Quantity] = None  # kW
    capacity_available: Optional[List[bool]] = None  # whether each interval can host the job

    @property
    def result(self):
        """Start time in hours and net emissions in kg.

        Equation: net emissions = run emissions + standby emissions + any deferral charge.
        """
        from ..solvers import TemporalShiftModel

        return TemporalShiftModel().solve(
            self.intensities,
            self.power,
            self.duration,
            self.slack,
            step=self.step,
            deferral_energy=self.deferral_energy,
            standby_power=self.standby_power,
            capacity_available=self.capacity_available,
        )


class PeriodicInferencePowerScenario(BaseScenario):
    """A board wakes once per period to run an inference.

    The longer it waits, the less an improvement to inference energy changes ``average_power``.
    Below ``crossover_duty``, waiting consumes more energy than computing. An
    inference longer than the period has no steady state, and ``result`` raises an error.

    Notes
    -----
    Equation: ``DutyCycledPowerModel`` computes mean board power in microwatts. Average power =
    active power × duty + idle power × idle fraction.

    Assumptions: Arithmetic reaches peak rate and board ratings represent both states.

    Excludes: Memory stalls and wake-up energy.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.DutyCycledPowerModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KeywordSpottingOnEsp32S3
    >>> value = case.average_power
    >>> print(f"{value:.3g~}")
    52.9 mW
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    period: Quantity  # s
    precision: str = "int8"
    energy_cut: Optional[float] = None  # divisor for active energy per inference

    @property
    def inference_time(self) -> Quantity:
        """Shortest compute time in ms at peak throughput.

        Equation: inference FLOPs / peak FLOPs per second.
        """
        return (self.workload.inference_flops / self.hardware.registered_rate(self.precision)).to("ms")

    @property
    def duty(self) -> float:
        """Fraction of the period needed for computation, which can exceed one for an infeasible
        schedule.

        Equation: inference time / period.
        """
        return (self.inference_time / self.period).to("").magnitude

    @property
    def active_power(self) -> Quantity:
        """Assumed power during computation in watts.

        Equation: use the board’s rated thermal design power.
        """
        return self.hardware.tdp

    @property
    def idle_power(self) -> Quantity:
        """Assumed waiting power in watts.

        Equation: use the board’s minimum power rating.
        """
        return self.hardware.tdp_min

    @property
    def inference_energy(self) -> Quantity:
        """Energy spent computing each answer in mJ.

        Equation: active power × inference time.
        """
        return (self.active_power * self.inference_time).to("mJ")

    @property
    def result(self):
        """Mean board power in microwatts for a schedule that fits the period.

        Equation: average power = active power × duty + idle power × idle fraction.
        """
        from ..solvers import DutyCycledPowerModel

        if exceeds(self.duty, 1):
            raise ValueError(f"inference takes {self.inference_time:.3g~P}, longer than the {self.period:~P} period")
        return DutyCycledPowerModel().solve(
            {"active": self.active_power, "idle": self.idle_power},
            {"active": self.duty, "idle": 1 - self.duty},
            self.active_power,
        )

    @property
    def active_contribution(self) -> Quantity:
        """Average mW due to computation.

        Equation: active power × duty.
        """
        return self.result.contributions["active"].to("mW")

    @property
    def idle_contribution(self) -> Quantity:
        """Average mW due to waiting.

        Equation: idle power × idle fraction.
        """
        return self.result.contributions["idle"].to("mW")

    @property
    def average_power(self) -> Quantity:
        """Mean draw in mW when inference fits within the period.

        Equation: active contribution + idle contribution.
        """
        return self.result.average_power.to("mW")

    @property
    def idle_share(self) -> float:
        """Fraction of energy spent waiting.

        Equation: idle contribution / average power.
        """
        return (self.idle_contribution / self.average_power).to("").magnitude

    @property
    def crossover_duty(self) -> float:
        """Active fraction where waiting and computing cost the same energy.

        Equation: idle power / (active power + idle power).
        """
        return (self.idle_power / (self.active_power + self.idle_power)).to("").magnitude

    @property
    def cut_saving(self) -> Quantity:
        """Average power saved in mW for a supplied ``energy_cut`` at unchanged idle cost.

        Equation: active contribution − active contribution / energy reduction factor.
        """
        return (self.active_contribution * (1 - 1 / self.energy_cut)).to("mW")

    @property
    def cut_gain(self) -> float:
        """Fraction of mean power saved for a supplied ``energy_cut``.

        Equation: power saved / original average power.
        """
        return (self.cut_saving / self.average_power).to("").magnitude


class TokenEnergyScenario(BaseScenario):
    """A server shares its power bill among the tokens it generates.

    With fewer requests the accelerator can draw less power while the host keeps drawing as much as
    before. If throughput falls faster than node power, ``low_use_ratio`` shows a higher cost per
    token. In the example, light use costs 9.61 times as much energy per token.

    Notes
    -----
    Equation: energy per token = node power / aggregate token rate.

    Assumptions: Concurrent requests generate tokens at the same rate.

    Excludes: Facility cooling and variation in response length.

    References
    ----------
    Derivation: Per-token energy is attributed node watts divided by aggregate tokens per second,
    then multiplied by response token count for response joules.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.H100ChatEnergyPerToken
    >>> value = scenario.node_power
    >>> str(value.units)
    'W'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    accelerator_power: Quantity  # W
    host_power: Quantity  # W
    low_use_accelerator_power: Quantity  # W
    concurrent_requests: int
    per_request_rate: Quantity  # tokens per second per request
    response_tokens: int
    low_use_fraction: float  # fraction of busy throughput retained

    @property
    def node_power(self) -> Quantity:
        """Busy node draw in watts.

        Equation: accelerator power + host power.
        """
        return (self.accelerator_power + self.host_power).to("watt")

    @property
    def low_use_power(self) -> Quantity:
        """Lightly loaded node draw in watts.

        Equation: low-use accelerator power + host power.
        """
        return (self.low_use_accelerator_power + self.host_power).to("watt")

    @property
    def token_rate(self) -> Quantity:
        """Total output in tokens per second.

        Equation: concurrent requests × tokens per second per request.
        """
        return (self.concurrent_requests * self.per_request_rate).to("1/second")

    def energy_per_token(self, token_rate: Quantity, low_use: bool = False) -> Quantity:
        """Joules per token at the supplied throughput.

        Equation: node power at the selected load / aggregate token rate.
        """
        power = self.low_use_power if low_use else self.node_power
        return (power / token_rate).to("joule")

    @property
    def joules_per_token(self) -> Quantity:
        """Joules per token on the busy node.

        Equation: busy node power / busy token rate.
        """
        return self.energy_per_token(self.token_rate)

    @property
    def response_energy(self) -> Quantity:
        """Joules per response on the busy node.

        Equation: joules per token × response length in tokens.
        """
        return (self.joules_per_token * self.response_tokens).to("joule")

    @property
    def low_use_token_rate(self) -> Quantity:
        """Output at low use in tokens per second.

        Equation: busy token rate × retained fraction.
        """
        return (self.token_rate * self.low_use_fraction).to("1/second")

    @property
    def low_use_joules_per_token(self) -> Quantity:
        """Joules per token at low use.

        Equation: low-use node power / low-use token rate.
        """
        return self.energy_per_token(self.low_use_token_rate, low_use=True)

    @property
    def low_use_ratio(self) -> float:
        """Energy per token at low use relative to busy operation.

        Equation: low-use joules per token / busy joules per token.
        """
        return (self.low_use_joules_per_token / self.joules_per_token).to("").magnitude


class OperationalCarbonScenario(BaseScenario):
    """A run draws electricity from a grid with a known emissions rate.

    Facility overhead raises ``carbon`` in proportion to power usage effectiveness (PUE). If the
    supplied energy already includes cooling, use one for PUE to avoid charging for it twice.

    Notes
    -----
    Equation: carbon = IT energy × PUE × grid intensity.

    Assumptions: A supplied energy total takes precedence over device draw and duration.

    Excludes: Equipment manufacturing and time-varying grid intensity.

    References
    ----------
    Implementation reference: ``mlsysim.physics.quantities.carbon_from_energy``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Gpt3TrainingCarbon
    >>> value = scenario.it_energy_total
    >>> str(value.units)
    'kWh'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    intensity: Quantity  # g/kWh
    pue: float = 1.0  # facility power divided by IT power
    it_energy: Optional[Quantity] = None  # MWh
    devices: Optional[float] = None  # accelerator count
    device_power: Optional[Quantity] = None  # watts per accelerator
    duration: Optional[Quantity] = None  # time at the stated device power
    comparison: Optional[Quantity] = None  # emissions per comparison unit

    @property
    def it_energy_total(self) -> Quantity:
        """IT electricity in kWh.

        Equation: use the supplied total if present, otherwise device count × device power ×
        duration.
        """
        if self.it_energy is not None:
            return self.it_energy.to("kWh")
        return (self.devices * self.device_power * self.duration).to("kWh")

    @property
    def energy(self) -> Quantity:
        """Facility electricity in kWh.

        Equation: IT energy × PUE.
        """
        return (self.it_energy_total * self.pue).to("kWh")

    @property
    def carbon(self) -> Quantity:
        """Operational emissions in metric tons.

        Equation: facility energy × grid intensity.
        """
        from ...physics.quantities import carbon_from_energy

        return carbon_from_energy(self.energy, self.intensity).to("metric_ton")

    @property
    def comparisons(self) -> float:
        """Equivalent count when ``comparison`` supplies the emissions per unit.

        Equation: emissions / emissions per comparison unit.
        """
        return (self.carbon / self.comparison).to("").magnitude
