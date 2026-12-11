"""Constructed boundary cases for fleet energy, emissions, and cost accounting."""

import json
import math

import pytest

from mlsysim import Hardware, Infrastructure, Q_, Scenarios, Systems
from mlsysim.physics import calc_fleet_tco
from mlsysim.solvers import EconomicsModel, EmbodiedPaybackModel, FacilityPowerModel, RunFootprintModel, SustainabilityModel


@pytest.mark.parametrize("manufacturing_kg", [0, 100])
def test_zero_operating_power_carbon_payback(manufacturing_kg):
    result = EmbodiedPaybackModel().solve(Q_(manufacturing_kg, "kg"), Q_("0 W"), 0.5, {"site": Q_("150 g/kWh")})
    assert result.avoided_per_day["site"] == Q_("0 kg")
    expected = math.inf if manufacturing_kg else 0.0
    assert result.payback["site"].m_as("day") == expected
    serialized = json.loads(result.model_dump_json())["payback"]["site"]
    assert isinstance(serialized, str) and Q_(serialized).m_as("day") == expected


def test_explicit_zero_device_power_keeps_operational_and_embodied_carbon_separate():
    reference = Systems.Clusters.Research_256
    off = reference.node.accelerator.model_copy(update={"tdp": Q_("0 W")})
    fleet = reference.model_copy(update={"node": reference.node.model_copy(update={"accelerator": off})})
    result = SustainabilityModel().solve(fleet, 1, embodied_carbon_per_device=2)
    assert result.it_energy_kwh == Q_("0 kWh")
    assert result.total_energy_kwh == Q_("0 kWh")
    assert result.water_usage_liters == 0
    assert result.carbon_footprint_kg == result.embodied_carbon_kg == 2 * fleet.total_accelerators


def test_missing_device_power_does_not_inherit_another_accelerators_rating():
    chip = Hardware.Tiny.STM32F4.model_copy(update={"tdp": None})
    reference = Systems.Clusters.Research_256
    node = reference.node.model_copy(update={"accelerator": chip})
    fleet = reference.model_copy(update={"node": node})
    with pytest.raises(ValueError, match="TDP.*STM32"):
        EconomicsModel().solve(fleet, 1)


def test_zero_power_placement_accepts_only_an_empty_energy_budget():
    case = Scenarios.CarbonPricedRegionPlacement
    off = case.fleet.node.accelerator.model_copy(update={"tdp": Q_("0 W")})
    node = case.fleet.node.model_copy(update={"accelerator": off})
    case = case.variant(fleet=case.fleet.model_copy(update={"node": node}))
    empty = case.variant(it_energy=Q_("0 Wh")).result
    assert empty.duration_days == 0
    assert all(cost == 0 for cost in empty.objective.values())
    with pytest.raises(ValueError, match="positive fleet power"):
        case.variant(it_energy=Q_("1 kWh")).result


def test_zero_device_hours_have_zero_allocated_carbon_and_undefined_share():
    result = RunFootprintModel().solve(
        Q_("0 h"), 2, Q_("300 W"), 1.2, 1.1, {"region": Q_("400 g/kWh")}, Q_("10 kg"), Q_("1000 h")
    )
    assert result.facility_energy == Q_("0 kWh")
    assert result.carbon["region"] == Q_("0 kg")
    assert result.embodied_allocated == Q_("0 kg")
    assert result.embodied_manufactured == 2 * Q_("10 kg")
    assert result.embodied_share["region"] is None


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"duration_days": -1}, "duration_days"),
        ({"amortization_years": 0}, "amortization_years"),
        ({"amortization_years": -1}, "amortization_years"),
        ({"infrastructure_multiplier": -1}, "infrastructure_multiplier"),
    ],
)
def test_fleet_accounting_rejects_impossible_inputs(kwargs, field):
    with pytest.raises(ValueError, match=field):
        EconomicsModel().solve(Systems.Clusters.Research_256, **({"duration_days": 1} | kwargs))


@pytest.mark.parametrize(
    ("devices", "device_power", "it_ratio", "pue", "field"),
    [
        (0, 100, 1, 1, "devices"),
        (1, -100, 1, 1, "device_power"),
        (1, 100, 0.9, 1, "it_ratio"),
        (1, 100, 1, 0.9, "pue"),
    ],
)
def test_facility_power_rejects_impossible_overheads(devices, device_power, it_ratio, pue, field):
    with pytest.raises(ValueError, match=field):
        FacilityPowerModel().solve(devices, Q_(device_power, "W"), it_ratio, pue)


def test_fleet_energy_rejects_grid_with_subunit_pue():
    grid = Infrastructure.Grids.Quebec.model_copy(update={"pue": 0.9})
    with pytest.raises(ValueError, match="pue"):
        SustainabilityModel().solve(Systems.Clusters.Research_256, 1, datacenter=grid)


def test_fleet_tco_keeps_typed_duration_when_the_unit_changes():
    duration = Q_(1, "year")
    # One kilowatt at one dollar per kWh directly exposes the billed hours.
    expected_bill = duration.m_as("hour")
    for unit in ("year", "month", "day", "hour"):
        assert calc_fleet_tco(0, 1000, 1, duration.to(unit), 1) == pytest.approx(expected_bill)
    assert calc_fleet_tco(0, 1000, 1, 1.0, 1) == 365 * 24
