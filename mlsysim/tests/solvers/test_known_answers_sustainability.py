"""Independent examples for sustainability."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.sustainability import (
    CascadeEnergyModel,
    DemandReboundModel,
    DevelopmentSweepModel,
    DutyCycledPowerModel,
    GridPlacementModel,
    PueRetrofitModel,
    RepeatedWorkEnergyModel,
    ServiceLifeExtensionModel,
    ServingCrossoverModel,
)


def test_pue_retrofit():
    result = PueRetrofitModel().solve(Q_(2, "MW"), 1.6, 1.2, Q_(5, "h"), Q_(30, "USD/MWh"))
    # Facility draw falls from 3.2 to 2.4 MW, saving 4 MWh over five hours.
    assert result.saved_cost.m_as("USD") == pytest.approx(120)


def test_grid_placement():
    result = GridPlacementModel().solve(Q_(6, "MWh"), {"a": Q_(200, "g/kWh"), "b": Q_(500, "g/kWh")}, 0.25)
    # The remaining 4500 kWh emit half a kilogram each on grid b.
    assert result.emissions_after_cut["b"].m_as("metric_ton") == pytest.approx(2.25)
    assert result.spread == pytest.approx(2.5)


def test_service_life_extension():
    result = ServiceLifeExtensionModel().solve(Q_(3, "year"), Q_(8, "year"))
    # A $24 asset costs $8 versus $3 per year, saving $5 of $8.
    assert result.annual_charge_reduction == pytest.approx(5 / 8)


def test_repeated_work_energy():
    result = RepeatedWorkEnergyModel().solve(8, Q_(250, "W"), {"retry": Q_(90, "min"), "restart": Q_(3, "h")})
    # Four devices draw a kilowatt, so two banks consume 3 kWh in 90 minutes.
    assert result.energy["retry"].m_as("kWh") == pytest.approx(3)
    assert result.energy["restart"].m_as("kWh") == pytest.approx(6)


def test_serving_crossover():
    result = ServingCrossoverModel().solve(Q_(7, "kWh"), 500, Q_(4, "Wh"))
    # Each 250 requests consumes a kWh, leaving one kWh after three days.
    assert result.crossover_days == pytest.approx(3.5)


def test_cascade_energy():
    result = CascadeEnergyModel().solve(Q_(2, "mJ"), Q_(3, "mJ"), Q_(9, "mJ"), 0.25)
    # Four calls spend 8 mJ locally and 12 mJ on one remote call.
    assert result.mean_energy.m_as("mJ") == pytest.approx(5)
    assert result.saving == pytest.approx(7 / 12)


def test_duty_cycled_power():
    result = DutyCycledPowerModel().solve(
        {"run": Q_(20, "mW"), "idle": Q_(4, "mW")}, {"run": 0.25, "idle": 0.75}, Q_(24, "mW")
    )
    # Four seconds consume 20 mJ running and 12 mJ idle.
    assert result.average_power.m_as("mW") == pytest.approx(8)
    assert result.reduction == pytest.approx(3)


def test_demand_rebound():
    result = DemandReboundModel().solve(0.4, 3)
    # Ten jobs at a joule each become thirty at 400 mJ each.
    assert result.net_factor == pytest.approx(12 / 10)


def test_development_sweep():
    result = DevelopmentSweepModel().solve(14, 0.25)
    # Four trials fill a run, leaving two trials after three runs.
    assert result.final_run_equivalents == pytest.approx(3.5)
