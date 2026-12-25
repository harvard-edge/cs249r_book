"""Physics behavior checks whose expected values are worked by hand or cited.

Every test uses small round inputs. The arithmetic or the published value that
gives the expected result is written next to the assertion.
"""

import importlib
import inspect
import math
import pkgutil

import pytest

from mlsysim import physics
from mlsysim.core.units import Q_, ureg
from mlsysim.physics import constants


# --------------------------------------------------------------------------
# Export lists
# --------------------------------------------------------------------------

def _calc_functions_defined_under(package):
    found = {}
    for info in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if name.startswith("calc_") and inspect.isfunction(obj) and obj.__module__ == module.__name__:
                found[name] = obj
    return found


@pytest.mark.parametrize("package_name", ["mlsysim.physics", "mlsysim.physics.robotics"])
def test_every_calc_function_is_exported_from_its_package(package_name):
    """Each calc_ function defined in a package's modules is in the package export list and star-importable."""
    package = importlib.import_module(package_name)
    defined = _calc_functions_defined_under(package)
    assert defined, "expected calc_ functions under the package"
    missing = sorted(name for name in defined if name not in package.__all__)
    assert missing == []
    namespace = {}
    exec(f"from {package_name} import *", namespace)
    assert all(namespace[name] is defined[name] for name in defined)


# --------------------------------------------------------------------------
# Thermal constants (published handbook values)
# --------------------------------------------------------------------------

def test_air_thermal_conductivity_matches_the_handbook_value():
    """Air near room temperature conducts about 0.026 W per meter per kelvin."""
    # Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, Table A.4:
    # air at 300 K and 1 atm, k = 26.3e-3 W/(m K).
    k = constants.THERMAL_CONDUCTIVITY_AIR.to("W/(m*K)").magnitude
    assert k == pytest.approx(0.0263, rel=0.05)


def test_water_thermal_conductivity_matches_the_handbook_value():
    """Liquid water near room temperature conducts about 0.6 W per meter per kelvin."""
    # Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, Table A.6:
    # saturated liquid water at 300 K, k = 613e-3 W/(m K).
    k = constants.THERMAL_CONDUCTIVITY_WATER.to("W/(m*K)").magnitude
    assert k == pytest.approx(0.613, rel=0.05)


# --------------------------------------------------------------------------
# Probability and statistics
# --------------------------------------------------------------------------

def test_beta_binomial_pmf_stays_finite_for_two_thousand_trials():
    """A symmetric beta-binomial over many trials sums to one, is symmetric and has mean n * p."""
    # The middle mass of 2000 trials outweighs the end mass by far more than
    # exp(709), the largest double exponential, so the weights must be rescaled.
    trials = 2000
    pmf = physics.calc_beta_binomial_pmf(trials, 0.5, 1e-4)
    assert len(pmf) == trials + 1
    assert all(math.isfinite(p) and p >= 0 for p in pmf)
    assert math.fsum(pmf) == pytest.approx(1.0)
    assert math.fsum(k * p for k, p in enumerate(pmf)) == pytest.approx(trials * 0.5)  # 1000
    assert pmf[900] == pytest.approx(pmf[1100])


@pytest.mark.parametrize("rho", [1e-26, 1e-28])
def test_beta_tail_one_standard_deviation_above_a_tight_mean(rho):
    """A very concentrated Beta is normal: one standard deviation above the mean leaves 15.87% above."""
    # Mean m and correlation rho give variance m * (1 - m) * rho.
    # m = 0.3, rho = 1e-28: sigma = sqrt(0.21e-28) = 4.58e-15 (and 1e-26 tests min(a,b)=3e25 >= 1e24).
    # Standard normal table: P(Z > 1) = 0.1587. The threshold is rounded to the
    # nearest double near 0.3 (spacing 5.6e-17), about 1% of sigma at 1e-28, hence the tolerance.
    mean = 0.3
    sigma = math.sqrt(mean * (1 - mean) * rho)
    assert physics.calc_beta_tail(mean, rho, mean + sigma) == pytest.approx(0.1587, rel=3e-2)


def test_false_positive_rate_from_ppv_uses_the_true_positive_rate():
    """FPR = p / (1 - p) * (1 - PPV) / PPV * (1 - FNR)  (Chouldechova 2017)."""
    # p = 0.5, PPV = 0.5, FNR = 0.5: 1 * 1 * 0.5 = 0.5.
    assert physics.calc_fpr_from_ppv(0.5, 0.5, 0.5) == pytest.approx(0.5)


def test_preference_pair_saturation_at_zero_margin_is_one_half():
    """With equal scores the margin is 0 and the saturation sigmoid(-0) = 1 / (1 + 1) = 0.5."""
    pair = physics.calc_preference_pair(-2, -2, -3, -3, 1)
    margin, preference, saturation, gradient = pair[2], pair[3], pair[5], pair[6]
    assert margin == 0
    assert preference == pytest.approx(0.5)
    assert saturation == pytest.approx(0.5)
    assert gradient == pytest.approx(1 * 0.5)  # beta * saturation


def test_preference_pair_saturation_at_positive_margin():
    """At margin ln 3 the saturation is exp(-m) / (1 + exp(-m)) = (1/3) / (4/3) = 0.25."""
    pair = physics.calc_preference_pair(math.log(3), 0, 0, 0, 1)
    assert pair[3] == pytest.approx(0.75)
    assert pair[5] == pytest.approx(0.25)


def test_group_relative_coefficients_divide_by_std_plus_stabilizer():
    """Coefficient = (reward - mean) / (std + stabilizer)."""
    # Rewards 0 and 2: mean 1, population std 1. With stabilizer 1: (0 - 1) / 2 and (2 - 1) / 2.
    mean, std, coefficients = physics.calc_group_relative_coefficients([0, 2], stabilizer=1)
    assert mean == pytest.approx(1.0)
    assert std == pytest.approx(1.0)
    assert coefficients == pytest.approx([-0.5, 0.5])


def test_zero_failure_trials_needed_at_an_exact_power():
    """The smallest n with (1 - p)**n <= 1 - confidence."""
    from mlsysim.physics.robotics.assurance import _zero_failure_trials_for_rate

    # p = 0.5: survival 0.5**n. Confidence 0.75 needs 0.5**n <= 0.25: n = 2 (0.5**1 = 0.5 is too big).
    assert _zero_failure_trials_for_rate(0.5, 0.75) == 2
    # Confidence 0.875 needs 0.5**n <= 0.125: n = 3.
    assert _zero_failure_trials_for_rate(0.5, 0.875) == 3
    # Confidence 0.5 needs 0.5**n <= 0.5: n = 1.
    assert _zero_failure_trials_for_rate(0.5, 0.5) == 1


def test_mg1_wait_ratio_is_zero_for_an_idle_server():
    """Pollaczek-Khinchine: W / S = rho / (1 - rho) * (1 + cv**2) / 2, which is 0 at rho = 0."""
    assert physics.calc_mg1_wait_ratio(0, 1) == 0.0
    # Deterministic service (cv = 0) at rho = 0.5: 1 * 1 / 2 = 0.5.
    assert physics.calc_mg1_wait_ratio(0.5, 0) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Rooflines and scaling
# --------------------------------------------------------------------------

def test_bottleneck_intensity_at_the_smallest_counted_operation_count():
    """Intensity is operations / bytes for any operation count at or above the 1e-15 floor."""
    result = physics.calc_bottleneck(Q_(1e-15, "flop"), Q_(1, "byte"), Q_(1, "flop/s"), Q_(1, "byte/s"))
    assert result["intensity"] == pytest.approx(1e-15 / 1, rel=1e-9, abs=0)


def test_loss_reduction_compute_multiple_rejects_reductions_of_one_or_more():
    """A loss cannot be cut by 100% or more under a power law; 0.5 at exponent 0.5 costs 4x compute."""
    # multiple**(-0.5) = 1 - 0.5  ->  multiple = (1 / 0.5)**(1 / 0.5) = 4.
    assert physics.calc_loss_reduction_compute_multiple(0.5, 0.5) == pytest.approx(4.0)
    for reduction in (1.0, 1.5):
        with pytest.raises(ValueError):
            physics.calc_loss_reduction_compute_multiple(1, reduction)


# --------------------------------------------------------------------------
# Robotics sensing
# --------------------------------------------------------------------------

def test_target_evidence_horizon_rejects_noise_equal_to_the_tolerance():
    """Noise that already fills the tolerance leaves no drift budget and is rejected."""
    from mlsysim.physics.robotics.perception import calc_target_evidence_horizon

    with pytest.raises(ValueError):
        calc_target_evidence_horizon(1 * ureg.meter, 1 * ureg.meter, 1 * ureg.meter / ureg.second)
    # Tolerance 2 m, noise 1 m, drift 1 m/s: (2 - 1) / 1 = 1 s.
    horizon = calc_target_evidence_horizon(2 * ureg.meter, 1 * ureg.meter, 1 * ureg.meter / ureg.second)
    assert horizon.to("s").magnitude == pytest.approx(1.0)


def test_stereo_depth_sigma_accepts_a_focal_length_below_one_pixel():
    """sigma_z = z**2 * sigma_d / (f * b) for any positive focal length."""
    from mlsysim.physics.robotics.sensing import calc_stereo_depth_sigma

    # z = 1 m, f = 0.5 px, b = 1 m, sigma_d = 1 px: 1 / (0.5 * 1) = 2 m = 2000 mm.
    sigma = calc_stereo_depth_sigma(1 * ureg.meter, 0.5, 1 * ureg.meter, 1)
    assert sigma.to("mm").magnitude == pytest.approx(2000.0)
    with pytest.raises(ValueError):
        calc_stereo_depth_sigma(1 * ureg.meter, 0, 1 * ureg.meter, 1)


# --------------------------------------------------------------------------
# Quantity helpers and cooling
# --------------------------------------------------------------------------

def test_quantity_helpers_module_exports_every_public_function():
    """Every public function defined in physics.quantities is in its export list."""
    from mlsysim.physics import quantities

    defined = sorted(
        name for name, obj in vars(quantities).items()
        if inspect.isfunction(obj) and obj.__module__ == quantities.__name__ and not name.startswith("_")
    )
    assert defined == sorted(quantities.__all__)


def test_coolant_mass_flow_reads_bare_specific_heat_in_joules_per_kilogram_kelvin():
    """m_dot = Q / (c_p * delta_T), in kg/s, with bare numbers taken as W, J/(kg K) and K."""
    # 4000 W / (4000 J/(kg K) * 1 K) = 1 kg/s.
    flow = physics.calc_coolant_mass_flow(4000, 4000, 1)
    assert flow.units == ureg.kilogram / ureg.second
    assert flow.magnitude == pytest.approx(1.0)
