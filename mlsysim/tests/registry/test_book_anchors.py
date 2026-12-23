"""Models, scenarios, and reference statistics that the books rely on."""

import mlsysim


def test_book_case_study_model_specs_are_registry_backed():
    """High-signal textbook model anchors should live under Models.*."""

    lenet = mlsysim.Models.Vision.LeNet1
    mixtral = mlsysim.Models.Language.Mixtral_8x7B

    assert lenet.parameters.m_as("param") == 10_000
    assert mixtral.parameters.m_as("Bparam") == 46.7
    assert mixtral.active_parameters.m_as("Bparam") == 12.9
    assert mixtral.experts == 8
    assert mixtral.active_experts_per_token == 2


def test_scenarios_are_executable_model_system_constraint_bundles():
    """Concrete scenarios compose existing registries rather than redefining facts."""

    assert not hasattr(mlsysim.Scenarios, "Archetypes")

    assert mlsysim.Scenarios.FrontierTraining.workload is mlsysim.Models.Language.GPT4
    assert mlsysim.Scenarios.FrontierTraining.system is mlsysim.Systems.Clusters.Frontier_8K

    assert mlsysim.Scenarios.AutonomousVehicle.workload is mlsysim.Models.Vision.YOLOv8_Nano
    assert mlsysim.Scenarios.AutonomousVehicle.system is mlsysim.Hardware.Edge.JetsonOrinNX

    assert mlsysim.Scenarios.MobileAssistant.workload is mlsysim.Models.Language.Llama3_8B
    assert mlsysim.Scenarios.MobileAssistant.system is mlsysim.Hardware.Mobile.iPhone15Pro

    assert mlsysim.Scenarios.SmartDoorbell.workload is mlsysim.Models.Tiny.WakeVision
    assert mlsysim.Scenarios.SmartDoorbell.system is mlsysim.Hardware.Tiny.ESP32_S3


def test_reference_stats_are_separate_from_executable_scenarios():
    """Sourced anchors stay under ReferenceStats, not executable Scenarios."""

    assert hasattr(mlsysim.ReferenceStats, "Workloads")
    assert hasattr(mlsysim.ReferenceStats, "MobilePower")
    assert hasattr(mlsysim.ReferenceStats, "PhoneBattery")
    assert hasattr(mlsysim.ReferenceStats, "OuraSleepStudy")
    assert not hasattr(mlsysim.Scenarios, "ReferenceStats")
    assert not hasattr(mlsysim.Scenarios, "Workloads")
    assert not hasattr(mlsysim.Scenarios, "MobilePower")


def test_no_legacy_scenario_aliases_remain():
    """Scenarios and reference statistics should have one public path each."""

    assert not hasattr(mlsysim, "Applications")
    assert not hasattr(mlsysim, "ScenarioBundles")
    assert not hasattr(mlsysim.Scenarios, "Doorbell")
    assert not hasattr(mlsysim.Scenarios, "AutoDrive")
    assert not hasattr(mlsysim.Scenarios, "Frontier")
    assert not hasattr(mlsysim.reference_stats.registry, "Scenarios")
