"""How sensing, computation, and motion limit what a robot can do in time.

Start with ``calc_safe_stopping_distance``. While the controller waits for a command, the robot
keeps moving. The stopping distance includes both the ground it covers during that delay
and the distance it needs to brake once the command arrives.

- Sensing, spatial perception, and state estimation describe what the robot knows and how long
  that information stays useful.
- Policy learning and control account for generating actions and sending them to the actuators.
- Kinematics maps joint motion to tool motion. Stopping and contact mechanics describe how the
  robot slows down and what happens if it hits something.
- Assurance relates the failures observed in tests to bounds on risk.
"""

from .actuation import (
    calc_alpha_power_gate_delay_stretch,
    calc_coasting_contact_peak_force,
    calc_contact_force,
    calc_contact_yield_deadline,
    calc_inductive_voltage_droop,
    calc_inverted_pendulum_fall_time,
    calc_kinetic_energy,
    calc_passive_compliance_stiffness_bound,
    calc_quasistatic_spill_acceleration,
    calc_quintic_blend_duration,
    calc_reduced_mass,
    calc_reflected_inertia,
    calc_seam_acceleration_torque_jump,
    calc_smoothstep_blend_window,
    calc_transient_contact_speed_limit,
    calc_transient_impact_force,
    calc_tripwire_contact_force_accumulation,
    calc_voltage_droop,
)
from .assurance import (
    RULE_OF_THREE_NUMERATOR,
    calc_clopper_pearson_lower_bound,
    calc_clopper_pearson_zero_failure_bound,
    calc_empirical_testing_exposure,
    calc_rule_of_three_bound,
    calc_rule_of_three_trials,
    calc_shielded_system_hazard_rate,
    calc_zero_failure_mission_count,
    calc_zero_failure_rate_upper_bound,
    calc_zero_failure_sample_size,
)
from .control import (
    CANFD_DATA_FIELD_SIZES,
    calc_action_chunk_streaming_amortization,
    calc_axi_fifo_contention,
    calc_canfd_bus_utilization,
    calc_canfd_frame_bits,
    calc_cbf_qp_orthogonal_projection,
    calc_chunk_renewal_schedule,
    calc_delay_phase_margin_ceiling,
    calc_ethercat_cycle_time,
    calc_phase_lag_total,
    calc_fixed_priority_response_time,
    calc_response_time_bound,
    calc_temporal_ensemble_weights,
    calc_watchdog_lease_bound,
)
from .estimation import (
    calc_belief_error_bound,
    calc_inertial_coast_errors,
    calc_quadratic_invalidation_horizon,
    calc_scalar_kalman_update,
)
from .kinematics import (
    calc_dls_joint_rate,
    calc_two_link_singular_values,
)
from .learning import (
    calc_complementary_series_stiffness,
    calc_contact_timescale,
    calc_discount_effective_horizon,
    calc_discount_for_retained_weight,
    calc_discounted_weight,
    calc_impact_stiffness_for_force,
    calc_iterative_decoder_latency,
    calc_max_decoder_evaluations,
    calc_penalty_stiffness_from_penetration,
    calc_series_stiffness,
    calc_trial_campaign_wall_time,
)
from .perception import (
    calc_3dgs_memory_footprint,
    calc_free_space_expiry,
    calc_linear_invalidation_horizon,
    calc_octree_depth,
    calc_spatial_information_age_displacement,
    calc_sphere_scan_cells,
    calc_target_evidence_horizon,
    calc_teleop_ingestion_budget,
    calc_tracked_evidence_horizon,
    calc_tsdf_voxel_grid_budget,
    calc_voxel_quantization_error,
)
from .sensing import (
    calc_contrast_visibility_range,
    calc_lever_arm_error,
    calc_scan_sector_angle,
    calc_stereo_baseline_bias,
    calc_stereo_depth_sigma,
    calc_stereo_range_for_sigma,
    calc_thermal_expansion,
)
from .stopping import (
    calc_blend_reserve_use,
    calc_braking_time,
    calc_c2_stop_suffix,
    calc_latch_contact_stopping_profile,
    calc_max_permitted_velocity,
    calc_safe_stopping_distance,
    calc_scurve_max_permitted_velocity,
    calc_scurve_rest_to_rest_time,
    calc_scurve_stop_distance,
    calc_scurve_stop_time,
    calc_smoothstep_braking_blend,
    calc_stopping_crossover_speed,
    calc_travel_between_speeds,
)

__all__ = [
    # Actuation & contact mechanics
    "calc_alpha_power_gate_delay_stretch",
    "calc_coasting_contact_peak_force",
    "calc_contact_force",
    "calc_contact_yield_deadline",
    "calc_inductive_voltage_droop",
    "calc_inverted_pendulum_fall_time",
    "calc_kinetic_energy",
    "calc_passive_compliance_stiffness_bound",
    "calc_quasistatic_spill_acceleration",
    "calc_quintic_blend_duration",
    "calc_reduced_mass",
    "calc_reflected_inertia",
    "calc_seam_acceleration_torque_jump",
    "calc_smoothstep_blend_window",
    "calc_transient_contact_speed_limit",
    "calc_transient_impact_force",
    "calc_tripwire_contact_force_accumulation",
    "calc_voltage_droop",
    # Assurance & statistical safety bounds
    "RULE_OF_THREE_NUMERATOR",
    "calc_clopper_pearson_lower_bound",
    "calc_clopper_pearson_zero_failure_bound",
    "calc_empirical_testing_exposure",
    "calc_rule_of_three_bound",
    "calc_rule_of_three_trials",
    "calc_shielded_system_hazard_rate",
    "calc_zero_failure_mission_count",
    "calc_zero_failure_rate_upper_bound",
    "calc_zero_failure_sample_size",
    # Real-time control, buses & action chunking
    "CANFD_DATA_FIELD_SIZES",
    "calc_action_chunk_streaming_amortization",
    "calc_axi_fifo_contention",
    "calc_canfd_bus_utilization",
    "calc_canfd_frame_bits",
    "calc_cbf_qp_orthogonal_projection",
    "calc_chunk_renewal_schedule",
    "calc_delay_phase_margin_ceiling",
    "calc_ethercat_cycle_time",
    "calc_phase_lag_total",
    "calc_fixed_priority_response_time",
    "calc_response_time_bound",
    "calc_temporal_ensemble_weights",
    "calc_watchdog_lease_bound",
    # State estimation & belief expiry
    "calc_belief_error_bound",
    "calc_inertial_coast_errors",
    "calc_quadratic_invalidation_horizon",
    "calc_scalar_kalman_update",
    # Manipulator kinematics
    "calc_dls_joint_rate",
    "calc_two_link_singular_values",
    # Robot policy learning & contact timescales
    "calc_complementary_series_stiffness",
    "calc_contact_timescale",
    "calc_discount_effective_horizon",
    "calc_discount_for_retained_weight",
    "calc_discounted_weight",
    "calc_impact_stiffness_for_force",
    "calc_iterative_decoder_latency",
    "calc_max_decoder_evaluations",
    "calc_penalty_stiffness_from_penetration",
    "calc_series_stiffness",
    "calc_trial_campaign_wall_time",
    # Spatial perception & world representations
    "calc_3dgs_memory_footprint",
    "calc_free_space_expiry",
    "calc_linear_invalidation_horizon",
    "calc_octree_depth",
    "calc_spatial_information_age_displacement",
    "calc_sphere_scan_cells",
    "calc_target_evidence_horizon",
    "calc_teleop_ingestion_budget",
    "calc_tracked_evidence_horizon",
    "calc_tsdf_voxel_grid_budget",
    "calc_voxel_quantization_error",
    # Sensing & calibration error scales
    "calc_contrast_visibility_range",
    "calc_lever_arm_error",
    "calc_scan_sector_angle",
    "calc_stereo_baseline_bias",
    "calc_stereo_depth_sigma",
    "calc_stereo_range_for_sigma",
    "calc_thermal_expansion",
    # Stopping envelopes & braking blends
    "calc_blend_reserve_use",
    "calc_braking_time",
    "calc_c2_stop_suffix",
    "calc_latch_contact_stopping_profile",
    "calc_max_permitted_velocity",
    "calc_safe_stopping_distance",
    "calc_scurve_max_permitted_velocity",
    "calc_scurve_rest_to_rest_time",
    "calc_scurve_stop_distance",
    "calc_scurve_stop_time",
    "calc_smoothstep_braking_blend",
    "calc_stopping_crossover_speed",
    "calc_travel_between_speeds",
]
