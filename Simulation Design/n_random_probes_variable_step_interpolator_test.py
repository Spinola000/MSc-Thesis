"""Tests for error due to state interpolation with n random probes and a variable step integrator.

This script tests the position error due to state interpolation for n random hopping probes
around a small body, propagated with a variable step integrator, as a function of the integrator's
maximum time step.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.dynamics.simulator import create_dynamics_simulator

from ASGARD import OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels, merge_all_arcs_state_history
from ASGARD.simulation.simulation_inputs import (
    get_rnd_kaula_coeff_matrices,
    get_rnd_surface_initial_states,
)

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_ditc = {key: value for key, value in vars(parsed_args).items() if value is not None}

load_all_spice_kernels()

# %%
# ============================================================================
# EASILY MODIFIABLE PARAMETERS
# ============================================================================

# Simulation parameters, as in Bennu_01
small_body_name = "Bennu"
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
t_init = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
simulation_min_duration = 24 * 3600  # seconds

# Small body parameters, as in Bennu_01
gravitational_parameter = 4.8904496746  # m^3/s^2
reference_radius = 246  # m
gravity_field_degree = 20
gravity_field_order = 20
gravity_field_seed = 2003

# Probe parameters, as in Bennu_01
number_of_probes = 400
time_separation_between_probes = 150.111111  # seconds
time_until_first_launch = 10.0  # seconds
probe_mass = 0.2  # kg
probe_reference_area = np.pi * 0.03**2  # m^2
probe_radiation_pressure_coefficient = 1.2
probe_launch_seed = 2028

# Benchmark
benchmark_time_step = 5  # seconds
benchmark_integrator = propagation_setup.integrator.rkf_56
benchmark_order = propagation_setup.integrator.OrderToIntegrate.higher

# Variable step integrator, chosen with n_random_probes_variable_step_integrator_test
integrator_to_use = propagation_setup.integrator.rkdp_87
relative_tolerance = 1e-10
minimum_time_step = 1  # seconds

maximum_time_steps_to_test = [50, 100, 200, 500, np.inf]
# Maximum time step shown on its own in the second plot
maximum_time_step_to_inspect = 200

# Integration steps at the end of each arc left out of the plot, where the ephemeris interpolator
# degrades at the arc boundary
arc_end_points_ignored_in_plot = 6

if "output_dir" in argument_ditc:
    CASE_STUDY_OUTPUT = Path(argument_ditc["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "n_random_probes_variable_step_interpolator_test"
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

# %%
# ============================================================================
# SETUP
# ============================================================================

t_final = t_init + max(
    simulation_min_duration,
    time_separation_between_probes * (number_of_probes - 1) + 2 * 3600,
)

probes = [f"Probe-{i+1:03d}" for i in range(number_of_probes)]

escape_velocity = np.sqrt(2 * gravitational_parameter / reference_radius)

probe_initial_states = {
    probe: probe_initial_state
    for probe, probe_initial_state in zip(
        probes,
        get_rnd_surface_initial_states(
            number_of_initial_states=number_of_probes,
            surface_radius=reference_radius + 5,
            latitude_range=(-90, 90),
            longitude_range=(-180, 180),
            speed_mean=0.1,
            speed_std=0.03,
            speed_min=0.02,
            speed_max=0.9 * escape_velocity,
            flight_path_angle_range=(30, 90),
            seed=probe_launch_seed,
        ),
    )
}

probe_initial_times = {
    probe: t_init + time_until_first_launch + i * time_separation_between_probes
    for i, probe in enumerate(probes)
}

acceleration_settings = {
    small_body_name: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            gravity_field_degree, gravity_field_order
        )
    ],
    "Sun": [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure(),
    ],
}

termination_settings = {probe: propagation_setup.propagator.hybrid_termination([
    propagation_setup.propagator.time_termination(t_final),
    propagation_setup.propagator.dependent_variable_termination(
            propagation_setup.dependent_variable.relative_distance(probe, small_body_name),
            reference_radius,
            use_as_lower_limit=True,
    )
],
fulfill_single_condition=True) for probe in probes}

# %%
# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

bodies_settings = environment_setup.get_default_body_settings(
    ["Sun"],
    base_frame_origin,
    base_frame_orientation,
)

bodies_settings.add_empty_settings(small_body_name)
bennu_settings = bodies_settings.get(small_body_name)

bennu_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
    frame_orientation="J2000"
)

bennu_settings.rotation_model_settings = environment_setup.rotation_model.simple_from_spice(
    "J2000",
    small_body_name,
    "IAU_Bennu",
    t_init
)

normalized_cosine_coefficients, normalized_sine_coefficients = get_rnd_kaula_coeff_matrices(
    max_degree=gravity_field_degree,
    max_order=gravity_field_order,
    K_zonal=0.084,
    std_K_zonal=0.021,
    K_rms=0.026,
    std_K_rms=0.005,
    alpha_rms=2.01,
    std_alpha_rms=0.12,
    alpha_zonal=2.08,
    std_alpha_zonal=0.13,
    min_degree=2,
    seed=gravity_field_seed,
)
bennu_settings.gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
    gravitational_parameter=gravitational_parameter,
    reference_radius=reference_radius,
    normalized_cosine_coefficients=normalized_cosine_coefficients,
    normalized_sine_coefficients=normalized_sine_coefficients,
    associated_reference_frame=small_body_name,
)
bennu_settings.shape_settings = environment_setup.shape.spherical(reference_radius)

for probe in probes:
    bodies_settings.add_empty_settings(probe)
    probe_settings = bodies_settings.get(probe)
    probe_settings.rigid_body_settings = (
        environment_setup.rigid_body.constant_rigid_body_properties(mass=probe_mass)
    )
    probe_settings.radiation_pressure_target_settings = (
        environment_setup.radiation_pressure.cannonball_radiation_target(
            reference_area=probe_reference_area,
            radiation_pressure_coefficient=probe_radiation_pressure_coefficient,
            per_source_occulting_bodies={"Sun": [small_body_name]},
        )
    )

# %%
# ============================================================================
# BENCHMARK PROPAGATION
# ============================================================================

print("Running benchmark propagation...")

benchmark_bodies = environment_setup.create_system_of_bodies(bodies_settings)

benchmark_acceleration_models = {probe:propagation_setup.create_acceleration_models(
    benchmark_bodies,
    {probe: acceleration_settings},
    bodies_to_propagate=[probe],
    central_bodies=[small_body_name]
) for probe in probes}

integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_time_step, benchmark_integrator, benchmark_order
)

benchmark_propagator_settings = propagation_setup.propagator.multi_arc(
    [
        propagation_setup.propagator.translational(
            [small_body_name],
            benchmark_acceleration_models[probe],
            [probe],
            probe_initial_states[probe],
            probe_initial_times[probe],
            integrator_settings,
            termination_settings[probe],
            propagation_setup.propagator.cowell,
        )
        for probe in probes
    ],
)
benchmark_propagator_settings.processing_settings.set_integrated_result = True

benchmark_dynamics_simulator = create_dynamics_simulator(
    benchmark_bodies,
    benchmark_propagator_settings,
)
benchmark_state_history_per_body = merge_all_arcs_state_history(
    benchmark_dynamics_simulator.propagation_results,
    multi_arc_bodies_per_arc=[[probe] for probe in probes]
)

# %%
# ============================================================================
# TEST DIFFERENT MAXIMUM TIME STEPS
# ============================================================================

system_of_bodies_per_maximum_time_step: dict[float, SystemOfBodies] = {}
position_interpolation_errors_per_method: dict[float, dict[str, np.ndarray]] = {}
plotted_errors_count_per_method: dict[float, dict[str, int]] = {}

for maximum_time_step in maximum_time_steps_to_test:
    print(f"  Maximum time step: {maximum_time_step} s")

    bodies = environment_setup.create_system_of_bodies(bodies_settings)

    acceleration_models = {probe: propagation_setup.create_acceleration_models(
        bodies,
        {probe: acceleration_settings},
        bodies_to_propagate=[probe],
        central_bodies=[small_body_name]
    ) for probe in probes}

    integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
        initial_time_step=minimum_time_step,
        coefficient_set=integrator_to_use,
        step_size_control_settings=(
            propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance(
                1e-10,
                1e-10,
            )
        ),
        step_size_validation_settings=propagation_setup.integrator.step_size_validation(
            minimum_step=minimum_time_step,
            maximum_step=maximum_time_step,
            minimum_step_size_handling=propagation_setup.integrator.set_to_minimum_step_silently,
        ),
    )

    propagator_settings = propagation_setup.propagator.multi_arc(
        [
            propagation_setup.propagator.translational(
                [small_body_name],
                acceleration_models[probe],
                [probe],
                probe_initial_states[probe],
                probe_initial_times[probe],
                integrator_settings,
                termination_settings[probe],
                propagation_setup.propagator.cowell,
            )
            for probe in probes
        ],
    )
    propagator_settings.processing_settings.set_integrated_result = True

    dynamics_simulator = create_dynamics_simulator(
        bodies,
        propagator_settings,
    )

    system_of_bodies_per_maximum_time_step[maximum_time_step] = bodies

    # Compute interpolation errors
    position_interpolation_errors_per_method[maximum_time_step] = {}
    plotted_errors_count_per_method[maximum_time_step] = {}

    for i, probe in enumerate(probes):
        arc_epochs = list(
            dynamics_simulator.propagation_results.single_arc_results[i].state_history.keys()
        )
        # The variable step arc can stop before the benchmark arc, its last step crossing the
        # surface may be shorter than the remaining benchmark steps past impact.
        benchmark_times = np.array(
            list(benchmark_state_history_per_body[probe].keys())
        )
        benchmark_times = benchmark_times[benchmark_times <= arc_epochs[-1]]
        plotted_errors_count_per_method[maximum_time_step][probe] = np.count_nonzero(
            benchmark_times
            <= arc_epochs[max(len(arc_epochs) - arc_end_points_ignored_in_plot - 1, 0)]
        )
        position_interpolation_errors_per_method[maximum_time_step][probe] = np.array([
            np.linalg.norm(
                benchmark_state_history_per_body[probe][epoch][:3]
                - bodies.get(probe).ephemeris.cartesian_position(epoch)
            )
            for epoch in benchmark_times
        ])

# %%
# ============================================================================
# PLOTTING
# ============================================================================

# Every benchmark arc is sampled every benchmark_time_step from its own launch, so the errors
# share a time-since-launch grid; probes that have already impacted are NaN from then on.
longest_arc_length = max(
    len(benchmark_state_history_per_body[probe]) for probe in probes
)
time_since_launch = np.arange(longest_arc_length) * benchmark_time_step

errors_matrix_per_method: dict[float, np.ndarray] = {}

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

for maximum_time_step in maximum_time_steps_to_test:
    errors_matrix = np.full((len(probes), longest_arc_length), np.nan)
    for i, probe in enumerate(probes):
        probe_errors = position_interpolation_errors_per_method[maximum_time_step][probe][
            :plotted_errors_count_per_method[maximum_time_step][probe]
        ]
        errors_matrix[i, :probe_errors.size] = probe_errors

    # Zero error (at launch) has no place on a log axis.
    errors_matrix[errors_matrix == 0.0] = np.nan
    errors_matrix_per_method[maximum_time_step] = errors_matrix
    valid_time_mask = np.any(~np.isnan(errors_matrix), axis=0)

    line = ax.plot(
        time_since_launch[valid_time_mask],
        np.nanmedian(errors_matrix[:, valid_time_mask], axis=0),
        linewidth=1.5,
        label=f"dt_max={maximum_time_step}s",
    )[0]
    ax.fill_between(
        time_since_launch[valid_time_mask],
        np.nanmin(errors_matrix[:, valid_time_mask], axis=0),
        np.nanmax(errors_matrix[:, valid_time_mask], axis=0),
        color=line.get_color(),
        alpha=0.25,
    )

ax.set_title("Position error due to interpolation across probes (median, min-max spread)")
ax.set_xlabel("Time since launch (s)")
ax.set_ylabel("Position error (m)")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="best")

fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "interpolation_error_spread.svg", dpi=300)
fig.savefig(CASE_STUDY_OUTPUT / "interpolation_error_spread.png", dpi=500)

# %%
errors_matrix = errors_matrix_per_method[maximum_time_step_to_inspect]
valid_time_mask = np.any(~np.isnan(errors_matrix), axis=0)

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

line = ax.plot(
    time_since_launch[valid_time_mask],
    np.nanmedian(errors_matrix[:, valid_time_mask], axis=0),
    linewidth=1.5,
    label="median",
)[0]
ax.fill_between(
    time_since_launch[valid_time_mask],
    np.nanmin(errors_matrix[:, valid_time_mask], axis=0),
    np.nanmax(errors_matrix[:, valid_time_mask], axis=0),
    color=line.get_color(),
    alpha=0.25,
    label="min-max spread",
)

ax.set_title(
    "Position error due to interpolation across probes, "
    f"dt_max={maximum_time_step_to_inspect}s"
)
ax.set_xlabel("Time since launch (s)")
ax.set_ylabel("Position error (m)")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="best")

fig.tight_layout()
fig.show()
fig.savefig(
    CASE_STUDY_OUTPUT / f"interpolation_error_spread_dt_max_{maximum_time_step_to_inspect}.svg",
    dpi=300,
)
fig.savefig(
    CASE_STUDY_OUTPUT / f"interpolation_error_spread_dt_max_{maximum_time_step_to_inspect}.png",
    dpi=500,
)

# %%
