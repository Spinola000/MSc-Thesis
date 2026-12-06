"""Test integrator settings for n random probes propagation.

This script provides a simple and fast way to test multiple integrator settings
for propagation of n random hopping probes around a small body.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator

from ASGARD import OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels
from ASGARD.simulation.simulation_inputs import (
    get_rnd_kaula_coeff_matrices,
    get_rnd_surface_initial_states,
)

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_ditc = {key: value for key, value in vars(parsed_args).items() if value is not None}

load_all_spice_kernels()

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
number_of_probes = 500
time_separation_between_probes = 150.111111  # seconds
time_until_first_launch = 10.0  # seconds
probe_mass = 0.2  # kg
probe_reference_area = np.pi * 0.03**2  # m^2
probe_radiation_pressure_coefficient = 1.2
probe_launch_seed = 2028

# Integrator settings to test
integrators_to_test = {
    "rk4": propagation_setup.integrator.rkf_45,
    "rk5 (rkf45 higher, Bennu_01)": (
        propagation_setup.integrator.rkf_45,
        propagation_setup.integrator.OrderToIntegrate.higher,
    ),
    "rk5": propagation_setup.integrator.rkf_56,
    "rk7": propagation_setup.integrator.rkf_78,
    "rk8": propagation_setup.integrator.rkf_89,
}

benchmark_settings = [propagation_setup.integrator.rkf_89, 0.1]
time_steps_to_test = [1, 5, 10, 20, 50, 100, 200, 300]

if "output_dir" in argument_ditc:
    CASE_STUDY_OUTPUT = Path(argument_ditc["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Numerical_Analysis" / "n_random_probes_integrator_test"
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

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

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

bodies_to_create = ["Sun"]

bodies_settings = environment_setup.get_default_body_settings(
    bodies_to_create,
    base_frame_origin,
    base_frame_orientation,
)

# Add small body
bodies_settings.add_empty_settings(small_body_name)
small_body_settings = bodies_settings.get(small_body_name)

small_body_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
    frame_orientation="J2000"
)

small_body_settings.rotation_model_settings = environment_setup.rotation_model.simple_from_spice(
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
small_body_settings.gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
    gravitational_parameter=gravitational_parameter,
    reference_radius=reference_radius,
    normalized_cosine_coefficients=normalized_cosine_coefficients,
    normalized_sine_coefficients=normalized_sine_coefficients,
    associated_reference_frame=small_body_name,
)
small_body_settings.shape_settings = environment_setup.shape.spherical(reference_radius)

# Add probes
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

bodies = environment_setup.create_system_of_bodies(bodies_settings)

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

# ============================================================================
# PROPAGATION TESTS
# ============================================================================

dynamics_simulators = {}
propagation_results = {}

for integrator_name, integrator_type_info in integrators_to_test.items():
    print(f"\nTesting integrator: {integrator_name}")
    dynamics_simulators[integrator_name] = []
    propagation_results[integrator_name] = []

    for time_step in time_steps_to_test:
        print(f"  Time step: {time_step} s")

        if isinstance(integrator_type_info, tuple):
            integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
                time_step,
                integrator_type_info[0],
                integrator_type_info[1],
            )
        else:
            integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
                time_step,
                integrator_type_info,
            )

        acceleration_models = {probe:propagation_setup.create_acceleration_models(
            bodies,
            {probe: acceleration_settings},
            bodies_to_propagate=[probe],
            central_bodies=[small_body_name]
        ) for probe in probes}
        propagator_settings = propagation_setup.propagator.multi_arc(
            [
                propagation_setup.propagator.translational(
                    central_bodies=[small_body_name],
                    acceleration_models=acceleration_models[probe],
                    bodies_to_integrate=[probe],
                    initial_states=probe_initial_states[probe],
                    initial_time=probe_initial_times[probe],
                    integrator_settings=integrator_settings,
                    termination_settings=termination_settings[probe],
                    propagator=propagation_setup.propagator.cowell,
                )
                for probe in probes
            ],
        )

        dynamics_simulator = create_dynamics_simulator(bodies, propagator_settings)
        dynamics_simulators[integrator_name].append(dynamics_simulator)
        propagation_results[integrator_name].append(
            dynamics_simulator.propagation_results
        )

# ============================================================================
# BENCHMARK PROPAGATION
# ============================================================================

benchmark_integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_settings[1],
    benchmark_settings[0],
)

benchmark_acceleration_models = {probe: propagation_setup.create_acceleration_models(
    bodies,
    {probe: acceleration_settings},
    bodies_to_propagate= [probe],
    central_bodies=[small_body_name]
) for probe in probes}

benchmark_propagator_settings = propagation_setup.propagator.multi_arc(
    [
        propagation_setup.propagator.translational(
            central_bodies=[small_body_name],
            acceleration_models=benchmark_acceleration_models[probe],
            bodies_to_integrate=[probe],
            initial_states=probe_initial_states[probe],
            initial_time=probe_initial_times[probe],
            integrator_settings=benchmark_integrator_settings,
            termination_settings=termination_settings[probe],
            propagator=propagation_setup.propagator.cowell,
        )
        for probe in probes
    ],
)

benchmark_dynamics_simulator = create_dynamics_simulator(
    bodies, benchmark_propagator_settings
)

# %% ============================================================================
# ANALYSIS
# ============================================================================

benchmark_results = benchmark_dynamics_simulator.propagation_results

max_position_error_per_integrator = {}
max_velocity_error_per_integrator = {}

print("\nProcessing results...")

benchmark_state_history_per_body = {probe: benchmark_results.single_arc_results[i].state_history
    for i, probe in enumerate(probes)}

for integrator_name, results_list in propagation_results.items():
    max_position_error_per_integrator[integrator_name] = []
    max_velocity_error_per_integrator[integrator_name] = []
    print(f"Processing integrator: {integrator_name}")

    for i, time_step in enumerate(time_steps_to_test):
        print(f"  Time step: {time_step} s")
        all_position_errors = []
        all_velocity_errors = []

        all_results = propagation_results[integrator_name][i].single_arc_results
        # Compare each probe's trajectory with benchmark
        state_history_per_body = {
            probe: all_results[i].state_history
        for i, probe in enumerate(probes)}

        for probe_idx, probe in enumerate(probes):
            
            result = state_history_per_body[probe]
            benchmark_result = benchmark_state_history_per_body[probe]

            for epoch in list(result.keys())[:-1]: # -1 to avoid exact impact moment.
                state = result[epoch]
                benchmark_state = benchmark_result[epoch]
                position_error = np.linalg.norm(state[:3] - benchmark_state[:3])
                velocity_error = np.linalg.norm(state[3:] - benchmark_state[3:])
                all_position_errors.append(position_error)
                all_velocity_errors.append(velocity_error)

        if all_position_errors:
            max_position_error_per_integrator[integrator_name].append(
                np.max(np.array(all_position_errors)[~np.isnan(np.array(all_position_errors))])
            )
            max_velocity_error_per_integrator[integrator_name].append(
                np.max(np.array(all_velocity_errors)[~np.isnan(np.array(all_velocity_errors))])
            )

# %% ============================================================================
# PLOTTING
# ============================================================================

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

for integrator_name, max_position_errors in max_position_error_per_integrator.items():
    num_function_evaluations = []
    for i, time_step in enumerate(time_steps_to_test):
        num_func_eval = 0
        for probe_idx in range(number_of_probes):
            num_func_eval += propagation_results[integrator_name][i].single_arc_results[probe_idx]\
                .total_number_of_function_evaluations
        num_function_evaluations.append(num_func_eval)

    axs[0].plot(
        num_function_evaluations,
        max_position_errors,
        label=integrator_name,
        marker="o"
    )
    axs[1].plot(
        num_function_evaluations,
        max_velocity_error_per_integrator[integrator_name],
        label=integrator_name,
        marker="o"
    )

axs[0].set_xlabel("Number of function evaluations")
axs[0].set_ylabel("Max position error (m)")
axs[0].set_title("Max position error vs number of function evaluations")
axs[0].set_xscale("log")
axs[0].set_yscale("log")
axs[0].legend()
axs[0].grid()

axs[1].set_xlabel("Number of function evaluations")
axs[1].set_ylabel("Max velocity error (m/s)")
axs[1].set_title("Max velocity error vs number of function evaluations")
axs[1].set_xscale("log")
axs[1].set_yscale("log")
axs[1].legend()
axs[1].grid()

fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "max_error_vs_function_evaluations.svg", dpi=300)

# %%
