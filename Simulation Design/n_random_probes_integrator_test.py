"""Test integrator settings for n random probes propagation.

This script provides a simple and fast way to test multiple integrator settings
for propagation of n random hopping probes around a small body.
"""
import numpy as np
import matplotlib.pyplot as plt

from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator

from NABOO import DATA_DIR
from NABOO.data_processing.data_handling import load_all_spice_kernels
from NABOO.simulation.simulation_inputs import gen_rnd_surface_initial_states

load_all_spice_kernels()

# ============================================================================
# EASILY MODIFIABLE PARAMETERS
# ============================================================================

# Simulation parameters
small_body_name = "Bennu"
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
bonus_time_after_last_probe = 3600  # seconds

# Probe parameters
number_of_probes = 50
time_separation_between_probes = 50  # seconds
propagation_time = time_separation_between_probes * (number_of_probes - 1)\
    + bonus_time_after_last_probe

# Integrator settings to test
integrators_to_test = {
    "rk4": propagation_setup.integrator.rkf_45,
    "rk5": propagation_setup.integrator.rkf_56,
    "rk7": propagation_setup.integrator.rkf_78,
    "rk8": propagation_setup.integrator.rkf_89,
}

benchmark_settings = [propagation_setup.integrator.rkf_89, 0.1]
time_steps_to_test = [1, 5, 10, 20, 30, 60, 100, 200]

# ============================================================================
# SETUP
# ============================================================================

t_init = DateTime(2019, 9, 1, 12, 0, 0).to_epoch()
t_orbital_c = DateTime(2019, 9, 1, 12, 0, 0).to_epoch()

observer_initial_state = spice.get_body_cartesian_state_at_epoch(
    "ORX",
    small_body_name,
    "J2000",
    "NONE",
    t_orbital_c
)

R_small_body = spice.get_average_radius(small_body_name) + 30

probes = [f"Probe-{i+1:03d}" for i in range(number_of_probes)]

probe_initial_states = {
    probe: probe_initial_state
    for probe, probe_initial_state in zip(
        probes,
        gen_rnd_surface_initial_states(
            number_of_initial_states=number_of_probes,
            surface_radius=R_small_body,
            latitude_range= (-90, 90),
            longitude_range=(-180, 180),
            speed_mean=0.1,
            speed_std=0.02,
            flight_path_angle_range=(10, 50),
            seed=2003,
        ),
    )
}

probe_initial_times = {
    probe: t_init + i * time_separation_between_probes
    for i, probe in enumerate(probes)
}

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

bodies_to_create = ["Earth", "Sun", "Jupiter"]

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

small_body_settings.gravity_field_settings = (
    environment_setup.gravity_field.from_file_spherical_harmonic(
        str(DATA_DIR / "bennu_SH.txt"), 10, 10, small_body_name
    )
)

# Add probes
for probe in probes:
    bodies_settings.add_empty_settings(probe)

bodies = environment_setup.create_system_of_bodies(bodies_settings)

acceleration_settings = {
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
}

termination_settings = {probe: propagation_setup.propagator.hybrid_termination([
    propagation_setup.propagator.time_termination(
        t_init + propagation_time
    ),
    propagation_setup.propagator.dependent_variable_termination(
            propagation_setup.dependent_variable.relative_distance(probe, small_body_name),
            R_small_body,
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
        for probe_idx, probe in enumerate(probes):
            state_history_per_body = {
                probe: all_results[probe_idx].state_history
            for i, probe in enumerate(probes)}
            result = state_history_per_body[probe]
            benchmark_result = benchmark_state_history_per_body[probe]

            for epoch, state in result.items():
                if epoch not in benchmark_result:
                    continue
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

# %%
