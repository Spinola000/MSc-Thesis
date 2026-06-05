"""Tests for error due to state interpolation with n random probes.

This script tests the position and velocity error due to state interpolation
for n random hopping probes around a small body.
"""
import numpy as np
import matplotlib.pyplot as plt

from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator
from tudatpy.dynamics.environment import SystemOfBodies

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
propagation_time = 3600 * 24  # seconds

# Probe parameters
number_of_probes = 50
time_separation_between_probes = 50  # seconds

# Benchmark and interpolation parameters
benchmark_time_step = 10  # seconds
integrator_to_use = propagation_setup.integrator.rk_4

time_steps_to_test = [20, 30, 100, 200]

# Interpolation methods to test
interpolation_methods = {
    "lagrange_4": {
        "name": "Lagrange 4th order",
        "interpolator": environment_setup.interpolation.lagrange(4),
    },
    "lagrange_6": {
        "name": "Lagrange 6th order",
        "interpolator": environment_setup.interpolation.lagrange(6),
    },
    "cubic_spline": {
        "name": "Cubic Spline",
        "interpolator": environment_setup.interpolation.cubic_spline(),
    },
}

# ============================================================================
# SETUP
# ============================================================================

t_init = DateTime(2019, 9, 1, 12, 0, 0).to_epoch()
t_orbital_c = DateTime(2019, 9, 1, 12, 0, 0).to_epoch()

R_small_body = spice.get_average_radius(small_body_name) + 30

probes = [f"Probe-{i+1:03d}" for i in range(number_of_probes)]

probe_initial_states = {
    probe: probe_initial_state
    for probe, probe_initial_state in zip(
        probes,
        gen_rnd_surface_initial_states(
            number_of_initial_states=number_of_probes,
            surface_radius=R_small_body,
            latitude_range=(-90, 90),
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

bodies_to_create = ["Earth", "Sun", "Jupiter"]

acceleration_settings = {
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
}

termination_settings = propagation_setup.propagator.time_termination(
    t_init + propagation_time
)

# ============================================================================
# BENCHMARK PROPAGATION
# ============================================================================

print("Running benchmark propagation...")

bodies_settings = environment_setup.get_default_body_settings(
    bodies_to_create,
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

bennu_settings.gravity_field_settings = (
    environment_setup.gravity_field.from_file_spherical_harmonic(
        str(DATA_DIR / "bennu_SH.txt"), 10, 10, small_body_name
    )
)

for probe in probes:
    bodies_settings.add_empty_settings(probe)

benchmark_bodies = environment_setup.create_system_of_bodies(bodies_settings)

benchmark_acceleration_models = propagation_setup.create_acceleration_models(
    benchmark_bodies,
    {probe: acceleration_settings for probe in probes},
    bodies_to_propagate=probes,
    central_bodies=[small_body_name]
)

integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_time_step, integrator_to_use
)

benchmark_propagator_settings = propagation_setup.propagator.multi_arc(
    [
        propagation_setup.propagator.translational(
            [small_body_name],
            benchmark_acceleration_models,
            [probe],
            probe_initial_states[probe],
            probe_initial_times[probe],
            integrator_settings,
            termination_settings,
            propagation_setup.propagator.cowell,
        )
        for probe in probes
    ],
    transfer_propagator_settings=[]
)

benchmark_dynamics_simulator = create_dynamics_simulator(
    benchmark_bodies,
    benchmark_propagator_settings,
)
benchmark_state_history_per_body = benchmark_dynamics_simulator.state_history_per_body

# ============================================================================
# TEST DIFFERENT INTERPOLATION METHODS
# ============================================================================

system_of_bodies_per_interpolation: dict[str, dict[int, SystemOfBodies]] = {}
state_interpolation_errors_per_method = {}

for interp_method_key, interp_config in interpolation_methods.items():
    print(f"\nTesting interpolation method: {interp_config['name']}")

    system_of_bodies_per_interpolation[interp_method_key] = {}
    state_interpolation_errors_per_method[interp_method_key] = {}

    for time_step in time_steps_to_test:
        print(f"  Time step: {time_step} s")

        bodies_settings = environment_setup.get_default_body_settings(
            bodies_to_create,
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

        bennu_settings.gravity_field_settings = (
            environment_setup.gravity_field.from_file_spherical_harmonic(
                str(DATA_DIR / "bennu_SH.txt"), 10, 10, small_body_name
            )
        )

        for probe in probes:
            bodies_settings.add_empty_settings(probe)

        bodies = environment_setup.create_system_of_bodies(bodies_settings)

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies,
            {probe: acceleration_settings for probe in probes},
            bodies_to_propagate=probes,
            central_bodies=[small_body_name]
        )

        integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
            time_step, integrator_to_use
        )

        propagator_settings = propagation_setup.propagator.multi_arc(
            [
                propagation_setup.propagator.translational(
                    [small_body_name],
                    acceleration_models,
                    [probe],
                    probe_initial_states[probe],
                    probe_initial_times[probe],
                    integrator_settings,
                    termination_settings,
                    propagation_setup.propagator.cowell,
                )
                for probe in probes
            ],
            transfer_propagator_settings=[]
        )
        propagator_settings.processing_settings.set_integrated_result = True

        dynamics_simulator = create_dynamics_simulator(
            bodies,
            propagator_settings,
        )

        system_of_bodies_per_interpolation[interp_method_key][time_step] = bodies

        # Compute interpolation errors
        state_interpolation_errors_per_method[interp_method_key][time_step] = {}

        for probe in probes:
            benchmark_times = np.array(
                list(benchmark_state_history_per_body[probe].keys())
            )
            errors = np.empty((benchmark_times.shape[0], 6))

            for i, epoch in enumerate(benchmark_times):
                benchmark_state = benchmark_state_history_per_body[probe][epoch]
                interpolated_state = bodies.get(probe).ephemeris.cartesian_state(epoch)
                errors[i] = benchmark_state - interpolated_state

            state_interpolation_errors_per_method[interp_method_key][time_step][
                probe
            ] = errors

# ============================================================================
# PLOTTING
# ============================================================================

fig, axs = plt.subplots(len(interpolation_methods), 2, figsize=(14, 5 * len(interpolation_methods)))

if len(interpolation_methods) == 1:
    axs = axs.reshape(1, -1)

for row, (interp_key, interp_config) in enumerate(interpolation_methods.items()):
    print(f"\nPlotting: {interp_config['name']}")

    for probe_idx, probe in enumerate(probes[:3]):  # Plot first 3 probes for clarity
        benchmark_times = np.array(
            list(benchmark_state_history_per_body[probe].keys())
        )

        for time_step in time_steps_to_test:
            errors = state_interpolation_errors_per_method[interp_key][time_step][probe]

            axs[row, 0].plot(
                benchmark_times - benchmark_times[0],
                np.linalg.norm(errors[:, :3], axis=1),
                label=f"{probe}, dt={time_step}s",
                marker="o",
                markersize=3
            )
            axs[row, 1].plot(
                benchmark_times - benchmark_times[0],
                np.linalg.norm(errors[:, 3:], axis=1),
                label=f"{probe}, dt={time_step}s",
                marker="o",
                markersize=3
            )

    axs[row, 0].set_title(f"{interp_config['name']} - Position error due to interpolation")
    axs[row, 0].set_xlabel("Time (s)")
    axs[row, 0].set_ylabel("Position error (m)")
    axs[row, 0].set_yscale("log")
    axs[row, 0].grid()
    axs[row, 0].legend(fontsize=8, loc="best")

    axs[row, 1].set_title(f"{interp_config['name']} - Velocity error due to interpolation")
    axs[row, 1].set_xlabel("Time (s)")
    axs[row, 1].set_ylabel("Velocity error (m/s)")
    axs[row, 1].set_yscale("log")
    axs[row, 1].grid()
    axs[row, 1].legend(fontsize=8, loc="best")

fig.tight_layout()
fig.show()

# %%
