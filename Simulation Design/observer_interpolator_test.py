""" Tests for error due to state iterpolation.

This script tests what is the position and velocity error due to state interpolation.
"""
import numpy as np
import matplotlib.pyplot as plt

from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator
from tudatpy.dynamics.environment import SystemOfBodies

from NABOO import DATA_DIR, OUTPUT_DIR
from NABOO.data_processing.data_handling import (
    load_all_spice_kernels
)

load_all_spice_kernels()

observer = "Observer"
small_body_name = "Bennu"
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
propagation_time = 3600*24 # seconds
t_init = DateTime(2019, 9, 1 , 12, 0, 0).to_epoch()

benchmark_time_step = 10
integrator_to_use = propagation_setup.integrator.rkf_45

time_steps_to_test = [20, 30, 100, 200]

t_orbital_c = DateTime(2019, 9, 1 , 12, 0, 0).to_epoch()
observer_initial_state = spice.get_body_cartesian_state_at_epoch(
    "ORX",
    "Bennu",
    "J2000",
    "NONE",
    t_orbital_c
)

bodies_to_create = ["Earth", "Sun", "Jupiter"]

bodies_settings = environment_setup.get_default_body_settings(
    bodies_to_create,
    base_frame_origin,
    base_frame_orientation,
)

bodies_settings.add_empty_settings(observer)
observer_settings = bodies_settings.get(observer)
observer_settings.constant_mass = 46 # kg

# %% Add Bennu - This responsibility of setting up the small body can be transfered to some
#  other module.
bodies_settings.add_empty_settings(small_body_name)
bennu_settings = bodies_settings.get(small_body_name) 

# Bennu Ephemeris
bennu_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
    frame_orientation="J2000"
    )

# Bennu Rotation model - Simple rotation model
bennu_settings.rotation_model_settings = environment_setup.rotation_model.simple_from_spice(
    "J2000",
    small_body_name,
    "IAU_Bennu",
    t_init
)

# Bennu Gravity field, from (Chesley et al., 2020)
bennu_settings.gravity_field_settings = (
    environment_setup.gravity_field.from_file_spherical_harmonic(
    str(DATA_DIR / "bennu_SH.txt"), 10, 10, small_body_name
))

benchmark_bodies = environment_setup.create_system_of_bodies(bodies_settings)
acceleration_settings = {
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
}

benchmark_acceleration_models = propagation_setup.create_acceleration_models(
    benchmark_bodies,
    {observer: acceleration_settings},
    bodies_to_propagate=[observer],
    central_bodies=[small_body_name]
)

termination_settings = propagation_setup.propagator.time_termination(t_init + propagation_time)

integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_time_step, integrator_to_use, order_to_use = propagation_setup.integrator.OrderToIntegrate.higher
)

benchmark_propagator_settings = propagation_setup.propagator.translational(
    [small_body_name],
    benchmark_acceleration_models,
    [observer],
    observer_initial_state,
    t_init,
    integrator_settings,
    termination_settings,
    propagation_setup.propagator.cowell,
)

benchmark_dynamics_simulator = create_dynamics_simulator(
    benchmark_bodies,
    benchmark_propagator_settings,
)
benchmark_state_history = benchmark_dynamics_simulator.state_history

system_of_bodies_per_time_step: dict[int, SystemOfBodies] = {}
for time_step in time_steps_to_test:
    bodies = environment_setup.create_system_of_bodies(bodies_settings)

    acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        {observer: acceleration_settings},
        bodies_to_propagate=[observer],
        central_bodies=[small_body_name]
    )

    integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
        time_step, integrator_to_use
    )

    propagator_settings = propagation_setup.propagator.translational(
        [small_body_name],
        acceleration_models,
        [observer],
        observer_initial_state,
        t_init,
        integrator_settings,
        termination_settings,
        propagation_setup.propagator.cowell,
    )
    propagator_settings.processing_settings.set_integrated_result = True

    dynamics_simulator = create_dynamics_simulator(
        bodies,
        propagator_settings,
    )

    system_of_bodies_per_time_step[time_step] = bodies

state_interpolation_errors_per_time_step = {}
times = np.array(list(benchmark_state_history.keys()))
for time_step, bodies in system_of_bodies_per_time_step.items():
    state_interpolation_errors_per_time_step[time_step] = np.empty((times.shape[0], 6))
    for i, (epoch, state) in enumerate(benchmark_state_history.items()):
        interpolated_state = bodies.get(observer).ephemeris.cartesian_state(epoch)
        error = state - interpolated_state
        state_interpolation_errors_per_time_step[time_step][i] = error

fig, ax = plt.subplots(1,2, figsize=(12, 6))
for time_step, errors in state_interpolation_errors_per_time_step.items():
    ax[0].plot(times - times[0], np.linalg.norm(errors[:,:3], axis=1), label=f"Time step: {time_step} s", marker="o")
    ax[1].plot(times - times[0], np.linalg.norm(errors[:,3:], axis=1), label=f"Time step: {time_step} s", marker="o")
ax[0].set_title("Position error due to interpolation")
ax[0].set_xlabel("Time (s)")
ax[0].set_ylabel("Position error (m)")
ax[0].set_yscale("log")
ax[0].grid()
ax[1].set_title("Velocity error due to interpolation")
ax[1].set_xlabel("Time (s)")
ax[1].set_ylabel("Velocity error (m/s)")
ax[1].grid()
ax[1].set_yscale("log")
ax[1].legend()

fig.tight_layout()
fig.show()
