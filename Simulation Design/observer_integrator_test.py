"""Test integrator settings for observer orbit propagation.

This script provides a simple and fast way to test multiple integrator settings
for observer orbit propagation.
"""
import numpy as np
import matplotlib.pyplot as plt

from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator

from NABOO import DATA_DIR, OUTPUT_DIR
from NABOO.data_processing.data_handling import (
    load_all_spice_kernels
)

load_all_spice_kernels()

observer = "Observer"
small_body_name = "Bennu"
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
propagation_time = 3600*24 # secondss
t_init = DateTime(2019, 9, 1 , 12, 0, 0).to_epoch()

integrators_to_test = {
    "rk4": propagation_setup.integrator.rkf_45,
    "rk5": propagation_setup.integrator.rkf_56,
    #"rk6": (
    #    propagation_setup.integrator.rkf_56,
    #    propagation_setup.integrator.OrderToIntegrate.higher
    #),
    "rk7": propagation_setup.integrator.rkf_78,
    "rk8": propagation_setup.integrator.rkf_89,
}

benchmark_settings = [propagation_setup.integrator.rkf_89, 0.1]


time_steps_to_test = [1, 5, 10, 20, 30, 60, 100, 200, 300, 600, 1000]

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

# %% Add Bennu - This responsability of setting up the small body can be transfered to some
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

bodies = environment_setup.create_system_of_bodies(bodies_settings)
acceleration_settings = {
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
}

acceleration_models = propagation_setup.create_acceleration_models(
    bodies,
    {observer: acceleration_settings},
    bodies_to_propagate=[observer],
    central_bodies=[small_body_name]
)

termination_settings = propagation_setup.propagator.time_termination(t_init + propagation_time)
dynamics_simulators = {}
propagation_results = {}
for integrator_name, integrator_type_info in integrators_to_test.items():
    dynamics_simulators[integrator_name] = []
    propagation_results[integrator_name] = []
    for time_step in time_steps_to_test:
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
        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=[small_body_name],
            acceleration_models=acceleration_models,
            bodies_to_integrate=[observer],
            initial_states=observer_initial_state,
            initial_time=t_init,
            integrator_settings=integrator_settings,
            termination_settings=termination_settings,
            propagator=propagation_setup.propagator.cowell,
        )
        propagator_settings.print_settings.print_initial_and_final_conditions = True
        dynamics_simulators[integrator_name] += [
            create_dynamics_simulator(bodies, propagator_settings)
        ]
        propagation_results[integrator_name] += [
            dynamics_simulators[integrator_name][-1].propagation_results
        ]


benchmark_integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_settings[1],
    benchmark_settings[0],
)
benchmark_propagator_settings = propagation_setup.propagator.translational(
    central_bodies=[small_body_name],
    acceleration_models=acceleration_models,
    bodies_to_integrate=[observer],
    initial_states=observer_initial_state,
    initial_time=t_init,
    integrator_settings=benchmark_integrator_settings,
    termination_settings=termination_settings,
    propagator=propagation_setup.propagator.cowell,
)
benchmark_propagator_settings.print_settings.print_initial_and_final_conditions = True
benchmark_dynamics_simulator = create_dynamics_simulator(bodies, benchmark_propagator_settings)
benchmark_results = benchmark_dynamics_simulator.propagation_results
max_position_error_per_integrator = {}
max_velocity_error_per_integrator = {}

benchmark_state_history = benchmark_results.state_history
benchmark_last_epoch = list(benchmark_state_history.keys())[-1]
for integrator_name, results in propagation_results.items():
    max_position_error_per_integrator[integrator_name] = []
    max_velocity_error_per_integrator[integrator_name] = []
    print(f"Processing results for integrator: {integrator_name}")
    for i, time_step in enumerate(time_steps_to_test):
        print(f"  Time step: {time_step} s")
        position_errors = {}
        velocity_errors = {}
        for epoch, state in results[i].state_history.items():
            if epoch > benchmark_last_epoch:
                continue
            benchmark_state = benchmark_state_history[epoch]
            position_errors[epoch] = np.linalg.norm(state[:3] - benchmark_state[:3])
            velocity_errors[epoch] = np.linalg.norm(state[3:] - benchmark_state[3:])
        position_errors_array = np.array(list(position_errors.values()))
        velocity_errors_array = np.array(list(velocity_errors.values()))
        max_position_error_per_integrator[integrator_name] += [np.max(position_errors_array)]
        max_velocity_error_per_integrator[integrator_name] += [np.max(velocity_errors_array)]

# %% Plot error as a function of number of function evaluations for each integrator
fig, axs = plt.subplots(1,1, figsize=(10, 6))
for integrator_name, max_position_errors in max_position_error_per_integrator.items():
    num_function_evaluations = []
    for i, time_step in enumerate(time_steps_to_test):
        num_func_eval = propagation_results[integrator_name][i].total_number_of_function_evaluations
        num_function_evaluations += [num_func_eval]
    axs.plot(num_function_evaluations, max_position_errors, label=integrator_name, marker="o")
axs.set_xlabel("Number of function evaluations")
axs.set_ylabel("Max position error (m)")
axs.set_title("Max position error vs number of function evaluations for different integrators")
axs.set_xscale("log")
axs.set_yscale("log")
axs.legend()
plt.grid()
fig.text(0.5, -0.02, f"Each dot corresponds to a tested time step: {time_steps_to_test} s", ha="center", fontsize=9)
plt.show()
# %%
