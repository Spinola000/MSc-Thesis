"""Test integrator settings for observer orbit propagation.

This script provides a simple and fast way to test multiple integrator settings
for observer orbit propagation.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.element_conversion import keplerian_to_cartesian_elementwise
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels
from ASGARD.simulation.scenario_bodies import DefaultScenarioBodies, add_scenario_body_settings

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument(
    "-b", "--body", choices=[body.value.name for body in DefaultScenarioBodies], default="Bennu"
)
# Observer semi-major axis for Bennu, scaled with the reference radius for the other bodies
arg_parser.add_argument("-a", "--bennu_semi_major_axis", type=float, default=1500.0)
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

load_all_spice_kernels()

scenario_body = DefaultScenarioBodies[argument_dict["body"].upper()].value
observer = "Observer"
small_body_name = scenario_body.name
# Apophis: gravity field of the radar shape model at the enclosing-sphere radius R_B, which replaces
# the reference radius (launch sphere, shape, scaling), as in the Apophis case studies
APOPHIS_SPHERICAL_HARMONIC_FILE = DATA_DIR / "Apophis_SH_v233s7_deg20.txt"
if small_body_name == "Apophis":
    scenario_body = dataclasses.replace(
        scenario_body,
        reference_radius=float(np.loadtxt(APOPHIS_SPHERICAL_HARMONIC_FILE, max_rows=1)[1]),
    )
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
propagation_time = 3600*24 # secondss
t_init = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
gravitational_parameter = scenario_body.gravitational_parameter # m^3/s^2
reference_radius = scenario_body.reference_radius # m
observer_semi_major_axis = argument_dict["bennu_semi_major_axis"] * scenario_body.length_scale # m
gravity_field_degree = 20
gravity_field_order = 20
gravity_field_seed = 2003

integrators_to_test = {
    "rk4": propagation_setup.integrator.rkf_45,
    "rk5": propagation_setup.integrator.rkf_56,
    "rk5 (rkf45 higher, Bennu_01)": (
        propagation_setup.integrator.rkf_45,
        propagation_setup.integrator.OrderToIntegrate.higher,
    ),
    #"rk6": (
    #    propagation_setup.integrator.rkf_56,
    #    propagation_setup.integrator.OrderToIntegrate.higher
    #),
    "rk7": propagation_setup.integrator.rkf_78,
    "rk8": propagation_setup.integrator.rkf_89,
}

benchmark_settings = [propagation_setup.integrator.rkf_89, 0.1]


time_steps_to_test = [1, 5, 10, 20, 50, 100, 200, 300]

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Numerical_Analysis" / "observer_integrator_test"
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

observer_initial_state = keplerian_to_cartesian_elementwise(
    semi_major_axis=observer_semi_major_axis, # m
    eccentricity=0.1,
    inclination=np.deg2rad(62.0),
    argument_of_periapsis=np.deg2rad(97.15),
    longitude_of_ascending_node=np.deg2rad(164.0),
    true_anomaly=np.deg2rad(111.0),
    gravitational_parameter=gravitational_parameter,
)

bodies_to_create = ["Sun"]

bodies_settings = environment_setup.get_default_body_settings(
    bodies_to_create,
    base_frame_origin,
    base_frame_orientation,
)

bodies_settings.add_empty_settings(observer)

# %% Small body: ephemeris, rotation and Kaula gravity field (Kaula draw as in Bennu_01)
add_scenario_body_settings(
    bodies_settings,
    scenario_body,
    t_init,
    gravity_field_degree,
    gravity_field_order,
    gravity_field_seed,
    global_frame_orientation=base_frame_orientation,
)
if small_body_name == "Apophis":
    bodies_settings.get(small_body_name).gravity_field_settings = (
        environment_setup.gravity_field.from_file_spherical_harmonic(
            str(APOPHIS_SPHERICAL_HARMONIC_FILE), gravity_field_degree,
            gravity_field_order, small_body_name,
        )
    )

bodies =environment_setup.create_system_of_bodies(bodies_settings)
acceleration_settings = {
    small_body_name: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            gravity_field_degree, gravity_field_order
        )
    ],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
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

summary_lines = [
    f"{small_body_name}: observer semi-major axis {observer_semi_major_axis:.1f} m "
    f"({observer_semi_major_axis / reference_radius:.2f} R), {propagation_time / 3600:.0f} h, "
    f"benchmark {benchmark_settings[0]} at {benchmark_settings[1]} s",
    "integrator | time step s | max position error m | max velocity error m/s | function evaluations",
]
for integrator_name in propagation_results:
    for i, time_step in enumerate(time_steps_to_test):
        summary_lines.append(
            f"{integrator_name} | {time_step} | {max_position_error_per_integrator[integrator_name][i]:.3e} | "
            f"{max_velocity_error_per_integrator[integrator_name][i]:.3e} | "
            f"{propagation_results[integrator_name][i].total_number_of_function_evaluations}"
        )
(CASE_STUDY_OUTPUT / "summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))

# %% Plot error as a function of number of function evaluations for each integrator
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
for integrator_name, max_position_errors in max_position_error_per_integrator.items():
    num_function_evaluations = []
    for i, time_step in enumerate(time_steps_to_test):
        num_func_eval = propagation_results[integrator_name][i].total_number_of_function_evaluations
        num_function_evaluations += [num_func_eval]
    axs[0].plot(num_function_evaluations, max_position_errors, label=integrator_name, marker="o")
    axs[1].plot(
        num_function_evaluations,
        max_velocity_error_per_integrator[integrator_name],
        label=integrator_name,
        marker="o",
    )
axs[0].set_ylabel("Max position error (m)")
axs[0].set_title("Max position error vs number of function evaluations")
axs[1].set_ylabel("Max velocity error (m/s)")
axs[1].set_title("Max velocity error vs number of function evaluations")
for ax in axs:
    ax.set_xlabel("Number of function evaluations")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid()
fig.tight_layout()
fig.text(0.5, -0.02, f"Each dot corresponds to a tested time step: {time_steps_to_test} s", ha="center", fontsize=9)
fig.savefig(
    CASE_STUDY_OUTPUT / "max_error_vs_function_evaluations.svg", dpi=300, bbox_inches="tight"
)
plt.show()
# %%
