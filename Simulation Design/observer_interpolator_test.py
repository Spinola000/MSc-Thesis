""" Tests for error due to state iterpolation.

This script tests what is the position error due to state interpolation.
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
from tudatpy.dynamics.environment import SystemOfBodies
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
propagation_time = 3600*24 # seconds
t_init = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
gravitational_parameter = scenario_body.gravitational_parameter # m^3/s^2
reference_radius = scenario_body.reference_radius # m
observer_semi_major_axis = argument_dict["bennu_semi_major_axis"] * scenario_body.length_scale # m
gravity_field_degree = 20
gravity_field_order = 20
gravity_field_seed = 2003

benchmark_time_step = 10
integrator_to_use = propagation_setup.integrator.rkf_45
order_to_use = propagation_setup.integrator.OrderToIntegrate.higher

time_steps_to_test = [20, 100, 200, 500, 1000, 3000]

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Numerical_Analysis" / "observer_interpolator_test"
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

benchmark_bodies = environment_setup.create_system_of_bodies(bodies_settings)
acceleration_settings = {
    small_body_name: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            gravity_field_degree, gravity_field_order
        )
    ],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
}

benchmark_acceleration_models = propagation_setup.create_acceleration_models(
    benchmark_bodies,
    {observer: acceleration_settings},
    bodies_to_propagate=[observer],
    central_bodies=[small_body_name]
)

termination_settings = propagation_setup.propagator.time_termination(t_init + propagation_time)

integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_time_step, integrator_to_use, order_to_use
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
        time_step, integrator_to_use, order_to_use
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

position_interpolation_errors_per_time_step = {}
times = np.array(list(benchmark_state_history.keys()))
for time_step, bodies in system_of_bodies_per_time_step.items():
    position_interpolation_errors_per_time_step[time_step] = np.array([
        np.linalg.norm(state[:3] - bodies.get(observer).ephemeris.cartesian_position(epoch))
        for epoch, state in benchmark_state_history.items()
    ])

# The Lagrange interpolator degrades within a few steps of the ends of the propagation, which the
# case studies avoid by starting the observations after the observers (report, chapter 6)
summary_lines = [
    f"{small_body_name}: observer semi-major axis {observer_semi_major_axis:.1f} m "
    f"({observer_semi_major_axis / reference_radius:.2f} R), {propagation_time / 3600:.0f} h, "
    f"benchmark rkf45 higher at {benchmark_time_step} s",
    "time step s | max position error m | max m without the first/last 4 steps | median m",
]
for time_step, position_errors in position_interpolation_errors_per_time_step.items():
    interior = (times - times[0] >= 4 * time_step) & (times[-1] - times >= 4 * time_step)
    summary_lines.append(
        f"{time_step} | {position_errors.max():.3e} | {position_errors[interior].max():.3e} | "
        f"{np.median(position_errors):.3e}"
    )
(CASE_STUDY_OUTPUT / "summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for time_step, position_errors in position_interpolation_errors_per_time_step.items():
    ax.plot(times - times[0], position_errors, label=f"Time step: {time_step} s", marker="o")
ax.set_title("Position error due to interpolation")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position error (m)")
ax.set_yscale("log")
ax.grid()
ax.legend()

fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "interpolation_error.svg", dpi=300)
