""" Tests for error due to state iterpolation.

This script tests what is the position error due to state interpolation.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.element_conversion import keplerian_to_cartesian_elementwise
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.dynamics.simulator import create_dynamics_simulator

from ASGARD import OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels
from ASGARD.simulation.simulation_inputs import get_rnd_kaula_coeff_matrices

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_ditc = {key: value for key, value in vars(parsed_args).items() if value is not None}

load_all_spice_kernels()

observer = "Observer"
small_body_name = "Bennu"
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
propagation_time = 3600*24 # seconds
t_init = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
gravitational_parameter = 4.8904496746 # m^3/s^2
reference_radius = 246 # m
gravity_field_degree = 20
gravity_field_order = 20
gravity_field_seed = 2003

benchmark_time_step = 10
integrator_to_use = propagation_setup.integrator.rkf_45
order_to_use = propagation_setup.integrator.OrderToIntegrate.higher

time_steps_to_test = [20, 100, 200, 500, 1000, 3000]

if "output_dir" in argument_ditc:
    CASE_STUDY_OUTPUT = Path(argument_ditc["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "observer_interpolator_test"
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

observer_initial_state = keplerian_to_cartesian_elementwise(
    semi_major_axis=1500.0, # m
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

# Bennu Gravity field, Kaula draw as in Bennu_01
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
