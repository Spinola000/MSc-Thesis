"""Case study Bennu - IOD only.

Same scenario as Bennu_01_single_case.py, run up to and including the initial orbit
determination, followed by the IOD diagnostics. Every IOD stage is compared to the truth: the
two-range Gooding state (first and last range), the patched-Lambert state (ranges at every knot)
and the refined state.
"""
import argparse
import csv
import sys
from pathlib import Path
from time import time

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    keplerian_to_cartesian_elementwise,
)
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import (
    environment_setup,
    parameters_setup,
    propagation_setup,
)
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.observations import observations_processing

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import (
    OpticalObservationCollectionManager,
    load_all_spice_kernels,
    write_error_statistics_latex_table,
)
from ASGARD.data_processing.plotting import (
    plot_arc_orbit_data_historiogram,
    plot_arc_pixel_coordinates_with_gradient,
    plot_IOD_errors_per_arc_length,
    plot_kepler_deviation_per_arc,
    plot_pixel_coordinates,
    plot_straight_line_deviation_per_arc,
    trajectory_3d,
    trajectory_3d_no_identification,
)
from ASGARD.estimation.initial_orbit_determination import (
    IOD_N_Gooding,
    estimate_gravitational_parameter_and_observer_states,
    pixels_to_inertial_lines_of_sight,
)
from ASGARD.simulation.observation_simulators import SingleBodyCameraPixelsSimulator
from ASGARD.simulation.simulation_inputs import (
    get_maximum_reachable_radius,
    get_rnd_kaula_coeff_matrices,
    get_rnd_surface_initial_states,
)

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument("--n_observers", type=int)
arg_parser.add_argument("--secondary_camera", choices=["primary", "secondary"])
arg_parser.add_argument("--no_iod_sh_estimation", action="store_true", default=None)
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

start_time = time()

# %%
# Case study constants

# Small body properties
SMALL_BODY_NAME = "Bennu"
SPHERICAL_HARMONIC_FILE = DATA_DIR / "bennu_SH.txt"
USE_KAULA_GRAVITY = True
GRAVITATIONAL_PARAMETER = 4.8904496746
# Kaula rule for Bennu, see Bennu_01_single_case.py; only valid at this reference radius
REFERENCE_RADIUS = 246
KAULA_ZONAL = 0.084
STD_KAULA_ZONAL = 0.021
KAULA_ALPHA_ZONAL = 2.08
STD_KAULA_ALPHA_ZONAL = 0.13
KAULA_RMS = 0.026
STD_KAULA_RMS = 0.005
KAULA_ALPHA_RMS = 2.01
STD_KAULA_ALPHA_RMS = 0.12

# Camera properties - the first observer carries the primary camera, all others the secondary
PRIMARY_CAMERA = {
    "sensor_size": (2592, 2192), # px
    "pixel_size": 6.5e-3, # mm
    "focal_length": 85, # mm
    "optical_center": (1296.0, 1096.0), # px
    "noise_std": 0.1, # px
}
SECONDARY_CAMERA = {
    "sensor_size": (1000, 1000), # px
    "pixel_size": 3.5e-3, # mm
    "focal_length": 5.76, # mm
    "optical_center": (500, 500), # px
    "noise_std": 1.0, # px
}

# "primary" gives the secondary observers the same camera as the main one
SECONDARIES_USE_PRIMARY_CAMERA = argument_dict.get("secondary_camera", "secondary") == "primary"

# Optical target properties
SRP_COEFFICIENT = 1.2
SRP_REFERENCE_AREA = np.pi * 0.03**2 # m^2
TARGET_MASS = 0.2 # kg

# Case geometry
N_OBSERVERS = argument_dict.get("n_observers", 2)
N_TARGETS = 500
TIME_BETWEEN_TARGETS = 150.111111 # seconds
TARGET_LAUNCH_ALTITUDE = 5 # m
TARGET_MAXIMUM_LAUNCH_SPEED = 0.9 # fraction of the escape velocity at the surface
TIME_UNTIL_FIRST_TARGET_LAUNCH = 10.0 # seconds, due to interpolation errors
OBSERVER_ANGULAR_SEPARATION = 20.0 # degrees of true anomaly between consecutive observers
OBSERVER_SEMI_MAJOR_AXIS = 4000 # m
OBSERVER_ECCENTRICITY = 0.1
OBSERVER_INCLINATION = 62 # degrees
OBSERVER_ARGUMENT_OF_PERIAPSIS = 97.15 # degrees
OBSERVER_LONGITUDE_OF_ASCENDING_NODE = 164 # degrees
OBSERVER_FIRST_TRUE_ANOMALY = 111 # degrees

# Simulation settings
SEED = 42
GRAVITY_FIELD_SEED = 42
RNG = np.random.default_rng(SEED)
SIM_START = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
SIM_MIN_DURATION = 24 * 3600 # seconds (Simulation can continue past if targets stay alive)
MIN_NUMBER_OF_OBSERVATIONS = 50
TIME_BETWEEN_OBSERVATIONS = 10.0 # seconds
TIME_BETWEEN_CARTESIAN_OBSERVATIONS = 10.0 * 60 # seconds
CARTESIAN_NOISE_STD = 5.0 # m
MAX_DEGREE = 20
MAX_ORDER = 20
LIGHT_TIME_BUFFER = 1e-4 # seconds

# IOD settings
IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER = 3.0 # m^3/s^2
# Without estimation the refinement keeps point mass + the fixed J2 guess (degree 2, order 0)
IOD_ESTIMATE_SPHERICAL_HARMONICS = not argument_dict.get("no_iod_sh_estimation", False)
IOD_MAX_DEGREE_TO_ESTIMATE = 4 if IOD_ESTIMATE_SPHERICAL_HARMONICS else 2
IOD_MAX_ORDER_TO_ESTIMATE = 4 if IOD_ESTIMATE_SPHERICAL_HARMONICS else 0
IOD_MAXIMUM_GOODING_DURATION = 1e5 # seconds
IOD_OCCLUSION_PENALTY_WEIGHT = 1e2
IOD_OBSERVER_STATE_PERTURBATION = [5, 5, 5, 0.01, 0.01, 0.01] # m and m/s
IOD_RESIDUAL_LIMIT = 3 # px, refined residual std above which the single case drops an arc
IOD_PATCHED_SEGMENT_LENGTH = 500.0 # seconds, None refines the two-range Gooding state only
IOD_PATCHED_SIGMA_DV = 1e-4 # m/s
IOD_INITIAL_REFINEMENT_WINDOW = 2000.0 # seconds, doubled up to the full arc; None fits it at once

# Plotting
PLOT_BOTH_LAMBERT_SOLUTIONS = True # False: only the Lambert solution the refinement kept

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Bennu_IOD" / ("Bennu_IOD_" + str(SEED) + "_" + str(GRAVITY_FIELD_SEED))
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

# %%
# Kernels, body names and simulation window
load_all_spice_kernels()

target_list = [f"Probe-{i+1:0{len(str(N_TARGETS))}d}" for i in range(N_TARGETS)]
observer_list = [f"Observer-{i+1:0{len(str(N_OBSERVERS))}d}" for i in range(N_OBSERVERS)]

sim_end = SIM_START + max(
    SIM_MIN_DURATION, TIME_BETWEEN_TARGETS * (N_TARGETS - 1) + 2 * 3600
)

# %%
# Environment - small body
solar_system_bodies = ["Sun"]
global_frame_origin = SMALL_BODY_NAME
global_frame_orientation = "J2000"

body_settings = environment_setup.get_default_body_settings(
    bodies=solar_system_bodies,
    base_frame_origin=global_frame_origin,
    base_frame_orientation=global_frame_orientation,
)

body_settings.add_empty_settings(SMALL_BODY_NAME)
small_body_settings = body_settings.get(SMALL_BODY_NAME)

small_body_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
    frame_orientation=global_frame_orientation
)

small_body_settings.rotation_model_settings = (
    environment_setup.rotation_model.simple_from_spice(
        base_frame = global_frame_orientation,
        target_frame = SMALL_BODY_NAME,
        target_frame_spice = "IAU_" + SMALL_BODY_NAME,
        initial_time = SIM_START,
    )
)
if not USE_KAULA_GRAVITY:
    small_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.from_file_spherical_harmonic(
            file = str(SPHERICAL_HARMONIC_FILE),
            maximum_degree = MAX_DEGREE,
            maximum_order = MAX_ORDER,
            associated_reference_frame = SMALL_BODY_NAME,
        )
    )
if USE_KAULA_GRAVITY:
    normalized_cosine_coefficients, normalized_sine_coefficients = (
        get_rnd_kaula_coeff_matrices(
            max_degree=MAX_DEGREE,
            max_order=MAX_ORDER,
            K_zonal=KAULA_ZONAL,
            std_K_zonal=STD_KAULA_ZONAL,
            K_rms=KAULA_RMS,
            std_K_rms=STD_KAULA_RMS,
            alpha_rms=KAULA_ALPHA_RMS,
            std_alpha_rms=STD_KAULA_ALPHA_RMS,
            alpha_zonal=KAULA_ALPHA_ZONAL,
            std_alpha_zonal=STD_KAULA_ALPHA_ZONAL,
            min_degree=2,
            seed=GRAVITY_FIELD_SEED,
        )
    )
    small_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.spherical_harmonic(
            gravitational_parameter = GRAVITATIONAL_PARAMETER,
            reference_radius = REFERENCE_RADIUS,
            normalized_cosine_coefficients = normalized_cosine_coefficients,
            normalized_sine_coefficients = normalized_sine_coefficients,
            associated_reference_frame = SMALL_BODY_NAME,
        )
    )

small_body_radius = small_body_settings.gravity_field_settings.reference_radius

gravitational_parameter = small_body_settings.gravity_field_settings.gravitational_parameter

small_body_settings.shape_settings = environment_setup.shape.spherical(
    radius = small_body_radius
)

# %%
# Environment - observers
camera_per_observer = {
    observer: PRIMARY_CAMERA if i == 0 or SECONDARIES_USE_PRIMARY_CAMERA else SECONDARY_CAMERA
    for i, observer in enumerate(observer_list)
}

observer_initial_states = {}
for i, observer in enumerate(observer_list):
    body_settings.add_empty_settings(observer)
    observer_settings = body_settings.get(observer)

    camera = camera_per_observer[observer]
    focal_length_px = camera["focal_length"] / camera["pixel_size"]
    observer_settings.camera_settings = [environment_setup.vehicle_systems.pinhole_camera(
        camera_name = "Camera",
        boresight_euler_angles=np.array([
            np.deg2rad(0), #RA
            np.deg2rad(0), #DEC
            np.deg2rad(0), #Twist
        ]),
        focal_lengths=(focal_length_px, focal_length_px),
        optical_center=camera["optical_center"],
    )]

    observer_initial_states[observer] = keplerian_to_cartesian_elementwise(
        semi_major_axis=OBSERVER_SEMI_MAJOR_AXIS, # m
        eccentricity=OBSERVER_ECCENTRICITY,
        inclination=np.deg2rad(OBSERVER_INCLINATION), # rad
        argument_of_periapsis=np.deg2rad(OBSERVER_ARGUMENT_OF_PERIAPSIS), # rad
        longitude_of_ascending_node=np.deg2rad(OBSERVER_LONGITUDE_OF_ASCENDING_NODE), # rad
        true_anomaly=np.deg2rad(
            OBSERVER_FIRST_TRUE_ANOMALY + OBSERVER_ANGULAR_SEPARATION*i
        ), # rad
        gravitational_parameter=gravitational_parameter
    )
    kepler_ephemeris_settings = environment_setup.ephemeris.keplerian(
        initial_keplerian_state = cartesian_to_keplerian(
            observer_initial_states[observer],
            gravitational_parameter=gravitational_parameter,
        ),
        initial_state_epoch = SIM_START,
        central_body_gravitational_parameter = gravitational_parameter,
        frame_origin = global_frame_origin,
        frame_orientation = global_frame_orientation
    )

    observer_settings.ephemeris_settings = environment_setup.ephemeris.tabulated_from_existing(
        ephemeris_settings = kepler_ephemeris_settings,
        start_time = SIM_START,
        end_time = sim_end,
        time_step = 10.0
    )

    observer_settings.rotation_model_settings = environment_setup.rotation_model.synchronous(
       central_body_name = SMALL_BODY_NAME,
       base_frame = global_frame_orientation,
       target_frame = observer
    )

# %%
# Environment - optical targets
for target in target_list:
    body_settings.add_empty_settings(target)
    target_settings = body_settings.get(target)

    target_settings.rigid_body_settings = (
        environment_setup.rigid_body.constant_rigid_body_properties(
            mass = TARGET_MASS,
        )
    )

    target_settings.radiation_pressure_target_settings = (
        environment_setup.radiation_pressure.cannonball_radiation_target(
            reference_area = SRP_REFERENCE_AREA,
            radiation_pressure_coefficient = SRP_COEFFICIENT,
            per_source_occulting_bodies = {
                "Sun": [SMALL_BODY_NAME]
            }
        )
    )

# %%
# Create the system of bodies
bodies = environment_setup.create_system_of_bodies(body_settings)

# %%
# Target initial states and launch times
target_initial_times = {
    target: SIM_START + TIME_UNTIL_FIRST_TARGET_LAUNCH + i * TIME_BETWEEN_TARGETS
    for i, target in enumerate(target_list)
}

escape_velocity = np.sqrt(2 * gravitational_parameter / small_body_radius)

target_initial_states = {target: target_initial_state
for target, target_initial_state in zip(target_list, get_rnd_surface_initial_states(
    number_of_initial_states=N_TARGETS,
    surface_radius=small_body_radius + TARGET_LAUNCH_ALTITUDE, # m
    latitude_range=(-90, 90), # degrees
    longitude_range=(-180, 180), # degrees
    speed_mean=0.1, # m/s
    speed_std=0.03, # m/s
    speed_min = 0.02,
    speed_max = TARGET_MAXIMUM_LAUNCH_SPEED * escape_velocity, # m/s
    flight_path_angle_range=(30, 90), # degrees
    seed=SEED+2,
    first_obs_visible=True,
    sensor_size=[camera["sensor_size"] for camera in camera_per_observer.values()],
    list_of_observers=[bodies.get(observer) for observer in observer_list],
    initial_times=list(target_initial_times.values()),
))}

# %%
# Acceleration settings - truth model
observer_acceleration_settings = {
    SMALL_BODY_NAME: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            maximum_degree=MAX_DEGREE,
            maximum_order=MAX_ORDER,
        )
    ]
}
optical_target_acceleration_settings = {
    SMALL_BODY_NAME: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            maximum_degree=MAX_DEGREE,
            maximum_order=MAX_ORDER,
        )
    ],
    "Sun": [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure()
    ]
}

for SS_body in solar_system_bodies:
    observer_acceleration_settings[SS_body] = [
        propagation_setup.acceleration.point_mass_gravity()
    ]
    if SS_body != "Sun":
        optical_target_acceleration_settings[SS_body] = [
            propagation_setup.acceleration.point_mass_gravity()
        ]

# %%
# Integrator settings - shared between all arcs
integrator_settings_multi_arcs = propagation_setup.integrator.runge_kutta_variable_step(
    initial_time_step=1,
    coefficient_set=propagation_setup.integrator.rkdp_87,
    step_size_control_settings=(
        propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance(
            1e-10,
            1e-10,
        )
    ),
    step_size_validation_settings=propagation_setup.integrator.step_size_validation(
        minimum_step=1,
        maximum_step=200,
        minimum_step_size_handling=propagation_setup.integrator.set_to_minimum_step_silently,
    ),
)
integrator_settings_single_arc = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=100.0,
    coefficient_set=propagation_setup.integrator.rkf_45,
    order_to_use = propagation_setup.integrator.OrderToIntegrate.higher
)

# %%
# Propagate the dynamics through the camera pixels simulator
camera_pixels_simulator = SingleBodyCameraPixelsSimulator(
    bodies=bodies,
    central_body_name=SMALL_BODY_NAME,
    global_initial_time=SIM_START,
    global_final_time=sim_end,
    optical_targets_initial_times=target_initial_times,
    optical_targets_initial_states=target_initial_states,
    observers_initial_states=observer_initial_states,
    general_acceleration_settings=observer_acceleration_settings,
    integrator_settings_multi_arcs=integrator_settings_multi_arcs,
    integrator_settings_single_arc=integrator_settings_single_arc,
    observer_positions_available=True,
    optical_target_acceleration_settings=optical_target_acceleration_settings
)

state_history_per_body = camera_pixels_simulator.state_history_per_body

# %%
# Plot all trajectories in 3D, to check if everything went ok with the propagation
fig, ax = trajectory_3d(
    state_history_per_body,
    central_body_name=SMALL_BODY_NAME,
    mark_size=25
)
# Add spherical grid representing the small body
u = np.linspace(0, 2 * np.pi, 60)
v = np.linspace(0, np.pi, 30)
x = small_body_radius * np.outer(np.cos(u), np.sin(v))
y = small_body_radius * np.outer(np.sin(u), np.sin(v))
z = small_body_radius * np.outer(np.ones_like(u), np.cos(v))
ax.plot_wireframe(x, y, z, color="gray", alpha=0.3, linewidth=0.5)

fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "trajectory_3d.svg", dpi=300)

fig, ax = trajectory_3d_no_identification(
    state_history_per_body,
    bodies_to_identify=observer_list,
    central_body_name=SMALL_BODY_NAME,
    mark_size=25
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "trajectory_3d_no_identification.svg", dpi=300)

# %%
# Simulate observations with the camera pixels simulator
original_simulated_observations = camera_pixels_simulator.simulate_observations(
    noise_level = {
        observer: camera["noise_std"] for observer, camera in camera_per_observer.items()
    },
    time_between_observations = TIME_BETWEEN_OBSERVATIONS,
    camera_sensor_size = {
        observer: camera["sensor_size"] for observer, camera in camera_per_observer.items()
    },
    noise_level_observer_positions = CARTESIAN_NOISE_STD,
    observation_times_buffer = LIGHT_TIME_BUFFER,
    time_between_position_observations = TIME_BETWEEN_CARTESIAN_OBSERVATIONS
)

# %%
# Weight the observations in the inversion and wrap them in a manager
# The body parser also catches the observer's position observations, so those are re-weighted last
for observer, camera in camera_per_observer.items():
    original_simulated_observations.set_constant_weight(
        camera["noise_std"] ** -2,
        observations_processing.observation_parser(observer),
    )
original_simulated_observations.set_constant_weight(
    CARTESIAN_NOISE_STD ** -2,
    observations_processing.observation_parser(
        observable_models_setup.model_settings.position_observable_type
    ),
)

optical_observations_manager = OpticalObservationCollectionManager(
    observation_collection=original_simulated_observations,
)

optical_observations_manager.split_arcs(
    time_threshold=TIME_BETWEEN_OBSERVATIONS * 5,
    minimum_number_of_observations=MIN_NUMBER_OF_OBSERVATIONS,
    split_original=True,
)

# %%
# Departure from two-body motion over each observed arc
fig, ax = plot_kepler_deviation_per_arc(
    state_history_per_body,
    optical_observations_manager,
    bodies,
    central_body_name=SMALL_BODY_NAME,
    reference_time=IOD_PATCHED_SEGMENT_LENGTH,
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "kepler_deviation_per_arc.svg", dpi=300)

# %%
# Departure from straight-line motion over each observed arc
fig, ax = plot_straight_line_deviation_per_arc(
    state_history_per_body,
    optical_observations_manager,
    central_body_name=SMALL_BODY_NAME,
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "straight_line_deviation_per_arc.svg", dpi=300)

# %%
# Plot the pixel coordinates of the simulated observations
fig, ax = plot_pixel_coordinates(
    optical_observations_manager.observation_collection, color_skip=N_OBSERVERS
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "pixel_coordinates.svg", dpi=300)

# %%
# True arc initial states and mean altitude over the arc
true_arc_initial_states = {}
arc_mean_altitudes = {}
for arc_id, arc in optical_observations_manager.full_arc_dict.items():
    true_arc_initial_states[arc_id] = bodies.get(arc.observed_body).ephemeris.cartesian_state(
        arc.arc_start_time
    )
    arc_mean_altitudes[arc_id] = np.mean([
        np.linalg.norm(bodies.get(arc.observed_body).ephemeris.cartesian_position(epoch))
        for epoch in np.linspace(arc.arc_start_time, arc.arc_end_time, 100)
    ]) - small_body_radius

# %%
# Initial Orbit Determination - gravitational parameter and observer states
perturbations = {
    parameters_setup.EstimatableParameterTypes.initial_body_state_type:
        lambda: RNG.normal(
            loc=0.0, scale=np.array(IOD_OBSERVER_STATE_PERTURBATION)*1e0, size=6
        ),
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type:
        lambda: RNG.normal(loc=0.0, scale=0.01, size=1), # m^3/s^2
}

gravitational_parameter_IOD = estimate_gravitational_parameter_and_observer_states(
    optical_observations_manager.non_optical_collection,
    initial_states_guess = np.concatenate([
        state + perturbations[
            parameters_setup.EstimatableParameterTypes.initial_body_state_type
        ]()
        for state in observer_initial_states.values()
    ]),
    initial_guess = IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER,
    central_body_ephemeris = bodies.get(SMALL_BODY_NAME).ephemeris,
    central_body_name = SMALL_BODY_NAME,
    final_time = optical_observations_manager.global_final_time,
)

# Line-of-sight directions below are taken on the true observer ephemerides, kept here
true_observer_ephemerides = {observer: bodies.get(observer).ephemeris for observer in observer_list}
for observer, ephemeris in gravitational_parameter_IOD.observers_ephemeris.items():
    bodies.get(observer).ephemeris = ephemeris

print(
    "Initial Orbit Determination estimate of gravitational parameter: "
    f"{gravitational_parameter_IOD.estimated_gravitational_parameter}"
)

# %%
# Initial Orbit Determination - arc initial states
truth_j2 = normalized_cosine_coefficients[2, 0]
J2_GUESS = truth_j2 + RNG.normal(loc=0.0, scale=np.abs(truth_j2) * 1e-2, size=1)[0]
iod_start_time = time()
IOD_results = IOD_N_Gooding(
    optical_observations_manager,
    bodies,
    gravitational_parameter = gravitational_parameter_IOD.estimated_gravitational_parameter,
    surface_radius = small_body_radius,
    enable_occlusion_penalty = True,
    occlusion_penalty_weight = IOD_OCCLUSION_PENALTY_WEIGHT,
    maximum_gooding_duration = IOD_MAXIMUM_GOODING_DURATION,
    estimate_spherical_harmonics = IOD_ESTIMATE_SPHERICAL_HARMONICS,
    maximum_degree_to_estimate = IOD_MAX_DEGREE_TO_ESTIMATE,
    maximum_order_to_estimate = IOD_MAX_ORDER_TO_ESTIMATE,
    initial_guess_J2 = J2_GUESS,
    use_triangulated_endpoints = True,
    pixel_noise = {
        observer: camera["noise_std"] for observer, camera in camera_per_observer.items()
    },
    kaula_K_zonal = KAULA_ZONAL,
    kaula_K_rms = KAULA_RMS,
    kaula_alpha_rms = KAULA_ALPHA_RMS,
    kaula_alpha_zonal = KAULA_ALPHA_ZONAL,
    maximum_radius = get_maximum_reachable_radius(
        gravitational_parameter_IOD.estimated_gravitational_parameter,
        small_body_radius + TARGET_LAUNCH_ALTITUDE,
        TARGET_MAXIMUM_LAUNCH_SPEED * escape_velocity,
    ),
    seed_from_previous_arc=True,
    patched_segment_length = IOD_PATCHED_SEGMENT_LENGTH,
    patched_sigma_dv = IOD_PATCHED_SIGMA_DV,
    initial_refinement_window = IOD_INITIAL_REFINEMENT_WINDOW,
)
iod_run_time = time() - iod_start_time

# %%
# State errors per IOD stage, at the arc start
IOD_STAGES = {
    "Gooding": {
        "label": "Gooding, first and last range",
        "states": IOD_results.final_states_N_Good_per_arc,
        "color": "tab:blue",
    },
    "Patched Lambert": {
        "label": "Patched Lambert, knot ranges",
        "states": IOD_results.patched_lambert_states_per_arc,
        "color": "tab:green",
    },
    "Refined": {
        "label": "Refined",
        "states": IOD_results.initial_states_per_arc,
        "color": "tab:orange",
    },
}

errors_per_stage = {}
for stage_name, stage in IOD_STAGES.items():
    errors_per_arc = {}
    for arc_id, state in stage["states"].items():
        arc = optical_observations_manager.full_arc_dict[arc_id]
        error = state - true_arc_initial_states[arc_id]
        # Split the position error along and across the observer-to-probe line of sight
        observer = arc.observer_list[0][0]
        line_of_sight = true_arc_initial_states[arc_id][:3] - (
            true_observer_ephemerides[observer].cartesian_position(arc.arc_start_time)
        )
        line_of_sight /= np.linalg.norm(line_of_sight)
        along_line_of_sight = float(error[:3] @ line_of_sight)
        errors_per_arc[arc_id] = {
            "position": float(np.linalg.norm(error[:3])),
            "velocity": float(np.linalg.norm(error[3:])),
            "along_line_of_sight": along_line_of_sight,
            "across_line_of_sight": float(
                np.linalg.norm(error[:3] - along_line_of_sight * line_of_sight)
            ),
        }
    errors_per_stage[stage_name] = errors_per_arc

arc_lengths = {
    arc_id: arc.length for arc_id, arc in optical_observations_manager.full_arc_dict.items()
}

# %%
# Per-arc IOD results, one row per arc
with open(CASE_STUDY_OUTPUT / "IOD_results_per_arc.csv", "w", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow([
        "arc", "probe", "arc_length_s",
        *(f"{stage.lower().replace(' ', '_')}_{quantity}" for stage in IOD_STAGES
          for quantity in ("position_error_m", "velocity_error_m_s")),
        "refinement_candidate", "gooding_pixel_rms_px", "refined_residual_std_px",
        "eclipse_fraction",
    ])
    for arc_id in IOD_results.initial_states_per_arc:
        errors = []
        for stage_name in IOD_STAGES:
            stage_errors = errors_per_stage[stage_name].get(arc_id)
            errors += (
                [stage_errors["position"], stage_errors["velocity"]] if stage_errors
                else [np.nan, np.nan]
            )
        writer.writerow([
            arc_id,
            optical_observations_manager.full_arc_dict[arc_id].observed_body,
            arc_lengths[arc_id],
            *errors,
            IOD_results.refinement_candidate_per_arc.get(arc_id, "failed"),
            IOD_results.gooding_residuals_per_arc[arc_id],
            IOD_results.residuals_std_per_arc[arc_id],
            IOD_results.percentage_of_eclipse_per_arc[arc_id],
        ])

# %%
# IOD errors against the arc length, per stage
fig, ax = plot_IOD_errors_per_arc_length(
    IOD_results,
    optical_observations_manager,
    bodies,
    plot_both_lambert_solutions=PLOT_BOTH_LAMBERT_SOLUTIONS,
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_per_arc_length.svg", dpi=300)

# %%
# IOD errors against the mean altitude of the arc, per stage
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
for stage_name, stage in IOD_STAGES.items():
    errors_per_arc = errors_per_stage[stage_name]
    for ax, quantity in zip(axes, ("position", "velocity")):
        ax.scatter(
            [arc_mean_altitudes[arc_id] for arc_id in errors_per_arc],
            [errors[quantity] for errors in errors_per_arc.values()],
            color=stage["color"], s=20, alpha=0.7, label=stage["label"],
        )
axes[0].set_ylabel("Position error [m]")
axes[1].set_ylabel("Velocity error [m/s]")
for ax in axes:
    ax.set_xlabel("Mean altitude over the arc [m]")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
fig.suptitle("IOD errors at the arc start against the mean altitude of the arc")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_per_mean_altitude.svg", dpi=300)

# %%
# IOD errors against the share of the arc's observations seen outside the body's limb, against
# the sky rather than the disc: the line of sight further from the body centre than its angular
# radius
percentage_outside_limb = {}
observers_per_arc = {}
for arc_id, arc in optical_observations_manager.full_arc_dict.items():
    outside_limb = []
    observers_per_arc[arc_id] = set()
    for observation_set in arc.observation_sets:
        receiver = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        )
        observers_per_arc[arc_id].add(receiver.body_name)
        times = np.array([time.to_float() for time in observation_set.observation_times])
        lines_of_sight, _ = pixels_to_inertial_lines_of_sight(
            np.array(observation_set.list_of_observations), times,
            bodies.get(receiver.body_name).system_models.get_camera(receiver.station_name),
            bodies.get(receiver.body_name).rotation_model,
        )
        observer_positions = np.array([
            true_observer_ephemerides[receiver.body_name].cartesian_position(time)
            for time in times
        ])
        observer_distances = np.linalg.norm(observer_positions, axis=1)
        outside_limb.append(
            np.arccos(np.einsum("ij,ij->i", lines_of_sight, -observer_positions)
                      / observer_distances)
            > np.arcsin(small_body_radius / observer_distances)
        )
    percentage_outside_limb[arc_id] = 100 * np.mean(np.concatenate(outside_limb))

# With several observers the arcs are grouped by which cameras observed them: the main observer
# carries the primary camera, all the others the secondary camera
refined_errors_per_arc = errors_per_stage["Refined"]
main_observer = observer_list[0]
if N_OBSERVERS == 1:
    arc_groups = {"All arcs": (list(refined_errors_per_arc), IOD_STAGES["Refined"]["color"])}
else:
    arc_groups = {
        "Seen by main and secondary": ([
            arc_id for arc_id in refined_errors_per_arc
            if main_observer in observers_per_arc[arc_id] and len(observers_per_arc[arc_id]) > 1
        ], "tab:green"),
        "Seen by main only": ([
            arc_id for arc_id in refined_errors_per_arc
            if observers_per_arc[arc_id] == {main_observer}
        ], "tab:blue"),
        "Seen by secondary only": ([
            arc_id for arc_id in refined_errors_per_arc
            if main_observer not in observers_per_arc[arc_id]
        ], "tab:red"),
    }

visibility_statistics_lines = []
for group_name, (arc_ids, _) in arc_groups.items():
    position_errors = [refined_errors_per_arc[arc_id]["position"] for arc_id in arc_ids]
    velocity_errors = [refined_errors_per_arc[arc_id]["velocity"] for arc_id in arc_ids]
    sky_percentages = [percentage_outside_limb[arc_id] for arc_id in arc_ids]
    if len(arc_ids) == 0:
        visibility_statistics_lines.append(f"{group_name}: 0 arcs")
        continue
    visibility_statistics_lines.append(
        f"{group_name}: {len(arc_ids)} arcs, refined position error median "
        f"{np.median(position_errors):.2f} m / p95 {np.percentile(position_errors, 95):.2f} m / "
        f"max {np.max(position_errors):.2f} m, refined velocity error median "
        f"{1e3*np.median(velocity_errors):.2f} mm/s / max {1e3*np.max(velocity_errors):.2f} mm/s, "
        f"median share against the sky {np.median(sky_percentages):.1f} %, arcs above 40 m: "
        f"{int(np.sum(np.array(position_errors) > 40))}"
    )
print("\n".join(visibility_statistics_lines))
with open(CASE_STUDY_OUTPUT / "IOD_errors_per_observer_visibility.txt", "w") as statistics_file:
    statistics_file.write("\n".join(visibility_statistics_lines) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
for ax, quantity in zip(axes, ("position", "velocity")):
    for group_name, (arc_ids, color) in arc_groups.items():
        ax.scatter(
            [percentage_outside_limb[arc_id] for arc_id in arc_ids],
            [refined_errors_per_arc[arc_id][quantity] for arc_id in arc_ids],
            color=color, s=20, alpha=0.7, label=f"{group_name} ({len(arc_ids)})",
        )
axes[0].set_ylabel("Position error [m]")
axes[1].set_ylabel("Velocity error [m/s]")
for ax in axes:
    ax.set_xlabel("Observations outside the limb, against the sky [%]")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    if N_OBSERVERS > 1:
        ax.legend(loc="best")
fig.suptitle(
    "Refined IOD errors at the arc start against the share of the arc seen outside the limb"
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_per_percentage_outside_limb.svg", dpi=300)

# %%
# Cumulative distribution of the IOD errors, per stage
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
for stage_name, stage in IOD_STAGES.items():
    errors_per_arc = errors_per_stage[stage_name]
    if not errors_per_arc:
        continue
    for ax, quantity in zip(axes, ("position", "velocity")):
        values = np.sort([e[quantity] for e in errors_per_arc.values()])
        ax.step(
            values, np.arange(1, values.size + 1) / values.size, where="post",
            color=stage["color"], label=f"{stage['label']} ({values.size} arcs)",
        )
axes[0].set_xlabel("Position error [m]")
axes[1].set_xlabel("Velocity error [m/s]")
for ax in axes:
    ax.set_xscale("log")
    ax.set_ylabel("Fraction of arcs [-]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
fig.suptitle("Cumulative distribution of the IOD errors at the arc start")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_cdf.svg", dpi=300)

# %%
# Two-range Gooding against patched Lambert, per arc, coloured by the refinement it fed
if errors_per_stage["Patched Lambert"]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    candidate_colors = {"Gooding": "tab:blue", "patched Lambert": "tab:green", "failed": "tab:red"}
    for ax, quantity, unit in zip(axes, ("position", "velocity"), ("m", "m/s")):
        for candidate, color in candidate_colors.items():
            arcs = [
                arc_id for arc_id in errors_per_stage["Patched Lambert"]
                if IOD_results.refinement_candidate_per_arc.get(arc_id, "failed") == candidate
            ]
            if not arcs:
                continue
            ax.scatter(
                [errors_per_stage["Gooding"][arc_id][quantity] for arc_id in arcs],
                [errors_per_stage["Patched Lambert"][arc_id][quantity] for arc_id in arcs],
                color=color, s=25, alpha=0.8, label=f"Refinement kept: {candidate}",
            )
        values = [
            errors_per_stage[stage_name][arc_id][quantity]
            for stage_name in ("Gooding", "Patched Lambert")
            for arc_id in errors_per_stage["Patched Lambert"]
        ]
        ax.plot(
            [min(values), max(values)], [min(values), max(values)],
            color="k", linewidth=0.8, linestyle="--",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"Gooding {quantity} error [{unit}]")
        ax.set_ylabel(f"Patched Lambert {quantity} error [{unit}]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="best")
    fig.suptitle("Two-range Gooding against patched Lambert (below the diagonal: patched better)")
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "IOD_gooding_vs_patched_lambert.svg", dpi=300)

# %%
# Refinement from the Gooding state against refinement from the patched-Lambert state, per arc,
# coloured by the one kept; on the diagonal both refinements reached the same solution
refined_from_both = {
    arc_id: states for arc_id, states in IOD_results.refined_states_per_candidate_per_arc.items()
    if {"Gooding", "patched Lambert"} <= states.keys()
}
if refined_from_both:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    for ax, quantity, part, unit in zip(
        axes, ("position", "velocity"), (slice(0, 3), slice(3, 6)), ("m", "m/s")
    ):
        errors = {
            arc_id: {
                candidate: np.linalg.norm(state[part] - true_arc_initial_states[arc_id][part])
                for candidate, state in states.items()
            }
            for arc_id, states in refined_from_both.items()
        }
        for candidate, color in (("Gooding", "tab:blue"), ("patched Lambert", "tab:green")):
            arcs = [
                arc_id for arc_id in errors
                if IOD_results.refinement_candidate_per_arc[arc_id] == candidate
            ]
            ax.scatter(
                [errors[arc_id]["Gooding"] for arc_id in arcs],
                [errors[arc_id]["patched Lambert"] for arc_id in arcs],
                color=color, s=25, alpha=0.8, label=f"Kept: {candidate} ({len(arcs)})",
            )
        values = [value for arc_errors in errors.values() for value in arc_errors.values()]
        ax.plot(
            [min(values), max(values)], [min(values), max(values)],
            color="k", linewidth=0.8, linestyle="--",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"Refined from Gooding, {quantity} error [{unit}]")
        ax.set_ylabel(f"Refined from patched Lambert, {quantity} error [{unit}]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="best")
    fig.suptitle(
        f"Refinement from each candidate, {len(refined_from_both)} arcs with both "
        "(below the diagonal: patched Lambert's refinement better)"
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "IOD_refined_gooding_vs_refined_patched_lambert.svg", dpi=300)

# %%
# Position error split along and across the line of sight, per stage
fig, axes = plt.subplots(1, len(IOD_STAGES), figsize=(6 * len(IOD_STAGES), 6), dpi=150,
                         sharex=True, sharey=True)
for ax, (stage_name, stage) in zip(axes, IOD_STAGES.items()):
    errors_per_arc = errors_per_stage[stage_name]
    if errors_per_arc:
        ax.scatter(
            [e["across_line_of_sight"] for e in errors_per_arc.values()],
            [abs(e["along_line_of_sight"]) for e in errors_per_arc.values()],
            color=stage["color"], s=25, alpha=0.8,
        )
    ax.set_title(stage["label"])
    ax.set_xlabel("Error across the line of sight [m]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("|Error along the line of sight| [m]")
values = [
    value
    for errors_per_arc in errors_per_stage.values()
    for errors in errors_per_arc.values()
    for value in (errors["across_line_of_sight"], abs(errors["along_line_of_sight"]))
]
for ax in axes:
    ax.plot(
        [min(values), max(values)], [min(values), max(values)],
        color="k", linewidth=0.8, linestyle="--",
    )
fig.suptitle("IOD position error along (range) and across the line of sight at the arc start")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_line_of_sight.svg", dpi=300)

# %%
# Fit residuals against the true error: does a good fit mean a good state?
fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150, constrained_layout=True)
length_norm = LogNorm(vmin=min(arc_lengths.values()), vmax=max(arc_lengths.values()))
gooding_arcs = list(errors_per_stage["Gooding"])
axes[0].scatter(
    [IOD_results.gooding_residuals_per_arc[arc_id] for arc_id in gooding_arcs],
    [errors_per_stage["Gooding"][arc_id]["position"] for arc_id in gooding_arcs],
    c=[arc_lengths[arc_id] for arc_id in gooding_arcs], norm=length_norm, s=25,
)
axes[0].set_xlabel("Gooding pixel residual RMS (Keplerian fit) [px]")
axes[0].set_ylabel("Gooding position error [m]")
refined_arcs = [
    arc_id for arc_id, std in IOD_results.residuals_std_per_arc.items() if np.isfinite(std)
]
scatter = axes[1].scatter(
    [IOD_results.residuals_std_per_arc[arc_id] for arc_id in refined_arcs],
    [errors_per_stage["Refined"][arc_id]["position"] for arc_id in refined_arcs],
    c=[arc_lengths[arc_id] for arc_id in refined_arcs], norm=length_norm, s=25,
)
axes[1].axvline(
    IOD_RESIDUAL_LIMIT, color="tab:red", linestyle="--", label="Single case removal limit"
)
axes[1].axvline(
    PRIMARY_CAMERA["noise_std"], color="k", linestyle=":", label="Primary camera pixel noise"
)
axes[1].set_xlabel("Refined pixel residual std [px]")
axes[1].set_ylabel("Refined position error [m]")
axes[1].legend(loc="best")
for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
fig.colorbar(scatter, ax=axes, label="Arc length [s]")
fig.suptitle("Fit residuals against the true IOD position error")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_residuals_vs_errors.svg", dpi=300)

# %%
# Refined true-to-formal error ratio against the arc length
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
for quantity, slice_, color in (
    ("Position", slice(0, 3), "tab:blue"), ("Velocity", slice(3, 6), "tab:orange")
):
    arcs = [
        arc_id for arc_id in refined_arcs
        if np.all(np.isfinite(IOD_results.state_std_per_arc[arc_id]))
    ]
    ratios = [
        np.linalg.norm(
            IOD_results.initial_states_per_arc[arc_id][slice_]
            - true_arc_initial_states[arc_id][slice_]
        ) / np.linalg.norm(IOD_results.state_std_per_arc[arc_id][slice_])
        for arc_id in arcs
    ]
    ax.scatter(
        [arc_lengths[arc_id] for arc_id in arcs], ratios, color=color, s=25, alpha=0.8,
        label=quantity,
    )
ax.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Arc length [s]")
ax.set_ylabel("True-to-formal error ratio [-]")
ax.set_title("Refined IOD state: true error against formal error")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="best")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_true_to_formal_ratio.svg", dpi=300)

# %%
# Orbit data of the arcs, grouped by refined IOD error
refined_errors = errors_per_stage["Refined"]
arcs_with_large_iod_error = []
arcs_with_medium_iod_error = []
arcs_with_low_iod_error = []
for arc_id, errors in refined_errors.items():
    if errors["position"] > 0.25*small_body_radius or errors["velocity"] > 0.5*escape_velocity:
        arcs_with_large_iod_error.append(arc_id)
    elif errors["position"] > 0.1*small_body_radius or errors["velocity"] > 0.2*escape_velocity:
        arcs_with_medium_iod_error.append(arc_id)
    else:
        arcs_with_low_iod_error.append(arc_id)

fig, ax = plot_arc_orbit_data_historiogram(
    optical_observations_manager,
    true_arc_initial_states,
    {
        "High IOD error": arcs_with_large_iod_error,
        "Medium IOD error": arcs_with_medium_iod_error,
        "Low IOD error": arcs_with_low_iod_error,
    },
    gravitational_parameter,
    small_body_radius,
    colors_per_group={
        "High IOD error": "tab:red",
        "Medium IOD error": "tab:orange",
        "Low IOD error": "tab:green",
    },
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "arc_orbit_data_iod_error_histogram.svg", dpi=300)

# %%
# Pixel tracks coloured by the refined IOD error coefficient. Position is scaled by half the body
# radius: an error of R/2 is about as damaging as one of the escape velocity
iod_error_coefficient = {
    arc_id: np.log(
        errors["position"]/(0.5*small_body_radius) + errors["velocity"]/escape_velocity
    )
    for arc_id, errors in refined_errors.items()
}
fig, axes = plot_arc_pixel_coordinates_with_gradient(
    optical_observations_manager,
    iod_error_coefficient,
    "IOD error coefficient"
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "arc_orbit_data_iod_error_gradient.svg", dpi=300)

# %%
# IOD error statistics per stage, over all arcs. "Best of both" takes, per arc, the Lambert
# solution whose refinement reached the lower pixel RMS (Gooding where refinement failed).
errors_per_table_row = {
    "Gooding": errors_per_stage["Gooding"],
    "Patched Lambert": errors_per_stage["Patched Lambert"],
    "Best of both": {
        arc_id: errors_per_stage[
            "Patched Lambert"
            if IOD_results.refinement_candidate_per_arc.get(arc_id) == "patched Lambert"
            else "Gooding"
        ][arc_id]
        for arc_id in errors_per_stage["Gooding"]
    },
    "Refined": errors_per_stage["Refined"],
    "Refined (res. filt.)": {
        arc_id: errors
        for arc_id, errors in errors_per_stage["Refined"].items()
        if IOD_results.residuals_std_per_arc.get(arc_id, np.nan) <= IOD_RESIDUAL_LIMIT
    },
}
number_of_simulated_arcs = len(IOD_results.initial_states_per_arc)
write_error_statistics_latex_table(
    errors_per_table_row,
    CASE_STUDY_OUTPUT / "IOD_error_statistics.txt",
    caption=rf"\acrshort{{iod}} results for {number_of_simulated_arcs} simulated arcs",
    label=f"tab: IOD results for {number_of_simulated_arcs} simulated arcs",
    row_header="IOD Type",
)
candidates_used = list(IOD_results.refinement_candidate_per_arc.values())
print(f"IOD run time: {iod_run_time/60:.2f} minutes")
print(
    "Refinement kept: "
    + ", ".join(f"{name} {candidates_used.count(name)}" for name in sorted(set(candidates_used)))
    + f", failed {len(IOD_results.initial_states_per_arc) - len(candidates_used)}"
)

# %%
run_time = time() - start_time
print(f"Total run time: {run_time/60:.2f} minutes")

# %%
