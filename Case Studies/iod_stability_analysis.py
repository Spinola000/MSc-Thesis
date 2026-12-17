"""IOD stability analysis.

Maps the cost IOD_N_Gooding minimises, the pixel RMS of the two-range Lambert arc, over a grid
of first and last ranges for every arc, and flags the arcs whose Gooding solution may not be the
global minimum. Same scenario as Bennu_01_single_case.py up to and including its IOD, so the
flagged arcs can be pasted into its ARCS_TO_REMOVE_IOD_STAB.

The grid is Gooding's own problem: the same Gooding window, anchors, occlusion penalty,
estimated gravitational parameter and estimated observer ephemerides. Both anchor ranges are
mapped as free; with several observers sharing an anchor epoch the IOD may instead fix that end
by triangulation.

An arc is flagged when
- Gooding is outside the basin of the grid minimum: no path joins Gooding's range pair to the
  minimum through cells costing at most BASIN_COST_TOLERANCE times Gooding's own cell, or
- it is ambiguous: the cells costing at most AMBIGUITY_COST_RATIO times the minimum form more
  than one connected region.
Only admissible ranges count, those short of the body's near side as in IOD_N_Gooding.
"""
import argparse
import gc
import multiprocessing
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import time
from types import SimpleNamespace

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import label  # type: ignore[import-untyped]
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    keplerian_to_cartesian,
    keplerian_to_cartesian_elementwise,
)
from tudatpy.astro.time_representation import DateTime
from tudatpy.astro.two_body_dynamics import propagate_kepler_orbit
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.observations import observations_processing

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import (
    OpticalObservationCollectionManager,
    load_all_spice_kernels,
)
from ASGARD.data_processing.plotting import plot_IOD_errors_per_arc_length
from ASGARD.estimation.initial_orbit_determination import (
    EPOCH_TOLERANCE,
    LIMB_MARGIN_FRACTION,
    IOD_N_Gooding,
    ProbeBehindCamera,
    estimate_gravitational_parameter_and_observer_states,
    gooding_pixel_residuals,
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
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

start_time = time()

# %%
# Case study constants - kept in step with Bennu_01_single_case.py

# Small body properties
SMALL_BODY_NAME = "Bennu"
SPHERICAL_HARMONIC_FILE = DATA_DIR / "bennu_SH.txt"
USE_KAULA_GRAVITY = True
GRAVITATIONAL_PARAMETER = 4.8904496746
REFERENCE_RADIUS = 246
KAULA_ZONAL = 0.084
STD_KAULA_ZONAL = 0.021
KAULA_ALPHA_ZONAL = 2.08
STD_KAULA_ALPHA_ZONAL = 0.13
KAULA_RMS = 0.026
STD_KAULA_RMS = 0.005
KAULA_ALPHA_RMS = 2.01
STD_KAULA_ALPHA_RMS = 0.12

# Camera properties
SENSOR_SIZE = (2592, 2192)
PIXEL_SIZE = 6.5e-3 # mm
FOCAL_LENGTH_MM = 85 # mm
FOCAL_LENGTHS = (FOCAL_LENGTH_MM/PIXEL_SIZE, FOCAL_LENGTH_MM/PIXEL_SIZE) # px
OPTICAL_CENTER = (1296.0, 1096.0) # px

# Optical target properties
SRP_COEFFICIENT = 1.2
SRP_REFERENCE_AREA = np.pi * 0.03**2 # m^2
TARGET_MASS = 0.2 # kg

# Case geometry
N_OBSERVERS = 1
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
OPTICAL_NOISE_STD = 0.1 # px
CARTESIAN_NOISE_STD = 5.0 # m
MAX_DEGREE = 20
MAX_ORDER = 20
LIGHT_TIME_BUFFER = 1e-4 # seconds

# IOD settings
IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER = 3.0 # m^3/s^2
IOD_MAX_DEGREE_TO_ESTIMATE = 4
IOD_MAX_ORDER_TO_ESTIMATE = 4
IOD_MAXIMUM_GOODING_DURATION = 1e5 # seconds
IOD_OCCLUSION_PENALTY_WEIGHT = 1e2
IOD_OBSERVER_STATE_PERTURBATION = [5, 5, 5, 0.01, 0.01, 0.01] # m and m/s
IOD_PATCHED_SEGMENT_LENGTH = 500.0 # seconds, None refines the two-range Gooding state only
IOD_PATCHED_SIGMA_DV = 1e-4 # m/s
IOD_INITIAL_REFINEMENT_WINDOW = 2000.0 # seconds, doubled up to the full arc; None fits it at once

# Grid search settings
GRID_POINTS_PER_AXIS = 61
GRID_HALF_WIDTH = 300.0 # m, margin around the true, Gooding and patched-Lambert ranges
BASIN_COST_TOLERANCE = 1.1
AMBIGUITY_COST_RATIO = 2.0
N_WORKERS = 4 # arcs mapped in parallel, by forked processes; 1 maps them serially

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Bennu_IOD" / ("IOD_stability_" + str(SEED) + "_" + str(GRAVITY_FIELD_SEED))
GRID_OUTPUT = CASE_STUDY_OUTPUT / "range_grid"
GRID_OUTPUT.mkdir(parents=True, exist_ok=True)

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
camera_settings = [environment_setup.vehicle_systems.pinhole_camera(
    camera_name = "Camera",
    boresight_euler_angles=np.array([
        np.deg2rad(0), #RA
        np.deg2rad(0), #DEC
        np.deg2rad(0), #Twist
    ]),
    focal_lengths=FOCAL_LENGTHS,
    optical_center=OPTICAL_CENTER,
)]

observer_initial_states = {}
for i, observer in enumerate(observer_list):
    body_settings.add_empty_settings(observer)
    observer_settings = body_settings.get(observer)

    observer_settings.camera_settings = camera_settings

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
    sensor_size=SENSOR_SIZE,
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
# Propagate the dynamics and simulate the observations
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

original_simulated_observations = camera_pixels_simulator.simulate_observations(
    noise_level = OPTICAL_NOISE_STD,
    time_between_observations = TIME_BETWEEN_OBSERVATIONS,
    camera_sensor_size = SENSOR_SIZE,
    noise_level_observer_positions = CARTESIAN_NOISE_STD,
    observation_times_buffer = LIGHT_TIME_BUFFER,
    time_between_position_observations = TIME_BETWEEN_CARTESIAN_OBSERVATIONS
)

# %%
# Weight the observations in the inversion and wrap them in a manager
pixels_parser = observations_processing.observation_parser(
    observable_models_setup.model_settings.pixel_coordinates_type
)
cartesian_parser = observations_processing.observation_parser(
    observable_models_setup.model_settings.position_observable_type
)

weights_per_observable = {
    pixels_parser: OPTICAL_NOISE_STD ** -2,
    cartesian_parser: CARTESIAN_NOISE_STD ** -2
}
original_simulated_observations.set_constant_weight_per_observation_parser(
    weights_per_observable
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
# True arc initial states and maximum altitude over the arc
true_arc_initial_states = {}
arc_maximum_altitudes = {}
for arc_id, arc in optical_observations_manager.full_arc_dict.items():
    true_arc_initial_states[arc_id] = bodies.get(arc.observed_body).ephemeris.cartesian_state(
        arc.arc_start_time
    )
    arc_maximum_altitudes[arc_id] = np.max([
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
IOD_results = IOD_N_Gooding(
    optical_observations_manager,
    bodies,
    gravitational_parameter = gravitational_parameter_IOD.estimated_gravitational_parameter,
    surface_radius = small_body_radius,
    enable_occlusion_penalty = True,
    occlusion_penalty_weight = IOD_OCCLUSION_PENALTY_WEIGHT,
    maximum_gooding_duration = IOD_MAXIMUM_GOODING_DURATION,
    estimate_spherical_harmonics = False,
    maximum_degree_to_estimate = IOD_MAX_DEGREE_TO_ESTIMATE,
    maximum_order_to_estimate = IOD_MAX_ORDER_TO_ESTIMATE,
    initial_guess_J2 = J2_GUESS,
    use_triangulated_endpoints = True,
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

IOD_errors_per_arc_mags = {
    arc_id: {
        "position": np.linalg.norm(state[:3] - true_arc_initial_states[arc_id][:3]),
        "velocity": np.linalg.norm(state[3:] - true_arc_initial_states[arc_id][3:]),
    }
    for arc_id, state in IOD_results.final_states_N_Good_per_arc.items()
}

fig, ax = plot_IOD_errors_per_arc_length(
    IOD_results,
    optical_observations_manager,
    bodies,
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_per_arc_length.svg", dpi=300)

# %%
# Grid inputs per arc: Gooding's window, anchors and range bounds, rebuilt as IOD_N_Gooding does
mu_IOD = gravitational_parameter_IOD.estimated_gravitational_parameter
grid_inputs = {}
for arc_id, arc in optical_observations_manager.arc_dict.items():
    gooding_cutoff = arc.arc_start_time + IOD_MAXIMUM_GOODING_DURATION
    observations_per_observer = {}
    cameras = {}
    for observation_set in arc.observation_sets:
        receiver = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        )
        observer_body = bodies.get(receiver.body_name)
        camera = observer_body.system_models.get_camera(receiver.station_name)
        # Plain arrays, so the camera survives the trip to a worker process
        cameras[receiver.body_name] = SimpleNamespace(
            focal_lengths=np.asarray(camera.focal_lengths),
            optical_center=np.asarray(camera.optical_center),
        )
        set_times = np.array([
            obs_time.to_float() for obs_time in observation_set.observation_times
        ])
        within_window = set_times <= gooding_cutoff
        if not within_window.any():
            continue
        set_times = set_times[within_window]
        set_pixels = np.array(observation_set.list_of_observations)[within_window]
        set_lines, set_inertial_to_camera = pixels_to_inertial_lines_of_sight(
            set_pixels, set_times, camera, observer_body.rotation_model
        )
        entry = observations_per_observer.setdefault(receiver.body_name, {
            "times": [], "pixels": [], "lines": [], "inertial_to_camera": [], "positions": []
        })
        entry["times"].append(set_times)
        entry["pixels"].append(set_pixels)
        entry["lines"].append(set_lines)
        entry["inertial_to_camera"].append(set_inertial_to_camera)
        entry["positions"].append(np.array([
            observer_body.ephemeris.cartesian_position(time) for time in set_times
        ]))
    observations_per_observer = {
        name: {field: np.concatenate(chunks) for field, chunks in entry.items()}
        for name, entry in observations_per_observer.items()
    }

    # Earliest and latest observation, ties to the lowest (time, observer); the range limit is
    # the near-side body intersection when the line of sight crosses the disc
    all_times = np.concatenate([obs["times"] for obs in observations_per_observer.values()])
    anchors = {}
    for end, target_epoch in (("initial", all_times.min()), ("final", all_times.max())):
        anchor_time, name, k = min(
            (obs["times"][k], name, int(k))
            for name, obs in observations_per_observer.items()
            for k in np.flatnonzero(np.abs(obs["times"] - target_epoch) <= EPOCH_TOLERANCE)
        )
        position = observations_per_observer[name]["positions"][k]
        line = observations_per_observer[name]["lines"][k]
        position_norm = np.linalg.norm(position)
        alpha = np.arccos(np.dot(line, -position) / position_norm)
        off_disc = small_body_radius**2 - position_norm**2 * np.sin(alpha)**2
        near_side_range = position_norm * np.cos(alpha) - np.sqrt(max(0, off_disc))
        anchors[end] = {
            "observer": name,
            "index": k,
            "time": float(anchor_time),
            "position": position,
            "line": line,
            "range_limit": (
                near_side_range
                if off_disc >= small_body_radius**2 * (1 - (1 - LIMB_MARGIN_FRACTION) ** 2)
                and near_side_range > 0
                else None
            ),
        }

    # Reference ranges along each anchor's line of sight, from the observer position the IOD used
    true_ranges = {
        end: float(
            (bodies.get(arc.observed_body).ephemeris.cartesian_position(anchor["time"])
             - anchor["position"]) @ anchor["line"]
        )
        for end, anchor in anchors.items()
    }
    time_of_flight = anchors["final"]["time"] - anchors["initial"]["time"]
    iod_ranges = {}
    for stage, states in (("Gooding", IOD_results.final_states_N_Good_per_arc),
                          ("Patched Lambert", IOD_results.patched_lambert_states_per_arc)):
        if arc_id not in states:
            continue
        final_state = keplerian_to_cartesian(
            propagate_kepler_orbit(
                cartesian_to_keplerian(states[arc_id], mu_IOD), time_of_flight, mu_IOD
            ),
            mu_IOD,
        )
        iod_ranges[stage] = {
            end: float((state[:3] - anchors[end]["position"]) @ anchors[end]["line"])
            for end, state in (("initial", states[arc_id]), ("final", final_state))
        }

    grid_axes = {}
    for end in anchors:
        references = [true_ranges[end]] + [ranges[end] for ranges in iod_ranges.values()]
        grid_axes[end] = np.linspace(
            max(1.0, min(references) - GRID_HALF_WIDTH),
            max(references) + GRID_HALF_WIDTH,
            GRID_POINTS_PER_AXIS,
        )

    grid_inputs[arc_id] = {
        "observations_per_observer": observations_per_observer,
        "cameras": cameras,
        "anchors": anchors,
        "initial_ranges": grid_axes["initial"],
        "final_ranges": grid_axes["final"],
        "true_ranges": true_ranges,
        "iod_ranges": iod_ranges,
        # The refinement only estimates the start state, so it has an initial range alone
        "refined_initial_range": (
            float(
                (IOD_results.initial_states_per_arc[arc_id][:3] - anchors["initial"]["position"])
                @ anchors["initial"]["line"]
            )
            if arc_id in IOD_results.initial_states_per_arc
            else None
        ),
    }

# %%
# Grid search: Gooding's cost at every range pair, arcs mapped in parallel
def map_gooding_cost(grid_input: dict) -> np.ndarray:
    """Pixel RMS of the two-range Lambert arc over the range grid, inf where it is infeasible."""
    initial, final = grid_input["anchors"]["initial"], grid_input["anchors"]["final"]
    skipped_observations = {
        (initial["observer"], initial["index"]), (final["observer"], final["index"])
    }
    cost = np.full((grid_input["initial_ranges"].size, grid_input["final_ranges"].size), np.inf)
    for i, initial_range in enumerate(grid_input["initial_ranges"]):
        for j, final_range in enumerate(grid_input["final_ranges"]):
            endpoints = np.array([
                initial["position"] + initial["line"] * initial_range,
                final["position"] + final["line"] * final_range,
            ])
            try:
                _, residuals = gooding_pixel_residuals(
                    endpoints,
                    np.cross(endpoints[0], endpoints[1])[2] < 0,
                    initial["time"],
                    final["time"],
                    grid_input["observations_per_observer"],
                    grid_input["cameras"],
                    mu_IOD,
                    small_body_radius,
                    skipped_observations,
                    enable_occlusion_penalty=True,
                    occlusion_penalty_weight=IOD_OCCLUSION_PENALTY_WEIGHT,
                )
            except (ProbeBehindCamera, RuntimeError):
                continue
            cost[i, j] = np.sqrt(np.mean(residuals**2))
    return cost


grid_start_time = time()
grid_costs = {}
if N_WORKERS > 1:
    # Forked workers share the parent's memory; freezing keeps the collector from copying it
    gc.freeze()
    with ProcessPoolExecutor(
        N_WORKERS, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        futures = {
            pool.submit(map_gooding_cost, grid_input): arc_id
            for arc_id, grid_input in grid_inputs.items()
        }
        for future in as_completed(futures):
            grid_costs[futures[future]] = future.result()
            print(f"Range grid {len(grid_costs)}/{len(grid_inputs)}: {futures[future]}")
    gc.unfreeze()
else:
    for arc_id, grid_input in grid_inputs.items():
        grid_costs[arc_id] = map_gooding_cost(grid_input)
        print(f"Range grid {len(grid_costs)}/{len(grid_inputs)}: {arc_id}")
print(f"Grid search took {(time() - grid_start_time) / 60:.1f} minutes")

# %%
# Basin and ambiguity checks on the admissible part of each grid
eight_connected = np.ones((3, 3), dtype=int)
grid_analysis = {}
for arc_id, grid_input in grid_inputs.items():
    initial_ranges = grid_input["initial_ranges"]
    final_ranges = grid_input["final_ranges"]
    cost = grid_costs[arc_id]
    admissible = np.isfinite(cost)
    for end, axis in (("initial", initial_ranges[:, None]), ("final", final_ranges[None, :])):
        if grid_input["anchors"][end]["range_limit"] is not None:
            admissible &= axis <= grid_input["anchors"][end]["range_limit"]
    analysis = {"reasons": []}
    grid_analysis[arc_id] = analysis
    if not admissible.any():
        analysis["reasons"].append("no admissible grid point")
        continue
    bounded_cost = np.where(admissible, cost, np.inf)
    minimum_index = np.unravel_index(np.argmin(bounded_cost), bounded_cost.shape)
    analysis["minimum_cost"] = float(bounded_cost[minimum_index])
    analysis["minimum_ranges"] = {
        "initial": float(initial_ranges[minimum_index[0]]),
        "final": float(final_ranges[minimum_index[1]]),
    }
    if (minimum_index[0] in (0, initial_ranges.size - 1)
            or minimum_index[1] in (0, final_ranges.size - 1)):
        analysis["reasons"].append("grid minimum on the grid edge")

    regions, n_regions = label(
        bounded_cost <= AMBIGUITY_COST_RATIO * analysis["minimum_cost"], eight_connected
    )
    analysis["n_low_cost_regions"] = n_regions
    if n_regions > 1:
        analysis["reasons"].append(
            f"{n_regions} separate regions below {AMBIGUITY_COST_RATIO} x the minimum cost"
        )

    if "Gooding" not in grid_input["iod_ranges"]:
        analysis["reasons"].append("no Gooding solution")
        continue
    # Gooding is often clamped on a range limit, so its nearest cell is taken on the admissible side
    distance_to_gooding = np.hypot(
        initial_ranges[:, None] - grid_input["iod_ranges"]["Gooding"]["initial"],
        final_ranges[None, :] - grid_input["iod_ranges"]["Gooding"]["final"],
    )
    gooding_index = np.unravel_index(
        np.argmin(np.where(admissible, distance_to_gooding, np.inf)), cost.shape
    )
    basins, _ = label(
        bounded_cost <= BASIN_COST_TOLERANCE * bounded_cost[gooding_index], eight_connected
    )
    if (basins[gooding_index] != basins[minimum_index]
            and IOD_results.gooding_residuals_per_arc[arc_id]
            > BASIN_COST_TOLERANCE * analysis["minimum_cost"]):
        analysis["reasons"].append("Gooding outside the basin of the grid minimum")

# %%
# Heatmap per arc, file names numbered from the worst IOD start state down
# Error coefficient as in Bennu_IOD_Main.py, on the refined state (Gooding where it failed)
error_coefficients = {
    arc_id: np.linalg.norm(state[:3] - true_arc_initial_states[arc_id][:3])
    / (0.5 * small_body_radius)
    + np.linalg.norm(state[3:] - true_arc_initial_states[arc_id][3:]) / escape_velocity
    for arc_id, state in IOD_results.initial_states_per_arc.items()
}
error_ranks = {
    arc_id: rank
    for rank, arc_id in enumerate(
        sorted(grid_inputs, key=lambda arc_id: -error_coefficients.get(arc_id, -np.inf)), 1
    )
}
arcs_per_probe = {}
for arc_id, arc in sorted(
    optical_observations_manager.full_arc_dict.items(), key=lambda item: item[1].arc_start_time
):
    arcs_per_probe.setdefault(arc.observed_body, []).append(arc_id)

for arc_id, grid_input in grid_inputs.items():
    analysis = grid_analysis[arc_id]
    cost = grid_costs[arc_id]
    file_stem = (
        f"{error_ranks[arc_id]:0{len(str(len(grid_inputs)))}d}_"
        + re.sub(r"[^A-Za-z0-9-]+", "_", arc_id).strip("_")
    )
    probe_arcs = arcs_per_probe[optical_observations_manager.full_arc_dict[arc_id].observed_body]
    finite_cost = np.ma.masked_invalid(cost)
    if finite_cost.count() == 0:
        continue
    fig, (ax, pixel_ax) = plt.subplots(
        1, 2, figsize=(20, 8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    mesh = ax.pcolormesh(
        grid_input["final_ranges"], grid_input["initial_ranges"], finite_cost,
        norm=LogNorm(vmin=finite_cost.min(), vmax=finite_cost.max()),
        cmap="viridis", shading="nearest",
    )
    if "minimum_cost" in analysis:
        ax.contour(
            grid_input["final_ranges"], grid_input["initial_ranges"], finite_cost,
            levels=[AMBIGUITY_COST_RATIO * analysis["minimum_cost"]],
            colors="white", linewidths=1.0,
        )
        ax.plot(
            analysis["minimum_ranges"]["final"], analysis["minimum_ranges"]["initial"],
            "wx", markersize=12, markeredgewidth=2,
            label=f"Grid minimum: {analysis['minimum_cost']:.3f} px",
        )
    ax.plot(
        grid_input["true_ranges"]["final"], grid_input["true_ranges"]["initial"],
        marker="o", linestyle="None", markerfacecolor="none", markeredgecolor="red",
        markeredgewidth=2.0, markersize=10, label="True ranges",
    )
    # Position and velocity error at the arc start, per stage
    stage_errors = {
        stage: (
            f"{np.linalg.norm(states[arc_id][:3] - true_arc_initial_states[arc_id][:3]):.1f} m, "
            f"{1e3 * np.linalg.norm(states[arc_id][3:] - true_arc_initial_states[arc_id][3:]):.1f}"
            " mm/s"
        )
        for stage, states in (("Gooding", IOD_results.final_states_N_Good_per_arc),
                              ("Patched Lambert", IOD_results.patched_lambert_states_per_arc),
                              ("Refined", IOD_results.initial_states_per_arc))
        if arc_id in states
    }
    if "Gooding" in grid_input["iod_ranges"]:
        ax.plot(
            grid_input["iod_ranges"]["Gooding"]["final"],
            grid_input["iod_ranges"]["Gooding"]["initial"],
            marker="*", linestyle="None", color="cyan", markersize=14,
            label=(
                f"Gooding: {IOD_results.gooding_residuals_per_arc[arc_id]:.3f} px, "
                f"error {stage_errors['Gooding']}"
            ),
        )
    if "Patched Lambert" in grid_input["iod_ranges"]:
        ax.plot(
            grid_input["iod_ranges"]["Patched Lambert"]["final"],
            grid_input["iod_ranges"]["Patched Lambert"]["initial"],
            marker="D", linestyle="None", markerfacecolor="none", markeredgecolor="lime",
            markeredgewidth=2.0, markersize=9,
            label=(
                "Patched Lambert (start state Kepler-propagated to the end): "
                f"error {stage_errors['Patched Lambert']}"
            ),
        )
    if grid_input["refined_initial_range"] is not None:
        ax.axhline(
            grid_input["refined_initial_range"], color="orange", linestyle=":", linewidth=2.0,
            label=f"Refined initial range: error {stage_errors['Refined']}",
        )
    if grid_input["anchors"]["initial"]["range_limit"] is not None:
        ax.axhline(
            grid_input["anchors"]["initial"]["range_limit"], color="red", linestyle="--",
            linewidth=1.5, label="Initial line of sight meets the body",
        )
    if grid_input["anchors"]["final"]["range_limit"] is not None:
        ax.axvline(
            grid_input["anchors"]["final"]["range_limit"], color="red", linestyle="-",
            linewidth=1.5, label="Final line of sight meets the body",
        )
    ax.set_xlim(grid_input["final_ranges"][[0, -1]])
    ax.set_ylim(grid_input["initial_ranges"][[0, -1]])
    ax.set_xlabel("Final range (m)", fontsize=12)
    ax.set_ylabel("Initial range (m)", fontsize=12)
    n_observations = sum(
        obs["times"].size for obs in grid_input["observations_per_observer"].values()
    )
    ax.set_title(
        f"Gooding cost - {arc_id} ({n_observations} obs)\n"
        f"Error rank {error_ranks[arc_id]}/{len(grid_inputs)} (coefficient "
        f"{error_coefficients.get(arc_id, np.nan):.3f}), "
        f"maximum altitude {arc_maximum_altitudes[arc_id]:.0f} m, "
        + (
            f"continuation arc {probe_arcs.index(arc_id) + 1} of {len(probe_arcs)} of the probe"
            if probe_arcs.index(arc_id) > 0
            else f"first arc of {len(probe_arcs)} of the probe"
        )
        + "\n"
        + ("; ".join(analysis["reasons"]) if analysis["reasons"] else "stable"),
        fontsize=12,
    )
    ax.legend(fontsize=9)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Pixel residual RMS (px)", fontsize=11)

    # Pixel track next to the body's limb as the anchor observer saw it at both anchors
    for name, obs in grid_input["observations_per_observer"].items():
        track = pixel_ax.scatter(
            obs["pixels"][:, 0], obs["pixels"][:, 1],
            c=(obs["times"] - grid_input["anchors"]["initial"]["time"]) / 3600,
            cmap="plasma", s=6, label=f"{name} observations",
        )
    limb_ratios = {}
    for end, linestyle in (("initial", "-"), ("final", "--")):
        anchor = grid_input["anchors"][end]
        obs = grid_input["observations_per_observer"][anchor["observer"]]
        camera = grid_input["cameras"][anchor["observer"]]
        to_centre = -anchor["position"] / np.linalg.norm(anchor["position"])
        angular_radius = np.arcsin(small_body_radius / np.linalg.norm(anchor["position"]))
        limb_ratios[end] = np.arccos(anchor["line"] @ to_centre) / angular_radius
        u = np.cross(to_centre, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(to_centre, u)
        phi = np.linspace(0, 2 * np.pi, 200)[:, None]
        limb_directions = np.cos(angular_radius) * to_centre + np.sin(angular_radius) * (
            np.cos(phi) * u + np.sin(phi) * v
        )
        limb_in_camera = limb_directions @ obs["inertial_to_camera"][anchor["index"]].T
        limb_pixels = (
            camera.optical_center
            + (limb_in_camera[:, :2] / limb_in_camera[:, 2:]) @ camera.focal_lengths
        )
        pixel_ax.plot(
            limb_pixels[:, 0], limb_pixels[:, 1], color="k", linestyle=linestyle,
            linewidth=1.2, label=f"Limb at the {end} anchor",
        )
        pixel_ax.plot(
            *obs["pixels"][anchor["index"]], marker="o" if end == "initial" else "s",
            linestyle="None", markerfacecolor="none", markeredgecolor="k", markersize=10,
            markeredgewidth=1.5, label=f"{end.capitalize()} anchor",
        )
    pixel_ax.set_xlim(0, SENSOR_SIZE[0])
    pixel_ax.set_ylim(0, SENSOR_SIZE[1])
    pixel_ax.set_aspect("equal")
    pixel_ax.set_xlabel("x (px)", fontsize=12)
    pixel_ax.set_ylabel("y (px)", fontsize=12)
    pixel_ax.set_title(
        "Pixel track - first/last line of sight at "
        f"{limb_ratios['initial']:.3f}/{limb_ratios['final']:.3f} limb radii from the centre",
        fontsize=12,
    )
    pixel_ax.legend(fontsize=9, loc="upper right")
    fig.colorbar(track, ax=pixel_ax).set_label("Time since initial anchor (h)", fontsize=11)
    fig.tight_layout()
    fig.savefig(GRID_OUTPUT / (file_stem + ".svg"), dpi=300)
    if analysis["reasons"]:
        plt.show()
    plt.close(fig)

# %%
# Gooding position error against how far its cost sits above the grid minimum
flagged_arcs = [arc_id for arc_id, analysis in grid_analysis.items() if analysis["reasons"]]
fig, ax = plt.subplots(figsize=(9, 6))
for is_flagged, color, name in ((False, "tab:blue", "Stable"), (True, "tab:red", "Flagged")):
    arcs = [
        arc_id for arc_id, analysis in grid_analysis.items()
        if (arc_id in flagged_arcs) == is_flagged and "minimum_cost" in analysis
        and arc_id in IOD_results.gooding_residuals_per_arc
    ]
    ax.scatter(
        [IOD_results.gooding_residuals_per_arc[arc_id] / grid_analysis[arc_id]["minimum_cost"]
         for arc_id in arcs],
        [IOD_errors_per_arc_mags[arc_id]["position"] for arc_id in arcs],
        color=color, label=f"{name} ({len(arcs)})", s=20,
    )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Gooding cost / grid minimum cost")
ax.set_ylabel("Gooding position error at arc start (m)")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "gooding_cost_ratio_vs_error.svg", dpi=300)

# %%
# Flagged arcs, ready to paste into ARCS_TO_REMOVE_IOD_STAB of Bennu_01_single_case.py
summary_lines = [
    f"{len(flagged_arcs)} of {len(grid_analysis)} arcs flagged",
    "ARCS_TO_REMOVE_IOD_STAB: list[str] = [",
    *(
        f"    {arc_id!r},  # {'; '.join(grid_analysis[arc_id]['reasons'])}, Gooding error "
        f"{IOD_errors_per_arc_mags[arc_id]['position']:.1f} m"
        if arc_id in IOD_errors_per_arc_mags
        else f"    {arc_id!r},  # {'; '.join(grid_analysis[arc_id]['reasons'])}"
        for arc_id in flagged_arcs
    ),
    "]",
]
summary_text = "\n".join(summary_lines)
print("\n" + summary_text)
(CASE_STUDY_OUTPUT / "IOD_stability_flags.txt").write_text(summary_text + "\n")

print(f"Total execution time: {(time() - start_time) / 60:.2f} minutes")
