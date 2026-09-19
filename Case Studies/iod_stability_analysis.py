"""IOD Stability Analysis

The purpose of this script is to analyze the stability of the Initial Orbit Determination
through a grid search with the initial and final range and the lambert solver.

This script mimics Bennu_01_single_case.py up to the IOD phase, and shares its settings, then
performs a grid search on the initial and final range estimates instead of using IOD_N_Gooding.
For each arc, a heatmap is generated showing residuals across all range combinations.

The grid search keeps the truth gravitational parameter, so that the residual surface it maps
is not confounded with the error of the estimated one; the IOD_N_Gooding overlay uses the
estimated value, exactly as Bennu_01_single_case.py does.
"""

# %% IMPORTS
from time import time

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    keplerian_to_cartesian,
    keplerian_to_cartesian_elementwise,
)
from tudatpy.astro.time_representation import DateTime
from tudatpy.astro.two_body_dynamics import LambertTargeterIzzo, propagate_kepler_orbit
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.observations import observations_processing

from NABOO import DATA_DIR
from NABOO.data_processing.data_handling import (
    OpticalObservationCollectionManager,
    load_all_spice_kernels,
)
from NABOO.data_processing.plotting import plot_IOD_errors_per_arc_length
from NABOO.estimation.initial_orbit_determination import (
    IOD_N_Gooding,
    estimate_gravitational_parameter_and_observer_states,
)
from NABOO.simulation.observation_simulators import SimpleCameraPixelsSimulator
from NABOO.simulation.simulation_inputs import (
    get_rnd_kaula_coeff_matrices,
    get_rnd_surface_initial_states,
)

start_time = time()

# %% ==============================================================================
# CONFIGURATION PARAMETERS - kept in step with Bennu_01_single_case.py
# ==============================================================================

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
PIXEL_SIZE = 6.5e-3  # mm
FOCAL_LENGTH_MM = 85  # mm
FOCAL_LENGTHS = (FOCAL_LENGTH_MM/PIXEL_SIZE, FOCAL_LENGTH_MM/PIXEL_SIZE)  # px
OPTICAL_CENTER = (1296.0, 1096.0)  # px

# Optical target properties
SRP_COEFFICIENT = 1.2
SRP_REFERENCE_AREA = np.pi * 0.03**2  # m^2
TARGET_MASS = 0.2  # kg

# Case geometry
N_OBSERVERS = 1
N_TARGETS = 100
TIME_BETWEEN_TARGETS = 150.111111  # seconds
TIME_UNTIL_FIRST_TARGET_LAUNCH = 10.0  # seconds, due to interpolation errors
OBSERVER_ANGULAR_SEPARATION = 20.0  # degrees of true anomaly between consecutive observers
OBSERVER_SEMI_MAJOR_AXIS = 4000  # m
OBSERVER_ECCENTRICITY = 0.1
OBSERVER_INCLINATION = 62  # degrees
OBSERVER_ARGUMENT_OF_PERIAPSIS = 97.15  # degrees
OBSERVER_LONGITUDE_OF_ASCENDING_NODE = 164  # degrees
OBSERVER_FIRST_TRUE_ANOMALY = 111  # degrees

# Simulation settings
SEED = 42
RNG = np.random.default_rng(SEED)
SIM_START = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
SIM_MIN_DURATION = 24 * 3600  # seconds (Simulation can continue past if targets stay alive)
MIN_NUMBER_OF_OBSERVATIONS = 50
TIME_BETWEEN_OBSERVATIONS = 10.0  # seconds
TIME_BETWEEN_CARTESIAN_OBSERVATIONS = 10.0 * 60  # seconds
OPTICAL_NOISE_STD = 0.1  # px
CARTESIAN_NOISE_STD = 5.0  # m
MAX_DEGREE = 20
MAX_ORDER = 20
LIGHT_TIME_BUFFER = 1e-4  # seconds

# IOD settings
ENABLE_IOD_N_GOODING_OVERLAY = True
IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER = 3.0  # m^3/s^2
IOD_INITIAL_GUESS_J2 = 0.0
IOD_MAX_DEGREE_TO_ESTIMATE = 4
IOD_MAX_ORDER_TO_ESTIMATE = 4
IOD_MAXIMUM_GOODING_DURATION = 1e5  # seconds
IOD_OCCLUSION_PENALTY_WEIGHT = 1e2  # px
IOD_OBSERVER_STATE_PERTURBATION = [5, 5, 5, 0.01, 0.01, 0.01]  # m and m/s

# Grid search parameters
GRID_DENSITY = 10  # meters - distance between grid points
MIN_RANGE = 3500  # meters
MAX_RANGE = 4500  # meters

# Occlusion penalty for the grid search: adds a smooth cost for any propagated arc segment
# whose line of sight from observer to probe passes through (or inside) the asteroid sphere.
# The penalty per occluded observation is ((R - min_clearance) / R)^2, summed over all
# observations and scaled by OCCLUSION_PENALTY_WEIGHT [px].  Tune the weight so that a
# single fully-occluded observation contributes a cost comparable to a bad pixel residual.
ENABLE_OCCLUSION_PENALTY = True
OCCLUSION_PENALTY_WEIGHT = 100.0  # px

# %% ==============================================================================
# SETUP PHASE - Mimic Bennu_01_single_case.py
# ==============================================================================

print("=" * 80)
print("IOD STABILITY ANALYSIS - GRID SEARCH")
print("=" * 80)
print(f"Grid density: {GRID_DENSITY} m")
print(f"Range: {MIN_RANGE} - {MAX_RANGE} m")
print(f"IOD_N_Gooding overlay enabled: {ENABLE_IOD_N_GOODING_OVERLAY}")
print(f"Occlusion penalty enabled: {ENABLE_OCCLUSION_PENALTY}" +
      (f" (weight={OCCLUSION_PENALTY_WEIGHT} px)" if ENABLE_OCCLUSION_PENALTY else ""))
print("=" * 80)

# Load SPICE kernels
print("Loading SPICE kernels...")
load_all_spice_kernels()

target_list = [f"Probe-{i+1:0{len(str(N_TARGETS))}d}" for i in range(N_TARGETS)]
observer_list = [f"Observer-{i+1:0{len(str(N_OBSERVERS))}d}" for i in range(N_OBSERVERS)]

sim_end = SIM_START + max(
    SIM_MIN_DURATION, TIME_BETWEEN_TARGETS * (N_TARGETS - 1) + 2 * 3600
)

# Setup environment and bodies
print("Setting up environment and bodies...")
solar_system_bodies = ["Sun"]
global_frame_origin = SMALL_BODY_NAME
global_frame_orientation = "J2000"

body_settings = environment_setup.get_default_body_settings(
    bodies=solar_system_bodies,
    base_frame_origin=global_frame_origin,
    base_frame_orientation=global_frame_orientation,
)

# Small body settings
body_settings.add_empty_settings(SMALL_BODY_NAME)
small_body_settings = body_settings.get(SMALL_BODY_NAME)

small_body_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
    frame_orientation=global_frame_orientation
)

small_body_settings.rotation_model_settings = (
    environment_setup.rotation_model.simple_from_spice(
        base_frame=global_frame_orientation,
        target_frame=SMALL_BODY_NAME,
        target_frame_spice="IAU_" + SMALL_BODY_NAME,
        initial_time=SIM_START,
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
            seed=SEED + 1,
        )
    )
    small_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.spherical_harmonic(
            gravitational_parameter=GRAVITATIONAL_PARAMETER,
            reference_radius=REFERENCE_RADIUS,
            normalized_cosine_coefficients=normalized_cosine_coefficients,
            normalized_sine_coefficients=normalized_sine_coefficients,
            associated_reference_frame=SMALL_BODY_NAME,
        )
    )
else:
    small_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.from_file_spherical_harmonic(
            file=str(SPHERICAL_HARMONIC_FILE),
            maximum_degree=MAX_DEGREE,
            maximum_order=MAX_ORDER,
            associated_reference_frame=SMALL_BODY_NAME,
        )
    )

small_body_radius = small_body_settings.gravity_field_settings.reference_radius
gravitational_parameter = small_body_settings.gravity_field_settings.gravitational_parameter

small_body_settings.shape_settings = environment_setup.shape.spherical(
    radius=small_body_radius
)

# Observer settings
camera_settings = [environment_setup.vehicle_systems.pinhole_camera(
    camera_name="Camera",
    boresight_euler_angles=np.array([
        np.deg2rad(0),  # RA
        np.deg2rad(0),  # DEC
        np.deg2rad(0),  # Twist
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
        semi_major_axis=OBSERVER_SEMI_MAJOR_AXIS,  # m
        eccentricity=OBSERVER_ECCENTRICITY,
        inclination=np.deg2rad(OBSERVER_INCLINATION),  # rad
        argument_of_periapsis=np.deg2rad(OBSERVER_ARGUMENT_OF_PERIAPSIS),  # rad
        longitude_of_ascending_node=np.deg2rad(OBSERVER_LONGITUDE_OF_ASCENDING_NODE),  # rad
        true_anomaly=np.deg2rad(
            OBSERVER_FIRST_TRUE_ANOMALY + OBSERVER_ANGULAR_SEPARATION*i
        ),  # rad
        gravitational_parameter=gravitational_parameter
    )
    kepler_ephemeris_settings = environment_setup.ephemeris.keplerian(
        initial_keplerian_state=cartesian_to_keplerian(
            observer_initial_states[observer],
            gravitational_parameter=gravitational_parameter,
        ),
        initial_state_epoch=SIM_START,
        central_body_gravitational_parameter=gravitational_parameter,
        frame_origin=global_frame_origin,
        frame_orientation=global_frame_orientation,
    )

    observer_settings.ephemeris_settings = environment_setup.ephemeris.tabulated_from_existing(
        ephemeris_settings=kepler_ephemeris_settings,
        start_time=SIM_START,
        end_time=sim_end,
        time_step=10.0,
    )

    observer_settings.rotation_model_settings = environment_setup.rotation_model.synchronous(
        central_body_name=SMALL_BODY_NAME,
        base_frame=global_frame_orientation,
        target_frame=observer,
    )

# Target settings
for target in target_list:
    body_settings.add_empty_settings(target)
    target_settings = body_settings.get(target)

    target_settings.rigid_body_settings = (
        environment_setup.rigid_body.constant_rigid_body_properties(
            mass=TARGET_MASS,
        )
    )

    target_settings.radiation_pressure_target_settings = (
        environment_setup.radiation_pressure.cannonball_radiation_target(
            reference_area=SRP_REFERENCE_AREA,
            radiation_pressure_coefficient=SRP_COEFFICIENT,
            per_source_occulting_bodies={
                "Sun": [SMALL_BODY_NAME]
            },
        )
    )

# Create system of bodies
bodies = environment_setup.create_system_of_bodies(body_settings)

# Target initial states and launch times
print("Generating target initial states...")
target_initial_times = {
    target: SIM_START + TIME_UNTIL_FIRST_TARGET_LAUNCH + i * TIME_BETWEEN_TARGETS
    for i, target in enumerate(target_list)
}

escape_velocity = np.sqrt(2 * gravitational_parameter / small_body_radius)

target_initial_states = {target: target_initial_state
for target, target_initial_state in zip(target_list, get_rnd_surface_initial_states(
    number_of_initial_states=N_TARGETS,
    surface_radius=small_body_radius + 5,  # m
    latitude_range=(-90, 90),  # degrees
    longitude_range=(-180, 180),  # degrees
    speed_mean=0.1,  # m/s
    speed_std=0.03,  # m/s
    speed_min=0.02,
    speed_max=0.9 * escape_velocity,  # m/s
    flight_path_angle_range=(30, 90),  # degrees
    seed=SEED + 2,
    first_obs_visible=True,
    sensor_size=SENSOR_SIZE,
    list_of_observers=[bodies.get(observer) for observer in observer_list],
    initial_times=list(target_initial_times.values()),
))}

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

integrator_settings_multi_arcs = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=50.0,
    coefficient_set=propagation_setup.integrator.rkf_45,
    order_to_use=propagation_setup.integrator.OrderToIntegrate.higher
)

integrator_settings_single_arc = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=100.0,
    coefficient_set=propagation_setup.integrator.rkf_45,
    order_to_use=propagation_setup.integrator.OrderToIntegrate.higher
)

# Create observations
print("Simulating observations...")
camera_pixels_simulator = SimpleCameraPixelsSimulator(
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
    optical_target_acceleration_settings=optical_target_acceleration_settings,
)

# Simulate observations
simulated_observations = camera_pixels_simulator.simulate_observations(
    noise_level=OPTICAL_NOISE_STD,
    time_between_observations=TIME_BETWEEN_OBSERVATIONS,
    camera_sensor_size=SENSOR_SIZE,
    noise_level_observer_positions=CARTESIAN_NOISE_STD,
    observation_times_buffer=LIGHT_TIME_BUFFER,
    time_between_position_observations=TIME_BETWEEN_CARTESIAN_OBSERVATIONS,
)

# Add weights to observations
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
simulated_observations.set_constant_weight_per_observation_parser(weights_per_observable)

# Wrap in manager and split into arcs
optical_observations_manager = OpticalObservationCollectionManager(
    observation_collection=simulated_observations
)
optical_observations_manager.split_arcs(
    time_threshold=TIME_BETWEEN_OBSERVATIONS * 5,
    minimum_number_of_observations=MIN_NUMBER_OF_OBSERVATIONS,
    split_original=True,
)
pixel_observations = optical_observations_manager.optical_collection

print("Observations simulated, processed, and split into arcs.")

iod_gooding_output = None
if ENABLE_IOD_N_GOODING_OVERLAY:
    print("Estimating the gravitational parameter and the observer states...")
    perturbations = {
        parameters_setup.EstimatableParameterTypes.initial_body_state_type:
            lambda: RNG.normal(
                loc=0.0, scale=np.array(IOD_OBSERVER_STATE_PERTURBATION)*1e0, size=6
            ),
        parameters_setup.EstimatableParameterTypes.gravitational_parameter_type:
            lambda: RNG.normal(loc=0.0, scale=0.01, size=1),  # m^3/s^2
    }

    gravitational_parameter_IOD = estimate_gravitational_parameter_and_observer_states(
        optical_observations_manager.non_optical_collection,
        initial_states_guess=np.concatenate([
            state + perturbations[
                parameters_setup.EstimatableParameterTypes.initial_body_state_type
            ]()
            for state in observer_initial_states.values()
        ]),
        initial_guess=IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER,
        central_body_ephemeris=bodies.get(SMALL_BODY_NAME).ephemeris,
        central_body_name=SMALL_BODY_NAME,
    )

    print(
        "Initial Orbit Determination estimate of gravitational parameter: "
        f"{gravitational_parameter_IOD.estimated_gravitational_parameter} "
        f"(truth {gravitational_parameter})"
    )

    print("Running IOD_N_Gooding for overlay diagnostics...")
    iod_gooding_output = IOD_N_Gooding(
        optical_observations_manager,
        bodies,
        gravitational_parameter=gravitational_parameter_IOD.estimated_gravitational_parameter,
        surface_radius=small_body_radius,
        enable_occlusion_penalty=ENABLE_OCCLUSION_PENALTY,
        occlusion_penalty_weight=IOD_OCCLUSION_PENALTY_WEIGHT,
        maximum_gooding_duration=IOD_MAXIMUM_GOODING_DURATION,
        estimate_spherical_harmonics=True,
        maximum_degree_to_estimate=IOD_MAX_DEGREE_TO_ESTIMATE,
        maximum_order_to_estimate=IOD_MAX_ORDER_TO_ESTIMATE,
        initial_guess_J2=IOD_INITIAL_GUESS_J2,
        use_triangulated_endpoints=True,
        reference_area_srp=SRP_REFERENCE_AREA,
        srp_coeff=SRP_COEFFICIENT,
        kaula_K_zonal=KAULA_ZONAL,
        kaula_K_rms=KAULA_RMS,
        kaula_alpha_rms=KAULA_ALPHA_RMS,
        kaula_alpha_zonal=KAULA_ALPHA_ZONAL,
    )

# %% ==============================================================================
# IOD GRID SEARCH PHASE
# ==============================================================================

def compute_residuals_for_range_pair(
    initial_range,
    final_range,
    observations_values,
    times,
    observer_positions,
    pixel_lines,
    body_fixed_to_inertial,
    camera,
    gravitational_parameter,
    surface_radius,
    enable_occlusion_penalty=False,
    occlusion_penalty_weight=100.0,
):
    """Compute residuals for a specific initial and final range pair.

    When enable_occlusion_penalty is True, a smooth penalty is added for each
    observation where the probe is occluded.  Only probes in the back hemisphere
    (cos of angle between observer and probe positions < 0) are checked.  For
    those, the perpendicular distance from the asteroid centre to the LOS is
    computed as obs_norm * sin(alpha), where alpha is the angle between the
    observer position vector and the LOS direction.  If this distance is below
    surface_radius, the penalty (clearance / R)² ∈ (0, 1] is accumulated and
    scaled by occlusion_penalty_weight [px].
    """
    rhos = np.array([initial_range, final_range])
    
    # Compute final positions using ray tracing
    final_initial_pos = observer_positions[[0, -1]] + pixel_lines[[0, -1]] * rhos.reshape(-1, 1)
    is_retrograde = np.cross(final_initial_pos[0], final_initial_pos[-1])[2] < 0
    
    # Set up Lambert solver
    try:
        lambert = LambertTargeterIzzo(
            departure_position=final_initial_pos[0],
            arrival_position=final_initial_pos[-1],
            time_of_flight=times[-1] - times[0],
            gravitational_parameter=gravitational_parameter,
            is_retrograde=is_retrograde,
            tolerance=1e-12
        )
    except Exception:
        return np.inf
    
    # Compute residuals
    residuals = np.empty(times.size * 2)
    camera_to_body_fixed = camera.rotation_from_body_fixed_to_camera_frame.T
    focal_lengths = camera.focal_lengths
    optical_center = camera.optical_center
    
    try:
        occlusion_penalty = 0.0
        for i in range(times.size):
            tof = times[i] - times[0]
            state = keplerian_to_cartesian(
                propagate_kepler_orbit(
                    cartesian_to_keplerian(
                        np.concatenate([
                            final_initial_pos[0],
                            lambert.get_departure_velocity()
                        ]),
                        gravitational_parameter
                    ),
                    tof,
                    gravitational_parameter
                ),
                gravitational_parameter,
            )

            if enable_occlusion_penalty:
                obs = observer_positions[i]
                pos = state[:3]
                obs_norm = np.linalg.norm(obs)
                pos_norm = np.linalg.norm(pos)

                cos_sep = np.dot(obs, pos) / (obs_norm * pos_norm)
                d = pos - obs
                d_norm = np.sqrt(np.dot(d, d))
                cos_alpha = np.dot(obs, d) / (obs_norm * d_norm)
                min_dist = obs_norm * np.sqrt(max(0.0, 1.0 - cos_alpha ** 2))
                clearance = min_dist - surface_radius
                if cos_sep < 0:  # probe in back hemisphere
                    # alpha = angle between obs and d (LOS direction)
                    # min distance from asteroid centre to LOS = obs_norm * sin(alpha)
                    if clearance < 0:
                        occlusion_penalty += (clearance / surface_radius) ** 2
                elif pos_norm < surface_radius:
                    sin_sep = (1 - cos_sep ** 2) ** 0.5
                    height = pos_norm * sin_sep
                    r_height = (surface_radius**2 - height**2) ** 0.5
                    occlusion_penalty += (clearance / surface_radius)**2 * (
                        r_height - cos_sep * pos_norm
                    )/r_height  # probe inside asteroid

            relative_position = camera_to_body_fixed.T @ body_fixed_to_inertial[i].T @ (state[:3] - observer_positions[i])
            if relative_position[2] <= 0:
                return np.inf
            
            observation = focal_lengths @ (relative_position[:2] / relative_position[2]) + optical_center
            residuals[i*2:(i+1)*2] = observation - observations_values[i]
        
        # Return L2 norm of residuals (excluding first and last 2 observations)
        base_norm = np.linalg.norm(residuals[2:-2])
        if enable_occlusion_penalty:
            return base_norm + occlusion_penalty_weight * occlusion_penalty
        return base_norm
    except Exception:
        return np.inf


def get_iod_overlay_data_for_arc(
    iod_output,
    arc_id,
    arc_start_time,
    arc_end_time,
    observer_ephemeris,
    gravitational_parameter,
):
    """Get IOD-based rho pair and error magnitudes for a given arc."""
    if iod_output is None:
        return None
    if arc_id not in iod_output.initial_states_per_arc:
        return None

    iod_initial_state = iod_output.initial_states_per_arc[arc_id]

    observer_initial_position = observer_ephemeris.cartesian_position(arc_start_time)
    observer_final_position = observer_ephemeris.cartesian_position(arc_end_time)

    time_of_flight = arc_end_time - arc_start_time
    iod_final_state = keplerian_to_cartesian(
        propagate_kepler_orbit(
            cartesian_to_keplerian(iod_initial_state, gravitational_parameter),
            time_of_flight,
            gravitational_parameter,
        ),
        gravitational_parameter,
    )

    iod_initial_rho = np.linalg.norm(iod_initial_state[:3] - observer_initial_position)
    iod_final_rho = np.linalg.norm(iod_final_state[:3] - observer_final_position)

    return {
        "iod_initial_state": iod_initial_state,
        "matched_iod_initial_time": iod_output.initial_times_per_arc[arc_id],
        "iod_initial_rho": iod_initial_rho,
        "iod_final_rho": iod_final_rho,
    }


def perform_grid_search_for_probe(
    probe_name,
    observations,
    camera,
    rotation_model,
    observer_ephemeris,
    probe_ephemeris,
    surface_radius,
    gravitational_parameter,
    grid_density=1.0,
    min_range=1.0,
    max_range=700.0,
    number_of_observations_to_use=None,
    enable_occlusion_penalty=False,
    occlusion_penalty_weight=100.0,
):
    """Perform grid search for a single probe."""
    
    # Extract observations
    observations_values = np.array(observations.list_of_observations)
    if number_of_observations_to_use is not None:
        observations_values = observations_values[:number_of_observations_to_use]
    
    times = np.array([
        obs_time.to_float()
        for obs_time in observations.observation_times[:len(observations_values)]
    ])
    
    # Convert pixel observations to direction vectors
    optical_center = camera.optical_center
    focal_lengths = camera.focal_lengths
    pixel_lines = np.concatenate([
        (observations_values - optical_center) @ np.linalg.inv(focal_lengths),
        np.ones((observations_values.shape[0], 1))
    ], axis=1)
    pixel_lines = pixel_lines / np.linalg.norm(pixel_lines, axis=1).reshape(-1, 1)
    
    # Rotate to inertial frame
    body_fixed_to_inertial = []
    for i, pixel_line in enumerate(pixel_lines):
        rot_matrix = rotation_model.body_fixed_to_inertial_rotation(times[i])
        body_fixed_to_inertial.append(rot_matrix)
        camera_to_body_fixed = camera.rotation_from_body_fixed_to_camera_frame.T
        pixel_lines[i] = rot_matrix @ camera_to_body_fixed @ pixel_line
    
    # Get observer positions
    observer_pos = np.array([observer_ephemeris.cartesian_position(time) for time in times])
    obs_pos_norm = np.linalg.norm(observer_pos, axis=1)

    true_probe_initial_position = probe_ephemeris.cartesian_position(times[0])
    true_probe_final_position = probe_ephemeris.cartesian_position(times[-1])
    true_initial_range = np.linalg.norm(true_probe_initial_position - observer_pos[0])
    true_final_range = np.linalg.norm(true_probe_final_position - observer_pos[-1])
    
    # Surface-intersection ranges for the first and last lines of sight.
    surface_intersection_rhos = [None, None]
    for i in range(2):
        j = i * (len(times) - 1)
        cos_alpha = np.clip(
            np.dot(pixel_lines[j], -observer_pos[j]) / obs_pos_norm[j],
            -1.0,
            1.0,
        )
        alpha = np.arccos(cos_alpha)
        discriminant = (
            surface_radius**2 - obs_pos_norm[j]**2 * np.sin(alpha)**2
        )
        if discriminant >= 0:
            surface_intersection_rhos[i] = (
                obs_pos_norm[j] * np.cos(alpha) - np.sqrt(discriminant)
            )
    
    # Create range arrays
    initial_ranges = np.arange(min_range, max_range + grid_density, grid_density)
    final_ranges = np.arange(min_range, max_range + grid_density, grid_density)
    
    # Create grid and compute residuals
    residuals_grid = np.zeros((len(initial_ranges), len(final_ranges)))
    
    print(f"  Grid search for {probe_name}: {len(initial_ranges)} x {len(final_ranges)} = {len(initial_ranges)*len(final_ranges)} combinations")
    
    for i, init_range in enumerate(initial_ranges):
        if i % max(1, len(initial_ranges) // 10) == 0:
            print(f"    Progress: {i}/{len(initial_ranges)}")
        
        for j, final_range in enumerate(final_ranges):
            residuals_grid[i, j] = compute_residuals_for_range_pair(
                init_range,
                final_range,
                observations_values,
                times,
                observer_pos,
                pixel_lines,
                body_fixed_to_inertial,
                camera,
                gravitational_parameter,
                surface_radius,
                enable_occlusion_penalty=enable_occlusion_penalty,
                occlusion_penalty_weight=occlusion_penalty_weight,
            )
    
    return (
        residuals_grid,
        initial_ranges,
        final_ranges,
        true_initial_range,
        true_final_range,
        surface_intersection_rhos[0],
        surface_intersection_rhos[1],
    )


# Perform grid search for all probes
print("\n" + "=" * 80)
print("PERFORMING GRID SEARCH FOR ALL PROBES AND ARCS")
print("=" * 80 + "\n")

grid_search_results = {}
IOD_errors_per_probe_mags = {}

for arc_id, arc in optical_observations_manager.arc_dict.items():
    probe_name = arc.observed_body
    arc_start_time = arc.arc_start_time
    arc_end_time = arc.arc_end_time
    probe_ephemeris = bodies.get(probe_name).ephemeris

    # Each arc may have observation sets from multiple observers; use the first one for
    # camera/observer metadata (N_OBSERVERS = 1, so there is always exactly one).
    observation_set = arc.observation_sets[0]
    observer_name = observation_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.receiver
    ).body_name
    camera_name = observation_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.receiver
    ).station_name
    camera = bodies.get(observer_name).system_models.get_camera(camera_name)
    rotation_model = bodies.get(observer_name).rotation_model
    observer_ephemeris = bodies.get(observer_name).ephemeris

    iod_overlay_data = get_iod_overlay_data_for_arc(
        iod_gooding_output,
        arc_id,
        arc_start_time,
        arc_end_time,
        observer_ephemeris,
        gravitational_parameter,
    )
    iod_initial_rho = None
    iod_final_rho = None
    iod_position_error_mag = None
    iod_velocity_error_mag = None
    matched_iod_initial_time = None
    if iod_overlay_data is not None:
        iod_initial_rho = iod_overlay_data["iod_initial_rho"]
        iod_final_rho = iod_overlay_data["iod_final_rho"]
        matched_iod_initial_time = iod_overlay_data["matched_iod_initial_time"]
        true_probe_initial_state = probe_ephemeris.cartesian_state(arc_start_time)
        iod_state_error = iod_overlay_data["iod_initial_state"] - true_probe_initial_state
        iod_position_error_mag = np.linalg.norm(iod_state_error[:3])
        iod_velocity_error_mag = np.linalg.norm(iod_state_error[3:])
        if probe_name not in IOD_errors_per_probe_mags:
            IOD_errors_per_probe_mags[probe_name] = []
        IOD_errors_per_probe_mags[probe_name].append(
            (iod_position_error_mag, iod_velocity_error_mag)
        )

    n_observations = sum(len(obs_set.observation_times) for obs_set in arc.observation_sets)
    print(f"Processing {arc_id} ({n_observations} observations, "
          f"t: {arc_start_time:.1f}s - {arc_end_time:.1f}s)...")

    (
        residuals_grid,
        initial_ranges,
        final_ranges,
        true_initial_range,
        true_final_range,
        initial_surface_intersection_rho,
        final_surface_intersection_rho,
    ) = perform_grid_search_for_probe(
        probe_name,
        observation_set,
        camera,
        rotation_model,
        observer_ephemeris,
        probe_ephemeris,
        small_body_radius,
        gravitational_parameter,
        grid_density=GRID_DENSITY,
        min_range=MIN_RANGE,
        max_range=MAX_RANGE,
        number_of_observations_to_use=MIN_NUMBER_OF_OBSERVATIONS,
        enable_occlusion_penalty=ENABLE_OCCLUSION_PENALTY,
        occlusion_penalty_weight=OCCLUSION_PENALTY_WEIGHT,
    )

    grid_search_results[arc_id] = {
        'probe_name': probe_name,
        'observer_name': observer_name,
        'arc_start_time': arc_start_time,
        'arc_end_time': arc_end_time,
        'n_observations': n_observations,
        'residuals': residuals_grid,
        'initial_ranges': initial_ranges,
        'final_ranges': final_ranges,
        'true_initial_range': true_initial_range,
        'true_final_range': true_final_range,
        'initial_surface_intersection_rho': initial_surface_intersection_rho,
        'final_surface_intersection_rho': final_surface_intersection_rho,
        'iod_initial_rho': iod_initial_rho,
        'iod_final_rho': iod_final_rho,
        'iod_position_error_mag': iod_position_error_mag,
        'iod_velocity_error_mag': iod_velocity_error_mag,
        'matched_iod_initial_time': matched_iod_initial_time,
    }

# %% ==============================================================================
# PLOTTING PHASE
# ==============================================================================

print("\n" + "=" * 80)
print("GENERATING PLOTS")
print("=" * 80 + "\n")

for arc_id, result_data in grid_search_results.items():
    probe_name = result_data['probe_name']
    observer_name = result_data['observer_name']
    arc_start_time = result_data['arc_start_time']
    arc_end_time = result_data['arc_end_time']
    n_observations = result_data['n_observations']
    true_initial_range = result_data['true_initial_range']
    true_final_range = result_data['true_final_range']
    initial_surface_intersection_rho = result_data['initial_surface_intersection_rho']
    final_surface_intersection_rho = result_data['final_surface_intersection_rho']
    iod_initial_rho = result_data['iod_initial_rho']
    iod_final_rho = result_data['iod_final_rho']
    iod_position_error_mag = result_data['iod_position_error_mag']
    iod_velocity_error_mag = result_data['iod_velocity_error_mag']
    matched_iod_initial_time = result_data['matched_iod_initial_time']
    
    residuals_grid = result_data['residuals']
    initial_ranges = result_data['initial_ranges']
    final_ranges = result_data['final_ranges']
    
    # Find minimum residuals
    min_idx = np.unravel_index(np.argmin(residuals_grid), residuals_grid.shape)
    min_residual = residuals_grid[min_idx]
    optimal_init_range = initial_ranges[min_idx[0]]
    optimal_final_range = final_ranges[min_idx[1]]
    admissible_mask = np.ones_like(residuals_grid, dtype=bool)
    if initial_surface_intersection_rho is not None:
        admissible_mask &= (
            initial_ranges[:, np.newaxis] <= initial_surface_intersection_rho
        )
    if final_surface_intersection_rho is not None:
        admissible_mask &= (
            final_ranges[np.newaxis, :] <= final_surface_intersection_rho
        )
    bounded_min_residual = None
    bounded_optimal_init_range = None
    bounded_optimal_final_range = None
    if np.any(admissible_mask):
        bounded_residuals_grid = np.where(admissible_mask, residuals_grid, np.inf)
        bounded_min_idx = np.unravel_index(
            np.argmin(bounded_residuals_grid),
            bounded_residuals_grid.shape,
        )
        bounded_min_residual = bounded_residuals_grid[bounded_min_idx]
        if np.isfinite(bounded_min_residual):
            bounded_optimal_init_range = initial_ranges[bounded_min_idx[0]]
            bounded_optimal_final_range = final_ranges[bounded_min_idx[1]]
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(11, 8))
    
    # Use contourf for heatmap visualization
    im = ax.contourf(
        final_ranges, initial_ranges, residuals_grid,
        levels=75, cmap='viridis'
    )
    
    # Mark the minimum
    ax.plot(optimal_final_range, optimal_init_range, 'r*', markersize=15, label=f'Min: {min_residual:.2f}')
    ax.plot(
        true_final_range,
        true_initial_range,
        marker='o',
        linestyle='None',
        markerfacecolor='none',
        markeredgecolor='Red',
        markeredgewidth=2.0,
        markersize=10,
        label='True ranges',
    )
    if iod_initial_rho is not None and iod_final_rho is not None:
        ax.plot(
            iod_final_rho,
            iod_initial_rho,
            marker='*',
            linestyle='None',
            color='cyan',
            markersize=13,
            label='IOD_N_Gooding rho',
        )
    if bounded_min_residual is not None and np.isfinite(bounded_min_residual):
        ax.plot(
            bounded_optimal_final_range,
            bounded_optimal_init_range,
            'g*',
            markersize=14,
            label=f'Bounded min: {bounded_min_residual:.2f}',
        )
    if initial_surface_intersection_rho is not None:
        ax.axhline(
            initial_surface_intersection_rho,
            color='red',
            linestyle='--',
            linewidth=1.5,
            label='Initial LOS asteroid crossing',
        )
    if final_surface_intersection_rho is not None:
        ax.axvline(
            final_surface_intersection_rho,
            color='red',
            linestyle='-',
            linewidth=1.5,
            label='Final LOS asteroid crossing',
        )
    
    ax.set_xlabel('Final Range (m)', fontsize=12)
    ax.set_ylabel('Initial Range (m)', fontsize=12)
    
    # Enhanced title with arc information
    title = f'IOD Grid Search - {arc_id} ({n_observations} obs)\nResidual L2 Norm'
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Residual L2 Norm (pixels)', fontsize=11)
    
    fig.tight_layout()
    fig.show()
    
    # Print detailed arc information
    print(f"{probe_name} (observed by {observer_name}):")
    print(f"  Arc start time: {arc_start_time:.1f} s")
    print(f"  Arc end time: {arc_end_time:.1f} s")
    print(f"  Number of observations: {n_observations}")
    print(f"  True initial range: {true_initial_range:.1f} m")
    print(f"  True final range: {true_final_range:.1f} m")
    if iod_initial_rho is not None and iod_final_rho is not None:
        print(f"  IOD initial range: {iod_initial_rho:.1f} m")
        print(f"  IOD final range: {iod_final_rho:.1f} m")
        print(f"  IOD matched initial epoch: {matched_iod_initial_time:.1f} s")
        print(f"  IOD initial position error magnitude: {iod_position_error_mag:.3f} m")
        print(f"  IOD initial velocity error magnitude: {iod_velocity_error_mag:.6f} m/s")
    if initial_surface_intersection_rho is not None:
        print(
            f"  Initial LOS asteroid crossing rho: "
            f"{initial_surface_intersection_rho:.1f} m"
        )
    if final_surface_intersection_rho is not None:
        print(
            f"  Final LOS asteroid crossing rho: "
            f"{final_surface_intersection_rho:.1f} m"
        )
    print(f"  Optimal initial range: {optimal_init_range:.1f} m")
    print(f"  Optimal final range: {optimal_final_range:.1f} m")
    print(f"  Minimum residual: {min_residual:.2f}")
    if bounded_min_residual is not None and np.isfinite(bounded_min_residual):
        print(f"  Bounded optimal initial range: {bounded_optimal_init_range:.1f} m")
        print(f"  Bounded optimal final range: {bounded_optimal_final_range:.1f} m")
        print(f"  Bounded minimum residual: {bounded_min_residual:.2f}")
    print()

# %% ==============================================================================
# IOD OVERLAY ERROR SUMMARY
# ==============================================================================

if ENABLE_IOD_N_GOODING_OVERLAY:
    print("\n" + "=" * 80)
    print("IOD_N_Gooding ERROR MAGNITUDES PER PROBE")
    print("=" * 80)
    for probe_name, arc_errors in IOD_errors_per_probe_mags.items():
        print(f"{probe_name}: {arc_errors}")

    fig, ax, IOD_errors_per_arc = plot_IOD_errors_per_arc_length(
        iod_gooding_output,
        optical_observations_manager,
        bodies,
    )
    fig.show()

# %% ==============================================================================
# SUMMARY
# ==============================================================================

elapsed_time = time() - start_time
print("=" * 80)
print(f"Total execution time: {elapsed_time/60:.2f} minutes")
print("=" * 80)