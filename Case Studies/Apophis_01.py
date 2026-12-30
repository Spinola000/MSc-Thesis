""" Case study Apophis 01 (scenario B) - full estimation pipeline, single case.

Copy of Bennu_01_single_case.py for Apophis, used to test whether the pipeline works on another
asteroid without changing its settings (RQ 3.b). Changed with respect to it:
- Apophis properties, a uniform rotation from its pole and period (no IAU frame exists for it) and
  its heliocentric orbit from the Horizons SPK in data/spice_kernels.
- Launch speeds as fractions of the surface escape velocity (rounded values of the Bennu ones).
- Observer semi-major axis scaled with R_B (4 km for Bennu's 246 m).
- Gravity field of the radar shape model (data/Apophis_SH_v233s7_deg20.txt, Werner, 1997) at the
  enclosing-sphere radius R_B instead of a Kaula draw; R_B replaces the reference radius for the
  launch sphere, shape and scaling, and the a priori is Kaula's rule fitted to that field.
- IOD initial guess of the gravitational parameter at 0.6 times the truth (Bennu: 3.0 for 4.89).
- Number of observers and targets from the command line, secondary camera from the command line.
- Manual arc removal lists read from a YAML file (-r) instead of edited in the script; the arcs the
  final range-basin scan flags are written to arcs_to_remove_next_run.yaml for the next run.
- summary.txt with the scaling quantities next to the ones of Bennu and the pipeline results.
All other pipeline settings (IOD, phases, thresholds, a priori) are those of Bennu_01_single_case.py.

Arguments:
    -o, --output_dir        output folder
    -n, --n_observers       number of observers, default 1
    -t, --n_targets         number of targets, default 200
    -r, --arcs_to_remove    YAML file with the manual arc removal lists
    -s, --secondary_camera  hq (default): all observers with the ASTERIA camera
                            lq: secondary observers with the DCAM3-like camera of Bennu-01 (1000 x 1000 px, 1 px)

Commands (from the repository root), as Bennu-01 (200 targets with one observer, 150 with two):
    python "Case Studies/Apophis_01.py" -n 1 -t 200 -o output/Apophis_01/<name>
    python "Case Studies/Apophis_01.py" -n 1 -t 200 -o output/Apophis_01/<name_2> -r output/Apophis_01/<name>/arcs_to_remove_next_run.yaml
    python "Case Studies/Apophis_01.py" -n 2 -t 150 -o output/Apophis_01/<name> -s hq
    python "Case Studies/Apophis_01.py" -n 2 -t 150 -o output/Apophis_01/<name> -s lq
"""
import argparse
import csv
import ctypes
import dataclasses
import sys
from pathlib import Path
from time import perf_counter as time  # monotonic: the WSL wall clock can jump

import numpy as np
import yaml  # type: ignore[import-untyped]
from scipy.stats import shapiro  # type: ignore[import-untyped]
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    keplerian_to_cartesian_elementwise,
)
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import (
    environment,
    environment_setup,
    parameters_setup,
    propagation_setup,
)
from tudatpy.estimation import estimation_analysis, observable_models_setup
from tudatpy.estimation.observations import observations_processing
from tudatpy.interface import spice

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.case_summaries import (
    ZONAL,
    Summary,
    describe_body_scaling,
    formal_snr_per_degree,
    get_body_scaling,
)
from ASGARD.data_processing.data_handling import (
    HarmonicBlockIndices,
    OpticalObservationCollectionManager,
    ParameterIndices,
    get_arc_indices_from_parameter_set,
    get_conditioning_per_arc,
    get_data_per_harmonic_parameter_from_indices,
    get_formal_errors_per_arc,
    get_information_gain_ratio_per_degree_per_arc,
    get_pixel_residual_components_per_arc,
    get_pixel_residuals_per_arc,
    get_values_per_arc,
    load_all_spice_kernels,
    transfer_parameter_values,
    write_error_statistics_latex_table,
)
from ASGARD.data_processing.plotting import (
    plot_arc_orbit_data_historiogram,
    plot_arc_pixel_coordinates_with_gradient,
    plot_covariance_matrix,
    plot_information_gain_per_degree,
    plot_IOD_errors_per_arc_length,
    plot_kepler_deviation_per_arc,
    plot_pixel_coordinates,
    plot_pixel_coordinates_accepted_rejected_arcs,
    plot_pixel_coordinates_grouped_arcs,
    plot_pixels_residuals_history_per_arc,
    plot_pixels_residuals_per_arc,
    plot_spherical_harmonics_SNR,
    plot_spherical_harmonics_true_to_formal_error_ratio,
    plot_straight_line_deviation_per_arc,
    plot_zonal_coefficients_per_iteration,
    trajectory_3d,
    trajectory_3d_no_identification,
)
from ASGARD.estimation.estimation_input import (
    fit_kaula_rule,
    get_inverse_apriori_covariance_matrix,
    get_kaula_rule_coefficients,
    get_kaula_signal_values,
    set_arc_initial_states_to_IOD_values,
    set_gravitational_parameter_to_value,
    set_spherical_harmonic_coefficients_to_zero,
)
from ASGARD.estimation.estimation_processing import fit_arcs_to_field
from ASGARD.estimation.initial_orbit_determination import (
    IOD_N_Gooding,
    estimate_gravitational_parameter_and_observer_states,
)
from ASGARD.simulation.observation_simulators import SingleBodyCameraPixelsSimulator
from ASGARD.simulation.scenario_bodies import (
    DefaultScenarioBodies,
    add_scenario_body_settings,
)
from ASGARD.simulation.simulation_inputs import (
    create_optical_arcs_propagator,
    get_maximum_reachable_radius,
    get_rnd_surface_initial_states,
)

libc = ctypes.CDLL("libc.so.6")
libc.mallopt(-3, 512 * 1024 * 1024)   # M_MMAP_THRESHOLD
libc.mallopt(-1, 512 * 1024 * 1024)   # M_TRIM_THRESHOLD

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument("-n", "--n_observers", type=int, default=1)
arg_parser.add_argument("-t", "--n_targets", type=int, default=200)
arg_parser.add_argument("-r", "--arcs_to_remove")
arg_parser.add_argument("-s", "--secondary_camera", choices=["hq", "lq"], default="hq")
arg_parser.add_argument("--seed", type=int, default=44)
# Diagnostic: start phase II from the truth, "all" for every parameter or a distance in metres
# above which an arc's phase II start is replaced by its true state
arg_parser.add_argument("--phase_ii_truth_start")
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

start_time = time()

# %%
# Case study constants

# Small body properties
# Gravity field of the radar shape model (Brozovic et al., 2018), computed with Werner (1997)
# by Simulation Design/apophis_polyhedron_spherical_harmonics.py. Its reference radius is the
# enclosing (Brillouin) sphere R_B, outside of which the expansion converges: it replaces the
# volume-equivalent radius everywhere (launch sphere, shape, length and speed scaling to Bennu)
SPHERICAL_HARMONIC_FILE = DATA_DIR / "Apophis_SH_v233s7_deg20.txt"
FILE_GRAVITATIONAL_PARAMETER, BRILLOUIN_RADIUS = np.loadtxt(SPHERICAL_HARMONIC_FILE, max_rows=1)
SMALL_BODY = dataclasses.replace(
    DefaultScenarioBodies.APOPHIS.value, reference_radius=float(BRILLOUIN_RADIUS)
)
if FILE_GRAVITATIONAL_PARAMETER != SMALL_BODY.gravitational_parameter:
    raise ValueError(f"{SPHERICAL_HARMONIC_FILE.name} has another gravitational parameter.")
SMALL_BODY_NAME = SMALL_BODY.name
BENNU = DefaultScenarioBodies.BENNU.value
BENNU_OBSERVER_SEMI_MAJOR_AXIS = 4000 # m

# Camera properties - the first observer carries the primary camera, all others the secondary
PRIMARY_CAMERA = {
    "sensor_size": (2592, 2192), # px
    "pixel_size": 6.5e-3, # mm
    "focal_length": 85, # mm
    "optical_center": (1296.0, 1096.0), # px
    "noise_std": 0.1, # px
}
# Secondary camera (-s): hq gives ASTERIA secondaries, lq the DCAM3-like camera
if argument_dict["secondary_camera"] == "hq":
    SECONDARY_CAMERA = dict(PRIMARY_CAMERA) # all observers ASTERIA
else:
    SECONDARY_CAMERA = {
        "sensor_size": (1000, 1000), # px
        "pixel_size": 3.5e-3, # mm
        "focal_length": 5.76, # mm
        "optical_center": (500, 500), # px
        "noise_std": 1.0, # px
    }

# Optical target properties
SRP_COEFFICIENT = 1.2
SRP_REFERENCE_AREA = np.pi * 0.03**2 # m^2
TARGET_MASS = 0.2 # kg

# Case geometry
N_OBSERVERS = int(argument_dict["n_observers"])
N_TARGETS = int(argument_dict["n_targets"])
TIME_BETWEEN_TARGETS = 150.111111 # seconds
TARGET_LAUNCH_ALTITUDE = 5 # m
# Launch speed distribution as fractions of the escape velocity at the surface, the rounded
# fractions of Bennu's 0.1 +- 0.03 m/s (minimum 0.02 m/s) with its v_esc of 0.1994 m/s
TARGET_MEAN_LAUNCH_SPEED = 0.5
TARGET_STD_LAUNCH_SPEED = 0.15
TARGET_MINIMUM_LAUNCH_SPEED = 0.1
TARGET_MAXIMUM_LAUNCH_SPEED = 0.9
TIME_UNTIL_FIRST_TARGET_LAUNCH = 10.0 # seconds, due to interpolation errors
OBSERVER_ANGULAR_SEPARATION = 20.0 # degrees of true anomaly between consecutive observers
# Bennu's observer orbit with the semi-major axis scaled with the reference radius
OBSERVER_SEMI_MAJOR_AXIS = BENNU_OBSERVER_SEMI_MAJOR_AXIS * SMALL_BODY.length_scale # m
OBSERVER_ECCENTRICITY = 0.1
OBSERVER_INCLINATION = 62 # degrees
OBSERVER_ARGUMENT_OF_PERIAPSIS = 97.15 # degrees
OBSERVER_LONGITUDE_OF_ASCENDING_NODE = 164 # degrees
OBSERVER_FIRST_TRUE_ANOMALY = 111 # degrees

# Simulation settings
SEED = int(argument_dict["seed"])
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

# Estimator settings
SIMULATE_ESTIMATION = True
IOD_RUN = True
ESTIMATE_SRP = True

ECLIPSE_PERCENTAGE_THRESHOLD = 0.7
USE_TRUE_SRP_KNOWLEDGE = True

MAX_DEGREE_TO_ESTIMATE = 20
MAX_ORDER_TO_ESTIMATE = 20
SMALL_BODY_GRAVITY_FIELD = environment_setup.gravity_field.from_file_spherical_harmonic(
    str(SPHERICAL_HARMONIC_FILE), MAX_DEGREE, MAX_ORDER, SMALL_BODY_NAME
)
# A priori: Kaula's rule fitted to the shape-model coefficients at R_B, the knowledge of the field
# a mission would have from the radar shape before arrival
KAULA_RMS, KAULA_ALPHA_RMS, KAULA_ZONAL, KAULA_ALPHA_ZONAL = fit_kaula_rule(
    SMALL_BODY_GRAVITY_FIELD.normalized_cosine_coefficients,
    SMALL_BODY_GRAVITY_FIELD.normalized_sine_coefficients,
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
)
LIGHT_TIME_BUFFER = 1e-4 # seconds

# Arc removal - automatic, on the conditioning of the full covariance
CONDITIONING_THRESHOLD = 1e6

# Arc removal - range-basin scan at the end of the run, printed for the next run: arcs that are
# ambiguous, cannot be fitted, or need a radiation pressure coefficient outside this range
SCAN_SRP_COEFFICIENT_RANGE = (0.0, 3.0)

# Arc removal - manual, from a YAML file with the lists corr, iod_stab and high_res (-r), filled
# in between runs from the diagnostics below (arcs_to_remove_next_run.yaml of the previous run)
arcs_to_remove_file = {}
if "arcs_to_remove" in argument_dict:
    with open(argument_dict["arcs_to_remove"]) as removal_file:
        arcs_to_remove_file = yaml.safe_load(removal_file) or {}
ARCS_TO_REMOVE_CORR: list[str] = list(arcs_to_remove_file.get("corr") or [])
ARCS_TO_REMOVE_IOD_STAB: list[str] = list(arcs_to_remove_file.get("iod_stab") or [
    'Arc 63: (Probe-062 -> Observer-1 (Camera))',
])
ARCS_TO_REMOVE_HIGH_RES: list[str] = list(arcs_to_remove_file.get("high_res") or [
])
# IOD settings
IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER = 0.6 * SMALL_BODY.gravitational_parameter # m^3/s^2
IOD_ESTIMATE_SPHERICAL_HARMONICS = True
IOD_MAX_DEGREE_TO_ESTIMATE = 3
IOD_MAX_ORDER_TO_ESTIMATE = 3
IOD_MAXIMUM_GOODING_DURATION = 1e5 # seconds
IOD_OCCLUSION_PENALTY_WEIGHT = 1e2
IOD_OBSERVER_STATE_PERTURBATION = [5, 5, 5, 0.01, 0.01, 0.01] # m and m/s
IOD_RESIDUAL_LIMIT = 5
IOD_PATCHED_SEGMENT_LENGTH = 500.0 # seconds, None refines the two-range Gooding state only
IOD_INITIAL_REFINEMENT_WINDOW = 2000
IOD_PATCHED_SIGMA_DV = 1e-4 # m/s
IOD_SURFACE_RADIAL_SIGMA = 1.0 # m, radial hold when the refined start ends inside the body

# Phase - I
MAX_RESIDUAL_MAGNITUDE = 25.0 # px
# A single observer needs two sets of about 15 iterations in phase I and about 15 in phase II to
# converge (Bennu-01); two observers converge with one set of 5 and 10.
PHASE_I_TRIES = 3 if N_OBSERVERS == 1 else 1
PHASE_I_MAX_ITERATIONS = 15 if N_OBSERVERS == 1 else 5
PHASE_I_MAX_FAILS = 3
PHASE_I_FAIL_ITERATIONS = 4

# Phase - II
PHASE_II_MAX_ITERATIONS = 15 if N_OBSERVERS == 1 else 10

# Phase - III, re-admitting removed arcs from their final range-scan states
PHASE_III = True
PHASE_III_MAX_ITERATIONS = 15
PHASE_III_SKIP_SCAN_FLAGGED_ARCS = True # ambiguous or high chi-squared in the final range scan
PHASE_III_SKIP_ILL_CONDITIONED_ARCS = True

# Plotting and reporting
TRUE_TO_FORMAL_ERROR_RATIO_THRESHOLD = 10.0
RESIDUAL_STD_THRESHOLD = 0.2 # px
USE_KAULA_PRIORI_FOR_SNR = False
if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / f"{SMALL_BODY_NAME}_01" / (
        f"{SMALL_BODY_NAME}_01_{SEED}_{GRAVITY_FIELD_SEED}_{N_OBSERVERS}_obs_{N_TARGETS}_targets"
    )
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

if SIMULATE_ESTIMATION and not IOD_RUN:
    raise ValueError("Estimation simulation requires IOD to be run first.")

# %%
# Parameter set creation, identical for the covariance analyses and the estimation

def get_snr_signal_values(
    harmonic_block: HarmonicBlockIndices,
    truth_parameters: np.ndarray,
) -> np.ndarray:
    """Signal vector for an SNR plot: the true values, or this case study's Kaula a priori
    uncertainties in the harmonic-coefficient slots when USE_KAULA_PRIORI_FOR_SNR is set."""
    if not USE_KAULA_PRIORI_FOR_SNR:
        return truth_parameters
    return get_kaula_signal_values(
        harmonic_block,
        truth_parameters,
        K_rms=KAULA_RMS,
        alpha_rms=KAULA_ALPHA_RMS,
        K_zonal=KAULA_ZONAL,
        alpha_zonal=KAULA_ALPHA_ZONAL,
    )


def parameter_set_creator(
    propagator_settings_object: propagation_setup.propagator.PropagatorSettings,
    system_of_bodies: environment.SystemOfBodies,
    optical_observations_manager_object: OpticalObservationCollectionManager,
    *,
    bodies_to_estimate_srp: list[str]|None = None,
):
    parameter_settings = parameters_setup.initial_states(
        propagator_settings_object,
        system_of_bodies,
    )
    parameter_settings += [parameters_setup.gravitational_parameter(SMALL_BODY_NAME)]
    if MAX_DEGREE_TO_ESTIMATE >= 2 and MAX_ORDER_TO_ESTIMATE >= 0:
        parameter_settings += [parameters_setup.spherical_harmonics_c_coefficients(
            SMALL_BODY_NAME,
            minimum_degree=2,
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            minimum_order=0,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
        )]
    if MAX_DEGREE_TO_ESTIMATE >= 2 and MAX_ORDER_TO_ESTIMATE >= 1:
        parameter_settings += [parameters_setup.spherical_harmonics_s_coefficients(
            SMALL_BODY_NAME,
            minimum_degree=2,
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            minimum_order=1,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
        )]
    if ESTIMATE_SRP:
        for body in optical_observations_manager_object.all_observed_bodies:
            if bodies_to_estimate_srp is not None and body not in bodies_to_estimate_srp:
                continue
            parameter_settings += [parameters_setup.radiation_pressure_coefficient(body)]
    return parameters_setup.create_parameter_set(
        parameter_settings,
        system_of_bodies,
    )

# %%
# Kernels, body names and simulation window
load_all_spice_kernels()

target_list =[f"Probe-{i+1:0{len(str(N_TARGETS))}d}" for i in range(N_TARGETS)]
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

add_scenario_body_settings(
    body_settings,
    SMALL_BODY,
    SIM_START,
    MAX_DEGREE,
    MAX_ORDER,
    GRAVITY_FIELD_SEED,
    global_frame_orientation=global_frame_orientation,
)
body_settings.get(SMALL_BODY_NAME).gravity_field_settings = SMALL_BODY_GRAVITY_FIELD
small_body_radius = SMALL_BODY.reference_radius
gravitational_parameter = SMALL_BODY.gravitational_parameter

# %%
# Environment - observers
camera_per_observer = {
    observer: PRIMARY_CAMERA if i == 0 else SECONDARY_CAMERA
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
    speed_mean=TARGET_MEAN_LAUNCH_SPEED * escape_velocity, # m/s
    speed_std=TARGET_STD_LAUNCH_SPEED * escape_velocity, # m/s
    speed_min=TARGET_MINIMUM_LAUNCH_SPEED * escape_velocity, # m/s
    speed_max=TARGET_MAXIMUM_LAUNCH_SPEED * escape_velocity, # m/s
    flight_path_angle_range=(30, 90), # degrees
    seed=SEED+2,
    first_obs_visible=True,
    visible_to_first_observer_only=True,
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
# Acceleration settings - estimation model
observer_acceleration_settings_est = {
    SMALL_BODY_NAME: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
        )
    ]
}
optical_target_acceleration_settings_est = {
    SMALL_BODY_NAME: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
        )
    ],
    "Sun": [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure(),
    ]
}

for SS_body in solar_system_bodies:
    observer_acceleration_settings_est[SS_body] = [
        propagation_setup.acceleration.point_mass_gravity()
    ]
    if SS_body != "Sun":
        optical_target_acceleration_settings_est[SS_body] = [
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
weights_per_parser = {
    observations_processing.observation_parser(observer): camera["noise_std"] ** -2
    for observer, camera in camera_per_observer.items()
}
weights_per_parser[observations_processing.observation_parser(
    observable_models_setup.model_settings.position_observable_type
)] = CARTESIAN_NOISE_STD ** -2
for parser, weight in weights_per_parser.items():
    original_simulated_observations.set_constant_weight(weight, parser)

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
# True arc initial states, including the arcs removed further down
true_arc_initial_states = {}
for arc_id, arc in optical_observations_manager.full_arc_dict.items():
    true_arc_initial_states[arc_id] = bodies.get(arc.observed_body).ephemeris.cartesian_state(
        arc.arc_start_time
    )

percentage_of_arc_observed = {}
for arc_id, arc in optical_observations_manager.full_arc_dict.items():
    percentage_of_arc_observed[arc_id] = (
        (arc.arc_end_time - arc.arc_start_time) / (
            list(state_history_per_body[arc.observed_body].keys())[-1] -
            list(state_history_per_body[arc.observed_body].keys())[0]  # noqa: RUF015
        )
    )

# %%
# Initial Orbit Determination - gravitational parameter and observer states
if IOD_RUN:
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
truth_j2 = body_settings.get(SMALL_BODY_NAME).gravity_field_settings.normalized_cosine_coefficients[2, 0]
J2_GUESS = truth_j2 + RNG.normal(loc=0.0, scale=np.abs(truth_j2) * 1e-2, size=1)[0]
if IOD_RUN:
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
        initial_refinement_window=IOD_INITIAL_REFINEMENT_WINDOW,
        surface_radial_sigma=IOD_SURFACE_RADIAL_SIGMA,
    )

    IOD_errors_per_arc = {
        arc_id: state - true_arc_initial_states[arc_id]
        for arc_id, state in IOD_results.initial_states_per_arc.items()
    }
    IOD_errors_per_arc_mags = {
        arc_id: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
        for arc_id, error in IOD_errors_per_arc.items()
    }
    IOD_N_Gooding_errors_per_arc = {
        arc_id: state - true_arc_initial_states[arc_id]
        for arc_id, state in IOD_results.final_states_N_Good_per_arc.items()
    }
    IOD_N_Gooding_errors_per_arc_mags = {
        arc_id: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
        for arc_id, error in IOD_N_Gooding_errors_per_arc.items()
    }

# IOD errors per arc written to CSV (Claude, 2026-12-06)
if IOD_RUN:
    with open(CASE_STUDY_OUTPUT / "iod_errors_per_arc.csv", "w") as iod_file:
        iod_file.write("arc,iod_position_error,iod_velocity_error,iod_residual_std\n")
        for arc_id, (position_error, velocity_error) in IOD_errors_per_arc_mags.items():
            residual_std = IOD_results.residuals_std_per_arc.get(arc_id, float("nan"))
            iod_file.write(
                f'"{arc_id}",{position_error:.6g},{velocity_error:.6g},{residual_std:.6g}\n'
            )

# %%
# IOD errors orbit data
arcs_with_large_iod_error = []
arcs_with_medium_iod_error = []
arcs_with_low_iod_error =[]
for arc_id in optical_observations_manager.full_arc_dict:
    if IOD_errors_per_arc_mags[arc_id][0] > 0.25*small_body_radius or IOD_errors_per_arc_mags[arc_id][1] > 0.5*escape_velocity:
        arcs_with_large_iod_error.append(arc_id)
    elif IOD_errors_per_arc_mags[arc_id][0] > 0.1*small_body_radius or IOD_errors_per_arc_mags[arc_id][1] > 0.2*escape_velocity:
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
# Plot iod error coefficient. Position is scaled by half the body radius: an error of R/2 is about
# as damaging as one of the escape velocity
iod_error_coefficient = {
    arc_id: np.log(pos_err/(0.5*small_body_radius) + vel_err/escape_velocity)
    for arc_id, (pos_err, vel_err) in  IOD_errors_per_arc_mags.items()
}
fig, axes = plot_arc_pixel_coordinates_with_gradient(
    optical_observations_manager,
    iod_error_coefficient,
    "IOD error coefficient"
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "arc_orbit_data_iod_error_gradient.svg", dpi=300)

# %%
# IOD errors against the arc length
if IOD_RUN:
    fig, ax = plot_IOD_errors_per_arc_length(
        IOD_results,
        optical_observations_manager,
        bodies,
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "IOD_errors_per_arc_length.svg", dpi=300)

# %%
# Full covariance analysis, on every arc, used to decide which arcs to drop
full_covariance_propagator_settings = create_optical_arcs_propagator(
    optical_observations_manager=optical_observations_manager,
    bodies=bodies,
    central_body=SMALL_BODY_NAME,
    acceleration_settings=observer_acceleration_settings_est,
    acceleration_settings_targets=optical_target_acceleration_settings_est,
    integrator_settings_multi_arcs=integrator_settings_multi_arcs,
    integrator_settings_single_arc=integrator_settings_single_arc,
    targets_initial_states=true_arc_initial_states,
    observers_initial_states=observer_initial_states,
    light_time_buffer=LIGHT_TIME_BUFFER
)

parameters_to_estimate_full_covariance = parameter_set_creator(
    full_covariance_propagator_settings,
    bodies,
    optical_observations_manager,
)
# taken before the arc removal below, which reshuffles the arc indices
full_covariance_indices = ParameterIndices.from_parameter_set(
    parameters_to_estimate_full_covariance,
    optical_observations_manager,
    harmonic_limits={SMALL_BODY_NAME: (MAX_DEGREE_TO_ESTIMATE, MAX_ORDER_TO_ESTIMATE)},
    reference_radii={SMALL_BODY_NAME: small_body_radius},
)

cov_inverse_apriori_covariance_per_type = {
    parameters_setup.EstimatableParameterTypes.radiation_pressure_coefficient_type:
        lambda: [0.2**-2],
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type:
        lambda: (1e0*get_kaula_rule_coefficients(
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
            K_rms=KAULA_RMS,
            alpha_rms=KAULA_ALPHA_RMS,
            K_zonal=KAULA_ZONAL,
            alpha_zonal=KAULA_ALPHA_ZONAL,
            minimum_degree=2,
            minimum_order=0,
        ))**-2,
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type:
        lambda: (1e0*get_kaula_rule_coefficients(
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
            K_rms=KAULA_RMS,
            alpha_rms=KAULA_ALPHA_RMS,
            K_zonal=KAULA_ZONAL,
            alpha_zonal=KAULA_ALPHA_ZONAL,
            minimum_degree=2,
            minimum_order=1,
        ))**-2,
}

# Eclipse percentage is not precise enough
full_cov_inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
    parameters_to_estimate_full_covariance,
    cov_inverse_apriori_covariance_per_type,
)

covariance_estimator = estimation_analysis.Estimator(
    bodies,
    estimated_parameters=parameters_to_estimate_full_covariance,
    observation_settings=camera_pixels_simulator.observation_settings,
    propagator_settings=full_covariance_propagator_settings,
)

covariance_input = estimation_analysis.CovarianceAnalysisInput(
    optical_observations_manager.observation_collection,
    inverse_apriori_covariance=full_cov_inverse_apriori_covariance
)
covariance_input.define_covariance_settings(
    reintegrate_variational_equations=False,
    save_design_matrix=True,
)

print("Running full covariance analysis")
full_covariance_output = covariance_estimator.compute_covariance(covariance_input)

# %%
# Per-arc conditioning and information gain from the full covariance
conditioning_per_arc = get_conditioning_per_arc(
    covariance_output = full_covariance_output,
    parameters_to_estimate = parameters_to_estimate_full_covariance,
    observation_manager = optical_observations_manager,
    arc_initial_states = true_arc_initial_states
)

information_gain_per_arc = get_information_gain_ratio_per_degree_per_arc(
    covariance_output = full_covariance_output,
    parameters_to_estimate = parameters_to_estimate_full_covariance,
    observation_manager = optical_observations_manager,
    body_name = SMALL_BODY_NAME,
    maximum_degree = MAX_DEGREE_TO_ESTIMATE,
    maximum_order = MAX_ORDER_TO_ESTIMATE,
)

correlation_per_arc = {
    arc_id: (
        conditioning_data.position_correlation_avg,
        conditioning_data.velocity_correlation_avg,
        conditioning_data.position_velocity_correlation_avg,
    )
    for arc_id, conditioning_data in conditioning_per_arc.items()
}

# %%
# Correlation matrix before arc removal
fig, ax = plot_covariance_matrix(full_covariance_output)
fig.suptitle("Correlations before arc removal")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "full_covariance_matrix.svg", dpi=300)

# %%
# Tag arcs for removal - high condition number, then the manual per-reason lists
arcs_to_remove = (
    ARCS_TO_REMOVE_CORR + ARCS_TO_REMOVE_IOD_STAB + ARCS_TO_REMOVE_HIGH_RES
)
arcs_removed_by_conditioning = []
arcs_removed_by_iod_stability = []

for arc_id, conditioning_data in conditioning_per_arc.items():
    if (
        conditioning_data.position_condition_number > CONDITIONING_THRESHOLD or
        conditioning_data.velocity_condition_number > CONDITIONING_THRESHOLD
    ):
        print(f"{arc_id} has a high condition number. Marking for removal.")
        arcs_to_remove.append(arc_id)
        arcs_removed_by_conditioning.append(arc_id)

for arc_id, res in IOD_results.residuals_std_per_arc.items():
    if np.isnan(res):
        print(f"{arc_id} has NaN residuals. Marking for removal.")
        arcs_to_remove.append(arc_id)
        arcs_removed_by_iod_stability.append(arc_id)
    if res > IOD_RESIDUAL_LIMIT and N_OBSERVERS == 1:
        print(f"{arc_id} has extremelly excessive residuals. Marking for removal.")
        arcs_to_remove.append(arc_id)
        arcs_removed_by_iod_stability.append(arc_id)

arcs_not_found = list(arcs_to_remove)

for arc_id, arc in optical_observations_manager.arc_dict.items():
    if arc_id in arcs_to_remove:
        arc.to_remove = True
        arcs_not_found.remove(arc_id)

if arcs_not_found:
    print(f"Warning: some arcs to remove were not found: {arcs_not_found}")

# %%
# Drop the tagged arcs
optical_observations_manager.remove_tagged_arcs()

# %%
# Information gain per degree, kept arcs against the ones tagged for removal
fig, ax = plot_information_gain_per_degree(
    optical_observations_manager,
    information_gain_per_arc,
    log_scale=True
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "information_gain_per_degree.svg", dpi=300)

# %%
# Removed arcs by reason, over the full arc list
all_arcs = optical_observations_manager.full_arc_dict
arcs_removed_by_conditioning_set = set(arcs_removed_by_conditioning)
arcs_removed_by_iod_stability_set = set(arcs_removed_by_iod_stability)
arcs_to_remove_corr_set = set(ARCS_TO_REMOVE_CORR)
arcs_to_remove_iod_stab_set = set(ARCS_TO_REMOVE_IOD_STAB)
arcs_to_remove_high_res_set = set(ARCS_TO_REMOVE_HIGH_RES)
arcs_removed_any_reason_set = (
    arcs_removed_by_conditioning_set
    | arcs_removed_by_iod_stability_set
    | arcs_to_remove_corr_set
    | arcs_to_remove_iod_stab_set
    | arcs_to_remove_high_res_set
)

removed_due_to_conditioning = []
removed_due_to_high_corr = []
removed_due_to_iod_stability = []
removed_due_to_high_residuals = []
not_removed = []

for arc_id, arc in all_arcs.items():
    if arc_id in arcs_removed_by_conditioning_set:
        removed_due_to_conditioning.append(arc)
    if arc_id in arcs_to_remove_corr_set:
        removed_due_to_high_corr.append(arc)
    if arc_id in arcs_to_remove_iod_stab_set:
        removed_due_to_iod_stability.append(arc)
    if arc_id in arcs_to_remove_high_res_set:
        removed_due_to_high_residuals.append(arc)
    if arc_id not in arcs_removed_any_reason_set:
        not_removed.append(arc)

fig, ax = plot_pixel_coordinates_grouped_arcs(
    {
        "Not removed": (not_removed, "tab:green"),
        "Removed - Ill conditioned": (removed_due_to_conditioning, "tab:blue"),
        "Removed - High correlations": (removed_due_to_high_corr, "tab:red"),
        "Removed - IOD stability": (removed_due_to_iod_stability, "tab:orange"),
        "Removed - High residuals": (removed_due_to_high_residuals, "tab:purple"),
    },
    sup_title="Removed arcs by reason",
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "removed_arcs_by_reason.svg", dpi=300)

# %%
# Used arcs against removed arcs
fig, ax = plot_pixel_coordinates_accepted_rejected_arcs(
    optical_observations_manager.arcs_info,
    optical_observations_manager.removed_arcs_info,
    sup_title = "Used arcs vs removed arcs"
)
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "used_vs_removed_arcs.svg", dpi=300)

# %%
# Covariance analysis after arc removal
covariance_propagator_settings = create_optical_arcs_propagator(
    optical_observations_manager=optical_observations_manager,
    bodies=bodies,
    central_body=SMALL_BODY_NAME,
    acceleration_settings=observer_acceleration_settings_est,
    acceleration_settings_targets=optical_target_acceleration_settings_est,
    integrator_settings_multi_arcs=integrator_settings_multi_arcs,
    integrator_settings_single_arc=integrator_settings_single_arc,
    targets_initial_states=true_arc_initial_states,
    observers_initial_states=observer_initial_states,
    light_time_buffer=LIGHT_TIME_BUFFER
)

if ESTIMATE_SRP and IOD_RUN:
    bodies_to_estimate_SRP = []
    for arc, percentage in IOD_results.percentage_of_eclipse_per_arc.items():
        body = optical_observations_manager.full_arc_dict[arc].observed_body
        if percentage < ECLIPSE_PERCENTAGE_THRESHOLD:
            bodies_to_estimate_SRP.append(body)
    if USE_TRUE_SRP_KNOWLEDGE:
        full_design_matrix = full_covariance_output.design_matrix
        bodies_to_estimate_SRP = [
            body
            for body, j in full_covariance_indices.radiation_pressure_indices.items()
            if abs(full_covariance_output.normalization_terms[j]) > 1e-3
            and np.linalg.norm(full_design_matrix[:, j]) > 0.0
        ]
else:
    bodies_to_estimate_SRP = None


parameters_to_estimate_covariance = parameter_set_creator(
    covariance_propagator_settings,
    bodies,
    optical_observations_manager,
    bodies_to_estimate_srp=bodies_to_estimate_SRP
)
covariance_indices = ParameterIndices.from_parameter_set(
    parameters_to_estimate_covariance,
    optical_observations_manager,
    harmonic_limits={SMALL_BODY_NAME: (MAX_DEGREE_TO_ESTIMATE, MAX_ORDER_TO_ESTIMATE)},
    reference_radii={SMALL_BODY_NAME: small_body_radius},
)
truth_parameters = parameters_to_estimate_covariance.parameter_vector.copy()

# Eclipse percentage is not precise enough
cov_inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
    parameters_to_estimate_covariance,
    cov_inverse_apriori_covariance_per_type,
)

covariance_estimator = estimation_analysis.Estimator(
    bodies,
    estimated_parameters=parameters_to_estimate_covariance,
    observation_settings=camera_pixels_simulator.observation_settings,
    propagator_settings=covariance_propagator_settings,
)

covariance_input = estimation_analysis.CovarianceAnalysisInput(
    optical_observations_manager.observation_collection,
    inverse_apriori_covariance=cov_inverse_apriori_covariance
)
covariance_input.define_covariance_settings(
    reintegrate_variational_equations=False,
    save_design_matrix=True,
)

print("Running covariance analysis after arc removal")
covariance_output = covariance_estimator.compute_covariance(covariance_input)

formal_errors_covariance_analysis = covariance_output.formal_errors
print(f'Formal Errors:\n{formal_errors_covariance_analysis}\n')

cov_formal_errors_per_arc = get_formal_errors_per_arc(
    covariance_output,
    parameters_to_estimate_covariance,
    optical_observations_manager,
)
cov_formal_errors_per_arc_mags = {
    arc_id: (np.linalg.norm(formal_error[:3]), np.linalg.norm(formal_error[3:]))
    for arc_id, formal_error in cov_formal_errors_per_arc.items()
}

# %%
# Correlation matrix after arc removal
fig, ax = plot_covariance_matrix(covariance_output)
fig.suptitle("Correlations after arc removal")
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "covariance_matrix_after_arc_removal.svg", dpi=300)

# %%
# Formal SNR of the harmonic coefficients, before against after the arc removal
fig, _ = plot_spherical_harmonics_SNR(
    {
        "Before arc removal": full_covariance_indices,
        "After arc removal": covariance_indices,
    },
    {
        "Before arc removal": full_covariance_output.formal_errors,
        "After arc removal": covariance_output.formal_errors,
    },
    {
        "Before arc removal": get_snr_signal_values(
            full_covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            parameters_to_estimate_full_covariance.parameter_vector,
        ),
        "After arc removal": get_snr_signal_values(
            covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            truth_parameters,
        ),
    },
    central_body_name=SMALL_BODY_NAME,
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE
)
fig.suptitle("Formal SNR of spherical harmonics coefficients")
fig.show()
fig.savefig(
    CASE_STUDY_OUTPUT / "formal_SNR_spherical_harmonics_before_after_arc_removal.svg", dpi=300
)

# %%
# Estimation - propagator and parameters, set to their pre-estimation values
if SIMULATE_ESTIMATION:
    estimation_propagator_settings = create_optical_arcs_propagator(
        optical_observations_manager=optical_observations_manager,
        bodies=bodies,
        central_body=SMALL_BODY_NAME,
        acceleration_settings=observer_acceleration_settings_est,
        acceleration_settings_targets=optical_target_acceleration_settings_est,
        integrator_settings_multi_arcs=integrator_settings_multi_arcs,
        integrator_settings_single_arc=integrator_settings_single_arc,
        targets_initial_states=true_arc_initial_states,
        observers_initial_states=observer_initial_states,
        light_time_buffer=LIGHT_TIME_BUFFER
    )

    parameters_to_estimate = parameter_set_creator(
        estimation_propagator_settings,
        bodies,
        optical_observations_manager,
        bodies_to_estimate_srp=bodies_to_estimate_SRP
    )

    set_spherical_harmonic_coefficients_to_zero(
        parameters_to_estimate,
        SMALL_BODY_NAME
    )
    set_arc_initial_states_to_IOD_values(
        parameters_to_estimate,
        optical_observations_manager,
        IOD_results.initial_states_per_arc
    )
    set_gravitational_parameter_to_value(
        parameters_to_estimate,
        SMALL_BODY_NAME,
        gravitational_parameter_IOD.estimated_gravitational_parameter
    )

    # The a priori sigma below is the IOD formal error, so the observers have to start at the
    # IOD estimate for the two to describe the same thing.
    parameter_vector = parameters_to_estimate.parameter_vector
    for i, observer in enumerate(observer_initial_states):
        observer_indices = parameters_to_estimate.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.initial_body_state_type, (observer, "")
        ))[0]
        parameter_vector[observer_indices[0]: observer_indices[0] + 6] = (
            gravitational_parameter_IOD.initial_state_estimate[i*6: (i+1)*6]
        )
    parameters_to_estimate.parameter_vector = parameter_vector

    estimation_indices = ParameterIndices.from_parameter_set(
        parameters_to_estimate,
        optical_observations_manager,
        harmonic_limits={SMALL_BODY_NAME: (MAX_DEGREE_TO_ESTIMATE, MAX_ORDER_TO_ESTIMATE)},
        reference_radii={SMALL_BODY_NAME: small_body_radius},
    )

    pre_estimation_true_errors = parameters_to_estimate.parameter_vector - truth_parameters
    print(f'Pre-estimation True Errors:\n\n{pre_estimation_true_errors}\n')

# %%
# Phase I - a priori covariance
if SIMULATE_ESTIMATION:
    inverse_apriori_covariance_per_type = {
        parameters_setup.EstimatableParameterTypes.gravitational_parameter_type:
            lambda: [(
                gravitational_parameter_IOD.formal_error_gravitational_parameter*1e0
            )**-2],
        parameters_setup.EstimatableParameterTypes.initial_body_state_type:
            lambda: (gravitational_parameter_IOD.initial_state_formal_errors[:6]*1e0)**-2,
        parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type:
            lambda: [200**-2]*3 + [(0.5*escape_velocity)**-2]*3,
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type:
            lambda: (1e0*get_kaula_rule_coefficients(
                maximum_degree=MAX_DEGREE_TO_ESTIMATE,
                maximum_order=MAX_ORDER_TO_ESTIMATE,
                K_rms=KAULA_RMS,
                alpha_rms=KAULA_ALPHA_RMS,
                K_zonal=KAULA_ZONAL,
                alpha_zonal=KAULA_ALPHA_ZONAL,
                minimum_degree=2,
                minimum_order=0,
            ))**-2,
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type:
            lambda: (1e0*get_kaula_rule_coefficients(
                maximum_degree=MAX_DEGREE_TO_ESTIMATE,
                maximum_order=MAX_ORDER_TO_ESTIMATE,
                K_rms=KAULA_RMS,
                alpha_rms=KAULA_ALPHA_RMS,
                K_zonal=KAULA_ZONAL,
                alpha_zonal=KAULA_ALPHA_ZONAL,
                minimum_degree=2,
                minimum_order=1,
            ))**-2,
        parameters_setup.EstimatableParameterTypes.radiation_pressure_coefficient_type:
            lambda: [0.2**-2],
    }
    inverse_apriori_covariance = 1e5*get_inverse_apriori_covariance_matrix(
        parameters_to_estimate,
        inverse_apriori_covariance_per_type
    )

# %%
# Phase I - estimation on the residual-reduced observations
if SIMULATE_ESTIMATION:
    residual_reduced_observations = None
    for i in range(PHASE_I_TRIES):
        for j in range(PHASE_I_MAX_FAILS + 1):
            estimator = estimation_analysis.Estimator(
                bodies,
                estimated_parameters=parameters_to_estimate,
                observation_settings=camera_pixels_simulator.observation_settings,
                propagator_settings=estimation_propagator_settings,
            )
            try:
                residual_reduced_observations = (
                    optical_observations_manager.get_residual_reduced_observation_collection(
                        max_residual = MAX_RESIDUAL_MAGNITUDE,
                        min_number_of_observations = MIN_NUMBER_OF_OBSERVATIONS,
                        observations_simulators = estimator.observation_simulators,
                        bodies = bodies,
                    )
                )
                break
            except RuntimeError as e:
                print(f"Residual reduction failed on try {j+1} of {PHASE_I_MAX_FAILS}. Error: {e}")
                if j == PHASE_I_MAX_FAILS or i == 0:
                    raise
                convergence_checker = estimation_analysis.estimation_convergence_checker(
                    maximum_iterations=PHASE_I_FAIL_ITERATIONS,
                )
                estimation_input = estimation_analysis.EstimationInput(
                    residual_reduced_observations,
                    convergence_checker=convergence_checker,
                    inverse_apriori_covariance=inverse_apriori_covariance,
                )
                estimation_input.define_estimation_settings(
                    reintegrate_variational_equations=True,
                    save_design_matrix=False,
                )
        
                phase_i_output = estimator.perform_estimation(estimation_input)
        
                parameters_to_estimate.parameter_vector = phase_i_output.final_parameters

        convergence_checker = estimation_analysis.estimation_convergence_checker(
            maximum_iterations=PHASE_I_MAX_ITERATIONS,
        )
        estimation_input = estimation_analysis.EstimationInput(
            residual_reduced_observations,
            convergence_checker=convergence_checker,
            inverse_apriori_covariance=inverse_apriori_covariance,
        )
        estimation_input.define_estimation_settings(
            reintegrate_variational_equations=True,
            save_design_matrix=False,
        )

        phase_i_output = estimator.perform_estimation(estimation_input)

        parameters_to_estimate.parameter_vector = phase_i_output.final_parameters

        phase_i_true_errors = parameters_to_estimate.parameter_vector - truth_parameters
        phase_i_states_per_arc = get_values_per_arc(
            parameters_to_estimate.parameter_vector,
            estimation_indices.arc_initial_state_indices,
        )
        phase_i_errors_per_arc = {
            arc_id: state - true_arc_initial_states[arc_id]
            for arc_id, state in phase_i_states_per_arc.items()
        }
        phase_i_errors_per_arc_mags = {
            arc_id: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
            for arc_id, error in phase_i_errors_per_arc.items()
        }
        phase_i_gravitational_parameter_error = (
            parameters_to_estimate.parameter_vector[
                estimation_indices.gravitational_parameter_indices[SMALL_BODY_NAME]
            ] - gravitational_parameter_IOD.estimated_gravitational_parameter
        )
        phase_i_cossine_harmonics_errors = phase_i_output.final_parameters[
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME].cosine_start:
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME].cosine_start +
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME].cosine_size
        ] - parameters_to_estimate.parameter_vector[
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME].cosine_start:
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME].cosine_start +
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME].cosine_size
        ]
        phase_i_res_per_arc = res_per_arc = get_pixel_residuals_per_arc(
            phase_i_output,
            optical_observations_manager,
            use_residual_reduced_observations=True
        )
        phase_i_res_per_arc_avg = {
            arc_id: (np.average(res_per_it**2, axis=0))**0.5
            for arc_id, res_per_it in phase_i_res_per_arc.items()
        }

        fig, ax = plot_zonal_coefficients_per_iteration(
            phase_i_output,
            parameters_to_estimate,
            truth_parameters,
            SMALL_BODY_NAME,
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
            symlog=True,
            formal_errors=covariance_output.formal_errors
        )
        fig.show()
        fig.savefig(
            CASE_STUDY_OUTPUT / ("zonal_coefficients_per_iteration_phase_i_" + f"{i}_" + ".svg"),
            dpi=300,
        )

# %%
# Phase II - Fit arc states to the field from phase I
if SIMULATE_ESTIMATION:
    estimator = estimation_analysis.Estimator(
        bodies,
        estimated_parameters=parameters_to_estimate,
        observation_settings=camera_pixels_simulator.observation_settings,
        propagator_settings=estimation_propagator_settings,
    )
    if PHASE_I_TRIES > 0:
        small_body_gravity_field = bodies.get(SMALL_BODY_NAME).gravity_field_model
        range_scan = fit_arcs_to_field(
            bodies,
            SMALL_BODY_NAME,
            {SMALL_BODY_NAME: (
                small_body_gravity_field.cosine_coefficients,
                small_body_gravity_field.sine_coefficients,
            )},
            get_values_per_arc(
                phase_i_output.final_parameters,
                estimation_indices.arc_initial_state_indices,
            ),
            optical_observations_manager,
            optical_target_acceleration_settings_est,
            integrator_settings_multi_arcs,
            bodies_to_estimate_srp=bodies_to_estimate_SRP or (),
            srp_coefficient_guess=SRP_COEFFICIENT,
            light_time_buffer=LIGHT_TIME_BUFFER,
        )

        post_fit_errors = {
            arc: range_scan.fitted_states[arc] - true_arc_initial_states[arc]
            for arc in range_scan.fitted_states
        }

        parameters_to_estimate.parameter_vector = phase_i_output.final_parameters
        set_arc_initial_states_to_IOD_values(
            parameters_to_estimate,
            optical_observations_manager,
            range_scan.fitted_states
        )
# %%
# Phase II - optional start from the truth (diagnostic): tells a wrong minimum, which the truth
# start avoids with a lower chi-squared, apart from a model error, which pulls it away again
if SIMULATE_ESTIMATION and "phase_ii_truth_start" in argument_dict:
    parameter_vector = parameters_to_estimate.parameter_vector
    if argument_dict["phase_ii_truth_start"] == "all":
        parameter_vector = truth_parameters.copy()
        print("Phase II starts every parameter at its true value")
    else:
        truth_start_distance = float(argument_dict["phase_ii_truth_start"])
        for arc_id, index in estimation_indices.arc_initial_state_indices.items():
            start_error = np.linalg.norm(
                parameter_vector[index: index + 3] - true_arc_initial_states[arc_id][:3]
            )
            if start_error > truth_start_distance:
                print(f"Phase II starts {arc_id} at its true state ({start_error:.1f} m off)")
                parameter_vector[index: index + 6] = true_arc_initial_states[arc_id]
    parameters_to_estimate.parameter_vector = parameter_vector

# %%
# Phase II - a priori covariance, loosened on the states and the gravitational parameter
if SIMULATE_ESTIMATION:
    inverse_apriori_covariance_per_type[
        parameters_setup.EstimatableParameterTypes.initial_body_state_type
    ] = lambda: (gravitational_parameter_IOD.initial_state_formal_errors[:6]*1e3)**-2
    inverse_apriori_covariance_per_type[
        parameters_setup.EstimatableParameterTypes.gravitational_parameter_type
    ] = lambda: [((gravitational_parameter_IOD.formal_error_gravitational_parameter*1e3)**-2)]
    inverse_apriori_covariance_per_type[
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
    ] = lambda: (1e0*get_kaula_rule_coefficients(
                maximum_degree=MAX_DEGREE_TO_ESTIMATE,
                maximum_order=MAX_ORDER_TO_ESTIMATE,
                K_rms=KAULA_RMS,
                alpha_rms=KAULA_ALPHA_RMS,
                K_zonal=KAULA_ZONAL,
                alpha_zonal=KAULA_ALPHA_ZONAL,
                minimum_degree=2,
                minimum_order=0,
    ))**-2
    inverse_apriori_covariance_per_type[
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
    ] = lambda: (1e0*get_kaula_rule_coefficients(
                maximum_degree=MAX_DEGREE_TO_ESTIMATE,
                maximum_order=MAX_ORDER_TO_ESTIMATE,
                K_rms=KAULA_RMS,
                alpha_rms=KAULA_ALPHA_RMS,
                K_zonal=KAULA_ZONAL,
                alpha_zonal=KAULA_ALPHA_ZONAL,
                minimum_degree=2,
                minimum_order=1,
    ))**-2

    inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
        parameters_to_estimate,
        inverse_apriori_covariance_per_type
    )

# %%
# Phase II - final estimation on the full observation set
if SIMULATE_ESTIMATION:
    convergence_checker = estimation_analysis.estimation_convergence_checker(
        maximum_iterations=PHASE_II_MAX_ITERATIONS,
    )
    estimation_input = estimation_analysis.EstimationInput(
        optical_observations_manager.observation_collection,
        convergence_checker=convergence_checker,
        inverse_apriori_covariance=inverse_apriori_covariance,
        apply_final_parameter_correction=False,
    )
    estimation_input.define_estimation_settings(
        reintegrate_variational_equations=True,
        save_design_matrix=False,
    )

    phase_ii_output = estimator.perform_estimation(estimation_input)
    parameters_to_estimate.parameter_vector = phase_ii_output.final_parameters

# %%
# Residual magnitudes per arc at the best iteration
if SIMULATE_ESTIMATION:
    res_per_arc = get_pixel_residuals_per_arc(
        phase_ii_output,
        optical_observations_manager,
    )

    # The magnitudes are Rayleigh distributed with std sigma*sqrt((4 - pi)/2); invert it to recover
    # the std of the two (assumed equal) normal components.
    RAYLEIGH_STD_OVER_SIGMA = np.sqrt((4.0 - np.pi) / 2.0)
    res_per_arc_avg = {}
    res_per_arc_std = {}
    res_per_arc_scalar = {}
    max_res_per_arc_per_iter = {}
    for arc_id, res in res_per_arc.items():
        res_per_arc_avg[arc_id] = np.mean(res, axis=0)[phase_ii_output.best_iteration]
        res_per_arc_std[arc_id] = np.std(res, axis=0)[phase_ii_output.best_iteration]
        res_per_arc_scalar[arc_id] = res_per_arc_std[arc_id] / RAYLEIGH_STD_OVER_SIGMA
        max_res_per_arc_per_iter[arc_id] = np.max(res, axis=0)

# %%
# Are the residuals normally distributed? One Shapiro-Wilk p-value per observed arc.
# A small p-value means the residuals of that arc are not drawn from a normal distribution,
# which is what an unmodelled systematic looks like.
if SIMULATE_ESTIMATION:
    residual_components_per_arc = get_pixel_residual_components_per_arc(
        phase_ii_output,
        optical_observations_manager,
    )

    best_iteration = phase_ii_output.best_iteration
    residual_normality_p_value_per_arc = {}
    for arc_id, (
        horizontal_residuals_per_iteration,
        vertical_residuals_per_iteration,
        observation_times,
    ) in residual_components_per_arc.items():
        residual_normality_p_value_per_arc[arc_id] = min(
            shapiro(horizontal_residuals_per_iteration[:, best_iteration]).pvalue,
            shapiro(vertical_residuals_per_iteration[:, best_iteration]).pvalue,
        )

# %%
# Are the residuals independent? Lag-one autocorrelation, as a z-score, per observed arc.
# For white noise the lag-one autocorrelation is distributed as N(0, 1/sqrt(n)), so scaling
# by sqrt(n) gives a z-score directly. A large value means each residual predicts the next,
# which is what a slow unmodelled drift through the arc looks like.
if SIMULATE_ESTIMATION:
    residual_serial_correlation_z_score_per_arc = {}
    for arc_id, (
        horizontal_residuals_per_iteration,
        vertical_residuals_per_iteration,
        observation_times,
    ) in residual_components_per_arc.items():
        residual_serial_correlation_z_score_per_arc[arc_id] = max(
            np.corrcoef(residuals[:-1], residuals[1:])[0, 1] * np.sqrt(residuals.size)
            for residuals in (
                horizontal_residuals_per_iteration[:, best_iteration],
                vertical_residuals_per_iteration[:, best_iteration],
            )
        )

# %%
# Estimation errors, per arc
if SIMULATE_ESTIMATION:
    parameter_vector = phase_ii_output.final_parameters
    formal_errors = phase_ii_output.formal_errors
    print(f'Formal Errors:\n\n{formal_errors}\n')
    true_errors = parameter_vector - truth_parameters
    print(f'True Errors:\n\n{true_errors}\n')

    estimated_states_per_arc = get_values_per_arc(
        parameter_vector, estimation_indices.arc_initial_state_indices
    )
    true_errors_per_arc = {
        arc_id: state - true_arc_initial_states[arc_id]
        for arc_id, state in estimated_states_per_arc.items()
    }
    true_errors_per_arc_mags = {
        arc_id: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
        for arc_id, error in true_errors_per_arc.items()
    }
    true_to_formal_error_ratio_per_arc = {
        arc_id: (
            np.linalg.norm(error[:3] / cov_formal_errors_per_arc[arc_id][:3]),
            np.linalg.norm(error[3:] / cov_formal_errors_per_arc[arc_id][3:]),
        )
        for arc_id, error in true_errors_per_arc.items()
    }

    true_to_formal_ratio = true_errors/formal_errors
    print(f'True-To-Formal-Error Ratio:\n\n{true_to_formal_ratio}\n')

# %%
# Arc errors against the formal covariance (after arc removal), written to arc_error_diagnostics.txt.
# Mahalanobis distance sqrt(e^T P^-1 e) of the 6-D state error: chi with 6 degrees of freedom,
# median 2.2 and 99th percentile 4.1 when the error is consistent with the covariance.
if SIMULATE_ESTIMATION:
    covariance_matrix = np.asarray(covariance_output.covariance)
    cov_arc_indices = get_arc_indices_from_parameter_set(
        parameters_to_estimate_covariance, optical_observations_manager
    )
    diagnostic_lines = [
        "arc | |dr| m | |dr|/R | Mahalanobis 6-D | pos sigmas (principal) m | error per principal "
        "axis / sigma | angle weakest axis to LOS deg | LOS error m | |dr| off LOS m | scan chi2/res"
    ]
    for arc_id, error in sorted(
        true_errors_per_arc.items(), key=lambda item: -np.linalg.norm(item[1][:3])
    ):
        index = cov_arc_indices[arc_id]
        state_covariance = covariance_matrix[index:index + 6, index:index + 6]
        mahalanobis = np.sqrt(error @ np.linalg.solve(state_covariance, error))
        eigenvalues, eigenvectors = np.linalg.eigh(state_covariance[:3, :3])
        principal_sigmas = np.sqrt(eigenvalues)
        error_per_axis = (eigenvectors.T @ error[:3]) / principal_sigmas
        arc = optical_observations_manager.full_arc_dict[arc_id]
        arc_epoch = arc.arc_start_time - LIGHT_TIME_BUFFER
        observer_position = np.asarray(
            bodies.get(arc.observer_list[0][0]).state_in_base_frame_from_ephemeris(arc_epoch)
        )[:3]
        line_of_sight = true_arc_initial_states[arc_id][:3] - observer_position
        line_of_sight /= np.linalg.norm(line_of_sight)
        weakest_angle = np.degrees(np.arccos(abs(eigenvectors[:, -1] @ line_of_sight)))
        los_error = error[:3] @ line_of_sight
        off_los_error = np.linalg.norm(error[:3] - los_error * line_of_sight)
        scan_chi = range_scan.chi_squared_per_residual.get(arc_id, np.nan) if PHASE_I_TRIES > 0 else np.nan
        diagnostic_lines.append(
            f"{arc_id} | {np.linalg.norm(error[:3]):.1f} | {np.linalg.norm(error[:3]) / small_body_radius:.3f} | "
            f"{mahalanobis:.2f} | {'/'.join(f'{s:.1f}' for s in principal_sigmas)} | "
            f"{'/'.join(f'{e:.2f}' for e in error_per_axis)} | {weakest_angle:.1f} | {los_error:.1f} | "
            f"{off_los_error:.1f} | {scan_chi:.3f}"
        )
    # Per-component true-to-formal ratios of all arc states, the same statistics as for the
    # harmonic coefficients in summary.txt
    for label, components in (("position", slice(0, 3)), ("velocity", slice(3, 6))):
        ratios = np.abs(np.concatenate([
            error[components] / cov_formal_errors_per_arc[arc_id][components]
            for arc_id, error in true_errors_per_arc.items()
        ]))
        diagnostic_lines.append(
            f"Arc {label} true-to-formal per component: median {np.median(ratios):.2f}, "
            f"mean {ratios.mean():.2f}, p90 {np.percentile(ratios, 90):.2f}, max {ratios.max():.2f}; "
            f"below 1/2/3: {np.mean(ratios < 1):.0%}/{np.mean(ratios < 2):.0%}/{np.mean(ratios < 3):.0%}"
        )
    mahalanobis_values = np.array([float(line.split(" | ")[3]) for line in diagnostic_lines[1:]
                                   if line.startswith("Arc ") and " | " in line])
    diagnostic_lines.append(
        f"Mahalanobis 6-D: median {np.median(mahalanobis_values):.2f}, max "
        f"{mahalanobis_values.max():.2f}, above 4.1 (chi_6 99 %) {np.mean(mahalanobis_values > 4.1):.0%}"
    )
    diagonal_check = np.max(np.abs(
        np.sqrt(np.diag(covariance_matrix)) / np.asarray(covariance_output.formal_errors) - 1
    ))
    diagnostic_lines.append(f"max |sqrt(diag P)/formal - 1| = {diagonal_check:.1e}")
    (CASE_STUDY_OUTPUT / "arc_error_diagnostics.txt").write_text("\n".join(diagnostic_lines) + "\n")
    print("\n".join(diagnostic_lines))

# %%
# Estimation errors, gravitational parameter and harmonic coefficients
if SIMULATE_ESTIMATION:
    index_gravitational_parameter = estimation_indices.gravitational_parameter_indices[
        SMALL_BODY_NAME
    ]
    cov_index_gravitational_parameter = covariance_indices.gravitational_parameter_indices[
        SMALL_BODY_NAME
    ]
    print(f'True error for gravitational parameter: {true_errors[index_gravitational_parameter]}')
    print(
        'Formal error for gravitational parameter: '
        f'{formal_errors_covariance_analysis[cov_index_gravitational_parameter]}'
    )
    print(
        'Value of gravitational parameter: '
        f'{truth_parameters[index_gravitational_parameter]}'
    )
    print(
        'True-to-formal error ratio for gravitational parameter: '
        f'{np.abs(true_errors[index_gravitational_parameter]/formal_errors_covariance_analysis[cov_index_gravitational_parameter])} \n'  # noqa: E501
    )

    true_errors_harmonic_parameters = get_data_per_harmonic_parameter_from_indices(
        estimation_indices.harmonic_blocks[SMALL_BODY_NAME],
        true_errors,
    )
    true_values_of_harmonic_parameters = get_data_per_harmonic_parameter_from_indices(
        estimation_indices.harmonic_blocks[SMALL_BODY_NAME],
        truth_parameters,
    )
    estimated_values_of_harmonic_parameters = get_data_per_harmonic_parameter_from_indices(
        estimation_indices.harmonic_blocks[SMALL_BODY_NAME],
        parameter_vector,
    )
    formal_errors_harmonic_parameters = get_data_per_harmonic_parameter_from_indices(
        covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
        formal_errors_covariance_analysis,
    )

    for parameter, true_error in true_errors_harmonic_parameters.items():
        label = f"{'C' if parameter[0] == 'cosine' else 'S'}_{parameter[1]}_{parameter[2]}"
        print(f"Value of {label}: {true_values_of_harmonic_parameters[parameter]}")
        print(f"Estimated value of {label}: {estimated_values_of_harmonic_parameters[parameter]}")
        print(f"True error for {label}: {true_error}")
        print(f"Formal error for {label}: {formal_errors_harmonic_parameters[parameter]}")
        print(
            f"True-to-formal error ratio for {label}: "
            f"{np.abs(true_error/formal_errors_harmonic_parameters[parameter])} \n"
        )

# %%
# Estimation errors, radiation pressure coefficients
if SIMULATE_ESTIMATION:
    estimated_pressure_coefficients_per_target = {}
    true_errors_pressure_coefficients_per_target = {}
    formal_errors_pressure_coefficients_per_target = {}
    true_to_formal_error_ratio_pressure_coefficients_per_target = {}
    true_values_pressure_coefficients_per_target = {}
    for target, index in estimation_indices.radiation_pressure_indices.items():
        cov_index = covariance_indices.radiation_pressure_indices[target]
        estimated_pressure_coefficients_per_target[target] = parameter_vector[index]
        true_errors_pressure_coefficients_per_target[target] = true_errors[index]
        formal_errors_pressure_coefficients_per_target[target] = (
            formal_errors_covariance_analysis[cov_index]
        )
        true_to_formal_error_ratio_pressure_coefficients_per_target[target] = np.abs(
            true_errors[index] / formal_errors_covariance_analysis[cov_index]
        )
        true_values_pressure_coefficients_per_target[target] = truth_parameters[index]

# %%
# Plot residuals history, one series per arc
if SIMULATE_ESTIMATION:
    fig, ax = plot_pixels_residuals_history_per_arc(
        phase_ii_output,
        optical_observations_manager,
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "pixels_residuals_history_per_arc.svg", dpi=300)

# %%
# Plot residuals at the best iteration, one series per arc
if SIMULATE_ESTIMATION:
    fig, ax = plot_pixels_residuals_per_arc(
        phase_ii_output,
        optical_observations_manager,
        phase_ii_output.best_iteration,
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "pixels_residuals_best_iteration_per_arc.svg", dpi=300)

# %%
# Signal to noise ratio of the harmonic coefficients, true errors and formal errors
if SIMULATE_ESTIMATION:
    fig, ax = plot_spherical_harmonics_SNR(
        estimated_parameters_set_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": estimation_indices
        },
        noise_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": true_errors
        },
        truth_parameters=get_snr_signal_values(
            estimation_indices.harmonic_blocks[SMALL_BODY_NAME],
            truth_parameters,
        ),
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle(f"True Errors SNR for {optical_observations_manager.number_of_arcs} arcs")
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "true_errors_SNR_spherical_harmonics.svg", dpi=300)

    fig, ax = plot_spherical_harmonics_SNR(
        estimated_parameters_set_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": covariance_indices
        },
        noise_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": formal_errors_covariance_analysis
        },
        truth_parameters=get_snr_signal_values(
            covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            truth_parameters,
        ),
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle(f"Formal Errors SNR for {optical_observations_manager.number_of_arcs} arcs")
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "formal_errors_SNR_spherical_harmonics.svg", dpi=300)

# %%
# True-to-formal error ratio of the gravity coefficients
if SIMULATE_ESTIMATION:
    fig, ax = plot_spherical_harmonics_true_to_formal_error_ratio(
        estimated_parameters_set_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": estimation_indices
        },
        true_errors_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": true_errors
        },
        formal_errors_per_case={
            f"{optical_observations_manager.number_of_arcs} arcs": formal_errors_covariance_analysis
        },
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle(
        f"True-to-formal error ratio for {optical_observations_manager.number_of_arcs} arcs"
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "true_to_formal_error_ratio_spherical_harmonics.svg", dpi=300)

# %%
# Convergence of the zonal coefficients over the estimation iterations
if SIMULATE_ESTIMATION:
    fig, ax = plot_zonal_coefficients_per_iteration(
        phase_ii_output,
        parameters_to_estimate,
        truth_parameters,
        SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE,
        symlog=True,
        formal_errors=covariance_output.formal_errors
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "zonal_coefficients_per_iteration.svg", dpi=300)

# %%
# Observations of the arcs with a high true to formal error ratio
if SIMULATE_ESTIMATION:
    high_true_to_formal = []
    low_true_to_formal = []
    for arc_id, arc in optical_observations_manager.arc_dict.items():
        ratio = true_to_formal_error_ratio_per_arc[arc_id]
        if (
            ratio[0] > TRUE_TO_FORMAL_ERROR_RATIO_THRESHOLD or
            ratio[1] > TRUE_TO_FORMAL_ERROR_RATIO_THRESHOLD
        ):
            high_true_to_formal.append(arc)
        else:
            low_true_to_formal.append(arc)

    fig, ax = plot_pixel_coordinates_accepted_rejected_arcs(
        low_true_to_formal,
        high_true_to_formal,
        sup_title = "Low and high true to formal error ratio arcs"
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "low_high_true_to_formal_error_ratio_arcs.svg", dpi=300)

# %%
# Plot historiogram with true to formal error ratio separation
if SIMULATE_ESTIMATION:
    fig, ax = plot_arc_orbit_data_historiogram(
        optical_observations_manager,
        true_arc_initial_states,
        {
            "High true to formal": [
                arc_id for arc_id, arc in optical_observations_manager.arc_dict.items()
                if arc in high_true_to_formal
            ],
            "Low true to formal": [
                arc_id for arc_id, arc in optical_observations_manager.arc_dict.items()
                if arc in low_true_to_formal
            ]
        },
        gravitational_parameter,
        small_body_radius,
    )
    fig.show()
    fig.savefig(
        CASE_STUDY_OUTPUT / "arc_orbit_data_true_to_formal_histogram.svg", dpi=300
    )

# %%
# Arcs still carrying residuals at the end of the estimation - candidates for
# ARCS_TO_REMOVE_HIGH_RES on the next run
if SIMULATE_ESTIMATION:
    print(
        f"Arcs with residuals on average greater than {RESIDUAL_STD_THRESHOLD} px "
        "at the end of the estimation:"
    )
    for arc_id, res in res_per_arc_scalar.items():
        if res > RESIDUAL_STD_THRESHOLD:
            print(f"{arc_id}: {res}")

# %% Last fit and prepare for next run
if SIMULATE_ESTIMATION:
    estimation_analysis.Estimator(
        bodies,
        estimated_parameters=parameters_to_estimate,
        observation_settings=camera_pixels_simulator.observation_settings,
        propagator_settings=estimation_propagator_settings,
    )
    small_body_gravity_field = bodies.get(SMALL_BODY_NAME).gravity_field_model
    final_range_scan = fit_arcs_to_field(
        bodies,
        SMALL_BODY_NAME,
        {SMALL_BODY_NAME: (
            small_body_gravity_field.cosine_coefficients,
            small_body_gravity_field.sine_coefficients,
        )},
        {
            arc_id: estimated_states_per_arc.get(arc_id, state)
            for arc_id, state in IOD_results.initial_states_per_arc.items()
        },
        optical_observations_manager,
        optical_target_acceleration_settings_est,
        integrator_settings_multi_arcs,
        bodies_to_estimate_srp=bodies_to_estimate_SRP or (),
        srp_coefficient_guess=SRP_COEFFICIENT,
        light_time_buffer=LIGHT_TIME_BUFFER,
    )

    final_post_fit_errors = {
        arc: final_range_scan.fitted_states[arc] - true_arc_initial_states[arc]
        for arc in final_range_scan.fitted_states
    }

    final_post_fit_errors_mags = {
        arc: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
        for arc, error in final_post_fit_errors.items()
    }

    arcs_with_large_chi = [
        arc for arc, chi_2 in final_range_scan.chi_squared_per_residual.items() if chi_2 > 3
    ]
    arcs_to_remove_next_run = sorted(
        set(final_range_scan.ambiguous_arcs)
        | set(final_range_scan.failed_arcs)
        | set(arcs_with_large_chi),
        key=lambda arc_id: int(arc_id.split(":")[0].split()[1]),
    )


    print(
        f"Range-basin scan: {len(final_range_scan.ambiguous_arcs)} ambiguous, "
        f"{len(final_range_scan.failed_arcs)} failed, {len(arcs_with_large_chi)} with high chi "
    )
    print("Arcs to remove next run:")
    for arc_id in arcs_to_remove_next_run:
        print(f"    '{arc_id}',")
    # The same arcs as a removal file for -r: ambiguous or failed arcs with the IOD stability ones,
    # arcs with a high chi-squared with the high residual ones, on top of this run's manual lists
    with open(CASE_STUDY_OUTPUT / "arcs_to_remove_next_run.yaml", "w") as removal_file:
        yaml.safe_dump({
            "corr": sorted(set(ARCS_TO_REMOVE_CORR)),
            "iod_stab": sorted(
                set(ARCS_TO_REMOVE_IOD_STAB)
                | set(final_range_scan.ambiguous_arcs) | set(final_range_scan.failed_arcs)
            ),
            "high_res": sorted(set(ARCS_TO_REMOVE_HIGH_RES) | set(arcs_with_large_chi)),
        }, removal_file)

    # Final fit per arc, also of the removed arcs (the fit covers every arc), with the reason each
    # arc is flagged (Claude, 2026-12-06)
    with open(CASE_STUDY_OUTPUT / "final_fit_per_arc.csv", "w") as final_fit_file:
        final_fit_file.write(
            "arc,kept,position_error,velocity_error,chi_squared_per_residual,ambiguous,failed,"
            "high_chi_squared\n"
        )
        for arc_id, (position_error, velocity_error) in final_post_fit_errors_mags.items():
            final_fit_file.write(
                f'"{arc_id}",{arc_id in optical_observations_manager.arc_dict},'
                f"{position_error:.6g},{velocity_error:.6g},"
                f"{final_range_scan.chi_squared_per_residual.get(arc_id, float('nan')):.6g},"
                f"{arc_id in final_range_scan.ambiguous_arcs},"
                f"{arc_id in final_range_scan.failed_arcs},{arc_id in arcs_with_large_chi}\n"
            )

# %%
# Plot final estimation error coefficient, scaled as the IOD one
if SIMULATE_ESTIMATION:
    estimation_error_coefficient = {
        arc_id: np.log(pos_err/(0.5*small_body_radius) + vel_err/escape_velocity)
        for arc_id, (pos_err, vel_err) in true_errors_per_arc_mags.items()
    }
    fig, axes = plot_arc_pixel_coordinates_with_gradient(
        optical_observations_manager,
        estimation_error_coefficient,
        "Estimation error coefficient"
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "arc_orbit_data_estimation_error_gradient.svg", dpi=300)

# %%
# Plot final true to formal error ratio
if SIMULATE_ESTIMATION:
    log_true_to_formal_ratio = {
        arc_id: np.log10(max(pos_ratio, vel_ratio))
        for arc_id, (pos_ratio, vel_ratio) in true_to_formal_error_ratio_per_arc.items()
    }
    fig, axes = plot_arc_pixel_coordinates_with_gradient(
        optical_observations_manager,
        log_true_to_formal_ratio,
        "log10 true to formal error ratio [-]"
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "arc_true_to_formal_ratio_gradient.svg", dpi=300)

# %%
# Phase III - re-admit the removed arcs the final range scan fits cleanly
phase_iii_output = None
if SIMULATE_ESTIMATION and PHASE_III:
    readmitted_arcs = [
        arc_id for arc_id in optical_observations_manager.removed_arc_dict
        if arc_id in final_range_scan.fitted_states
        and not (PHASE_III_SKIP_SCAN_FLAGGED_ARCS and arc_id in arcs_to_remove_next_run)
        and not (PHASE_III_SKIP_ILL_CONDITIONED_ARCS and arc_id in arcs_removed_by_conditioning)
    ]
    print(
        f"Phase III re-admits {len(readmitted_arcs)} of "
        f"{len(optical_observations_manager.removed_arc_dict)} removed arcs"
    )

    phase_iii_manager = optical_observations_manager.original_manager
    if set(phase_iii_manager.full_arc_dict) != set(optical_observations_manager.full_arc_dict):
        raise ValueError("The original manager does not reproduce the arc identifiers.")
    for parser, weight in weights_per_parser.items():
        phase_iii_manager.observation_collection.set_constant_weight(weight, parser)
    for arc_id, arc in phase_iii_manager.arc_dict.items():
        arc.to_remove = (
            arc_id not in optical_observations_manager.arc_dict and arc_id not in readmitted_arcs
        )
    if any(arc.to_remove for arc in phase_iii_manager.arcs_info):
        phase_iii_manager.remove_tagged_arcs()

    phase_iii_propagator_settings = create_optical_arcs_propagator(
        optical_observations_manager=phase_iii_manager,
        bodies=bodies,
        central_body=SMALL_BODY_NAME,
        acceleration_settings=observer_acceleration_settings_est,
        acceleration_settings_targets=optical_target_acceleration_settings_est,
        integrator_settings_multi_arcs=integrator_settings_multi_arcs,
        integrator_settings_single_arc=integrator_settings_single_arc,
        targets_initial_states=true_arc_initial_states,
        observers_initial_states=observer_initial_states,
        light_time_buffer=LIGHT_TIME_BUFFER
    )
    phase_iii_parameters = parameter_set_creator(
        phase_iii_propagator_settings,
        bodies,
        phase_iii_manager,
        bodies_to_estimate_srp=bodies_to_estimate_SRP
    )
    phase_iii_indices = ParameterIndices.from_parameter_set(
        phase_iii_parameters,
        phase_iii_manager,
        harmonic_limits={SMALL_BODY_NAME: (MAX_DEGREE_TO_ESTIMATE, MAX_ORDER_TO_ESTIMATE)},
        reference_radii={SMALL_BODY_NAME: small_body_radius},
    )
    # Built from the pre-estimation truth vector, never from the environment, which by now holds
    # the estimates and the range scans' trial radiation pressure coefficients.
    phase_iii_truth_parameters = transfer_parameter_values(
        truth_parameters,
        covariance_indices,
        phase_iii_parameters.parameter_vector,
        phase_iii_indices,
    )
    for arc_id, index in phase_iii_indices.arc_initial_state_indices.items():
        phase_iii_truth_parameters[index:index + 6] = true_arc_initial_states[arc_id]
    for body, index in phase_iii_indices.radiation_pressure_indices.items():
        if body not in covariance_indices.radiation_pressure_indices:
            phase_iii_truth_parameters[index] = SRP_COEFFICIENT

# %%
# Phase III - covariance analysis at the truth, for the true-to-formal ratios
if SIMULATE_ESTIMATION and PHASE_III:
    phase_iii_parameters.parameter_vector = phase_iii_truth_parameters
    covariance_estimator = estimation_analysis.Estimator(
        bodies,
        estimated_parameters=phase_iii_parameters,
        observation_settings=camera_pixels_simulator.observation_settings,
        propagator_settings=phase_iii_propagator_settings,
    )
    covariance_input = estimation_analysis.CovarianceAnalysisInput(
        phase_iii_manager.observation_collection,
        inverse_apriori_covariance=get_inverse_apriori_covariance_matrix(
            phase_iii_parameters,
            cov_inverse_apriori_covariance_per_type,
        ),
    )
    covariance_input.define_covariance_settings(reintegrate_variational_equations=False)

    print("Running Phase III covariance analysis")
    phase_iii_covariance_output = covariance_estimator.compute_covariance(covariance_input)
    phase_iii_formal_errors = phase_iii_covariance_output.formal_errors

# %%
# Phase III - estimation from the Phase II field and the final range-scan arc states
if SIMULATE_ESTIMATION and PHASE_III:
    phase_iii_start_parameters = transfer_parameter_values(
        phase_ii_output.final_parameters,
        estimation_indices,
        phase_iii_truth_parameters,
        phase_iii_indices,
    )
    for arc_id, index in phase_iii_indices.arc_initial_state_indices.items():
        phase_iii_start_parameters[index:index + 6] = final_range_scan.fitted_states.get(
            arc_id, estimated_states_per_arc.get(arc_id)
        )
    phase_iii_parameters.parameter_vector = phase_iii_start_parameters

    try:
        estimator = estimation_analysis.Estimator(
            bodies,
            estimated_parameters=phase_iii_parameters,
            observation_settings=camera_pixels_simulator.observation_settings,
            propagator_settings=phase_iii_propagator_settings,
        )
        phase_iii_observations = phase_iii_manager.get_residual_reduced_observation_collection(
            max_residual = MAX_RESIDUAL_MAGNITUDE,
            min_number_of_observations = MIN_NUMBER_OF_OBSERVATIONS,
            observations_simulators = estimator.observation_simulators,
            bodies = bodies,
        )
        estimation_input = estimation_analysis.EstimationInput(
            phase_iii_observations,
            convergence_checker=estimation_analysis.estimation_convergence_checker(
                maximum_iterations=PHASE_III_MAX_ITERATIONS,
            ),
            inverse_apriori_covariance=get_inverse_apriori_covariance_matrix(
                phase_iii_parameters,
                inverse_apriori_covariance_per_type,
            ),
            apply_final_parameter_correction=False,
        )
        estimation_input.define_estimation_settings(
            reintegrate_variational_equations=True,
            save_design_matrix=False,
        )
        phase_iii_output = estimator.perform_estimation(estimation_input)
        phase_iii_parameters.parameter_vector = phase_iii_output.final_parameters
    except RuntimeError as error:
        print(f"Phase III failed, the Phase II results stand: {error}")

# %%
# Phase III - estimation errors
if phase_iii_output is not None:
    phase_iii_true_errors = phase_iii_output.final_parameters - phase_iii_truth_parameters
    phase_iii_errors_per_arc = {
        arc_id: state - true_arc_initial_states[arc_id]
        for arc_id, state in get_values_per_arc(
            phase_iii_output.final_parameters, phase_iii_indices.arc_initial_state_indices
        ).items()
    }
    phase_iii_errors_per_arc_mags = {
        arc_id: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
        for arc_id, error in phase_iii_errors_per_arc.items()
    }
    phase_iii_formal_errors_per_arc = get_values_per_arc(
        phase_iii_formal_errors, phase_iii_indices.arc_initial_state_indices
    )
    phase_iii_true_to_formal_error_ratio_per_arc = {
        arc_id: (
            np.linalg.norm(error[:3] / phase_iii_formal_errors_per_arc[arc_id][:3]),
            np.linalg.norm(error[3:] / phase_iii_formal_errors_per_arc[arc_id][3:]),
        )
        for arc_id, error in phase_iii_errors_per_arc.items()
    }

    phase_iii_index_gravitational_parameter = phase_iii_indices.gravitational_parameter_indices[
        SMALL_BODY_NAME
    ]
    print(
        "True error for gravitational parameter, Phase II: "
        f"{true_errors[index_gravitational_parameter]}, Phase III: "
        f"{phase_iii_true_errors[phase_iii_index_gravitational_parameter]}"
    )
    print(
        "True-to-formal error ratio for gravitational parameter, Phase III: "
        f"{np.abs(phase_iii_true_errors[phase_iii_index_gravitational_parameter] / phase_iii_formal_errors[phase_iii_index_gravitational_parameter])}"  # noqa: E501
    )
    print(
        f"Arcs with residuals on average greater than {RESIDUAL_STD_THRESHOLD} px "
        "after Phase III:"
    )
    for arc_id, res in get_pixel_residuals_per_arc(
        phase_iii_output,
        phase_iii_manager,
        use_residual_reduced_observations=True,
    ).items():
        res_scalar = np.std(res[:, phase_iii_output.best_iteration]) / RAYLEIGH_STD_OVER_SIGMA
        if res_scalar > RESIDUAL_STD_THRESHOLD:
            print(f"{arc_id}: {res_scalar}")

# %%
# Phase III - harmonic coefficient SNR and true-to-formal ratio, against Phase II
if phase_iii_output is not None:
    phase_ii_label = f"Phase II, {optical_observations_manager.number_of_arcs} arcs"
    phase_iii_label = f"Phase III, {phase_iii_manager.number_of_arcs} arcs"

    fig, ax = plot_spherical_harmonics_SNR(
        {phase_ii_label: estimation_indices, phase_iii_label: phase_iii_indices},
        {phase_ii_label: true_errors, phase_iii_label: phase_iii_true_errors},
        {
            phase_ii_label: get_snr_signal_values(
                estimation_indices.harmonic_blocks[SMALL_BODY_NAME], truth_parameters
            ),
            phase_iii_label: get_snr_signal_values(
                phase_iii_indices.harmonic_blocks[SMALL_BODY_NAME], phase_iii_truth_parameters
            ),
        },
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle("True Errors SNR, Phase II against Phase III")
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "true_errors_SNR_spherical_harmonics_phase_iii.svg", dpi=300)

    fig, ax = plot_spherical_harmonics_SNR(
        {phase_ii_label: covariance_indices, phase_iii_label: phase_iii_indices},
        {
            phase_ii_label: formal_errors_covariance_analysis,
            phase_iii_label: phase_iii_formal_errors,
        },
        {
            phase_ii_label: get_snr_signal_values(
                covariance_indices.harmonic_blocks[SMALL_BODY_NAME], truth_parameters
            ),
            phase_iii_label: get_snr_signal_values(
                phase_iii_indices.harmonic_blocks[SMALL_BODY_NAME], phase_iii_truth_parameters
            ),
        },
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle("Formal Errors SNR, Phase II against Phase III")
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "formal_errors_SNR_spherical_harmonics_phase_iii.svg", dpi=300)

    fig, ax = plot_spherical_harmonics_true_to_formal_error_ratio(
        estimated_parameters_set_per_case={
            phase_ii_label: estimation_indices, phase_iii_label: phase_iii_indices
        },
        true_errors_per_case={phase_ii_label: true_errors, phase_iii_label: phase_iii_true_errors},
        formal_errors_per_case={
            phase_ii_label: formal_errors_covariance_analysis,
            phase_iii_label: phase_iii_formal_errors,
        },
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle("True-to-formal error ratio, Phase II against Phase III")
    fig.show()
    fig.savefig(
        CASE_STUDY_OUTPUT / "true_to_formal_error_ratio_spherical_harmonics_phase_iii.svg", dpi=300
    )

# %%
# Phase III - zonal coefficients per iteration and per-arc true-to-formal ratio
if phase_iii_output is not None:
    fig, ax = plot_zonal_coefficients_per_iteration(
        phase_iii_output,
        phase_iii_indices,
        phase_iii_truth_parameters,
        SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE,
        symlog=True,
        formal_errors=phase_iii_formal_errors
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "zonal_coefficients_per_iteration_phase_iii.svg", dpi=300)

    fig, axes = plot_arc_pixel_coordinates_with_gradient(
        phase_iii_manager,
        {
            arc_id: np.log10(max(pos_ratio, vel_ratio))
            for arc_id, (pos_ratio, vel_ratio) in
            phase_iii_true_to_formal_error_ratio_per_arc.items()
        },
        "log10 true to formal error ratio [-]"
    )
    fig.show()
    fig.savefig(CASE_STUDY_OUTPUT / "arc_true_to_formal_ratio_gradient_phase_iii.svg", dpi=300)

# %%
# Arc initial state error statistics per stage. IOD and the final fit cover every arc, the
# estimation phases only the kept ones, so IOD is also given over the kept arcs alone.
if SIMULATE_ESTIMATION:
    errors_per_table_row = {
        stage_name: {
            arc_id: {"position": position_error, "velocity": velocity_error}
            for arc_id, (position_error, velocity_error) in errors_per_arc.items()
        }
        for stage_name, errors_per_arc in {
            "IOD": IOD_errors_per_arc_mags,
            "IOD (kept arcs)": {
                arc_id: IOD_errors_per_arc_mags[arc_id]
                for arc_id in optical_observations_manager.arc_dict
            },
            "Phase I": phase_i_errors_per_arc_mags,
            "Phase II": true_errors_per_arc_mags,
            "Final fit": final_post_fit_errors_mags,
            # The final fit covers every arc, also the removed ones (Claude, 2026-12-06)
            "Final fit (kept arcs)": {
                arc_id: final_post_fit_errors_mags[arc_id]
                for arc_id in optical_observations_manager.arc_dict
                if arc_id in final_post_fit_errors_mags
            },
            **({
                "Phase III": phase_iii_errors_per_arc_mags,
                "Phase III (Phase II arcs)": {
                    arc_id: phase_iii_errors_per_arc_mags[arc_id]
                    for arc_id in optical_observations_manager.arc_dict
                },
                "Phase III (re-admitted)": {
                    arc_id: phase_iii_errors_per_arc_mags[arc_id] for arc_id in readmitted_arcs
                },
            } if phase_iii_output is not None else {}),
        }.items()
    }
    write_error_statistics_latex_table(
        errors_per_table_row,
        CASE_STUDY_OUTPUT / "estimation_error_statistics.txt",
        caption=(
            "Arc initial state errors per estimation stage, "
            f"{optical_observations_manager.number_of_arcs} kept arcs out of "
            f"{len(optical_observations_manager.full_arc_dict)}. Seed {SEED}"
        ),
        label="tab: arc initial state errors per estimation stage",
    )


# %%
# Estimation performance written to CSV files, to compare runs (Claude, 2026-12-06)
if SIMULATE_ESTIMATION:
    harmonic_block_est = estimation_indices.harmonic_blocks[SMALL_BODY_NAME]
    harmonic_block_cov = covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    signal_values = get_snr_signal_values(harmonic_block_est, truth_parameters)
    with open(CASE_STUDY_OUTPUT / "gravity_field_performance.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "coefficient", "degree", "order", "signal", "true_error", "formal_error",
            "formal_SNR", "true_SNR", "true_to_formal",
        ])
        for kind, degree, order in sorted(
            harmonic_block_est.index_per_coefficient,
            key=lambda key: (key[1], key[2], key[0] == "sine"),
        ):
            index = harmonic_block_est.index_per_coefficient[(kind, degree, order)]
            cov_index = harmonic_block_cov.index_per_coefficient[(kind, degree, order)]
            signal = abs(signal_values[index])
            true_error = abs(true_errors[index])
            formal_error = abs(formal_errors_covariance_analysis[cov_index])
            writer.writerow([
                f"{'C' if kind == 'cosine' else 'S'}{degree},{order}", degree, order,
                f"{signal:.8g}", f"{true_error:.8g}", f"{formal_error:.8g}",
                f"{signal / formal_error:.8g}", f"{signal / true_error:.8g}",
                f"{true_error / formal_error:.8g}",
            ])

    with open(CASE_STUDY_OUTPUT / "arc_performance.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "arc", "true_position_error", "true_velocity_error", "formal_position_error",
            "formal_velocity_error", "true_to_formal_position", "true_to_formal_velocity",
            "residual_per_arc",
        ])
        for arc_id, (position_error, velocity_error) in true_errors_per_arc_mags.items():
            writer.writerow([
                arc_id, f"{position_error:.8g}", f"{velocity_error:.8g}",
                f"{np.linalg.norm(cov_formal_errors_per_arc.get(arc_id, np.full(6, np.nan))[:3]):.8g}",
                f"{np.linalg.norm(cov_formal_errors_per_arc.get(arc_id, np.full(6, np.nan))[3:]):.8g}",
                f"{true_to_formal_error_ratio_per_arc[arc_id][0]:.8g}",
                f"{true_to_formal_error_ratio_per_arc[arc_id][1]:.8g}",
                f"{res_per_arc_scalar.get(arc_id, np.nan):.8g}",
            ])

    (CASE_STUDY_OUTPUT / "removed_arcs.txt").write_text("\n".join([
        f"arcs: {len(optical_observations_manager.full_arc_dict)}, "
        f"used in the estimation: {len(optical_observations_manager.arc_dict)}",
        f"removed by conditioning: {sorted(arcs_removed_by_conditioning)}",
        f"removed by IOD stability: {sorted(set(arcs_removed_by_iod_stability))}",
        f"manual removals: {ARCS_TO_REMOVE_CORR + ARCS_TO_REMOVE_IOD_STAB + ARCS_TO_REMOVE_HIGH_RES}",
        f"range-basin scan, to remove next run: {arcs_to_remove_next_run}",
    ]) + "\n")

# %%
run_time = time() - start_time
print(f"Total run time: {run_time/60:.2f} minutes")

# %% Numbers quoted in the report, written to summary.txt
summary = Summary(CASE_STUDY_OUTPUT / "summary.txt")
heliocentric_distance = {
    body: [
        float(np.linalg.norm(spice.get_body_cartesian_position_at_epoch(body, "Sun", "J2000", "NONE", epoch)))
        for epoch in (SIM_START, sim_end)
    ]
    for body in (SMALL_BODY_NAME, "Bennu")
}
scaling_settings = {
    "observer_inclination": OBSERVER_INCLINATION,
    "observer_longitude_of_ascending_node": OBSERVER_LONGITUDE_OF_ASCENDING_NODE,
    "srp_coefficient": SRP_COEFFICIENT,
    "srp_reference_area": SRP_REFERENCE_AREA,
    "target_mass": TARGET_MASS,
    "observer_position_noise": CARTESIAN_NOISE_STD,
}
pole = SMALL_BODY.get_pole(SIM_START)
pole_right_ascension = float(np.rad2deg(np.arctan2(pole[1], pole[0])) % 360)
pole_declination = float(np.rad2deg(np.arcsin(pole[2])))
bennu_pole = BENNU.get_pole(SIM_START)
scaling = get_body_scaling(
    gravitational_parameter, small_body_radius, SMALL_BODY.get_rotation_period(),
    pole_right_ascension, pole_declination, OBSERVER_SEMI_MAJOR_AXIS,
    heliocentric_distance=heliocentric_distance[SMALL_BODY_NAME][0], **scaling_settings,
)
bennu_scaling = get_body_scaling(
    BENNU.gravitational_parameter, BENNU.reference_radius, BENNU.get_rotation_period(),
    np.rad2deg(np.arctan2(bennu_pole[1], bennu_pole[0])), np.rad2deg(np.arcsin(bennu_pole[2])),
    BENNU_OBSERVER_SEMI_MAJOR_AXIS,
    heliocentric_distance=heliocentric_distance["Bennu"][0], **scaling_settings,
)
summary.add(
    f"=== {SMALL_BODY_NAME}-01 pipeline: {N_OBSERVERS} observers, {N_TARGETS} targets, seeds "
    f"{SEED}/{GRAVITY_FIELD_SEED}, secondary camera {argument_dict['secondary_camera']}, "
    f"run time {run_time / 60:.1f} min"
)
summary.add(
    f"Pole RA/Dec (J2000) {pole_right_ascension:.2f}/{pole_declination:.2f} deg, rotation "
    f"period {SMALL_BODY.get_rotation_period() / 3600:.4g} h; heliocentric distance (AU) "
    + ", ".join(f"{body} {d[0] / 1.495978707e11:.4f}-{d[1] / 1.495978707e11:.4f}"
                for body, d in heliocentric_distance.items())
)
# The density of a sphere of radius R_B is not the one of Apophis (2267 kg/m^3 from the volume
# of the shape model, output/Apophis_Gravity_Field/summary.txt), so it is left out
scaling.pop("bulk_density")
for line in describe_body_scaling(SMALL_BODY_NAME, scaling, "Bennu", bennu_scaling):
    summary.add(line)

summary.add("=== Arcs")
summary.add(
    f"Arcs {len(optical_observations_manager.full_arc_dict)}, kept {optical_observations_manager.number_of_arcs}; "
    f"removed for conditioning {len(arcs_removed_by_conditioning_set)}, IOD residuals/NaN "
    f"{len(arcs_removed_by_iod_stability_set)}, manual lists corr/iod_stab/high_res "
    f"{len(ARCS_TO_REMOVE_CORR)}/{len(ARCS_TO_REMOVE_IOD_STAB)}/{len(ARCS_TO_REMOVE_HIGH_RES)}"
)
arc_durations = [arc.arc_end_time - arc.arc_start_time for arc in optical_observations_manager.full_arc_dict.values()]
summary.add(
    f"Median arc duration {np.median(arc_durations):.0f} s ({np.median(arc_durations) / scaling['time_scale']:.2f} T), "
    f"median observations per arc "
    f"{np.median([arc.number_of_observations for arc in optical_observations_manager.full_arc_dict.values()]):.0f}"
)

summary.add("=== IOD")
summary.add(
    f"Gravitational parameter: guess {IOD_INITIAL_GUESS_GRAVITATIONAL_PARAMETER:.4g}, estimate "
    f"{gravitational_parameter_IOD.estimated_gravitational_parameter:.6g}, truth {gravitational_parameter:.6g} m^3/s^2 "
    f"(relative error {(gravitational_parameter_IOD.estimated_gravitational_parameter - gravitational_parameter) / gravitational_parameter:.2e})"
)
stage_errors = {"IOD (all arcs)": IOD_errors_per_arc_mags}
if SIMULATE_ESTIMATION:
    stage_errors |= {
        "IOD (kept arcs)": {arc_id: IOD_errors_per_arc_mags[arc_id] for arc_id in optical_observations_manager.arc_dict},
        "Phase I": phase_i_errors_per_arc_mags,
        "Phase II": true_errors_per_arc_mags,
        "Final fit": final_post_fit_errors_mags,
        "Final fit (kept arcs)": {
            arc_id: final_post_fit_errors_mags[arc_id]
            for arc_id in optical_observations_manager.arc_dict
            if arc_id in final_post_fit_errors_mags
        },
    }
for stage, errors in stage_errors.items():
    position_errors = np.array([position for position, _ in errors.values()])
    velocity_errors = np.array([velocity for _, velocity in errors.values()])
    summary.add(
        f"{stage}: {len(position_errors)} arcs, position error median/p95/max "
        f"{np.median(position_errors):.3g}/{np.percentile(position_errors, 95):.3g}/{position_errors.max():.3g} m "
        f"({np.median(position_errors) / small_body_radius:.2e}/{np.percentile(position_errors, 95) / small_body_radius:.2e}/"
        f"{position_errors.max() / small_body_radius:.2e} R), velocity error median/p95 "
        f"{np.median(velocity_errors):.3g}/{np.percentile(velocity_errors, 95):.3g} m/s "
        f"({np.median(velocity_errors) / scaling['escape_velocity']:.2e}/"
        f"{np.percentile(velocity_errors, 95) / scaling['escape_velocity']:.2e} v_esc), arcs over 0.1 R "
        f"{int((position_errors > 0.1 * small_body_radius).sum())}"
    )

if SIMULATE_ESTIMATION:
    summary.add("=== Estimation (Phase II)")
    ratios = np.abs(np.array([
        true_errors_harmonic_parameters[parameter] / formal_errors_harmonic_parameters[parameter]
        for parameter in true_errors_harmonic_parameters
    ]))
    summary.add(
        f"Harmonic coefficients true-to-formal ratio: median {np.median(ratios):.2f}, mean "
        f"{ratios.mean():.2f}, p90 {np.percentile(ratios, 90):.2f}, max {ratios.max():.2f}; below 1/2/3: "
        + "/".join(f"{100 * (ratios < limit).mean():.0f} %" for limit in (1, 2, 3))
    )
    summary.add(
        f"Gravitational parameter: true error {true_errors[index_gravitational_parameter]:.3e}, "
        f"true-to-formal {abs(true_errors[index_gravitational_parameter] / formal_errors_covariance_analysis[cov_index_gravitational_parameter]):.2f}"
    )
    collection = optical_observations_manager.observation_collection
    pixel_rows = np.concatenate([
        np.arange(start, start + size)
        for sets in collection.observation_set_start_index_and_size[
            observable_models_setup.model_settings.pixel_coordinates_type
        ].values()
        for start, size in sets
    ])
    pixel_weights = collection.concatenated_weights[pixel_rows]
    phase_ii_residuals = np.asarray(phase_ii_output.residual_history)[pixel_rows]
    summary.add(
        f"Pixel chi-squared per residual ({pixel_rows.size} residuals): phase II start "
        f"{np.mean(pixel_weights * phase_ii_residuals[:, 0]**2):.4f}, phase II best iteration "
        f"{np.mean(pixel_weights * phase_ii_residuals[:, phase_ii_output.best_iteration]**2):.4f}"
        + (f"; phase II truth start: {argument_dict['phase_ii_truth_start']}"
           if "phase_ii_truth_start" in argument_dict else "")
    )
    summary.add(
        f"Median pixel residual per arc {np.median(list(res_per_arc_scalar.values())):.3f} px, arcs above "
        f"{RESIDUAL_STD_THRESHOLD} px {sum(res > RESIDUAL_STD_THRESHOLD for res in res_per_arc_scalar.values())}"
    )
    snr_true = formal_snr_per_degree(
        estimation_indices.harmonic_blocks[SMALL_BODY_NAME],
        get_snr_signal_values(estimation_indices.harmonic_blocks[SMALL_BODY_NAME], truth_parameters),
        true_errors,
    )
    snr_formal = formal_snr_per_degree(
        covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
        get_snr_signal_values(covariance_indices.harmonic_blocks[SMALL_BODY_NAME], truth_parameters),
        formal_errors_covariance_analysis,
    )
    for name, values in (("true errors", snr_true), ("formal errors", snr_formal)):
        below_10 = [degree for degree in sorted(values) if values[degree][ZONAL] <= 10]
        summary.add(
            f"Zonal SNR ({name}) C2,0/C10,0/C15,0/C20,0 "
            + "/".join(f"{values[d][ZONAL]:.4g}" for d in (2, 10, 15, 20))
            + f"; above 10 for every degree up to {below_10[0] - 1 if below_10 else max(values)}"
            + f", degrees above 10: {','.join(str(d) for d in sorted(values) if values[d][ZONAL] > 10) or '-'}"
        )
    summary.add(f"Arcs flagged by the final range-basin scan for the next run: {len(arcs_to_remove_next_run)}")
summary.save()

# %%
