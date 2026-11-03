""" Case study Bennu 02"""
import argparse
import ctypes
import sys
from builtins import ValueError
from pathlib import Path
from time import time

import numpy as np
import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field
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

from ASGARD import DATA_DIR, INPUT_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import (
    CaseResults,
    CovarianceRecord,
    HarmonicBlockIndices,
    OpticalObservationCollectionManager,
    ParameterIndices,
    get_conditioning_per_arc,
    get_information_gain_ratio_per_degree_per_arc,
    load_all_spice_kernels,
)
from ASGARD.data_processing.plotting import (
    plot_coefficient_SNR_per_number_of_observers,
    plot_covariance_matrix,
    plot_information_gain_per_degree,
    plot_kepler_deviation_per_arc,
    plot_pixel_coordinates,
    plot_spherical_harmonics_SNR,
    trajectory_3d,
    trajectory_3d_no_identification,
)
from ASGARD.estimation.estimation_input import (
    get_inverse_apriori_covariance_matrix,
    get_kaula_rule_coefficients,
    get_kaula_signal_values,
)
from ASGARD.estimation.initial_orbit_determination import is_in_eclipse
from ASGARD.simulation.observation_simulators import SingleBodyCameraPixelsSimulator
from ASGARD.simulation.simulation_inputs import (
    create_optical_arcs_propagator,
    get_rnd_kaula_coeff_matrices,
    get_rnd_surface_initial_states,
)

libc = ctypes.CDLL("libc.so.6")
libc.mallopt(-3, 512 * 1024 * 1024)   # M_MMAP_THRESHOLD
libc.mallopt(-1, 512 * 1024 * 1024)   # M_TRIM_THRESHOLD

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument("-c", "--cases_file")
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_ditc = {key: value for key, value in vars(parsed_args).items() if value is not None}

start_time = time()

# %% 
# Case study constants

# Small body properties
SMALL_BODY_NAME = "Bennu"
SPHERICAL_HARMONIC_FILE = DATA_DIR / "bennu_SH.txt"
USE_KAULA_GRAVITY = True
GRAVITATIONAL_PARAMETER = 4.8904496746
# Kaula rule for Bennu: K and alpha from Hockman et al. (2022), Gravity Poppers, Table 2,
# forward-modelled by McMahon et al. (2016), Understanding Kaula's Rule for Small Bodies,
# LPSC #2129. Both are fit at REFERENCE_RADIUS, Bennu's volume-equivalent radius, and hold
# only there: re-referencing a field scales degree n by (R/R')^n, so a different reference
# radius changes alpha (-3.2 at the circumscribing sphere) instead of scaling K.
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
    "sensor_size": (2592, 2192), # px
    "pixel_size": 6.5e-3, # mm
    "focal_length": 85, # mm
    "optical_center": (1296.0, 1096.0), # px
    "noise_std": 0.1, # px
}

# Optical target properties
SRP_COEFFICIENT = 1.2
SRP_REFERENCE_AREA = np.pi * 0.03**2 # m^2
TARGET_MASS = 0.2 # kg

# Case geometry
OBSERVER_SEMI_MAJOR_AXIS = 4000 # m
OBSERVER_ECCENTRICITY = 0.1
OBSERVER_INCLINATION = 62 # degrees
OBSERVER_ARGUMENT_OF_PERIAPSIS = 97.15 # degrees
OBSERVER_LONGITUDE_OF_ASCENDING_NODE = 164 # degrees
OBSERVER_FIRST_TRUE_ANOMALY = 111 # degrees

# Simulation settings
SEED = 42
SIM_START = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
SIM_MIN_DURATION = 24 * 3600 # seconds (Simulation can continue past if targets stay alive)
TIME_BETWEEN_TARGETS = 150.111111 # seconds
TARGET_LAUNCH_ALTITUDE = 5 # m
TARGET_MAXIMUM_LAUNCH_SPEED = 0.9 # fraction of the escape velocity at the surface
TIME_UNTIL_FIRST_TARGET_LAUNCH = 10.0 # seconds, due to interpolation errors
MIN_NUMBER_OF_OBSERVATIONS = 50
TIME_BETWEEN_OBSERVATIONS = 10.0 # seconds
TIME_BETWEEN_CARTESIAN_OBSERVATIONS = 10.0 * 60 # seconds
CARTESIAN_NOISE_STD = 5.0 # m
MAX_DEGREE = 20
MAX_ORDER = 20

# Estimator settings
ESTIMATE_SRP = True
MAX_DEGREE_TO_ESTIMATE = 20
MAX_ORDER_TO_ESTIMATE = 20
LIGHT_TIME_BUFFER = 1e-4 # seconds

# Arc removal - automatic, on the conditioning of the full covariance
CONDITIONING_THRESHOLD = 5e4


# Plotting
VERBOSE_PLOTTING = True
USE_KAULA_PRIORI_FOR_SNR = False
if "output_dir" in argument_ditc:
    CASE_STUDY_OUTPUT = Path(argument_ditc["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Bennu_02"

if "cases_file" in argument_ditc:
    CASES_FILE = Path(argument_ditc["cases_file"])
else:
    CASES_FILE = INPUT_DIR / "Bennu_02_cases.yaml"

# %%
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
    eclipse_fraction_per_arc: dict[str, float],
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
        # A probe shadowed over every arc has a zero Cr partial, which makes the covariance singular
        lit_bodies = {
            arc.observed_body
            for arc_id, arc in optical_observations_manager_object.arc_dict.items()
            if eclipse_fraction_per_arc[arc_id] < 1.0
        }
        for body in optical_observations_manager_object.all_observed_bodies:
            if body in lit_bodies:
                parameter_settings += [parameters_setup.radiation_pressure_coefficient(body)]
    return parameters_setup.create_parameter_set(
        parameter_settings,
        system_of_bodies,
    )

# %%
# Case definition class
class CaseDefinition(BaseModel):
    """One scenario of the Bennu_02 case study, loaded from YAML.

    Every field describing the case is frozen; only `results` is assignable, so a run's output
    stays attached to the case that produced it while the definition itself cannot drift from
    the file it came from.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str = Field(frozen=True)
    n_observers: int = Field(frozen=True)
    n_targets: int = Field(frozen=True)
    observer_angular_separation: float = Field(frozen=True)
    enabled: bool = Field(default=True, frozen=True)

    results: CaseResults = Field(default=None, repr=False)

    @property
    def label(self) -> str:
        """Human-readable identification of the case, used to key multi-case plots."""
        return (
            f"{self.n_observers} obs. - {self.n_targets} tgts. - "
            f"{self.results.n_arcs} arcs - {self.observer_angular_separation} deg. sep."
        )

    @classmethod
    def load_enabled(cls, path: Path) -> list["CaseDefinition"]:
        """Load the enabled cases from `path`, in file order.

        Reads the list under the top-level `cases` key. Unknown or missing keys raise, so a
        typo in the file fails at load instead of silently dropping a setting.
        """
        with open(path) as case_file:
            entries = yaml.safe_load(case_file)["cases"]

        cases = [cls(**entry) for entry in entries]

        seen: set[str] = set()
        for case in cases:
            if case.name in seen:
                raise ValueError(f"Duplicate case name {case.name!r} in {path}.")
            seen.add(case.name)

        return [case for case in cases if case.enabled]


# %% Set the cases to be tested
cases = CaseDefinition.load_enabled(CASES_FILE)

# %%
## Simulation phase
load_all_spice_kernels()

def run_case(case: CaseDefinition):
    n_observers = case.n_observers
    n_targets = case.n_targets

    CASE_OUTPUT = CASE_STUDY_OUTPUT / (
        f"Bennu_02_cov_{n_observers:02d}_{n_targets:03d}"
        f"_{case.observer_angular_separation:02.0f}"
    )
    if not CASE_OUTPUT.exists():
        CASE_OUTPUT.mkdir(parents=True, exist_ok=True)

    print(f"Running case with {n_observers} observers and {n_targets} targets.")

    target_list = [
        f"Probe-{i+1:0{len(str(n_targets))}d}" for i in range(n_targets)
    ]
    observer_list = [
        f"Observer-{i+1:0{len(str(n_observers))}d}" for i in range(n_observers)
    ]

    ## Build environment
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
            base_frame = global_frame_orientation,
            target_frame = SMALL_BODY_NAME,
            target_frame_spice = "IAU_" + SMALL_BODY_NAME,
            initial_time = SIM_START,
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
                gravitational_parameter = GRAVITATIONAL_PARAMETER,
                reference_radius = REFERENCE_RADIUS,
                normalized_cosine_coefficients = normalized_cosine_coefficients,
                normalized_sine_coefficients = normalized_sine_coefficients,
                associated_reference_frame = SMALL_BODY_NAME,
            )
        )
    else:
        small_body_settings.gravity_field_settings = (
            environment_setup.gravity_field.from_file_spherical_harmonic(
                file = str(SPHERICAL_HARMONIC_FILE),
                maximum_degree = MAX_DEGREE,
                maximum_order = MAX_ORDER,
                associated_reference_frame = SMALL_BODY_NAME,
            )
        )

    small_body_radius = small_body_settings.gravity_field_settings.reference_radius

    gravitational_parameter = small_body_settings.gravity_field_settings.gravitational_parameter

    small_body_settings.shape_settings = environment_setup.shape.spherical(
        radius = small_body_radius
    )

    # Observer settings
    camera_per_observer = {
        observer: PRIMARY_CAMERA if i == 0 else SECONDARY_CAMERA
        for i, observer in enumerate(observer_list)
    }

    observer_initial_states = {}
    for i, observer in enumerate(observer_list):
        body_settings.add_empty_settings(observer)
        observer_settings = body_settings.get(observer)

        sim_end = SIM_START + max(
            SIM_MIN_DURATION, TIME_BETWEEN_TARGETS * (n_targets - 1) + 2 * 3600
        )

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

        obs_angular_separation = case.observer_angular_separation
        observer_initial_states[observer] = keplerian_to_cartesian_elementwise(
            semi_major_axis=OBSERVER_SEMI_MAJOR_AXIS, # m
            eccentricity=OBSERVER_ECCENTRICITY,
            inclination=np.deg2rad(OBSERVER_INCLINATION), # rad
            argument_of_periapsis=np.deg2rad(OBSERVER_ARGUMENT_OF_PERIAPSIS), # rad
            longitude_of_ascending_node=np.deg2rad(OBSERVER_LONGITUDE_OF_ASCENDING_NODE), # rad
            true_anomaly=np.deg2rad(
                OBSERVER_FIRST_TRUE_ANOMALY + obs_angular_separation*i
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

    # taget settings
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

    # Create the system of bodies
    bodies = environment_setup.create_system_of_bodies(body_settings)

    ## Define the target initial states and times
    target_initial_times = {
        target: SIM_START + TIME_UNTIL_FIRST_TARGET_LAUNCH + i * TIME_BETWEEN_TARGETS
        for i, target in enumerate(target_list)
    }

    escape_velocity = np.sqrt(2 * gravitational_parameter / small_body_radius)

    target_initial_states = {target: target_initial_state
    for target, target_initial_state in zip(target_list, get_rnd_surface_initial_states(
        number_of_initial_states=n_targets,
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

    ## Propagation settings - Accelerations
    observer_acceleration_settings = {
        SMALL_BODY_NAME: [
            propagation_setup.acceleration.spherical_harmonic_gravity(
                maximum_degree=MAX_DEGREE,
                maximum_order=MAX_ORDER,
            )
        ]
    }
    observer_acceleration_settings_est = {
        SMALL_BODY_NAME: [
            propagation_setup.acceleration.spherical_harmonic_gravity(
                maximum_degree=MAX_DEGREE_TO_ESTIMATE,
                maximum_order=MAX_ORDER_TO_ESTIMATE,
            )
        ]
    }

    for SS_body in solar_system_bodies:
        observer_acceleration_settings[SS_body] = [
            propagation_setup.acceleration.point_mass_gravity()
        ]
        observer_acceleration_settings_est[SS_body] = [
            propagation_setup.acceleration.point_mass_gravity()
        ]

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
        if SS_body != "Sun":
            optical_target_acceleration_settings[SS_body] = [
                propagation_setup.acceleration.point_mass_gravity()
            ]
            optical_target_acceleration_settings_est[SS_body] = [
                propagation_setup.acceleration.point_mass_gravity()
            ]

    ## Propagator settings - Integration and propagation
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
        initial_time_step=200.0,
        coefficient_set=propagation_setup.integrator.rkf_45,
        order_to_use = propagation_setup.integrator.OrderToIntegrate.higher
    )

    ## Run case simulation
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

    fig, ax = trajectory_3d(
        state_history_per_body,
        central_body_name=SMALL_BODY_NAME,
        mark_size=25
    )
    # Add spherical grid representing Bennu
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x = small_body_radius * np.outer(np.cos(u), np.sin(v))
    y = small_body_radius * np.outer(np.sin(u), np.sin(v))
    z = small_body_radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color="gray", alpha=0.3, linewidth=0.5)

    fig.show()

    fig, ax = trajectory_3d_no_identification(
        state_history_per_body,
        bodies_to_identify=list(observer_initial_states.keys()),
        central_body_name=SMALL_BODY_NAME,
        mark_size=25
    )
    fig.show()
    fig.savefig(CASE_OUTPUT / "3d_trajectory_no_identification.svg", dpi=300)

    ## Get simulated observations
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

    # Define weighting of the observations in the inversion. The body parser also catches the
    # observer's position observations, so those are re-weighted last.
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

    # Create an observations manager object to handle the simulated observations
    optical_observations_manager = OpticalObservationCollectionManager(
        observation_collection=original_simulated_observations,
    )

    optical_observations_manager.split_arcs(
        time_threshold=TIME_BETWEEN_OBSERVATIONS * 5,
        minimum_number_of_observations=MIN_NUMBER_OF_OBSERVATIONS,
        split_original=True,
    )

    if VERBOSE_PLOTTING:
        fig, ax = plot_kepler_deviation_per_arc(
            state_history_per_body,
            optical_observations_manager,
            bodies,
            central_body_name=SMALL_BODY_NAME,
        )
        fig.show()
        fig.savefig(CASE_OUTPUT / "kepler_deviation_per_arc.svg", dpi=300)

    fig, ax = plot_pixel_coordinates(
        optical_observations_manager.observation_collection, color_skip=n_observers
    )
    fig.show()
    fig.savefig(CASE_OUTPUT / "pixel_coordinates.svg", dpi=300)

    ## Get true arc initial states (including removed arcs)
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

    # Shadow by the small body, sampled on the true trajectory over each arc
    eclipse_fraction_per_arc = {}
    for arc_id, arc in optical_observations_manager.full_arc_dict.items():
        eclipse_fraction_per_arc[arc_id] = float(np.mean([
            is_in_eclipse(
                bodies.get("Sun").state_in_base_frame_from_ephemeris(time)[:3],
                bodies.get(arc.observed_body).ephemeris.cartesian_position(time),
                small_body_radius,
            )
            for time in np.linspace(
                arc.arc_start_time,
                arc.arc_end_time,
                int((arc.arc_end_time - arc.arc_start_time) / TIME_BETWEEN_OBSERVATIONS) + 1,
            )
        ]))

    ## Full covariance analysis phase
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

    # Parameter set creation´
    parameters_to_estimate_full_covariance = parameter_set_creator(
        full_covariance_propagator_settings,
        bodies,
        optical_observations_manager,
        eclipse_fraction_per_arc,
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

    ## Now run the covariance analysis
    covariance_input = estimation_analysis.CovarianceAnalysisInput(
        optical_observations_manager.observation_collection,
        inverse_apriori_covariance=full_cov_inverse_apriori_covariance
    )
    covariance_input.define_covariance_settings(
        reintegrate_variational_equations=False,
        save_design_matrix=True,
    )

    print(f"Running full covariance analysis for case {case}")
    full_covariance_output = covariance_estimator.compute_covariance(covariance_input)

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

    for arc_id, conditioning_data in conditioning_per_arc.items():
        if (
            conditioning_data.position_condition_number > CONDITIONING_THRESHOLD or
            conditioning_data.velocity_condition_number > CONDITIONING_THRESHOLD
        ):
            print(f"{arc_id} has a high condition number. Marking for removal.")
            optical_observations_manager.arc_dict[arc_id].to_remove = True
    optical_observations_manager.remove_tagged_arcs()

    fig, ax = plot_information_gain_per_degree(
        optical_observations_manager,
        information_gain_per_arc,
        log_scale=True
    )
    fig.show()
    fig.savefig(CASE_OUTPUT / "information_gain_per_degree.svg", dpi=300)

    if VERBOSE_PLOTTING:
        fig, ax = plot_covariance_matrix(full_covariance_output)
        fig.show()
        fig.savefig(CASE_OUTPUT / "full_covariance_matrix.svg", dpi=300)

    ## Covariance - after arc removal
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

    parameters_to_estimate_covariance = parameter_set_creator(
        covariance_propagator_settings,
        bodies,
        optical_observations_manager,
        eclipse_fraction_per_arc,
    )
    covariance_indices = ParameterIndices.from_parameter_set(
        parameters_to_estimate_covariance,
        optical_observations_manager,
        harmonic_limits={SMALL_BODY_NAME: (MAX_DEGREE_TO_ESTIMATE, MAX_ORDER_TO_ESTIMATE)},
        reference_radii={SMALL_BODY_NAME: small_body_radius},
    )
    truth_parameters = parameters_to_estimate_covariance.parameter_vector

    covariance_estimator = estimation_analysis.Estimator(
        bodies,
        estimated_parameters=parameters_to_estimate_covariance,
        observation_settings=camera_pixels_simulator.observation_settings,
        propagator_settings=covariance_propagator_settings,
    )

    # Eclipse percentage is not precise enough
    cov_inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
        parameters_to_estimate_covariance,
        cov_inverse_apriori_covariance_per_type,
    )

    covariance_input = estimation_analysis.CovarianceAnalysisInput(
        optical_observations_manager.observation_collection,
        inverse_apriori_covariance=cov_inverse_apriori_covariance
    )
    covariance_input.define_covariance_settings(
        reintegrate_variational_equations=False,
        save_design_matrix=False,
    )

    print(f"Running covariance analysis after arc removal for case {case}")
    covariance_output = covariance_estimator.compute_covariance(covariance_input)

    if VERBOSE_PLOTTING:
        fig, ax = plot_covariance_matrix(covariance_output)
        fig.show()
        fig.savefig(CASE_OUTPUT / "covariance_matrix_after_arc_removal.svg", dpi=300)

    covariance_formal_errors_dict = {
        "Before arc removal": full_covariance_output.formal_errors,
        "After arc removal": covariance_output.formal_errors
    }
    covariance_parameter_sets = {
        "Before arc removal": parameters_to_estimate_full_covariance,
        "After arc removal": parameters_to_estimate_covariance
    }
    covariance_ground_truths = {
        "Before arc removal": get_snr_signal_values(
            full_covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            parameters_to_estimate_full_covariance.parameter_vector,
        ),
        "After arc removal": get_snr_signal_values(
            covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            parameters_to_estimate_covariance.parameter_vector,
        ),
    }

    fig, _ = plot_spherical_harmonics_SNR(
        covariance_parameter_sets,
        covariance_formal_errors_dict,
        covariance_ground_truths,
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE
    )
    fig.suptitle("Formal SNR of spherical harmonics coefficients")
    fig.show()
    fig.savefig(CASE_OUTPUT / "formal_SNR_spherical_harmonics.svg", dpi=300)


    case.results = CaseResults(
        n_observers=n_observers,
        n_targets=n_targets,
        n_arcs=optical_observations_manager.number_of_arcs,
        conditioning_per_arc=conditioning_per_arc,
        percentage_of_arc_observed=percentage_of_arc_observed,
        true_arc_initial_states=true_arc_initial_states,
        full_covariance=CovarianceRecord.from_covariance_output(
            full_covariance_output, keep_correlations = False
        ),
        full_covariance_indices=full_covariance_indices,
        full_covariance_parameters=parameters_to_estimate_full_covariance.parameter_vector,
        covariance=CovarianceRecord.from_covariance_output(
            covariance_output, keep_correlations = False
        ),
        covariance_indices=covariance_indices,
        truth_parameters=truth_parameters
    )

# %%
# ## Run the cases
for case in cases:
    run_case(case)

run_time = time() - start_time
print(f"Total run time: {run_time/60:.2f} minutes")

# %%
# Multi-case analysis
## SNR plots
cov_estimated_parameters_set_per_case = {
    case.label: case.results.covariance_indices
    for case in cases
}
cov_formal_errors_per_case = {
    case.label: case.results.covariance.formal_errors
    for case in cases
}

truth_parameters_per_case = {
    case.label: case.results.truth_parameters
    for case in cases
}

truth_parameters_per_case = {
    case.label: get_snr_signal_values(
        case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
        case.results.truth_parameters,
    )
    for case in cases
}

fig, ax = plot_spherical_harmonics_SNR(
    cov_estimated_parameters_set_per_case,
    cov_formal_errors_per_case,
    truth_parameters = truth_parameters_per_case,
    central_body_name=SMALL_BODY_NAME,
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)

## J2 SNR against the number of observers, one line per number of observed bodies
cov_indices_per_observer_count = {}
cov_formal_errors_per_observer_count = {}
truth_parameters_per_observer_count = {}
one_observer_cases = [case for case in cases if case.n_observers == 1]
all_sep_per_target_count = {}
for case in cases:
    n_observers = case.n_observers
    n_targets = case.n_targets
    sep = case.observer_angular_separation
    all_sep_per_target_count.setdefault(n_targets, []).append(sep)
    if n_observers == 1:
        continue
    key = (n_observers, f"{n_targets} targets - {sep} deg. sep.")
    cov_indices_per_observer_count[key] = case.results.covariance_indices
    cov_formal_errors_per_observer_count[key] = case.results.covariance.formal_errors
    truth_parameters_per_observer_count[key] = get_snr_signal_values(
        case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
        case.results.truth_parameters,
    )
for case in one_observer_cases:
    n_targets = case.n_targets
    for sep in all_sep_per_target_count[n_targets]:
        key = (1, f"{n_targets} targets - {sep} deg. sep.")
        cov_indices_per_observer_count[key] = case.results.covariance_indices
        cov_formal_errors_per_observer_count[key] = case.results.covariance.formal_errors
        truth_parameters_per_observer_count[key] = get_snr_signal_values(
            case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            case.results.truth_parameters,
        )

fig, ax = plot_coefficient_SNR_per_number_of_observers(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    coefficient=("cosine", 2, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)

fig, ax = plot_coefficient_SNR_per_number_of_observers(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    coefficient=("cosine", 10, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)

fig, ax = plot_coefficient_SNR_per_number_of_observers(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    coefficient=("cosine", 20, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)

# %%
