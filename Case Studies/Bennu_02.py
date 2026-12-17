""" Case study Bennu 02 - covariance analysis with varying number of observers, number of targets and
angular separation between the observers.

Launches are accepted only if visible to the main observer and, as in Bennu_03.py and Bennu_04.py,
only if they stay in view for a margin x the minimum arc duration. Each case can set the seed of the
target launches (`launch_seed`, default SEED + 2 = 44) and that margin
(`min_visible_duration_margin`, default MIN_VISIBLE_DURATION_MARGIN; 0 disables the condition).
A cases file with more than one population (launch seed and margin) is a launch seed test: the
output folders and plot labels then carry the population, the observer, separation and target
sections of summary.txt use the main population (seed 44, default margin), and summary.txt adds the
gains per population and their ranges over the seeds.

It writes diagnostics_summary.csv, formal_SNR_per_degree_per_case.csv, zonal_formal_SNR_per_case.csv
and formal_SNR_per_coefficient_per_case.csv, and the numbers quoted in the report to summary.txt.
With -i it also writes the leave-one-target-out information of each case
(information_per_target.csv) and how the information gain is spread over the targets (summary.txt).

Arguments:
    -o, --output_dir                   output folder
    -c, --cases_file                   YAML file with the cases
    -s, --secondary_camera             hq (default): all observers with the ASTERIA camera
                                       lq: secondary observers with the DCAM3-like camera (2000 x 2000 px, 1 px)
    -m, --min_visible_duration_margin  default margin of the cases, 1.3; 0 disables the condition
    -i, --information_per_target       information per target (keeps the design matrix in memory)

Commands for the report figures and numbers (run from the repository root):
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_H_100_targets_10_to_60_deg.yaml -s hq
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_H_100_targets_10_to_60_deg.yaml -s lq
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_F_hq_30_deg.yaml -s hq
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_G_hq_300_targets_30_deg.yaml -s hq
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_seed_test_all.yaml -s hq
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_seed_test_all.yaml -s lq
    python "Case Studies/Bennu_02.py" -o output/Bennu_02/<name> -c input/Bennu_02_cases_seed_test_all.yaml -s hq -i
"""
import argparse
import csv
import ctypes
import gc
import json
import math
import sys
from builtins import ValueError
from pathlib import Path
from time import perf_counter as time  # monotonic: the WSL wall clock can jump

import matplotlib.pyplot as plt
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
from ASGARD.data_processing.case_summaries import (
    TESSERAL_SECTORAL,
    ZONAL,
    Summary,
    best_per_degree,
    degrees_higher,
    describe_gain,
    describe_information_gain,
    formal_snr_per_degree,
    gain_per_degree,
    information_per_target,
)
from ASGARD.data_processing.data_handling import (
    CaseResults,
    CovarianceRecord,
    HarmonicBlockIndices,
    OpticalObservationCollectionManager,
    ParameterIndices,
    get_harmonic_magnitudes_per_degree,
    get_information_gain_ratio_per_degree_per_arc,
    load_all_spice_kernels,
)
from ASGARD.data_processing.plotting import (
    plot_coefficient_SNR_per_case_parameter,
    plot_covariance_matrix,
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
arg_parser.add_argument("-s", "--secondary_camera", choices=["hq", "lq"], default="hq")
arg_parser.add_argument("-m", "--min_visible_duration_margin", type=float, default=1.3)
arg_parser.add_argument("-i", "--information_per_target", action="store_true")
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
# Secondary camera (-s): hq gives ASTERIA secondaries, lq the DCAM3-like camera
if argument_dict["secondary_camera"] == "hq":
    SECONDARY_CAMERA = dict(PRIMARY_CAMERA) # all observers ASTERIA
else:
    SECONDARY_CAMERA = {
        "sensor_size": (2000, 2000), # px, full DCAM3-D detector (same as Bennu-04)
        "pixel_size": 3.5e-3, # mm
        "focal_length": 5.76, # mm
        "optical_center": (1000, 1000), # px
        "noise_std": 1.0, # px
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
# Launches must stay in view of the main observer for this many times the minimum arc (as Bennu-03/04)
MIN_VISIBLE_DURATION_MARGIN = argument_dict["min_visible_duration_margin"]
# Launch acceptance: True keeps a launch only if the main observer sees it, which fixes the
# target population across cases. False accepts launches seen by any observer.
VISIBLE_TO_MAIN_OBSERVER_ONLY = True
# Launch seed of the main population (the other Bennu-02 cases and the launch seed test)
MAIN_LAUNCH_SEED = SEED + 2
# Leave-one-target-out information per case (needs the design matrix in memory)
INFORMATION_PER_TARGET = argument_dict["information_per_target"]
INFORMATION_COEFFICIENTS = (("cosine", 2, 0), ("cosine", 10, 0), ("cosine", 15, 0), ("cosine", 20, 0))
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


# Plotting
VERBOSE_PLOTTING = True
USE_KAULA_PRIORI_FOR_SNR = False
if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Bennu_02" / "Bennu_02"

if "cases_file" in argument_dict:
    CASES_FILE = Path(argument_dict["cases_file"])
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
    # Seed of the target launches and launch filter margin (0 disables the filter)
    launch_seed: int = Field(default=MAIN_LAUNCH_SEED, frozen=True)
    min_visible_duration_margin: float = Field(default=MIN_VISIBLE_DURATION_MARGIN, frozen=True)

    results: CaseResults = Field(default=None, repr=False)
    # Leave-one-target-out information and observations per target (INFORMATION_PER_TARGET)
    information_per_target: dict | None = Field(default=None, repr=False)
    observations_per_target: dict | None = Field(default=None, repr=False)

    @property
    def population(self) -> tuple[float, int]:
        """Launch filter margin and launch seed, which set the population of optical targets."""
        return (self.min_visible_duration_margin, self.launch_seed)

    @property
    def population_label(self) -> str:
        """Population added to labels and folder names when a run holds more than one."""
        if not MULTIPLE_POPULATIONS:
            return ""
        return f" - seed {self.launch_seed} - margin {self.min_visible_duration_margin:g}"

    @property
    def output_name(self) -> str:
        """Name of the output folder of the case."""
        name = (
            f"Bennu_02_cov_{self.n_observers:02d}_{self.n_targets:03d}"
            f"_{self.observer_angular_separation:02.0f}"
        )
        if MULTIPLE_POPULATIONS:
            name += f"_seed_{self.launch_seed}_margin_{self.min_visible_duration_margin:g}"
        return name

    @property
    def label(self) -> str:
        """Human-readable identification of the case, used to key multi-case plots."""
        return (
            f"{self.n_observers} obs. - {self.n_targets} tgts. - "
            f"{self.results.n_arcs} arcs - {self.observer_angular_separation} deg. sep."
            f"{self.population_label}"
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
MULTIPLE_POPULATIONS = len({case.population for case in cases}) > 1
# Cases of the main population, used for the observer, separation and target sections
main_population = (
    (MIN_VISIBLE_DURATION_MARGIN, MAIN_LAUNCH_SEED)
    if (MIN_VISIBLE_DURATION_MARGIN, MAIN_LAUNCH_SEED) in {case.population for case in cases}
    else cases[0].population
)
main_cases = [case for case in cases if case.population == main_population]

# %%
## Simulation phase
load_all_spice_kernels()

def run_case(case: CaseDefinition):
    n_observers = case.n_observers
    n_targets = case.n_targets

    CASE_OUTPUT = CASE_STUDY_OUTPUT / case.output_name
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
                OBSERVER_FIRST_TRUE_ANOMALY + obs_angular_separation*(
                    (1 - (2*i + 1) * np.cos(np.pi * i))/4
                )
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
        seed=case.launch_seed,
        first_obs_visible=True,
        visible_to_first_observer_only=VISIBLE_TO_MAIN_OBSERVER_ONLY,
        sensor_size=[camera["sensor_size"] for camera in camera_per_observer.values()],
        list_of_observers=[bodies.get(observer) for observer in observer_list],
        initial_times=list(target_initial_times.values()),
        minimum_visible_duration=(
            case.min_visible_duration_margin * MIN_NUMBER_OF_OBSERVATIONS * TIME_BETWEEN_OBSERVATIONS
        ),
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
    fig.savefig(CASE_OUTPUT / "3d_trajectory.svg", dpi=300)

    fig, ax = trajectory_3d_no_identification(
        state_history_per_body,
        bodies_to_identify=list(observer_initial_states.keys()),
        central_body_name=SMALL_BODY_NAME,
        mark_size=25
    )
    ax.plot_wireframe(x, y, z, color="gray", alpha=0.3, linewidth=0.5)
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
    fig.savefig(CASE_OUTPUT / "pixel_coordinates.svg", dpi=300, bbox_inches="tight")

    ## Get true arc initial states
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

    ## Covariance analysis phase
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

    parameters_to_estimate = parameter_set_creator(
        covariance_propagator_settings,
        bodies,
        optical_observations_manager,
        eclipse_fraction_per_arc,
    )
    covariance_indices = ParameterIndices.from_parameter_set(
        parameters_to_estimate,
        optical_observations_manager,
        harmonic_limits={SMALL_BODY_NAME: (MAX_DEGREE_TO_ESTIMATE, MAX_ORDER_TO_ESTIMATE)},
        reference_radii={SMALL_BODY_NAME: small_body_radius},
    )
    truth_parameters = parameters_to_estimate.parameter_vector

    inverse_apriori_covariance_per_type = {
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
    inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
        parameters_to_estimate,
        inverse_apriori_covariance_per_type,
    )

    covariance_estimator = estimation_analysis.Estimator(
        bodies,
        estimated_parameters=parameters_to_estimate,
        observation_settings=camera_pixels_simulator.observation_settings,
        propagator_settings=covariance_propagator_settings,
    )

    covariance_input = estimation_analysis.CovarianceAnalysisInput(
        optical_observations_manager.observation_collection,
        inverse_apriori_covariance=inverse_apriori_covariance
    )
    covariance_input.define_covariance_settings(
        reintegrate_variational_equations=False,
        save_design_matrix=INFORMATION_PER_TARGET,
    )

    print(f"Running covariance analysis for case {case}")
    covariance_output = covariance_estimator.compute_covariance(covariance_input)

    # --- Diagnostics (added for the observer-count analysis) ---
    primary_observer = observer_list[0]
    formal_errors = covariance_output.formal_errors
    arc_rows = []
    for arc_id, arc in optical_observations_manager.arc_dict.items():
        times_per_observer = {}
        for observation_set in arc.observation_sets:
            receiver = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            times_per_observer.setdefault(receiver, set()).update(
                round(t.to_float(), 1) for t in observation_set.observation_times
            )
        primary_times = times_per_observer.get(primary_observer, set())
        secondary_times = set().union(*(
            times for observer, times in times_per_observer.items()
            if observer != primary_observer
        )) if len(times_per_observer) > 1 else set()
        index = covariance_indices.arc_initial_state_indices.get(arc_id)
        arc_rows.append({
            "arc": arc_id,
            "n_primary_obs": len(primary_times),
            "n_secondary_obs": len(secondary_times),
            "n_primary_shared": len(primary_times & secondary_times),
            "seen_by_primary": len(primary_times) > 0,
            "position_sigma": (
                float(np.linalg.norm(formal_errors[index:index + 3]))
                if index is not None else None
            ),
            "velocity_sigma": (
                float(np.linalg.norm(formal_errors[index + 3:index + 6]))
                if index is not None else None
            ),
        })
    position_sigmas = np.array([r["position_sigma"] for r in arc_rows if r["position_sigma"] is not None])
    n_primary = sum(r["n_primary_obs"] for r in arc_rows)
    n_shared = sum(r["n_primary_shared"] for r in arc_rows)
    triangulated = [r for r in arc_rows if r["n_primary_shared"] > 0]
    untriangulated = [r for r in arc_rows if r["n_primary_shared"] == 0]
    def _median(rows):
        values = [r["position_sigma"] for r in rows if r["position_sigma"] is not None]
        return float(np.median(values)) if values else float("nan")
    diagnostics = {
        "n_observers": n_observers,
        "n_targets": n_targets,
        "separation": case.observer_angular_separation,
        "n_arcs": len(arc_rows),
        "n_pixel_obs_total": int(sum(r["n_primary_obs"] + r["n_secondary_obs"] for r in arc_rows)),
        "n_pixel_obs_primary": int(n_primary),
        "fraction_primary_obs_shared": float(n_shared / n_primary) if n_primary else float("nan"),
        "n_arcs_with_shared_obs": len(triangulated),
        "n_arcs_without_shared_obs": len(untriangulated),
        "median_arc_position_sigma": float(np.median(position_sigmas)),
        "p90_arc_position_sigma": float(np.percentile(position_sigmas, 90)),
        "median_arc_position_sigma_shared_arcs": _median(triangulated),
        "median_arc_position_sigma_unshared_arcs": _median(untriangulated),
        "median_arc_velocity_sigma": float(np.median(
            [r["velocity_sigma"] for r in arc_rows if r["velocity_sigma"] is not None]
        )),
    }
    with open(CASE_OUTPUT / "diagnostics.json", "w") as diagnostics_file:
        json.dump({"summary": diagnostics, "arcs": arc_rows}, diagnostics_file, indent=1)
    print("DIAGNOSTICS", diagnostics)
    # --- end diagnostics ---

    if INFORMATION_PER_TARGET:
        # Observations and leave-one-target-out information per optical target
        inflation_per_target = get_information_gain_ratio_per_degree_per_arc(
            covariance_output,
            parameters_to_estimate,
            optical_observations_manager,
            SMALL_BODY_NAME,
            MAX_DEGREE_TO_ESTIMATE,
            MAX_ORDER_TO_ESTIMATE,
            coefficients=INFORMATION_COEFFICIENTS,
            per_observed_body=True,
        )
        with open(CASE_OUTPUT / "information_per_target.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["target", "n_arcs", "n_observations"]
                + [f"inflation_C{degree},{order}" for _, degree, order in INFORMATION_COEFFICIENTS]
                + [f"inflation_degree_{degree}" for degree in range(2, MAX_DEGREE_TO_ESTIMATE + 1)]
            )
            for target, arcs in optical_observations_manager.probe_arcs_dict.items():
                gains = inflation_per_target[target]
                writer.writerow(
                    [target, len(arcs), sum(arc.number_of_observations for arc in arcs)]
                    + [gains[coefficient] for coefficient in INFORMATION_COEFFICIENTS]
                    + [gains[degree] for degree in range(2, MAX_DEGREE_TO_ESTIMATE + 1)]
                )
        case.information_per_target = inflation_per_target
        case.observations_per_target = {
            target: sum(arc.number_of_observations for arc in arcs)
            for target, arcs in optical_observations_manager.probe_arcs_dict.items()
        }

    if VERBOSE_PLOTTING:
        fig, ax = plot_covariance_matrix(covariance_output)
        fig.show()
        fig.savefig(CASE_OUTPUT / "covariance_matrix.svg", dpi=300)

    fig, _ = plot_spherical_harmonics_SNR(
        {case.name: covariance_indices},
        {case.name: covariance_output.formal_errors},
        get_snr_signal_values(
            covariance_indices.harmonic_blocks[SMALL_BODY_NAME], truth_parameters
        ),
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
        percentage_of_arc_observed=percentage_of_arc_observed,
        true_arc_initial_states=true_arc_initial_states,
        covariance=CovarianceRecord.from_covariance_output(
            covariance_output, keep_correlations = False
        ),
        covariance_indices=covariance_indices,
        truth_parameters=truth_parameters
    )
    plt.close("all")

# %%
# ## Run the cases
for case in cases:
    run_case(case)
    gc.collect()
    libc.malloc_trim(0)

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

# Per-case line style: colour = number of targets, line style = number of observers,
# marker = angular separation
TARGET_COLOURS = {100: "tab:blue", 200: "tab:orange", 300: "tab:green", 400: "tab:red"}
for i, n_targets in enumerate(sorted({case.n_targets for case in cases} - set(TARGET_COLOURS))):
    TARGET_COLOURS[n_targets] = f"C{4 + i}"  # other target counts
OBSERVER_LINESTYLES = {1: "-", 2: "--", 3: ":", 4: "-."}
SEPARATION_MARKERS = {10.0: "o", 20.0: "s", 30.0: "^", 40.0: "D", 50.0: "v", 60.0: "P"}
style_per_case = {
    case.label: {
        "color": TARGET_COLOURS[case.n_targets],
        "linestyle": OBSERVER_LINESTYLES[case.n_observers],
        "marker": SEPARATION_MARKERS[case.observer_angular_separation],
    }
    for case in cases
}

fig, ax = plot_spherical_harmonics_SNR(
    cov_estimated_parameters_set_per_case,
    cov_formal_errors_per_case,
    truth_parameters = truth_parameters_per_case,
    central_body_name=SMALL_BODY_NAME,
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
    style_per_case=style_per_case,
)
fig.savefig(CASE_STUDY_OUTPUT / "formal_SNR_spherical_harmonics_all_cases.svg", dpi=300)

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
    all_sep_per_target_count.setdefault((n_targets, case.population), []).append(sep)
    if n_observers == 1:
        continue
    key = (n_observers, f"{n_targets} targets - {sep} deg. sep.{case.population_label}")
    cov_indices_per_observer_count[key] = case.results.covariance_indices
    cov_formal_errors_per_observer_count[key] = case.results.covariance.formal_errors
    truth_parameters_per_observer_count[key] = get_snr_signal_values(
        case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
        case.results.truth_parameters,
    )
for case in one_observer_cases:
    n_targets = case.n_targets
    for sep in all_sep_per_target_count[(n_targets, case.population)]:
        key = (1, f"{n_targets} targets - {sep} deg. sep.{case.population_label}")
        cov_indices_per_observer_count[key] = case.results.covariance_indices
        cov_formal_errors_per_observer_count[key] = case.results.covariance.formal_errors
        truth_parameters_per_observer_count[key] = get_snr_signal_values(
            case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
            case.results.truth_parameters,
        )

fig, ax = plot_coefficient_SNR_per_case_parameter(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    parameter_label="Number of observers",
    coefficient=("cosine", 2, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)
fig.savefig(CASE_STUDY_OUTPUT / "formal_SNR_C2_0_per_number_of_observers.svg", dpi=300)

fig, ax = plot_coefficient_SNR_per_case_parameter(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    parameter_label="Number of observers",
    coefficient=("cosine", 10, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)
fig.savefig(CASE_STUDY_OUTPUT / "formal_SNR_C10_0_per_number_of_observers.svg", dpi=300)

fig, ax = plot_coefficient_SNR_per_case_parameter(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    parameter_label="Number of observers",
    coefficient=("cosine", 15, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)
fig.savefig(CASE_STUDY_OUTPUT / "formal_SNR_C15_0_per_number_of_observers.svg", dpi=300)

fig, ax = plot_coefficient_SNR_per_case_parameter(
    cov_indices_per_observer_count,
    cov_formal_errors_per_observer_count,
    truth_parameters = truth_parameters_per_observer_count,
    central_body_name=SMALL_BODY_NAME,
    parameter_label="Number of observers",
    coefficient=("cosine", 20, 0),
    maximum_degree=MAX_DEGREE_TO_ESTIMATE,
    maximum_order=MAX_ORDER_TO_ESTIMATE,
)
fig.savefig(CASE_STUDY_OUTPUT / "formal_SNR_C20_0_per_number_of_observers.svg", dpi=300)


# %% Save the formal SNR of every zonal coefficient per case, so report numbers come from the code
with open(CASE_STUDY_OUTPUT / "zonal_formal_SNR_per_case.csv", "w") as snr_file:
    snr_file.write("n_observers,n_targets,separation,n_arcs,degree,snr,launch_seed,margin" + chr(10))
    for case in cases:
        harmonic_block = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
        signal = get_snr_signal_values(harmonic_block, case.results.truth_parameters)
        for degree in range(2, MAX_DEGREE_TO_ESTIMATE + 1):
            index = harmonic_block.index_per_coefficient[("cosine", degree, 0)]
            snr = abs(signal[index]) / abs(case.results.covariance.formal_errors[index])
            snr_file.write(
                f"{case.n_observers},{case.n_targets},{case.observer_angular_separation},"
                f"{case.results.n_arcs},{degree},{snr:.6g},{case.launch_seed},"
                f"{case.min_visible_duration_margin:g}" + chr(10)
            )

# %% Diagnostics summary over all cases
import json as _json
summary_rows = []
for case in cases:
    with open(CASE_STUDY_OUTPUT / case.output_name / "diagnostics.json") as diagnostics_file:
        summary_rows.append(_json.load(diagnostics_file)["summary"]
                            | {"launch_seed": case.launch_seed, "margin": case.min_visible_duration_margin})
columns = list(summary_rows[0].keys())
with open(CASE_STUDY_OUTPUT / "diagnostics_summary.csv", "w") as summary_file:
    summary_file.write(",".join(columns) + chr(10))
    for row in summary_rows:
        summary_file.write(",".join(str(row[c]) for c in columns) + chr(10))

# %% Per-degree formal SNR (zonal and tesseral/sectoral RMS) per case, for the report
rows = []
for case in cases:
    hb = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    sz, st = get_harmonic_magnitudes_per_degree(get_snr_signal_values(hb, case.results.truth_parameters), hb)
    nz, nt = get_harmonic_magnitudes_per_degree(case.results.covariance.formal_errors, hb)
    for k, degree in enumerate(range(2, hb.maximum_degree + 1)):
        rows.append({"case": case.name, "n_observers": case.n_observers, "n_targets": case.n_targets,
                     "separation_deg": case.observer_angular_separation,
                     "launch_seed": case.launch_seed, "margin": case.min_visible_duration_margin,
                     "n_arcs": case.results.n_arcs,
                     "degree": degree, "zonal_SNR": abs(sz[k] / nz[k]),
                     "tesseral_sectoral_SNR": abs(st[k] / nt[k])})
with open(CASE_STUDY_OUTPUT / "formal_SNR_per_degree_per_case.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# %% Formal SNR of every harmonic coefficient, one row per coefficient and one column per case (Claude)
case_columns = [f"{case.n_observers}obs_{case.n_targets}tgts_{case.observer_angular_separation:.0f}deg"
                + (f"_seed{case.launch_seed}_margin{case.min_visible_duration_margin:g}" if MULTIPLE_POPULATIONS else "")
                for case in cases]
snr_per_case = []
for case in cases:
    hb = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    signal = get_snr_signal_values(hb, case.results.truth_parameters)
    snr_per_case.append({key: abs(signal[index]) / abs(case.results.covariance.formal_errors[index])
                         for key, index in hb.index_per_coefficient.items()})
coefficients = sorted(snr_per_case[0], key=lambda key: (key[1], key[2], key[0] == "sine"))
with open(CASE_STUDY_OUTPUT / "formal_SNR_per_coefficient_per_case.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["coefficient", "degree", "order"] + case_columns)
    for kind, degree, order in coefficients:
        name = f"{'C' if kind == 'cosine' else 'S'}{degree},{order}"
        w.writerow([name, degree, order] + [f"{snr[(kind, degree, order)]:.6g}" for snr in snr_per_case])

# %% Numbers quoted in the report, written to summary.txt (Claude)
# Cases are keyed by (observers, targets, separation). The single observer case does not depend on
# the separation, so it is the reference of every 1 -> 2 step with the same number of targets.
# With more than one population, these sections use the main population only.
REFERENCE_SEPARATION = 30.0
summary = Summary(CASE_STUDY_OUTPUT / "summary.txt")
snr = {}
diagnostics = {}
for case, row in zip(cases, summary_rows):
    if case.population != main_population:
        continue
    key = (case.n_observers, case.n_targets, case.observer_angular_separation)
    harmonic_block = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    snr[key] = formal_snr_per_degree(
        harmonic_block,
        get_snr_signal_values(harmonic_block, case.results.truth_parameters),
        case.results.covariance.formal_errors,
    )
    diagnostics[key] = row
single = {key[1]: values for key, values in snr.items() if key[0] == 1}


def previous_case(key):
    """Case with one observer less, same targets and separation (any separation for 1 observer)."""
    n_observers, n_targets, separation = key
    if n_observers - 1 == 1:
        return (1, n_targets, None) if n_targets in single else None
    previous = (n_observers - 1, n_targets, separation)
    return previous if previous in snr else None


def snr_of(key):
    return single[key[1]] if key[0] == 1 else snr[key]


if MULTIPLE_POPULATIONS:
    summary.add(f"Sections up to 'One more observer against more targets': population seed "
                f"{main_population[1]}, margin {main_population[0]:g}")
summary.add("=== Cases")
for key in sorted(snr):
    row = diagnostics[key]
    summary.add(
        f"{key[0]} obs {key[1]} targets {key[2]:.0f} deg: arcs {row['n_arcs']}, shared "
        f"{100 * row['fraction_primary_obs_shared']:.1f} %, arcs without shared obs "
        f"{row['n_arcs_without_shared_obs']}, median arc sigma {row['median_arc_position_sigma']:.3f} m, "
        "C2,0/C10,0/C15,0/C20,0 " + "/".join(f"{snr[key][d][ZONAL]:.4g}" for d in (2, 10, 15, 20))
        + ", tess/sect deg 2/10/20 " + "/".join(f"{snr[key][d][TESSERAL_SECTORAL]:.4g}" for d in (2, 10, 20))
    )

summary.add("=== Gain from one more observer")
steps = {}
for key in sorted(snr):
    previous = previous_case(key)
    if previous is None:
        continue
    steps[key] = {kind: gain_per_degree(snr[key], snr_of(previous), kind) for kind in (ZONAL, TESSERAL_SECTORAL)}
    zonal = steps[key][ZONAL]
    line = (
        f"{key[0] - 1}->{key[0]} obs, {key[1]} targets, {key[2]:.0f} deg: C2,0/C10,0/C15,0/C20,0 "
        + "/".join(f"{zonal[d]:.2f}" for d in (2, 10, 15, 20)) + "; "
        + describe_gain(snr[key], snr_of(previous))
    )
    if previous[0] > 1 and previous in diagnostics:
        sigma_factor = (diagnostics[previous]["median_arc_position_sigma"]
                        / diagnostics[key]["median_arc_position_sigma"])
        line += (f"; arc sigma reduced by {sigma_factor:.2f} (sqrt({key[0]}/{key[0] - 1}) = "
                 f"{math.sqrt(key[0] / (key[0] - 1)):.2f})")
    if previous in steps:
        larger = {kind: sum(steps[key][kind][d] > steps[previous][kind][d] for d in zonal) for kind in steps[key]}
        line += (f"; degrees where this step gains more than the previous one: zonal {larger[ZONAL]}/"
                 f"{len(zonal)}, tess/sect {larger[TESSERAL_SECTORAL]}/{len(zonal)}")
    summary.add(line)
for n_observers in sorted({key[0] for key in steps}):
    for degrees, name in (((2, 10, 15), "C2,0/C10,0/C15,0"), ((20,), "C20,0")):
        gains = [steps[key][ZONAL][d] for key in steps if key[0] == n_observers for d in degrees]
        summary.add(f"{n_observers - 1}->{n_observers} obs overall {name}: {min(gains):.2f}-{max(gains):.2f}")

summary.add("=== Separation")
for n_observers, n_targets in sorted({key[:2] for key in snr if key[0] > 1}):
    per_separation = {key[2]: snr[key] for key in snr if key[:2] == (n_observers, n_targets)}
    if len(per_separation) < 2:
        continue
    for kind, name in ((ZONAL, "zonal"), (TESSERAL_SECTORAL, "tess/sect")):
        best = best_per_degree(per_separation, kind)
        summary.add(f"{n_observers} obs {n_targets} targets best separation per degree ({name}, deg "
                    f"{min(best)}-{max(best)}): " + " ".join(f"{s:.0f}" for s in best.values()))
    spread = {d: max(v[d][ZONAL] for v in per_separation.values()) / min(v[d][ZONAL] for v in per_separation.values())
              for d in (2, 10, 15, 20)}
    summary.add(f"{n_observers} obs {n_targets} targets max/min C_n,0 over separations: "
                + ", ".join(f"C{d},0 {v:.3f}" for d, v in spread.items()))
    if REFERENCE_SEPARATION in per_separation:
        for separation, values in sorted(per_separation.items()):
            if separation != REFERENCE_SEPARATION:
                summary.add(f"{n_observers} obs {n_targets} targets {separation:.0f} vs "
                            f"{REFERENCE_SEPARATION:.0f} deg: "
                            + describe_gain(values, per_separation[REFERENCE_SEPARATION]))

summary.add("=== One more observer against more targets")
for key in sorted(k for k in snr if k[0] == 2):
    for factor in (2, 3, 4):
        if key[1] * factor not in single:
            continue
        reference = single[key[1] * factor]
        text = []
        for kind, name in ((ZONAL, "zonal"), (TESSERAL_SECTORAL, "tess/sect")):
            higher = degrees_higher(snr[key], reference, kind)
            lower = [d for d in snr[key] if d not in higher]
            text.append(f"{name} higher for {len(higher)}/{len(snr[key])} degrees (lower: "
                        + ",".join(map(str, lower)) + ")")
        summary.add(f"2 obs {key[1]} targets {key[2]:.0f} deg vs 1 obs {key[1] * factor} targets: "
                    + "; ".join(text) + "; " + describe_gain(snr[key], reference))
for key in sorted(k for k in snr if k[0] == 2 and 2 * k[1] in single and 4 * k[1] in single):
    for kind, name in ((ZONAL, "zonal"), (TESSERAL_SECTORAL, "tess/sect")):
        observer = gain_per_degree(snr[key], single[key[1]], kind)
        targets_2 = gain_per_degree(single[2 * key[1]], single[key[1]], kind)
        targets_4 = gain_per_degree(single[4 * key[1]], single[key[1]], kind)
        for low, high in ((2, 8), (9, 15), (16, 20)):
            selection = range(low, high + 1)
            summary.add(
                f"{name} degrees {low}-{high}, {key[1]} targets {key[2]:.0f} deg: 1->2 observers "
                f"{min(observer[d] for d in selection):.2f}-{max(observer[d] for d in selection):.2f}, "
                f"{key[1]}->{2 * key[1]} targets {min(targets_2[d] for d in selection):.2f}-"
                f"{max(targets_2[d] for d in selection):.2f}, {key[1]}->{4 * key[1]} targets "
                f"{min(targets_4[d] for d in selection):.2f}-{max(targets_4[d] for d in selection):.2f}"
            )

# Per population (launch seed and filter margin): gains from 1 to 2 and 2 to 3 observers, their
# ranges over the seeds, and how the information gain is spread over the targets. Each population
# needs one case per number of observers.
snr_per_population = {}
cases_per_population = {}
for case in cases:
    harmonic_block = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    cases_per_population.setdefault(case.population, {}).setdefault(case.n_observers, []).append(case)
    snr_per_population.setdefault(case.population, {})[case.n_observers] = formal_snr_per_degree(
        harmonic_block,
        get_snr_signal_values(harmonic_block, case.results.truth_parameters),
        case.results.covariance.formal_errors,
    )
single_case_populations = {
    population: {n: per_n[0] for n, per_n in per_observers.items()}
    for population, per_observers in cases_per_population.items()
    if all(len(per_n) == 1 for per_n in per_observers.values())
}

if MULTIPLE_POPULATIONS:
    summary.add("=== Gains per population")
    ranges = {}
    for (margin, seed), per_observers in sorted(snr_per_population.items()):
        if (margin, seed) not in single_case_populations or not {1, 2, 3} <= set(per_observers):
            continue
        one, two, three = (per_observers[n] for n in (1, 2, 3))
        step_1_2 = {kind: gain_per_degree(two, one, kind) for kind in (ZONAL, TESSERAL_SECTORAL)}
        step_2_3 = {kind: gain_per_degree(three, two, kind) for kind in (ZONAL, TESSERAL_SECTORAL)}
        larger = {kind: sum(step_2_3[kind][d] > step_1_2[kind][d] for d in one) for kind in step_1_2}
        summary.add(
            f"margin {margin:g} seed {seed}: C2,0 1/2/3 obs " + "/".join(f"{s[2][ZONAL]:.0f}" for s in (one, two, three))
            + ", C10,0 1/2/3 obs " + "/".join(f"{s[10][ZONAL]:.2f}" for s in (one, two, three))
            + ", C15,0 1/2/3 obs " + "/".join(f"{s[15][ZONAL]:.2f}" for s in (one, two, three))
            + f"; 1->2 {describe_gain(two, one)}; 2->3 {describe_gain(three, two)}"
            + "; C2,0/C10,0/C15,0/C20,0 1->2 " + "/".join(f"{step_1_2[ZONAL][d]:.2f}" for d in (2, 10, 15, 20))
            + " 2->3 " + "/".join(f"{step_2_3[ZONAL][d]:.2f}" for d in (2, 10, 15, 20))
            + f"; degrees with 2->3 > 1->2: zonal {larger[ZONAL]}/{len(one)}, "
            f"tess/sect {larger[TESSERAL_SECTORAL]}/{len(one)}"
        )
        for group in ("all seeds", "main seed" if seed == MAIN_LAUNCH_SEED else "other seeds"):
            values = ranges.setdefault((margin, group), {})
            for d in (2, 10, 15, 20):
                values.setdefault(f"C{d},0 1->2", []).append(step_1_2[ZONAL][d])
                values.setdefault(f"C{d},0 2->3", []).append(step_2_3[ZONAL][d])
            values.setdefault("zonal 2->3 (all degrees)", []).extend(step_2_3[ZONAL].values())
            values.setdefault("tess/sect 1->2 (all degrees)", []).extend(step_1_2[TESSERAL_SECTORAL].values())
            values.setdefault("tess/sect 2->3 (all degrees)", []).extend(step_2_3[TESSERAL_SECTORAL].values())
            values.setdefault("degrees with zonal 2->3 > 1->2", []).append(larger[ZONAL])
            values.setdefault("degrees with tess/sect 2->3 > 1->2", []).append(larger[TESSERAL_SECTORAL])
    summary.add("=== Ranges over the seeds (min-max)")
    for (margin, group), values in sorted(ranges.items()):
        summary.add(f"margin {margin:g} {group}: " + "; ".join(
            f"{name} {min(v):.2f}-{max(v):.2f}" if not name.startswith("degrees") else f"{name} {min(v)}-{max(v)}"
            for name, v in values.items()
        ))

if INFORMATION_PER_TARGET:
    summary.add("=== Information per target")
    for (margin, seed), per_observers in sorted(single_case_populations.items()):
        if 1 not in per_observers:
            continue
        for coefficient in INFORMATION_COEFFICIENTS:
            _, degree, order = coefficient
            population_snr = snr_per_population[(margin, seed)]
            total = {n: (population_snr[n][degree][ZONAL] / population_snr[1][degree][ZONAL]) ** 2
                     for n in per_observers}
            information = {
                n: information_per_target(
                    {t: gains[coefficient] for t, gains in case.information_per_target.items()}, total[n]
                )
                for n, case in per_observers.items()
            }
            for before, after in ((1, 2), (2, 3)):
                if before in information and after in information:
                    summary.add(
                        f"margin {margin:g} seed {seed} C{degree},{order} {before}->{after} obs: total information "
                        f"x{total[after] / total[before]:.2f}; " + describe_information_gain(
                            information[before], information[after],
                            per_observers[before].observations_per_target,
                            per_observers[after].observations_per_target,
                        )
                    )
summary.save()

# %%
run_time = time() - start_time
print(f"Total run time: {run_time/60:.2f} minutes")
