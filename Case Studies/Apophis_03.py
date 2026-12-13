""" Case study Apophis 03 (scenario B) - secondary observers in a lower orbit than the main observer.

Copy of Bennu_04.py for Apophis, with the body block of Apophis_02.py (Claude, 2026-12-05). Changed
with respect to Bennu_04.py:
- Apophis properties, a uniform rotation from its pole and period (no IAU frame exists for it) and
  its heliocentric orbit from the Horizons SPK in data/spice_kernels.
- Launch speeds as fractions of the surface escape velocity (rounded values of the Bennu ones).
- Main observer semi-major axis scaled with the reference radius (4 km for Bennu's 246 m). The
  secondary semi-major axis is given in m in the cases file (1.5 km for Bennu scaled the same way).
- Orbit labels and the plot groupings of the main and noise comparisons follow the body's orbits
  instead of Bennu's 4/3.25/1.5 km.
- summary.txt starts with the quantities that do not scale with the size of the body, next to the
  ones of Bennu, gives the orbits also in units of R, and the hop altitudes of the main-only case.
- The run time is measured with a monotonic clock (perf_counter): the WSL wall clock can jump.
The gravity field (Kaula rule of Bennu at the volume-equivalent radius), cameras, launch filter,
observation and estimation settings and the phasing at the median observation epoch are those of
Bennu_04.py. Compared with output/Bennu_04/Bennu_04_observation_median (case names kept).

Command (from the repository root):
    python "Case Studies/Apophis_03.py" -o output/Apophis_03/<name> -c input/Apophis_03_cases.yaml
"""
import argparse
import csv
import ctypes
import gc
import sys
from builtins import ValueError
from pathlib import Path
from time import perf_counter as time # monotonic: the WSL wall clock can jump

import matplotlib.pyplot as plt
import numpy as np
import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    keplerian_to_cartesian_elementwise,
)
from tudatpy.astro import frame_conversion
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

from ASGARD import INPUT_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import (
    CaseResults,
    CovarianceRecord,
    HarmonicBlockIndices,
    OpticalObservationCollectionManager,
    ParameterIndices,
    get_harmonic_magnitudes_per_degree,
    load_all_spice_kernels,
)
from ASGARD.data_processing.case_summaries import (
    TESSERAL_SECTORAL,
    ZONAL,
    Summary,
    best_per_degree,
    crossing_degree,
    describe_body_scaling,
    describe_camera,
    describe_gain,
    formal_snr_per_degree,
    get_body_scaling,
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
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_ditc = {key: value for key, value in vars(parsed_args).items() if value is not None}

start_time = time()

# %% 
# Case study constants

# Small body properties
SMALL_BODY_NAME = "Apophis"
# Horizons small-body SPK data/spice_kernels/20099942-Apophis.bsp (orbit solution JPL#220, DE441,
# 2024-2027). SPICE's built-in name APOPHIS is the old ID 2099942; data/spice_kernels/
# apophis_ryugu_names.tf maps the name to the ID of this SPK.
APOPHIS_NAIF_ID = 20099942
# Gravitational parameter assumed by Pedros-Faura & Mitchell (2024), Table 1 (3e-9 km^3/s^2),
# within the 1.68-4.37 m^3/s^2 range of DellaGiustina et al. (2023), OSIRIS-APEX, Table 1
GRAVITATIONAL_PARAMETER = 3.0
# Volume-equivalent radius: mean diameter 340 m (Brozovic et al. 2018; DellaGiustina et al. 2023, Table 1)
REFERENCE_RADIUS = 170
# Uniform rotation about the rotational angular momentum vector, at ecliptic longitude 250 deg and
# latitude -75 deg (J2000), with the 30.56 h precession period of the long axis (Pravec et al. 2014,
# photometric solution, as listed in Benson et al. 2023, Table 1). The pole is the positive spin axis
# (right-hand rule), so the rotation rate is positive. Prime meridian at 0 deg at SIM_START.
POLE_ECLIPTIC_LONGITUDE = 250.0 # degrees
POLE_ECLIPTIC_LATITUDE = -75.0 # degrees
ROTATION_PERIOD = 30.56 * 3600 # seconds
PRIME_MERIDIAN_AT_SIM_START = 0.0 # degrees
# Bennu (scenario A) values the Apophis cases are scaled from and compared with in summary.txt:
# GM and volume-equivalent radius of Bennu_02.py, pole and rotation rate of bennu_v17.tpc
BENNU_GRAVITATIONAL_PARAMETER = 4.8904496746
BENNU_REFERENCE_RADIUS = 246
BENNU_POLE_RIGHT_ASCENSION = 85.45864 # degrees
BENNU_POLE_DECLINATION = -60.36468 # degrees
BENNU_ROTATION_PERIOD = 360 / 2011.143058731885 * 86400 # seconds
BENNU_OBSERVER_SEMI_MAJOR_AXIS = 4000 # m
# Kaula rule for Bennu: K and alpha from Hockman et al. (2022), Gravity Poppers, Table 2,
# forward-modelled by McMahon et al. (2016), Understanding Kaula's Rule for Small Bodies,
# LPSC #2129. Both are fit at Bennu's volume-equivalent radius. They are applied here at the
# volume-equivalent radius of Apophis, so the normalised field has the same roughness as Bennu's.
KAULA_ZONAL = 0.084
STD_KAULA_ZONAL = 0.021
KAULA_ALPHA_ZONAL = 2.08
STD_KAULA_ALPHA_ZONAL = 0.13
KAULA_RMS = 0.026
STD_KAULA_RMS = 0.005
KAULA_ALPHA_RMS = 2.01
STD_KAULA_ALPHA_RMS = 0.12

# Camera properties - the main observer always carries ASTERIA, the secondaries the camera
# named by the case
CAMERAS = {
    "ASTERIA": {
        "sensor_size": (2592, 2192), # px
        "pixel_size": 6.5e-3, # mm
        "focal_length": 85, # mm
        "optical_center": (1296.0, 1096.0), # px
        "noise_std": 0.1, # px
    },
    "DCAM3": {
        "sensor_size": (2000, 2000), # px, full DCAM3-D detector
        "pixel_size": 3.5e-3, # mm
        "focal_length": 5.76, # mm
        "optical_center": (1000, 1000), # px
        "noise_std": 1.0, # px
    },
}
# DCAM3 with a lower centroid/pointing noise, to test how much a better close camera adds
CAMERAS["DCAM3_0.5px"] = {**CAMERAS["DCAM3"], "noise_std": 0.5}
CAMERAS["DCAM3_0.1px"] = {**CAMERAS["DCAM3"], "noise_std": 0.1}
PRIMARY_CAMERA = CAMERAS["ASTERIA"]

# Optical target properties
SRP_COEFFICIENT = 1.2
SRP_REFERENCE_AREA = np.pi * 0.03**2 # m^2
TARGET_MASS = 0.2 # kg

# Case geometry - main observer orbit. Secondaries share it (offset in true anomaly) unless the
# case gives them their own semi-major axis, in which case they fly a circular orbit in the
# same plane, offset in argument of latitude.
OBSERVER_SEMI_MAJOR_AXIS = BENNU_OBSERVER_SEMI_MAJOR_AXIS * REFERENCE_RADIUS / BENNU_REFERENCE_RADIUS # m, Bennu's 4 km scaled with R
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
# Launch speed distribution as fractions of the escape velocity at the surface, the rounded
# fractions of Bennu's 0.1 +- 0.03 m/s (minimum 0.02 m/s) with its v_esc of 0.1994 m/s
TARGET_MEAN_LAUNCH_SPEED = 0.5
TARGET_STD_LAUNCH_SPEED = 0.15
TARGET_MINIMUM_LAUNCH_SPEED = 0.1
TARGET_MAXIMUM_LAUNCH_SPEED = 0.9
TIME_UNTIL_FIRST_TARGET_LAUNCH = 10.0 # seconds, due to interpolation errors
MIN_NUMBER_OF_OBSERVATIONS = 50
MIN_VISIBLE_DURATION_MARGIN = 1.3 # launches must stay in view this many times the minimum arc
# Launch acceptance by the main observer only, so the target population is the same in all cases
VISIBLE_TO_MAIN_OBSERVER_ONLY = True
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
if "output_dir" in argument_ditc:
    CASE_STUDY_OUTPUT = Path(argument_ditc["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Apophis_03" / "Apophis_03"

if "cases_file" in argument_ditc:
    CASES_FILE = Path(argument_ditc["cases_file"])
else:
    CASES_FILE = INPUT_DIR / "Apophis_03_cases.yaml"

# Median of the main observer's unique observation epochs (s since the simulation start) per number
# of targets, set by the main-only case and used by `secondary_separations_at_observation_median`
OBSERVATION_MEDIAN_S: dict[int, float] = {}

# %%
def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of equally keyed dicts to `path`, one row per dict."""
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
    """One scenario of the Apophis_03 case study, loaded from YAML.

    The main observer always flies the orbit of the module constants with the ASTERIA camera.
    The secondaries carry `secondary_camera` and start at `secondary_initial_offsets` (deg, one
    per secondary) from the main observer: in true anomaly on the main orbit when
    `secondary_semi_major_axis` is None, otherwise in argument of latitude on a circular orbit
    of that semi-major axis in the same plane.

    Every field describing the case is frozen; only the run outputs are assignable, so a run's
    output stays attached to the case that produced it while the definition itself cannot
    drift from the file it came from.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str = Field(frozen=True)
    n_observers: int = Field(frozen=True)
    n_targets: int = Field(frozen=True)
    secondary_camera: str = Field(default="ASTERIA", frozen=True)
    secondary_semi_major_axis: float | None = Field(default=None, frozen=True) # m
    secondary_initial_offsets: list[float] = Field(default_factory=list, frozen=True) # deg
    # Test (Claude): alternative to the initial offsets for secondaries on their own circular orbit:
    # their separations from the main observer (deg) at the middle of the launch window, from which
    # the initial offsets follow with the drift rate (circular mean motions)
    secondary_separations_at_launch_center: list[float] | None = Field(default=None, frozen=True)
    # Test (Claude, 2026-11-17): same, but the separations hold at the median of the main observer's
    # observation epochs (unique epochs, so an epoch seen for several targets counts once). The main
    # observer's observations are the same in every case, so the median comes from the main-only case
    # with the same number of targets, which therefore runs first.
    secondary_separations_at_observation_median: list[float] | None = Field(default=None, frozen=True)
    main_observes_secondaries: bool = Field(default=False, frozen=True)
    enabled: bool = Field(default=True, frozen=True)

    results: CaseResults = Field(default=None, repr=False)
    launch_angles: np.ndarray = Field(default=None, repr=False) # degrees, from the main observer
    arc_data: list[dict] = Field(default=None, repr=False) # one row per arc
    observation_altitudes: np.ndarray = Field(default=None, repr=False) # m, one per pixel epoch
    separation_history: dict = Field(default=None, repr=False) # secondary -> (times, deg)
    # s since the simulation start, unique epochs at which the main observer observes any target
    main_observation_epochs: np.ndarray = Field(default=None, repr=False)
    # s since the simulation start, epochs at which the main observer observes each secondary
    main_to_secondary_epochs: dict = Field(default=None, repr=False) # secondary -> np.ndarray

    def model_post_init(self, __context) -> None:
        given = [
            separations for separations in (
                self.secondary_separations_at_launch_center,
                self.secondary_separations_at_observation_median,
            ) if separations is not None
        ]
        if len(given) > 1:
            raise ValueError(f"{self.name}: give the separations at one reference time only.")
        if given and (self.secondary_initial_offsets or self.secondary_semi_major_axis is None):
            raise ValueError(f"{self.name}: separations at a reference time need a secondary "
                             "semi-major axis and no initial offsets.")
        n_offsets = len(given[0]) if given else len(self.secondary_initial_offsets)
        if n_offsets != self.n_observers - 1:
            raise ValueError(
                f"{self.name}: {self.n_observers - 1} secondaries but {n_offsets} initial offsets."
            )

    @property
    def launch_center_s(self) -> float:
        """Time from the simulation start to the middle of the launch window."""
        return TIME_UNTIL_FIRST_TARGET_LAUNCH + (self.n_targets - 1) * TIME_BETWEEN_TARGETS / 2

    @property
    def drift_rate_deg_s(self) -> float:
        """Drift of the secondaries from the main observer (circular mean motions), deg/s."""
        if self.secondary_semi_major_axis is None:
            return 0.0
        return np.degrees(
            np.sqrt(GRAVITATIONAL_PARAMETER / self.secondary_semi_major_axis**3)
            - np.sqrt(GRAVITATIONAL_PARAMETER / OBSERVER_SEMI_MAJOR_AXIS**3)
        )

    @property
    def reference_time_s(self) -> float | None:
        """Time (s since the simulation start) at which the given separations hold, or None when
        the initial offsets are given directly."""
        if self.secondary_separations_at_launch_center is not None:
            return self.launch_center_s
        if self.secondary_separations_at_observation_median is not None:
            if self.n_targets not in OBSERVATION_MEDIAN_S:
                raise RuntimeError(
                    f"{self.name}: no observation median for {self.n_targets} targets yet; enable "
                    "a main-only case with the same number of targets (it runs first)."
                )
            return OBSERVATION_MEDIAN_S[self.n_targets]
        return None

    @property
    def initial_offsets(self) -> list[float]:
        """Initial offsets of the secondaries (deg), given or computed from the separations at the
        reference time (middle of the launch window or median observation epoch)."""
        reference_time_s = self.reference_time_s
        if reference_time_s is None:
            return list(self.secondary_initial_offsets)
        separations = (
            self.secondary_separations_at_launch_center
            if self.secondary_separations_at_launch_center is not None
            else self.secondary_separations_at_observation_median
        )
        return [
            float((separation - self.drift_rate_deg_s * reference_time_s + 180) % 360 - 180)
            for separation in separations
        ]
        if self.secondary_camera not in CAMERAS:
            raise ValueError(f"{self.name}: unknown camera {self.secondary_camera!r}.")

    @property
    def secondary_orbit_km(self) -> float:
        """Semi-major axis of the secondaries' orbit in km (the main one when shared)."""
        return (self.secondary_semi_major_axis or OBSERVER_SEMI_MAJOR_AXIS) / 1000

    @property
    def series(self) -> str:
        """Secondary setup, shared by the cases that only differ in number of observers."""
        return (f"{self.secondary_camera} secondaries at {self.secondary_orbit_km:.3g} km "
                f"({1000 * self.secondary_orbit_km / REFERENCE_RADIUS:.1f} R)")

    @property
    def label(self) -> str:
        """Human-readable identification of the case, used to key multi-case plots."""
        if self.n_observers == 1:
            return f"1 obs. (main only) - {self.n_targets} tgts. - {self.results.n_arcs} arcs"
        return (
            f"{self.n_observers} obs. - {self.series} - {self.n_targets} tgts. - "
            f"{self.results.n_arcs} arcs"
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

if spice.convert_body_name_to_naif_id(SMALL_BODY_NAME) != APOPHIS_NAIF_ID:
    raise ValueError(f"SPICE does not map {SMALL_BODY_NAME} to {APOPHIS_NAIF_ID}, see apophis_ryugu_names.tf.")

# Pole from ecliptic to equatorial J2000 coordinates
pole_direction = spice.compute_rotation_matrix_between_frames("ECLIPJ2000", "J2000", SIM_START) @ np.array([
    np.cos(np.deg2rad(POLE_ECLIPTIC_LATITUDE)) * np.cos(np.deg2rad(POLE_ECLIPTIC_LONGITUDE)),
    np.cos(np.deg2rad(POLE_ECLIPTIC_LATITUDE)) * np.sin(np.deg2rad(POLE_ECLIPTIC_LONGITUDE)),
    np.sin(np.deg2rad(POLE_ECLIPTIC_LATITUDE)),
])
POLE_RIGHT_ASCENSION = float(np.rad2deg(np.arctan2(pole_direction[1], pole_direction[0])) % 360)
POLE_DECLINATION = float(np.rad2deg(np.arcsin(pole_direction[2])))

def run_case(case: CaseDefinition):
    n_observers = case.n_observers
    n_targets = case.n_targets

    CASE_OUTPUT = CASE_STUDY_OUTPUT / (
        f"{SMALL_BODY_NAME}_03_cov_{n_observers:02d}_{n_targets:03d}_{case.name}"
    )
    if not CASE_OUTPUT.exists():
        CASE_OUTPUT.mkdir(parents=True, exist_ok=True)

    print(
        f"Running case {case.name}: {n_observers} observers, {n_targets} targets, "
        f"{case.series}, offsets {case.initial_offsets} deg."
    )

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

    # Uniform rotation about the pole, with the IAU (pole right ascension, declination, prime
    # meridian) parametrisation of the body-fixed frame at SIM_START
    small_body_settings.rotation_model_settings = environment_setup.rotation_model.simple(
        base_frame = global_frame_orientation,
        target_frame = SMALL_BODY_NAME,
        initial_orientation = frame_conversion.inertial_to_body_fixed_rotation_matrix(
            np.deg2rad(POLE_DECLINATION),
            np.deg2rad(POLE_RIGHT_ASCENSION),
            np.deg2rad(PRIME_MERIDIAN_AT_SIM_START),
        ),
        initial_time = SIM_START,
        rotation_rate = 2 * np.pi / ROTATION_PERIOD,
    )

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

    small_body_radius = small_body_settings.gravity_field_settings.reference_radius

    gravitational_parameter = small_body_settings.gravity_field_settings.gravitational_parameter

    small_body_settings.shape_settings = environment_setup.shape.spherical(
        radius = small_body_radius
    )

    # Observer settings
    camera_per_observer = {
        observer: PRIMARY_CAMERA if i == 0 else CAMERAS[case.secondary_camera]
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

        # The main observer has offset 0. With e = 0 the true anomaly below is the argument of
        # latitude minus the main orbit's argument of periapsis, so offsets are measured along
        # the orbit from the main observer in both geometries.
        offset = 0.0 if i == 0 else case.initial_offsets[i - 1]
        on_main_orbit = i == 0 or case.secondary_semi_major_axis is None
        observer_initial_states[observer] = keplerian_to_cartesian_elementwise(
            semi_major_axis=(
                OBSERVER_SEMI_MAJOR_AXIS if on_main_orbit else case.secondary_semi_major_axis
            ), # m
            eccentricity=OBSERVER_ECCENTRICITY if on_main_orbit else 0.0,
            inclination=np.deg2rad(OBSERVER_INCLINATION), # rad
            argument_of_periapsis=np.deg2rad(OBSERVER_ARGUMENT_OF_PERIAPSIS), # rad
            longitude_of_ascending_node=np.deg2rad(OBSERVER_LONGITUDE_OF_ASCENDING_NODE), # rad
            true_anomaly=np.deg2rad(OBSERVER_FIRST_TRUE_ANOMALY + offset), # rad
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
        speed_mean=TARGET_MEAN_LAUNCH_SPEED * escape_velocity, # m/s
        speed_std=TARGET_STD_LAUNCH_SPEED * escape_velocity, # m/s
        speed_min=TARGET_MINIMUM_LAUNCH_SPEED * escape_velocity, # m/s
        speed_max=TARGET_MAXIMUM_LAUNCH_SPEED * escape_velocity, # m/s
        flight_path_angle_range=(30, 90), # degrees
        seed=SEED+2,
        first_obs_visible=True,
        sensor_size=[camera["sensor_size"] for camera in camera_per_observer.values()],
        list_of_observers=[bodies.get(observer) for observer in observer_list],
        initial_times=list(target_initial_times.values()),
        visible_to_first_observer_only=VISIBLE_TO_MAIN_OBSERVER_ONLY,
        minimum_visible_duration=(
            MIN_VISIBLE_DURATION_MARGIN * MIN_NUMBER_OF_OBSERVATIONS * TIME_BETWEEN_OBSERVATIONS
        ),
    ))}

    # Angle between each launch point and the main observer at launch
    case.launch_angles = np.array([
        np.rad2deg(np.arccos(np.clip(np.dot(
            target_initial_states[target][:3] / np.linalg.norm(target_initial_states[target][:3]),
            main_position / np.linalg.norm(main_position),
        ), -1.0, 1.0)))
        for target, main_position in (
            (
                target,
                bodies.get(observer_list[0]).ephemeris.cartesian_position(
                    target_initial_times[target]
                ),
            )
            for target in target_list
        )
    ])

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
        initial_time_step=100.0,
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
        optical_target_acceleration_settings=optical_target_acceleration_settings,
        observer_observations=(
            [(observer_list[0], observer_list[1:])]
            if case.main_observes_secondaries and n_observers > 1 else ()
        ),
    )

    state_history_per_body = camera_pixels_simulator.state_history_per_body

    # Angle between the main observer and each secondary, seen from the asteroid centre
    main_history = state_history_per_body[observer_list[0]]
    case.separation_history = {}
    for observer in observer_list[1:]:
        secondary_history = state_history_per_body[observer]
        epochs = np.array(sorted(set(main_history) & set(secondary_history)))
        main_positions = np.array([main_history[epoch][:3] for epoch in epochs])
        secondary_positions = np.array([secondary_history[epoch][:3] for epoch in epochs])
        cosines = np.sum(main_positions * secondary_positions, axis=1) / (
            np.linalg.norm(main_positions, axis=1) * np.linalg.norm(secondary_positions, axis=1)
        )
        case.separation_history[observer] = (
            np.array([float(epoch) for epoch in epochs]) - float(SIM_START),
            np.rad2deg(np.arccos(np.clip(cosines, -1.0, 1.0))),
        )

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
    # observer's position observations, so those are re-weighted last. It also matches the observed
    # end of the main -> secondary links, so the main observer comes last: those links then get the
    # weight of the main observer's camera, which took them.
    for observer, camera in reversed(camera_per_observer.items()):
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
        known_observers=frozenset(observer_list),
    )
    case.main_to_secondary_epochs = {observer: [] for observer in observer_list[1:]}
    for arc in optical_observations_manager.observer_arcs_info:
        for observation_set in arc.observation_sets:
            case.main_to_secondary_epochs[arc.observed_body].extend(
                float(epoch) - float(SIM_START) for epoch in observation_set.observation_times
            )
    case.main_to_secondary_epochs = {
        observer: np.array(sorted(set(epochs)))
        for observer, epochs in case.main_to_secondary_epochs.items()
    }
    print("Main observer observes the secondaries at: " + ", ".join(
        f"{observer} {len(epochs)} epochs" for observer, epochs in case.main_to_secondary_epochs.items()
    ))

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

    print(
        f"{optical_observations_manager.number_of_arcs} arcs, "
        f"{sum(arc.number_of_observations for arc in optical_observations_manager)} pixel "
        f"observations. Launch angle from the closest observer: "
        f"median {np.median(case.launch_angles):.1f} deg, max {case.launch_angles.max():.1f} deg."
    )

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

    # Per-arc data on the true trajectory, at the epochs where the arc was actually observed
    case.arc_data = []
    observation_altitudes = []
    for arc_id, arc in optical_observations_manager.full_arc_dict.items():
        times_per_observer: dict[str, set[float]] = {}
        for observation_set in arc.observation_sets:
            receiver = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            times_per_observer.setdefault(receiver, set()).update(
                float(epoch) for epoch in observation_set.observation_times
            )
        observation_times = np.array(sorted(set().union(*times_per_observer.values())))
        main_times = times_per_observer.get(observer_list[0], set())
        secondary_times = set().union(*(
            times for observer, times in times_per_observer.items()
            if observer != observer_list[0]
        ))
        target_ephemeris = bodies.get(arc.observed_body).ephemeris
        altitudes = np.array([
            np.linalg.norm(target_ephemeris.cartesian_position(epoch)) - small_body_radius
            for epoch in observation_times
        ])
        observation_altitudes.append(altitudes)
        keplerian_elements = cartesian_to_keplerian(
            true_arc_initial_states[arc_id], gravitational_parameter
        )
        semi_major_axis, eccentricity = keplerian_elements[0], keplerian_elements[1]
        case.arc_data.append({
            "arc_id": arc_id,
            "observed_body": arc.observed_body,
            "duration_s": arc.arc_end_time - arc.arc_start_time,
            "n_epochs": len(observation_times),
            "n_epochs_main": len(main_times),
            "n_epochs_secondaries": len(secondary_times),
            "n_epochs_shared_with_main": len(main_times & secondary_times),
            "fraction_of_trajectory": percentage_of_arc_observed[arc_id],
            "min_altitude_m": altitudes.min(),
            "median_altitude_m": float(np.median(altitudes)),
            "max_altitude_m": altitudes.max(),
            "apoapsis_altitude_m": (
                semi_major_axis * (1.0 + eccentricity) - small_body_radius
                if eccentricity < 1.0 else np.nan
            ),
            "eccentricity": eccentricity,
            "start_speed_cm_s": np.linalg.norm(true_arc_initial_states[arc_id][3:]) * 100,
        })
    case.observation_altitudes = np.concatenate(observation_altitudes)
    write_csv(CASE_OUTPUT / "arc_data.csv", case.arc_data)

    # Unique epochs at which the main observer observes any target (a set, so an epoch shared by
    # several targets counts once). They are the same in every case, as launches are only accepted
    # if the main observer sees them.
    main_epochs: set[float] = set()
    for arc in optical_observations_manager.full_arc_dict.values():
        for observation_set in arc.observation_sets:
            receiver = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            if receiver == observer_list[0]:
                main_epochs.update(float(epoch) for epoch in observation_set.observation_times)
    case.main_observation_epochs = np.array(sorted(main_epochs)) - float(SIM_START)
    median_s = float(np.median(case.main_observation_epochs))
    if n_observers == 1:
        OBSERVATION_MEDIAN_S[n_targets] = median_s
    elif n_targets in OBSERVATION_MEDIAN_S and not np.isclose(
        median_s, OBSERVATION_MEDIAN_S[n_targets], atol=1.0
    ):
        print(f"WARNING {case.name}: median main observation epoch {median_s / 3600:.3f} h differs "
              f"from the main-only case ({OBSERVATION_MEDIAN_S[n_targets] / 3600:.3f} h).")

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
        save_design_matrix=False,
    )

    print(f"Running covariance analysis for case {case}")
    covariance_output = covariance_estimator.compute_covariance(covariance_input)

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
# ## Run the cases. Main-only cases first: they set the observation median used by the others.
cases = sorted(cases, key=lambda case: case.n_observers > 1)
for case in cases:
    if case.secondary_separations_at_observation_median is not None and case.n_targets not in {
        other.n_targets for other in cases if other.n_observers == 1
    }:
        raise RuntimeError(f"{case.name} needs a main-only case with {case.n_targets} targets.")
for case in cases:
    run_case(case)
    gc.collect()
    libc.malloc_trim(0)

# %%
# Multi-case analysis
def sort_key(case: CaseDefinition):
    """Main-only case first, then grouped by secondary setup and number of observers."""
    return (case.n_observers > 1, case.secondary_camera, case.secondary_orbit_km, case.n_observers)

main_only_cases = [case for case in cases if case.n_observers == 1]
# Test (Claude): the DCAM3 variants with a lower noise only enter the noise comparison below
NOISE_VARIANT_CAMERAS = {"DCAM3_0.5px", "DCAM3_0.1px"}
# All secondary setups of the run enter the noise comparison (Bennu_04.py lists them by their km)
NOISE_COMPARISON_SERIES = tuple(sorted({case.series for case in cases if case.n_observers > 1}))
# Test (Claude): secondary distances of the main comparison; the others only enter the distance sweep
MAIN_SECONDARY_ORBITS_KM = {case.secondary_orbit_km for case in cases}  # all orbits of the run
main_cases = [
    case for case in cases
    if case.n_observers == 1 or (
        case.secondary_camera not in NOISE_VARIANT_CAMERAS
        and case.secondary_orbit_km in MAIN_SECONDARY_ORBITS_KM
    )
]
series_names = sorted({case.series for case in main_cases if case.n_observers > 1})

def get_snr_inputs(cases_per_key: dict) -> tuple[dict, dict, dict]:
    return (
        {key: case.results.covariance_indices for key, case in cases_per_key.items()},
        {key: case.results.covariance.formal_errors for key, case in cases_per_key.items()},
        {
            key: get_snr_signal_values(
                case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME],
                case.results.truth_parameters,
            )
            for key, case in cases_per_key.items()
        },
    )

## SNR against degree: all cases, and per secondary camera (main-only case in each)
for camera in [None, *sorted({case.secondary_camera for case in cases if case.n_observers > 1})]:
    selected_cases = sorted(
        (
            case for case in (main_cases if camera is None else cases)
            if camera is None or case.n_observers == 1 or case.secondary_camera == camera
        ),
        key=sort_key,
    )
    indices, formal_errors, signals = get_snr_inputs({case.label: case for case in selected_cases})
    fig, ax = plot_spherical_harmonics_SNR(
        indices,
        formal_errors,
        truth_parameters=signals,
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE,
    )
    file_suffix = "all_cases" if camera is None else f"{camera}_secondaries"
    fig.savefig(CASE_STUDY_OUTPUT / f"formal_SNR_spherical_harmonics_{file_suffix}.svg", dpi=300)

## SNR of single coefficients against the number of observers, one line per secondary setup.
## The main-only case is the first point of every line.
cases_per_key = {}
for series in series_names:
    for case in main_only_cases:
        cases_per_key[(1, series)] = case
    for case in main_cases:
        if case.n_observers > 1 and case.series == series:
            cases_per_key[(case.n_observers, series)] = case

for degree in (2, 10, 15, 20):
    indices, formal_errors, signals = get_snr_inputs(cases_per_key)
    fig, ax = plot_coefficient_SNR_per_case_parameter(
        indices,
        formal_errors,
        truth_parameters=signals,
        central_body_name=SMALL_BODY_NAME,
        parameter_label="Number of observers",
        coefficient=("cosine", degree, 0),
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE,
    )
    fig.savefig(CASE_STUDY_OUTPUT / f"formal_SNR_C{degree}_0_per_number_of_observers.svg", dpi=300)

## Test (Claude): lower noise of the close DCAM3 camera, against the 1 px DCAM3 and the ASTERIA
## secondaries, when the run holds these setups
noise_series = [s for s in NOISE_COMPARISON_SERIES if any(c.series == s for c in cases if c.n_observers > 1)]
if any(case.secondary_camera in NOISE_VARIANT_CAMERAS for case in cases if case.n_observers > 1):
    noise_cases_per_key = {
        (case.n_observers if case.n_observers > 1 else 1, series): case
        for series in noise_series
        for case in [*main_only_cases, *(c for c in cases if c.n_observers > 1 and c.series == series)]
    }
    for degree in (2, 10, 15, 20):
        indices, formal_errors, signals = get_snr_inputs(noise_cases_per_key)
        fig, ax = plot_coefficient_SNR_per_case_parameter(
            indices,
            formal_errors,
            truth_parameters=signals,
            central_body_name=SMALL_BODY_NAME,
            parameter_label="Number of observers",
            coefficient=("cosine", degree, 0),
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
        )
        fig.savefig(
            CASE_STUDY_OUTPUT / f"noise_comparison_formal_SNR_C{degree}_0_per_number_of_observers.svg",
            dpi=300,
        )
    noise_cases = sorted(
        (case for case in cases if case.n_observers == 1 or case.series in noise_series), key=sort_key
    )
    indices, formal_errors, signals = get_snr_inputs({case.label: case for case in noise_cases})
    fig, ax = plot_spherical_harmonics_SNR(
        indices,
        formal_errors,
        truth_parameters=signals,
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE,
    )
    fig.savefig(CASE_STUDY_OUTPUT / "noise_comparison_formal_SNR_spherical_harmonics.svg", dpi=300)

## Test (Claude): distance sweep of the secondaries, per camera with at least three distances
sweep_cases = {}  # camera -> {secondary orbit km: case}, cases with two secondaries
for case in cases:
    if case.n_observers == 3 and case.secondary_camera not in NOISE_VARIANT_CAMERAS:
        sweep_cases.setdefault(case.secondary_camera, {})[case.secondary_orbit_km] = case
sweep_cases = {camera: per_km for camera, per_km in sweep_cases.items() if len(per_km) >= 3}
for camera, per_km in sweep_cases.items():
    cases_per_key = {(km, f"{camera}, 2 secondaries"): case for km, case in per_km.items()}
    for degree in (2, 10, 15, 20):
        indices, formal_errors, signals = get_snr_inputs(cases_per_key)
        fig, ax = plot_coefficient_SNR_per_case_parameter(
            indices,
            formal_errors,
            truth_parameters=signals,
            central_body_name=SMALL_BODY_NAME,
            parameter_label="Secondary semi-major axis [km]",
            coefficient=("cosine", degree, 0),
            maximum_degree=MAX_DEGREE_TO_ESTIMATE,
            maximum_order=MAX_ORDER_TO_ESTIMATE,
        )
        fig.savefig(
            CASE_STUDY_OUTPUT / f"distance_sweep_{camera}_formal_SNR_C{degree}_0_per_secondary_orbit.svg",
            dpi=300,
        )
    indices, formal_errors, signals = get_snr_inputs(
        {case.label: case for case in [*main_only_cases, *(per_km[km] for km in sorted(per_km))]}
    )
    fig, ax = plot_spherical_harmonics_SNR(
        indices,
        formal_errors,
        truth_parameters=signals,
        central_body_name=SMALL_BODY_NAME,
        maximum_degree=MAX_DEGREE_TO_ESTIMATE,
        maximum_order=MAX_ORDER_TO_ESTIMATE,
    )
    fig.savefig(CASE_STUDY_OUTPUT / f"distance_sweep_{camera}_formal_SNR_spherical_harmonics.svg", dpi=300)

## Angular separation between the main observer and each secondary against time. The geometry only
## depends on the secondary orbit and its initial offset (not on the camera), so secondaries with
## the same orbit and offset are one line, labelled with the cases that share it.
separation_lines = {}  # (secondary orbit km, initial offset deg) -> (elapsed, separation, cases)
for case in sorted(cases, key=sort_key):
    for (observer, (elapsed, separation)), offset in zip(
        (case.separation_history or {}).items(), case.initial_offsets
    ):
        key = (case.secondary_orbit_km, round(offset, 1))
        separation_lines.setdefault(key, (elapsed, separation, []))[2].append(case.name)
fig, ax = plt.subplots(figsize=(9, 5), dpi=300, constrained_layout=True)
for (orbit_km, offset), (elapsed, separation, case_names) in sorted(separation_lines.items()):
    orbit = "main orbit" if orbit_km == OBSERVER_SEMI_MAJOR_AXIS / 1000 else f"{orbit_km:g} km circular"
    ax.plot(elapsed / 3600, separation, label=f"{orbit}, start {offset:+.1f} deg ({', '.join(case_names)})")
launch_center_h = max(case.launch_center_s for case in cases) / 3600
ax.axvline(launch_center_h, color="black", linestyle=":", label="middle of the launch window")
for n_targets, median_s in sorted(OBSERVATION_MEDIAN_S.items()):
    ax.axvline(median_s / 3600, color="black", linestyle="--",
               label=f"median observation epoch of the main observer ({n_targets} targets)")
ax.set_xlabel("Time since simulation start [h]")
ax.set_ylabel("Angle between main and secondary observer [deg]")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=7)
fig.savefig(CASE_STUDY_OUTPUT / "observer_separation_per_case.svg", dpi=300)

## Tables for the report: SNR per degree (same quantity as the SNR plots) and per-case summary
snr_rows = []
summary_rows = []
for case in sorted(cases, key=sort_key):
    case_description = {
        "case": case.name,
        "n_observers": case.n_observers,
        "secondary_camera": case.secondary_camera if case.n_observers > 1 else "",
        "secondary_orbit_km": case.secondary_orbit_km if case.n_observers > 1 else "",
        "secondary_initial_offsets_deg": " ".join(
            f"{offset:.1f}" for offset in case.initial_offsets
        ),
    }
    harmonic_block = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    signal_zonal, signal_tess_sect = get_harmonic_magnitudes_per_degree(
        get_snr_signal_values(harmonic_block, case.results.truth_parameters), harmonic_block
    )
    noise_zonal, noise_tess_sect = get_harmonic_magnitudes_per_degree(
        case.results.covariance.formal_errors, harmonic_block
    )
    for degree_index, degree in enumerate(range(2, harmonic_block.maximum_degree + 1)):
        snr_rows.append({
            **case_description,
            "degree": degree,
            "zonal_SNR": abs(signal_zonal[degree_index] / noise_zonal[degree_index]),
            "tesseral_sectoral_SNR": abs(
                signal_tess_sect[degree_index] / noise_tess_sect[degree_index]
            ),
        })
    separations = np.concatenate(
        [separation for _, separation in case.separation_history.values()]
    ) if case.separation_history else np.array([np.nan])
    # Same, but only at the main observer's unique observation epochs
    separations_at_observations = np.concatenate([
        np.interp(case.main_observation_epochs, elapsed, separation)
        for elapsed, separation in case.separation_history.values()
    ]) if case.separation_history else np.array([np.nan])
    epochs_h = case.main_observation_epochs / 3600
    epochs_main = sum(row["n_epochs_main"] for row in case.arc_data)
    epochs_shared = sum(row["n_epochs_shared_with_main"] for row in case.arc_data)
    summary_rows.append({
        **case_description,
        "n_arcs": case.results.n_arcs,
        "n_pixel_epochs": len(case.observation_altitudes),
        "n_epochs_main": epochs_main,
        "n_epochs_secondaries": sum(row["n_epochs_secondaries"] for row in case.arc_data),
        "n_epochs_shared_with_main": epochs_shared,
        "fraction_main_epochs_shared": epochs_shared / epochs_main if epochs_main else np.nan,
        "arcs_with_shared_epochs": sum(
            row["n_epochs_shared_with_main"] > 0 for row in case.arc_data
        ),
        "separation_min_deg": np.nanmin(separations),
        "separation_mean_deg": np.nanmean(separations),
        "separation_max_deg": np.nanmax(separations),
        "separation_at_observations_min_deg": np.nanmin(separations_at_observations),
        "separation_at_observations_mean_deg": np.nanmean(separations_at_observations),
        "separation_at_observations_max_deg": np.nanmax(separations_at_observations),
        "n_unique_main_epochs": len(epochs_h),
        "main_epoch_first_h": epochs_h.min(),
        "main_epoch_p05_h": np.percentile(epochs_h, 5),
        "main_epoch_median_h": np.median(epochs_h),
        "main_epoch_p95_h": np.percentile(epochs_h, 95),
        "main_epoch_last_h": epochs_h.max(),
        "reference_time_h": (
            case.reference_time_s / 3600 if case.reference_time_s is not None else np.nan
        ),
        "launch_angle_p95_deg": np.percentile(case.launch_angles, 95),
        "observation_altitude_median_m": np.median(case.observation_altitudes),
        "main_observes_secondaries": case.main_observes_secondaries,
        "n_main_to_secondary_epochs": sum(
            len(epochs) for epochs in case.main_to_secondary_epochs.values()
        ),
    })
write_csv(CASE_STUDY_OUTPUT / "formal_SNR_per_degree_per_case.csv", snr_rows)
write_csv(CASE_STUDY_OUTPUT / "case_summary.csv", summary_rows)
for row in summary_rows:
    print(row)

## Numbers quoted in the report, written to summary.txt (Claude)
summary = Summary(CASE_STUDY_OUTPUT / "summary.txt")

# Quantities that do not scale with the size of the body, next to the ones of Bennu
heliocentric_distance = {
    body: [
        float(np.linalg.norm(spice.get_body_cartesian_position_at_epoch(body, "Sun", "J2000", "NONE", epoch)))
        for epoch in (SIM_START, SIM_START + SIM_MIN_DURATION)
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
scaling = get_body_scaling(
    GRAVITATIONAL_PARAMETER, REFERENCE_RADIUS, ROTATION_PERIOD, POLE_RIGHT_ASCENSION,
    POLE_DECLINATION, OBSERVER_SEMI_MAJOR_AXIS, heliocentric_distance=heliocentric_distance[SMALL_BODY_NAME][0],
    **scaling_settings,
)
bennu_scaling = get_body_scaling(
    BENNU_GRAVITATIONAL_PARAMETER, BENNU_REFERENCE_RADIUS, BENNU_ROTATION_PERIOD,
    BENNU_POLE_RIGHT_ASCENSION, BENNU_POLE_DECLINATION, BENNU_OBSERVER_SEMI_MAJOR_AXIS,
    heliocentric_distance=heliocentric_distance["Bennu"][0], **scaling_settings,
)
summary.add(f"=== {SMALL_BODY_NAME} against Bennu (at SIM_START)")
summary.add(
    f"Pole RA/Dec (J2000) {POLE_RIGHT_ASCENSION:.2f}/{POLE_DECLINATION:.2f} deg, from ecliptic "
    f"longitude/latitude {POLE_ECLIPTIC_LONGITUDE:g}/{POLE_ECLIPTIC_LATITUDE:g} deg; rotation period "
    f"{ROTATION_PERIOD / 3600:.4g} h (Bennu {BENNU_ROTATION_PERIOD / 3600:.4g} h)"
)
summary.add(
    "Heliocentric distance over the simulation (AU): "
    + ", ".join(f"{body} {distances[0] / 1.495978707e11:.4f}-{distances[1] / 1.495978707e11:.4f}"
                for body, distances in heliocentric_distance.items())
)
summary.add(
    f"Launch speed (m/s): mean {TARGET_MEAN_LAUNCH_SPEED * scaling['escape_velocity']:.4f}, std "
    f"{TARGET_STD_LAUNCH_SPEED * scaling['escape_velocity']:.4f}, range "
    f"{TARGET_MINIMUM_LAUNCH_SPEED * scaling['escape_velocity']:.4f}-"
    f"{TARGET_MAXIMUM_LAUNCH_SPEED * scaling['escape_velocity']:.4f}"
)
for line in describe_body_scaling(SMALL_BODY_NAME, scaling, "Bennu", bennu_scaling):
    summary.add(line)

snr = {}
for case in cases:
    harmonic_block = case.results.covariance_indices.harmonic_blocks[SMALL_BODY_NAME]
    snr[case.name] = formal_snr_per_degree(
        harmonic_block,
        get_snr_signal_values(harmonic_block, case.results.truth_parameters),
        case.results.covariance.formal_errors,
    )
summary.add("=== Camera and orbit geometry")
for name, camera in CAMERAS.items():
    summary.add(describe_camera(name, camera))
for name in NOISE_VARIANT_CAMERAS | {"DCAM3"}:
    ratio = (CAMERAS[name]["noise_std"] * CAMERAS[name]["pixel_size"] / CAMERAS[name]["focal_length"]) / (
        PRIMARY_CAMERA["noise_std"] * PRIMARY_CAMERA["pixel_size"] / PRIMARY_CAMERA["focal_length"])
    summary.add(f"{name} angular sigma / ASTERIA angular sigma: {ratio:.1f}")
period_main = 2 * np.pi * np.sqrt(OBSERVER_SEMI_MAJOR_AXIS**3 / GRAVITATIONAL_PARAMETER)
for semi_major_axis in sorted({OBSERVER_SEMI_MAJOR_AXIS, *(1000 * c.secondary_orbit_km for c in cases)}):
    period = 2 * np.pi * np.sqrt(semi_major_axis**3 / GRAVITATIONAL_PARAMETER)
    line = (f"a = {semi_major_axis:.0f} m ({semi_major_axis / REFERENCE_RADIUS:.2f} R): period {period / 3600:.1f} h = {period / 86400:.2f} d, disc "
            f"angular diameter {2 * np.degrees(np.arcsin(REFERENCE_RADIUS / semi_major_axis)):.1f} deg")
    if semi_major_axis != OBSERVER_SEMI_MAJOR_AXIS:  # circular approximation of the main orbit
        line += (f", relative drift to the main orbit {360 * 86400 * (1 / period - 1 / period_main):.1f} deg "
                 f"in 24 h, synodic period {1 / (1 / period - 1 / period_main) / 3600:.1f} h")
    summary.add(line)
narrow_half_fov = np.arctan(
    min(PRIMARY_CAMERA["sensor_size"]) * PRIMARY_CAMERA["pixel_size"] / 2 / PRIMARY_CAMERA["focal_length"]
)
summary.add(f"ASTERIA narrow side fits the whole disc beyond {REFERENCE_RADIUS / np.sin(narrow_half_fov) / 1000:.2f} km")
for name in ("ASTERIA", "DCAM3"):
    half_fov = np.arctan(
        min(CAMERAS[name]["sensor_size"]) * CAMERAS[name]["pixel_size"] / 2 / CAMERAS[name]["focal_length"]
    )
    summary.add(f"{name}: the disc covers 80 % of the narrow side of the field of view at "
                f"{REFERENCE_RADIUS / np.sin(0.8 * half_fov):.0f} m")
summary.add("=== Observation epochs of the main observer (unique epochs, h since the simulation start)")
for row in summary_rows:
    if row["n_observers"] == 1:
        case = next(case for case in cases if case.name == row["case"])
        summary.add(
            f"{row['case']} ({case.n_targets} targets): {row['n_unique_main_epochs']} unique epochs, first "
            f"{row['main_epoch_first_h']:.2f}, 5 % {row['main_epoch_p05_h']:.2f}, median "
            f"{row['main_epoch_median_h']:.2f}, 95 % {row['main_epoch_p95_h']:.2f}, last "
            f"{row['main_epoch_last_h']:.2f}; last launch "
            f"{(TIME_UNTIL_FIRST_TARGET_LAUNCH + (case.n_targets - 1) * TIME_BETWEEN_TARGETS) / 3600:.2f} h"
        )
for row in summary_rows:
    if not np.isnan(row["reference_time_h"]):
        summary.add(f"{row['case']}: separations set at {row['reference_time_h']:.2f} h -> initial offsets "
                    f"{row['secondary_initial_offsets_deg']} deg")
summary.add("=== Hop altitudes of the main-only cases (true trajectories, altitude above R)")
for case in cases:
    if case.n_observers != 1:
        continue
    max_altitudes = np.array([row["max_altitude_m"] for row in case.arc_data])
    apoapsis_altitudes = np.array([row["apoapsis_altitude_m"] for row in case.arc_data], dtype=float)
    bound = apoapsis_altitudes[~np.isnan(apoapsis_altitudes)]
    summary.add(
        f"{case.name}: max observed altitude per arc p95 {np.percentile(max_altitudes, 95):.0f} m "
        f"({np.percentile(max_altitudes, 95) / REFERENCE_RADIUS:.2f} R), max {max_altitudes.max():.0f} m "
        f"({max_altitudes.max() / REFERENCE_RADIUS:.2f} R); apoapsis altitude ({len(bound)} of "
        f"{len(apoapsis_altitudes)} arcs bound) p99 {np.percentile(bound, 99):.0f} m "
        f"({np.percentile(bound, 99) / REFERENCE_RADIUS:.2f} R), max {bound.max():.0f} m "
        f"({bound.max() / REFERENCE_RADIUS:.2f} R)"
    )
summary.add("=== Cases")
for row in summary_rows:
    values = snr[row["case"]]
    summary.add(
        f"{row['case']} {row['secondary_camera'] or 'main only'} {row['secondary_orbit_km'] or '-'} km, "
        f"obs {row['n_observers']}, arcs {row['n_arcs']}, epochs {row['n_pixel_epochs']}, shared "
        f"{100 * row['fraction_main_epochs_shared']:.1f} %, separation {row['separation_min_deg']:.1f}/"
        f"{row['separation_mean_deg']:.1f}/{row['separation_max_deg']:.1f} deg (whole simulation), "
        f"{row['separation_at_observations_min_deg']:.1f}/{row['separation_at_observations_mean_deg']:.1f}/"
        f"{row['separation_at_observations_max_deg']:.1f} deg (at the main observation epochs), "
        f"offsets {row['secondary_initial_offsets_deg'] or '-'} deg, median altitude "
        f"{row['observation_altitude_median_m']:.1f} m; C2,0/C10,0/C15,0/C20,0 "
        + "/".join(f"{values[d][ZONAL]:.4g}" for d in (2, 10, 15, 20))
        + f", tess/sect deg 20 {values[20][TESSERAL_SECTORAL]:.2f}"
    )
summary.add("=== Main observer observing the secondaries (h since the simulation start)")
for case in sorted(cases, key=sort_key):
    if case.n_observers == 1:
        continue
    summary.add(f"{case.name}: main observes secondaries {case.main_observes_secondaries}")
    for observer, epochs in case.main_to_secondary_epochs.items():
        if len(epochs) == 0:
            summary.add(f"  {observer}: no epochs")
            continue
        # Passes: runs of epochs without a gap longer than the arc-splitting threshold
        n_passes = 1 + int(np.sum(np.diff(epochs) > 5 * TIME_BETWEEN_OBSERVATIONS))
        elapsed, separation = case.separation_history[observer]
        separation_at_epochs = np.interp(epochs, elapsed, separation)
        summary.add(
            f"  {observer}: {len(epochs)} epochs in {n_passes} passes, first {epochs[0] / 3600:.2f}, "
            f"last {epochs[-1] / 3600:.2f}; separation at these epochs "
            f"{separation_at_epochs.min():.1f}-{separation_at_epochs.max():.1f} deg"
        )
summary.add("=== Comparisons")
COMPARISONS = {  # label: (case, reference); Bennu_04.py labels, the missing cases are skipped
    "1->2 observers ASTERIA main orbit": ("case_02", "case_01"),
    "1->2 observers DCAM3 0.5 px low orbit": ("case_10", "case_01"),
    "2->3 observers DCAM3 0.5 px low orbit": ("case_11", "case_10"),
    "ASTERIA 3.25 km vs 4 km, 1 secondary": ("case_06", "case_02"),
    "ASTERIA 3.25 km vs 4 km, 2 secondaries": ("case_07", "case_03"),
    "DCAM3 1.5 km vs 4 km, 1 secondary": ("case_08", "case_04"),
    "DCAM3 1.5 km vs 4 km, 2 secondaries": ("case_09", "case_05"),
    "2 ASTERIA 4 km vs 2 DCAM3 1.5 km": ("case_03", "case_09"),
    "2 ASTERIA 4 km vs 2 DCAM3 4 km": ("case_03", "case_05"),
    "2->3 observers DCAM3 4 km": ("case_05", "case_04"),
    "2->3 observers DCAM3 1.5 km": ("case_09", "case_08"),
    "2->3 observers ASTERIA main orbit": ("case_03", "case_02"),
    "DCAM3 0.5 px vs 1 px, 1 secondary": ("case_10", "case_08"),
    "DCAM3 0.5 px vs 1 px, 2 secondaries": ("case_11", "case_09"),
    "DCAM3 0.1 px vs 1 px, 1 secondary": ("case_12", "case_08"),
    "DCAM3 0.1 px vs 1 px, 2 secondaries": ("case_13", "case_09"),
    "1 DCAM3 0.5 px vs 2 DCAM3 1 px": ("case_10", "case_09"),
    "1 DCAM3 0.1 px vs 2 DCAM3 1 px": ("case_12", "case_09"),
    **{f"{case} vs {reference} (ASTERIA on the main orbit)": (case, reference)
       for case in ("case_10", "case_11", "case_12", "case_13") for reference in ("case_02", "case_03")},
}
for label, (case, reference) in COMPARISONS.items():
    if case not in snr or reference not in snr:
        continue
    a, b = snr[case], snr[reference]
    summary.add(
        f"{label}: {describe_gain(a, b)}; C2,0 {100 * (a[2][ZONAL] / b[2][ZONAL] - 1):+.0f} %, "
        f"C20,0 {100 * (a[20][ZONAL] / b[20][ZONAL] - 1):+.0f} %, zonal crossing degree "
        f"{crossing_degree(a, b, ZONAL)}, tesseral crossing degree {crossing_degree(a, b, TESSERAL_SECTORAL)}"
    )
summary.add("=== Distance sweep of the secondaries (two secondaries)")
rows_per_case = {row["case"]: row for row in summary_rows}
for camera, per_km in sweep_cases.items():
    for km, case in sorted(per_km.items()):
        values, row = snr[case.name], rows_per_case[case.name]
        summary.add(
            f"{camera} {km:g} km ({case.name}): shared {100 * row['fraction_main_epochs_shared']:.1f} %, "
            f"separation {row['separation_min_deg']:.1f}/{row['separation_mean_deg']:.1f}/"
            f"{row['separation_max_deg']:.1f} deg (whole simulation), "
            f"{row['separation_at_observations_min_deg']:.1f}/{row['separation_at_observations_mean_deg']:.1f}/"
            f"{row['separation_at_observations_max_deg']:.1f} deg (at the main observation epochs); "
            "C2,0/C10,0/C15,0/C20,0 "
            + "/".join(f"{values[d][ZONAL]:.4g}" for d in (2, 10, 15, 20))
            + ", tess/sect deg 2/10/20 " + "/".join(f"{values[d][TESSERAL_SECTORAL]:.3g}" for d in (2, 10, 20))
        )
    per_km_snr = {km: snr[case.name] for km, case in per_km.items()}
    for kind, name in ((ZONAL, "zonal"), (TESSERAL_SECTORAL, "tess/sect")):
        best = best_per_degree(per_km_snr, kind)
        summary.add(f"{camera} best secondary distance per degree ({name}, deg {min(best)}-{max(best)}): "
                    + " ".join(f"{km:g}" for km in best.values()))
    for reference_km in (1.5, 4.0):
        if reference_km in per_km_snr:
            for km in sorted(per_km_snr):
                if km != reference_km:
                    summary.add(f"{camera} {km:g} vs {reference_km:g} km: "
                                + describe_gain(per_km_snr[km], per_km_snr[reference_km]))
if "case_09" in snr and "case_05" in snr:
    summary.add("DCAM3 1.5 vs 4 km, 2 secondaries, zonal degrees 3-8: " + " ".join(
        f"{d}:{snr['case_09'][d][ZONAL] / snr['case_05'][d][ZONAL]:.2f}" for d in range(3, 9)))
summary.save()

## Observations shared between the main observer and the secondaries, per case
fig, ax = plt.subplots(figsize=(9, 5), dpi=300, constrained_layout=True)
multi_rows = [row for row in summary_rows if row["n_observers"] > 1]
ax.bar(
    range(len(multi_rows)),
    [row["fraction_main_epochs_shared"] for row in multi_rows],
)
ax.set_xticks(
    range(len(multi_rows)),
    [
        f"{row['n_observers']} obs.\n{row['secondary_camera']}\n{row['secondary_orbit_km']:g} km"
        for row in multi_rows
    ],
    fontsize=8,
)
ax.set_ylabel("Fraction of main observer epochs\nalso seen by a secondary [-]")
ax.grid(True, axis="y", alpha=0.3)
fig.savefig(CASE_STUDY_OUTPUT / "shared_epochs_per_case.svg", dpi=300)

# %%
run_time = time() - start_time
print(f"Total run time: {run_time/60:.2f} minutes")

# %%
