"""Numbers derived from the formal SNR of several cases of a case study.

The case-study scripts use these to write the numbers quoted in the report (gains between cases,
degree ranges, best setups) to a `summary.txt` next to their other outputs, computed from the
cases they just ran.
"""
import math
from pathlib import Path

import numpy as np

from ASGARD.data_processing.data_handling import (
    HarmonicBlockIndices,
    get_harmonic_magnitudes_per_degree,
)

# degree -> (zonal SNR, tesseral/sectoral RMS SNR)
SNRPerDegree = dict[int, tuple[float, float]]
ZONAL = 0
TESSERAL_SECTORAL = 1
KIND_NAMES = {ZONAL: "zonal", TESSERAL_SECTORAL: "tesseral/sectoral"}


class Summary:
    """Lines of a case study summary, printed as they are added and saved to a text file."""

    def __init__(self, path: Path):
        self.path = path
        self.lines: list[str] = []

    def add(self, line: str = "") -> None:
        print(line)
        self.lines.append(line)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n")


def formal_snr_per_degree(
    harmonic_block: HarmonicBlockIndices,
    signal: np.ndarray,
    formal_errors: np.ndarray,
) -> SNRPerDegree:
    """Zonal and tesseral/sectoral formal SNR per degree, as in the SNR plots."""
    signal_zonal, signal_tesseral = get_harmonic_magnitudes_per_degree(signal, harmonic_block)
    noise_zonal, noise_tesseral = get_harmonic_magnitudes_per_degree(formal_errors, harmonic_block)
    return {
        degree: (
            abs(signal_zonal[k] / noise_zonal[k]),
            abs(signal_tesseral[k] / noise_tesseral[k]),
        )
        for k, degree in enumerate(range(harmonic_block.minimum_degree, harmonic_block.maximum_degree + 1))
    }


def gain_per_degree(snr: SNRPerDegree, reference: SNRPerDegree, kind: int, degrees=None) -> dict[int, float]:
    """SNR of `snr` over the one of `reference`, per degree."""
    degrees = sorted(snr) if degrees is None else degrees
    return {degree: snr[degree][kind] / reference[degree][kind] for degree in degrees}


def describe_gain(snr: SNRPerDegree, reference: SNRPerDegree, degrees=None) -> str:
    """Range of the gain over the degrees, for the zonal and the tesseral/sectoral SNR."""
    text = []
    for kind, name in KIND_NAMES.items():
        gains = gain_per_degree(snr, reference, kind, degrees).values()
        text.append(f"{name} {min(gains):.2f}-{max(gains):.2f}")
    return ", ".join(text)


def degrees_higher(snr: SNRPerDegree, reference: SNRPerDegree, kind: int) -> list[int]:
    """Degrees for which `snr` is at least as high as `reference`."""
    return [degree for degree, gain in gain_per_degree(snr, reference, kind).items() if gain >= 1]


def crossing_degree(snr: SNRPerDegree, reference: SNRPerDegree, kind: int) -> int | None:
    """Lowest degree from which `snr` stays above `reference` up to the highest degree."""
    degrees = sorted(snr)
    for k, degree in enumerate(degrees):
        if all(snr[d][kind] > reference[d][kind] for d in degrees[k:]):
            return degree
    return None


def best_per_degree(snr_per_key: dict, kind: int) -> dict[int, object]:
    """Key of the setup with the highest SNR, per degree."""
    degrees = sorted(next(iter(snr_per_key.values())))
    return {
        degree: max(snr_per_key, key=lambda key: snr_per_key[key][degree][kind])
        for degree in degrees
    }


def information_per_target(
    inflation_per_target: dict[str, float],
    total_information: float,
) -> dict[str, float]:
    """Information of each target on one coefficient, from the leave-one-target-out variance
    inflation f: the target carries a fraction 1 - 1/f of the total information."""
    return {
        target: (1 - 1 / inflation) * total_information
        for target, inflation in inflation_per_target.items()
    }


def describe_information_gain(
    information_before: dict[str, float],
    information_after: dict[str, float],
    observations_before: dict[str, int],
    observations_after: dict[str, int],
    n_top: int = 5,
) -> str:
    """How much of the information gain between two cases is carried by the targets with the
    largest gain, and how many more observations these targets have than the median target."""
    targets = sorted(information_before)
    gain = {t: information_after[t] - information_before[t] for t in targets}
    ranked = sorted(targets, key=gain.get, reverse=True)
    positive_gain = sum(g for g in gain.values() if g > 0)
    observation_ratio = {t: observations_after[t] / observations_before[t] for t in targets}
    top = ranked[:n_top]
    return (
        f"top {n_top} targets carry {100 * sum(gain[t] for t in top) / positive_gain:.0f} % of the "
        f"positive per-target gain (top {2 * n_top}: "
        f"{100 * sum(gain[t] for t in ranked[:2 * n_top]) / positive_gain:.0f} %), and "
        f"{100 * sum(information_before[t] for t in top) / sum(information_before.values()):.0f} % "
        f"of the information before; observation ratio top {n_top} "
        + "/".join(f"{observation_ratio[t]:.2f}" for t in top)
        + f" vs median {float(np.median(list(observation_ratio.values()))):.2f}; top {n_top}: "
        + ", ".join(f"{t} {information_before[t]:.3f}->{information_after[t]:.3f}" for t in top)
    )


def describe_camera(name: str, camera: dict, ranges_m=(1250, 1500, 3250, 4000, 8000)) -> str:
    """Field of view, angular uncertainty and perpendicular position uncertainty at some ranges,
    for a camera given as the case-study camera dicts (sensor_size, pixel_size, focal_length,
    noise_std)."""
    width, height = camera["sensor_size"]
    pixel, focal = camera["pixel_size"], camera["focal_length"]
    fov = [2 * math.degrees(math.atan(n * pixel / 2 / focal)) for n in (width, height)]
    sigma = camera["noise_std"] * pixel / focal
    return (
        f"{name}: FOV {fov[0]:.1f} x {fov[1]:.1f} deg, IFOV {1e6 * pixel / focal:.1f} urad/px, "
        f"sigma {1e6 * sigma:.1f} urad, sigma_perp at "
        + "/".join(f"{r / 1000:g}" for r in ranges_m) + " km: "
        + " ".join(f"{sigma * r:.3g}" for r in ranges_m) + " m"
    )


GRAVITATIONAL_CONSTANT = 6.67430e-11 # m^3/(kg s^2), CODATA 2018
SOLAR_LUMINOSITY = 3.828e26 # W, IAU 2015 nominal value
SPEED_OF_LIGHT = 299792458.0 # m/s
ASTRONOMICAL_UNIT = 1.495978707e11 # m


def get_body_scaling(
    gravitational_parameter: float,
    reference_radius: float,
    rotation_period: float,
    pole_right_ascension: float,
    pole_declination: float,
    observer_semi_major_axis: float,
    observer_inclination: float,
    observer_longitude_of_ascending_node: float,
    heliocentric_distance: float,
    srp_coefficient: float,
    srp_reference_area: float,
    target_mass: float,
    observer_position_noise: float,
) -> dict[str, float]:
    """Quantities that set how a case on one small body compares with the same case on another.

    With lengths in units of the reference radius R and times in units of T = sqrt(R^3/mu), the
    normalised field, the launch states (as fractions of v_esc), the observer orbit (scaled with R)
    and the camera angles are the same on every body, so only these quantities can differ. Angles
    in degrees, the rotation period in seconds and distances in metres. The SRP acceleration is the
    one of a cannonball optical target at the given heliocentric distance.
    """
    time_scale = math.sqrt(reference_radius**3 / gravitational_parameter)
    pole = np.array([
        math.cos(math.radians(pole_declination)) * math.cos(math.radians(pole_right_ascension)),
        math.cos(math.radians(pole_declination)) * math.sin(math.radians(pole_right_ascension)),
        math.sin(math.radians(pole_declination)),
    ])
    inclination = math.radians(observer_inclination)
    node = math.radians(observer_longitude_of_ascending_node)
    orbit_normal = np.array([
        math.sin(node) * math.sin(inclination),
        -math.cos(node) * math.sin(inclination),
        math.cos(inclination),
    ])
    srp_acceleration = (
        SOLAR_LUMINOSITY / (4 * math.pi * heliocentric_distance**2 * SPEED_OF_LIGHT)
        * srp_coefficient * srp_reference_area / target_mass
    )
    observer_period = 2 * math.pi * math.sqrt(observer_semi_major_axis**3 / gravitational_parameter)
    return {
        "gravitational_parameter": gravitational_parameter,
        "reference_radius": reference_radius,
        "bulk_density": 3 * gravitational_parameter / (
            4 * math.pi * GRAVITATIONAL_CONSTANT * reference_radius**3
        ),
        "escape_velocity": math.sqrt(2 * gravitational_parameter / reference_radius),
        "time_scale": time_scale,
        "rotation_period_over_time_scale": rotation_period / time_scale,
        "observer_semi_major_axis": observer_semi_major_axis,
        "observer_semi_major_axis_over_radius": observer_semi_major_axis / reference_radius,
        "observer_period_days": observer_period / 86400,
        "observer_period_over_time_scale": observer_period / time_scale,
        "observer_orbit_inclination_to_equator": math.degrees(
            math.acos(float(np.clip(orbit_normal @ pole, -1.0, 1.0)))
        ),
        "heliocentric_distance_au": heliocentric_distance / ASTRONOMICAL_UNIT,
        "srp_over_surface_gravity": srp_acceleration / (gravitational_parameter / reference_radius**2),
        "observer_position_noise_over_radius": observer_position_noise / reference_radius,
    }


def describe_body_scaling(name: str, scaling: dict[str, float], reference_name: str,
                          reference: dict[str, float]) -> list[str]:
    """Summary lines with the scaling quantities of a body and their ratio to a reference body."""
    units = {
        "gravitational_parameter": "m^3/s^2", "reference_radius": "m", "bulk_density": "kg/m^3",
        "escape_velocity": "m/s", "time_scale": "s", "observer_semi_major_axis": "m",
        "observer_period_days": "days", "observer_orbit_inclination_to_equator": "deg",
        "heliocentric_distance_au": "AU",
    }
    return [
        f"{key}: {name} {value:.4g}, {reference_name} {reference[key]:.4g}"
        f"{' ' + units[key] if key in units else ''} (ratio {value / reference[key]:.3f})"
        for key, value in scaling.items()
    ]
