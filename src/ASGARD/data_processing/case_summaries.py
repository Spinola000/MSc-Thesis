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
