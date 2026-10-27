"""Mass against volume-equivalent diameter of small bodies, with the targets of XXI century
missions and the Scenario B sweep range on top.

Background population: Table 1 of Carry (2012), Density of asteroids, Planetary and Space
Science 73, converted from the arXiv source (1203.4336) to data/carry_2012_density_table.csv.
Estimates that Carry flags as unrealistic (rank X) are left out.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "carry_2012_density_table.csv"
OUTPUT_DIR = ROOT / "output" / "asteroid_mass_size_overview"

# Scenario B sweep range
SWEEP_DIAMETER_KM = (0.2, 1.0)
SWEEP_DENSITY_GCC = (1.0, 3.0)

DENSITY_LINES_GCC = [0.5, 1.0, 2.0, 4.0, 8.0]


def diameter_from_volume_km(volume_km3):
    return (6.0 * volume_km3 / np.pi) ** (1.0 / 3.0)


def diameter_from_mass_density_km(mass_kg, density_kg_m3):
    return diameter_from_volume_km(mass_kg / density_kg_m3 / 1e9)


def mass_from_diameter_density_kg(diameter_km, density_kg_m3):
    return np.pi / 6.0 * (diameter_km * 1e3) ** 3 * density_kg_m3


# (name, mission, diameter [km], mass [kg], measured in situ)
MISSION_TARGETS = [
    # Miller et al. (2002): volume 2503 km^3, mass 6.6904e15 kg
    ("Eros", "NEAR", diameter_from_volume_km(2503.0), 6.6904e15, True),
    # Scheeres et al. (2006): mean radius 0.1620 km, mass 3.54e10 kg (Abe et al. 2006)
    ("Itokawa", "Hayabusa", 2 * 0.1620, 3.54e10, True),
    # Carry (2012), from the Rosetta flyby
    ("Lutetia", "Rosetta", 98.0, 1.70e18, True),
    # Paetzold et al. (2016): mass 9.982e12 kg, density 533 kg/m^3
    ("67P", "Rosetta", diameter_from_mass_density_km(9.982e12, 533.0), 9.982e12, True),
    # Russell et al. (2012): mass 2.59076e20 kg, density 3456 kg/m^3
    ("Vesta", "Dawn", diameter_from_mass_density_km(2.59076e20, 3456.0), 2.59076e20, True),
    # Park et al. (2016): mass 9.384e20 kg, density 2162 kg/m^3
    ("Ceres", "Dawn", diameter_from_mass_density_km(9.384e20, 2162.0), 9.384e20, True),
    # Watanabe et al. (2019): volume 0.377 km^3, mass 4.50e11 kg
    ("Ryugu", "Hayabusa2", diameter_from_volume_km(0.377), 4.50e11, True),
    # Scheeres et al. (2019): volume 6.16e7 m^3, mass 7.329e10 kg
    ("Bennu", "OSIRIS-REx", diameter_from_volume_km(0.0616), 7.329e10, True),
    # Daly et al. (2023): diameter 761 m, system density 2400 kg/m^3
    ("Didymos", "DART, Hera", 0.761, mass_from_diameter_density_kg(0.761, 2400.0), True),
    # Shepard et al. (2021): diameter 222 km; Siltala & Granvik (2021): 1.117e-11 solar masses
    ("Psyche", "Psyche", 222.0, 1.117e-11 * 1.98847e30, False),
    # Brozovic et al. (2018): diameter 340 m; GM 3 m^3/s^2 as assumed by Pedros-Faura et al. (2024)
    ("Apophis", "OSIRIS-APEX, RAMSES", 0.34, 3.0 / 6.6743e-11, False),
]


def plot_density_lines(ax, diameter_range_km, labelled=True):
    diameters = np.logspace(*np.log10(diameter_range_km), 50)
    for density in DENSITY_LINES_GCC:
        ax.plot(diameters, mass_from_diameter_density_kg(diameters, density * 1e3),
                color="0.6", linestyle="--", linewidth=0.8, zorder=1)
        if not labelled:
            continue
        ax.annotate(f"{density:g} g/cm$^3$",
                    (diameters[-1], mass_from_diameter_density_kg(diameters[-1], density * 1e3)),
                    xytext=(3, 0), textcoords="offset points", fontsize=8, color="0.4",
                    va="center", annotation_clip=False)


def plot_sweep_region(ax):
    (d_min, d_max), (rho_min, rho_max) = SWEEP_DIAMETER_KM, SWEEP_DENSITY_GCC
    diameters = np.logspace(np.log10(d_min), np.log10(d_max), 50)
    ax.fill_between(diameters,
                    mass_from_diameter_density_kg(diameters, rho_min * 1e3),
                    mass_from_diameter_density_kg(diameters, rho_max * 1e3),
                    color="tab:orange", alpha=0.2, linewidth=0, zorder=0,
                    label="Scenario B sweep")


def plot_targets(ax, label_offsets):
    for name, mission, diameter, mass, measured in MISSION_TARGETS:
        if name not in label_offsets:
            continue
        ax.plot(diameter, mass, marker="*" if name == "Bennu" else "o",
                markersize=11 if name == "Bennu" else 7,
                markerfacecolor="tab:blue" if measured else "white",
                markeredgecolor="tab:blue", linestyle="none", zorder=3)
        ax.annotate(f"{name}\n({mission})", (diameter, mass), xytext=label_offsets[name],
                    textcoords="offset points", fontsize=8, zorder=4)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    population = pd.read_csv(DATA_FILE)
    population = population[population["rank"] != "X"]

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(14, 6.5))

    ax_all.scatter(population["diameter_km"], population["mass_kg"], s=10, color="0.75",
                   zorder=2, label=f"Carry (2012), {len(population)} bodies")
    plot_density_lines(ax_all, (0.1, 3000.0), labelled=False)
    plot_sweep_region(ax_all)
    plot_targets(ax_all, {
        "Eros": (6, -10), "Lutetia": (6, -10), "67P": (6, -10), "Vesta": (-48, -2),
        "Ceres": (6, -22), "Psyche": (6, -14), "Itokawa": (-20, 10), "Didymos": (6, -10),
    })
    ax_all.set_xlim(0.1, 3000.0)
    ax_all.set_ylim(1e9, 1e22)
    ax_all.set_title("(a) Small bodies with measured mass")

    ax_zoom.scatter(population["diameter_km"], population["mass_kg"], s=10, color="0.75", zorder=2)
    plot_density_lines(ax_zoom, (0.15, 1.5))
    plot_sweep_region(ax_zoom)
    plot_targets(ax_zoom, {
        "Itokawa": (-62, -22), "Apophis": (8, -6), "Bennu": (8, -10),
        "Didymos": (-40, 10), "Ryugu": (8, -12),
    })
    ax_zoom.set_xlim(0.15, 1.5)
    ax_zoom.set_ylim(1e9, 1e13)
    ax_zoom.set_title("(b) Scenario B sweep range")

    for ax in (ax_all, ax_zoom):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Volume-equivalent diameter [km]")
        ax.set_ylabel("Mass [kg]")
        ax.grid(True, which="major", alpha=0.3)
    ax_zoom.set_xticks([0.2, 0.3, 0.5, 1.0], labels=["0.2", "0.3", "0.5", "1"])
    ax_zoom.set_xticks([], minor=True)
    ax_all.plot([], [], "o", color="tab:blue", label="Mission target, measured in situ")
    ax_all.plot([], [], "o", markerfacecolor="white", markeredgecolor="tab:blue",
                label="Mission target, ground-based estimate")
    ax_all.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "asteroid_mass_size.svg")
    fig.savefig(OUTPUT_DIR / "asteroid_mass_size.png", dpi=150)

    for name, mission, diameter, mass, _ in MISSION_TARGETS:
        density = mass / mass_from_diameter_density_kg(diameter, 1.0)
        print(f"{name:8s} {mission:20s} D = {diameter:9.3f} km  M = {mass:.3e} kg  rho = {density:6.0f} kg/m^3")


if __name__ == "__main__":
    main()
