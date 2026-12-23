"""Spherical harmonics of Apophis from its radar shape model, checked against tudat's polyhedron.

Computes the fully normalised constant-density coefficients of the Brozovic et al. (2018) radar
shape model (PDS bundle gbo.ast-apophis.jpl.radar.shape_model v1.0, model v233s7) with
Werner (1997), about the centroid and the principal axes of the model, with the radius of the
smallest enclosing sphere (R_B) as reference radius. It then checks the normalisation and the
signs, writes the coefficients in the format of data/bennu_SH.txt, and compares the accelerations
of the expansion (read back from that file) with those of tudat's polyhedron model on spheres of
several radii outside R_B. Finally it fits Kaula's rule to the coefficients, the a priori of the
Apophis case studies. (Claude, 2026-12-20)
"""
# %%
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]
from tudatpy import constants
from tudatpy.astro import gravitation
from tudatpy.dynamics import environment_setup, propagation_setup, simulator

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.estimation.estimation_input import fit_kaula_rule
from ASGARD.simulation.polyhedron_spherical_harmonics import (
    Polyhedron,
    spherical_harmonics_from_polyhedron,
)
from ASGARD.simulation.scenario_bodies import (
    KAULA_ALPHA_RMS,
    KAULA_ALPHA_ZONAL,
    KAULA_RMS,
    KAULA_ZONAL,
    DefaultScenarioBodies,
)

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument("--overwrite", action="store_true")
parsed_args, _ = arg_parser.parse_known_args(sys.argv[1:])

output_dir = Path(parsed_args.output_dir) if parsed_args.output_dir else (
    OUTPUT_DIR / "Apophis_Gravity_Field"
)
output_dir.mkdir(parents=True, exist_ok=True)

SHAPE_MODEL_DIR = (
    DATA_DIR / "gbo.ast-apophis.jpl.radar.shape_model_v1.0"
    / "gbo.ast-apophis.jpl.radar.shape_model_v1.0" / "data"
)
SHAPE_MODEL_FILE = SHAPE_MODEL_DIR / "apophis_v233s7.obj"  # km
SPIN_STATE_FILE = SHAPE_MODEL_DIR / "apophis_v233s7_spin_state.csv"

SMALL_BODY = DefaultScenarioBodies.APOPHIS.value
GRAVITATIONAL_PARAMETER = SMALL_BODY.gravitational_parameter  # m^3/s^2
MAX_DEGREE = 20  # as in the Apophis case studies
GRID_STEP = 5.0  # deg, longitude and latitude
# Euler angles (z-x-z) of the rotated copy used to check the odd-order terms
CHECK_ROTATION_ANGLES = [30.0, 50.0, 70.0]  # deg

# Radii of the test spheres beyond the enclosing sphere: Bennu's secondary observers (1.5 km)
# and main observer (4 km), scaled with R_B over Bennu's radius as in the case studies
BENNU_RADIUS = DefaultScenarioBodies.BENNU.value.reference_radius  # m
BENNU_SECONDARY_OBSERVER_RADIUS = 1500.0  # m
BENNU_OBSERVER_SEMI_MAJOR_AXIS = 4000.0  # m
ENCLOSING_SPHERE_FACTORS = [1.0, 1.25, 1.5, 2.0]

summary_lines = ["Apophis spherical harmonics from the radar polyhedron (Werner, 1997)", ""]

# %%
# Shape model
raw_polyhedron = Polyhedron.from_obj(SHAPE_MODEL_FILE, length_unit=1e3)
raw_polyhedron.check_closed_and_oriented()
if raw_polyhedron.volume <= 0:
    raise ValueError("Negative volume: the facets run clockwise seen from outside.")
centroid_offset = raw_polyhedron.centroid
polyhedron = raw_polyhedron.centered()
reference_radius = polyhedron.brillouin_radius
volume = polyhedron.volume
density = GRAVITATIONAL_PARAMETER / (constants.GRAVITATIONAL_CONSTANT * volume)

inertia_tensor = polyhedron.inertia_tensor(density)
principal_moments = np.linalg.eigvalsh(inertia_tensor)  # ascending: long, intermediate, short
spin_state = np.loadtxt(SPIN_STATE_FILE, delimiter=",")
pds_inertia_ratios = spin_state[12:14]  # moment of inertia ratios of the PDS spin-state table

equivalent_radius = (3 * volume / (4 * np.pi))**(1 / 3)
largest_product_of_inertia = np.max(np.abs(inertia_tensor - np.diag(np.diag(inertia_tensor))))
summary_lines += [
    (f"Shape model: {SHAPE_MODEL_FILE.name}, {len(polyhedron.vertices)} vertices, "
    f"{len(polyhedron.facets)} facets, closed and consistently oriented"),
    f"Volume: {volume:.6e} m^3, volume-equivalent radius {equivalent_radius:.2f} m",
    (f"Centroid offset from the model origin: {np.array2string(centroid_offset, precision=3)} m "
    f"(|offset| {np.linalg.norm(centroid_offset):.3f} m), removed"),
    f"Reference radius = enclosing-sphere radius R_B about the centroid: {reference_radius:.3f} m",
    f"Gravitational parameter {GRAVITATIONAL_PARAMETER} m^3/s^2 -> density {density:.1f} kg/m^3",
    (f"Inertia ratios A/C, B/C: {principal_moments[0] / principal_moments[2]:.4f}, "
    f"{principal_moments[1] / principal_moments[2]:.4f} (PDS spin-state file: "
    f"{pds_inertia_ratios[0]}, {pds_inertia_ratios[1]})"),
    ("Largest product of inertia / largest moment: "
    f"{largest_product_of_inertia / principal_moments[2]:.2e}\n"),
]

# %%
# Coefficients
start_time = time.perf_counter()

cosine, sine = spherical_harmonics_from_polyhedron(polyhedron, MAX_DEGREE, reference_radius)
coefficient_run_time = time.perf_counter() - start_time

unnormalized_cosine, unnormalized_sine = spherical_harmonics_from_polyhedron(
    polyhedron, MAX_DEGREE, reference_radius, normalized=False
)

summary_lines += [
    f"Fully normalised coefficients up to degree {MAX_DEGREE} in {coefficient_run_time:.1f} s\n",
]

# %%
# Normalisation and sign checks
normalization_factors = np.array([
    [gravitation.legendre_normalization_factor(n, m) if m <= n else 0.0
     for m in range(MAX_DEGREE + 1)]
    for n in range(MAX_DEGREE + 1)
])
summary_lines += [
    "Checks",
    (f"1. C00 - 1 = {cosine[0, 0] - 1:.2e} (Werner's signed tetrahedra against tudat's volume); "
    f"max |C1m|, |S11| = {max(np.abs(cosine[1, :2]).max(), abs(sine[1, 1])):.2e}"),
]

largest_relative_difference = 0.0
for n in range(2, MAX_DEGREE + 1):
    unnormalized = np.concatenate([unnormalized_cosine[n, :n + 1], unnormalized_sine[n, 1:n + 1]])
    renormalized = np.concatenate([
        cosine[n, :n + 1] * normalization_factors[n, :n + 1],
        sine[n, 1:n + 1] * normalization_factors[n, 1:n + 1],
    ])
    largest_relative_difference = max(
        largest_relative_difference,
        np.max(np.abs(unnormalized - renormalized)) / np.sqrt(np.mean(unnormalized**2)),
    )
summary_lines.append(
    "2. Unnormalised recurrences (Eqs. 4-6) against tudat's normalisation factor times the "
    f"normalised ones (Eqs. 7-9), degrees 2-{MAX_DEGREE}: max |C - N Cbar| / RMS of the degree = "
    f"{largest_relative_difference:.2e}"
)

check_rotation = Rotation.from_euler("zxz", CHECK_ROTATION_ANGLES, degrees=True).as_matrix()
rotated_polyhedron = polyhedron.rotated(check_rotation)
rotated_cosine, rotated_sine = spherical_harmonics_from_polyhedron(
    rotated_polyhedron, MAX_DEGREE, reference_radius
)
rotated_unnormalized_cosine, rotated_unnormalized_sine = spherical_harmonics_from_polyhedron(
    rotated_polyhedron, MAX_DEGREE, reference_radius, normalized=False
)
for label, mesh, werner in (
    ("3. Degree 2 against tudat's inertia-tensor route, principal axes", polyhedron,
     {True: (cosine, sine), False: (unnormalized_cosine, unnormalized_sine)}),
    (f"4. Same, mesh rotated by z-x-z Euler angles {CHECK_ROTATION_ANGLES} deg",
     rotated_polyhedron,
     {True: (rotated_cosine, rotated_sine),
      False: (rotated_unnormalized_cosine, rotated_unnormalized_sine)}),
):
    summary_lines.append(label)
    for normalized in (True, False):
        tudat_cosine, tudat_sine, _ = gravitation.spherical_harmonic_coefficients_from_inertia(
            mesh.inertia_tensor(density), GRAVITATIONAL_PARAMETER, reference_radius, normalized
        )
        werner_cosine, werner_sine = werner[normalized]
        werner_values = [werner_cosine[2, 0], werner_cosine[2, 1], werner_cosine[2, 2],
                         werner_sine[2, 1], werner_sine[2, 2]]
        tudat_values = [tudat_cosine[2, 0], tudat_cosine[2, 1], tudat_cosine[2, 2],
                        tudat_sine[2, 1], tudat_sine[2, 2]]
        summary_lines.append(
            f"   {'normalised  ' if normalized else 'unnormalised'} "
            "C20, C21, C22, S21, S22 Werner: "
            + ", ".join(f"{value: .6e}" for value in werner_values)
        )
        summary_lines.append(
            "                tudat:  " + ", ".join(f"{value: .6e}" for value in tudat_values)
            + f"   max difference / |C20|: "
            f"{np.max(np.abs(np.subtract(werner_values, tudat_values))) / abs(tudat_values[0]):.2e}"
        )

degree_variance = np.array([
    np.sum(cosine[n, :n + 1]**2) + np.sum(sine[n, :n + 1]**2) for n in range(MAX_DEGREE + 1)
])
rotated_degree_variance = np.array([
    np.sum(rotated_cosine[n, :n + 1]**2) + np.sum(rotated_sine[n, :n + 1]**2)
    for n in range(MAX_DEGREE + 1)
])
summary_lines += [
    ("5. Rotation invariance of the degree variances sum_m(C^2 + S^2), degrees 2-"
    f"{MAX_DEGREE}: max relative difference "
    f"{np.max(np.abs(rotated_degree_variance[2:] / degree_variance[2:] - 1)):.2e}"),
    "",
    "RMS of the normalised coefficients per degree",
]
for n in range(2, MAX_DEGREE + 1):
    summary_lines.append(f"   n = {n:2d}: {np.sqrt(degree_variance[n] / (2 * n + 1)):.4e}")
summary_lines.append("")

# %%
# Coefficient file, in the format of data/bennu_SH.txt
coefficient_file = output_dir / f"Apophis_SH_v233s7_deg{MAX_DEGREE}.txt"
coefficient_lines = [f"{GRAVITATIONAL_PARAMETER:.12E} {reference_radius:.12E}"]
for n in range(MAX_DEGREE + 1):
    for m in range(n + 1):
        coefficient_lines.append(f"{n:4d} {m:4d} {cosine[n, m]: .15E} {sine[n, m]: .15E}")
coefficient_file.write_text("\n".join(coefficient_lines) + "\n")
summary_lines += [f"Coefficients written to {coefficient_file.name}", ""]

# %%
# Kaula's rule fitted to the coefficients (a priori of the case studies), against Bennu's
# (Hockman et al., 2022, at Bennu's volume-equivalent radius)
fit_K_rms, fit_alpha_rms, fit_K_zonal, fit_alpha_zonal = fit_kaula_rule(cosine, sine)
kaula_degrees = np.arange(2, MAX_DEGREE + 1)
zonal_magnitudes = np.abs(cosine[kaula_degrees, 0])
tesseral_rms = np.array([
    np.sqrt(np.mean(np.concatenate([cosine[n, 1:n + 1], sine[n, 1:n + 1]])**2))
    for n in kaula_degrees
])
summary_lines += [
    f"Kaula's rule K/n^alpha fitted by linear least squares in log space, degrees 2-{MAX_DEGREE}",
    f"   zonal:   K = {fit_K_zonal:.4e}, alpha = {fit_alpha_zonal:.4f} "
    f"(Bennu: {KAULA_ZONAL}, {KAULA_ALPHA_ZONAL})",
    f"   RMS m>0: K = {fit_K_rms:.4e}, alpha = {fit_alpha_rms:.4f} "
    f"(Bennu: {KAULA_RMS}, {KAULA_ALPHA_RMS})",
    "    n      |Cn0|  zonal fit   RMS m>0    RMS fit",
]
for n, zonal, rms in zip(kaula_degrees, zonal_magnitudes, tesseral_rms):
    summary_lines.append(
        f"   {n:2d} {zonal:10.3e} {fit_K_zonal / n**fit_alpha_zonal:10.3e} {rms:10.3e} "
        f"{fit_K_rms / n**fit_alpha_rms:10.3e}"
    )
summary_lines.append("")

fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
axis.semilogy(kaula_degrees, zonal_magnitudes, "o", color="C0", label=r"$|\bar{C}_{n0}|$")
axis.semilogy(kaula_degrees, tesseral_rms, "s", color="C1",
              label=r"RMS $\bar{C}_{nm}, \bar{S}_{nm}$, $m>0$")
axis.semilogy(kaula_degrees, fit_K_zonal / kaula_degrees**fit_alpha_zonal, "-", color="C0",
              label=f"zonal fit: {fit_K_zonal:.3g}/$n^{{{fit_alpha_zonal:.2f}}}$")
axis.semilogy(kaula_degrees, fit_K_rms / kaula_degrees**fit_alpha_rms, "-", color="C1",
              label=f"RMS fit: {fit_K_rms:.3g}/$n^{{{fit_alpha_rms:.2f}}}$")
axis.semilogy(kaula_degrees, KAULA_ZONAL / kaula_degrees**KAULA_ALPHA_ZONAL, "--", color="C0",
              alpha=0.6, label="Bennu zonal rule")
axis.semilogy(kaula_degrees, KAULA_RMS / kaula_degrees**KAULA_ALPHA_RMS, "--", color="C1",
              alpha=0.6, label="Bennu RMS rule")
axis.set_xlabel("Degree n [-]")
axis.set_ylabel("Normalised coefficient [-]")
axis.set_xticks(kaula_degrees)
axis.grid(True, which="both", alpha=0.3)
axis.legend(fontsize=8)
fig.savefig(output_dir / "kaula_rule_fit.svg", bbox_inches="tight")

# %%
# Bodies: the same Apophis as a polyhedron and as the expansion read back from the file, both at
# the origin with the body frame equal to the inertial frame, and one massless probe per grid point
longitudes = np.arange(-180 + GRID_STEP / 2, 180, GRID_STEP)
latitudes = np.arange(-90 + GRID_STEP / 2, 90, GRID_STEP)
grid_longitudes, grid_latitudes = np.meshgrid(np.deg2rad(longitudes), np.deg2rad(latitudes))
grid_directions = np.stack([
    np.cos(grid_latitudes) * np.cos(grid_longitudes),
    np.cos(grid_latitudes) * np.sin(grid_longitudes),
    np.sin(grid_latitudes),
], axis=-1).reshape(-1, 3)  # latitude-major, as the maps
probe_names = [f"probe_{i}" for i in range(len(grid_directions))]

body_settings = environment_setup.BodyListSettings("SSB", "J2000")
for body_name, gravity_field_settings in (
    ("Apophis_polyhedron", environment_setup.gravity_field.polyhedron_from_mu(
        GRAVITATIONAL_PARAMETER, polyhedron.vertices, polyhedron.facets,
        "Apophis_polyhedron_fixed",
    )),
    ("Apophis_SH", environment_setup.gravity_field.from_file_spherical_harmonic(
        str(coefficient_file), MAX_DEGREE, MAX_DEGREE, "Apophis_SH_fixed",
    )),
):
    body_settings.add_empty_settings(body_name)
    body_settings.get(body_name).ephemeris_settings = environment_setup.ephemeris.constant(
        np.zeros(6), "SSB", "J2000"
    )
    body_settings.get(body_name).rotation_model_settings = (
        environment_setup.rotation_model.constant_rotation_model(
            "J2000", f"{body_name}_fixed", np.eye(3)
        )
    )
    body_settings.get(body_name).gravity_field_settings = gravity_field_settings
for probe_name in probe_names:
    body_settings.add_empty_settings(probe_name)
bodies = environment_setup.create_system_of_bodies(body_settings)

degree_order_terms = [(n, m) for n in range(MAX_DEGREE + 1) for m in range(n + 1)]
term_degrees = np.array([n for n, _ in degree_order_terms])

model_settings = {
    "Apophis_polyhedron": (
        propagation_setup.acceleration.polyhedron_gravity(),
        [propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.polyhedron_gravity_type, probe_name,
            "Apophis_polyhedron",
        ) for probe_name in probe_names],
    ),
    "Apophis_SH": (
        propagation_setup.acceleration.spherical_harmonic_gravity(MAX_DEGREE, MAX_DEGREE),
        [variable for probe_name in probe_names for variable in (
            propagation_setup.dependent_variable.single_acceleration(
                propagation_setup.acceleration.spherical_harmonic_gravity_type, probe_name,
                "Apophis_SH",
            ),
            propagation_setup.dependent_variable.spherical_harmonic_terms_acceleration(
                probe_name, "Apophis_SH", degree_order_terms
            ),
        )],
    ),
}

# %%
# Accelerations at t0 of one fixed step, on each sphere
radii = [factor * reference_radius for factor in ENCLOSING_SPHERE_FACTORS] + [
    BENNU_SECONDARY_OBSERVER_RADIUS * reference_radius / BENNU_RADIUS,
    BENNU_OBSERVER_SEMI_MAJOR_AXIS * reference_radius / BENNU_RADIUS,
]
radius_labels = [f"{factor:g} R_B" for factor in ENCLOSING_SPHERE_FACTORS] + [
    "secondary observers", "main observer"
]
polyhedron_accelerations, expansion_accelerations, degree_accelerations = [], [], []
start_time = time.perf_counter()
for radius in radii:
    positions = radius * grid_directions
    initial_states = np.concatenate([positions, np.zeros_like(positions)], axis=1).reshape(-1)
    values_per_model = {}
    for model_body, (acceleration_settings, dependent_variables) in model_settings.items():
        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=[model_body] * len(probe_names),
            acceleration_models=propagation_setup.create_acceleration_models(
                bodies,
                {probe_name: {model_body: [acceleration_settings]} for probe_name in probe_names},
                bodies_to_propagate=probe_names,
                central_bodies=[model_body] * len(probe_names),
            ),
            bodies_to_integrate=probe_names,
            initial_states=initial_states,
            initial_time=0.0,
            integrator_settings=propagation_setup.integrator.runge_kutta_fixed_step(
                1.0, propagation_setup.integrator.CoefficientSets.rk_4
            ),
            termination_settings=propagation_setup.propagator.time_termination(1.0),
            output_variables=dependent_variables,
        )
        propagator_settings.print_settings.print_initial_and_final_conditions = False
        dependent_variable_history = simulator.create_dynamics_simulator(
            bodies, propagator_settings
        ).propagation_results.dependent_variable_history
        values_per_model[model_body] = dependent_variable_history[
            min(dependent_variable_history)
        ].reshape(len(probe_names), -1)
    polyhedron_accelerations.append(values_per_model["Apophis_polyhedron"])
    expansion_accelerations.append(values_per_model["Apophis_SH"][:, :3])
    terms = values_per_model["Apophis_SH"][:, 3:].reshape(
        len(probe_names), len(degree_order_terms), 3
    )
    degree_accelerations.append(np.stack(
        [terms[:, term_degrees == n].sum(axis=1) for n in range(MAX_DEGREE + 1)], axis=1
    ))  # (probe, degree, 3)
    if not all(np.all(np.isfinite(values)) for values in values_per_model.values()):
        raise ValueError(f"Non-finite accelerations on the sphere of radius {radius:.2f} m.")
field_run_time = time.perf_counter() - start_time

# %%
# Differences, truncation and summary
absolute_differences = [
    np.linalg.norm(expansion - polyhedron_field, axis=1)
    for expansion, polyhedron_field in zip(expansion_accelerations, polyhedron_accelerations)
]
relative_differences = [
    difference / np.linalg.norm(polyhedron_field, axis=1)
    for difference, polyhedron_field in zip(absolute_differences, polyhedron_accelerations)
]
summary_lines += [
    (f"Field comparison on {len(latitudes)} x {len(longitudes)} cell centres every "
    f"{GRID_STEP:g} deg ({field_run_time:.1f} s)"),
    "|a_SH - a_polyhedron| / |a_polyhedron| per radius: max, median, RMS",
]
for label, radius, relative in zip(radius_labels, radii, relative_differences):
    summary_lines.append(
        f"   r = {radius:8.2f} m ({label:>19s}): {relative.max():.3e}, {np.median(relative):.3e}, "
        f"{np.sqrt(np.mean(relative**2)):.3e}"
    )

summary_lines += [
    "",
    "Truncation: max |a_SH(N) - a_polyhedron| / |a_polyhedron| with degrees 0..N, per radius",
    "    N " + "".join(f"{label:>21s}" for label in radius_labels),
]
for truncation_degree in range(2, MAX_DEGREE + 1):
    row = f"   {truncation_degree:2d} "
    for degree_terms, polyhedron_field in zip(degree_accelerations, polyhedron_accelerations):
        truncated = degree_terms[:, :truncation_degree + 1].sum(axis=1)
        truncation_error = (
            np.linalg.norm(truncated - polyhedron_field, axis=1)
            / np.linalg.norm(polyhedron_field, axis=1)
        )
        row += f"{truncation_error.max():21.3e}"
    summary_lines.append(row)

(output_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))

# %%
# Maps
map_shape = (len(latitudes), len(longitudes))
longitude_edges = np.arange(-180, 180 + GRID_STEP / 2, GRID_STEP)
latitude_edges = np.arange(-90, 90 + GRID_STEP / 2, GRID_STEP)
row_titles = [
    f"r = {radius:.0f} m ({radius / reference_radius:.2f} $R_B$, {label})"
    for radius, label in zip(radii, radius_labels)
]

fig, axes = plt.subplots(
    len(radii), 2, figsize=(11, 2.6 * len(radii)), sharex=True, sharey=True,
    constrained_layout=True,
)
for row, (title, polyhedron_field, expansion) in enumerate(
        zip(row_titles, polyhedron_accelerations, expansion_accelerations)
):
    magnitudes = [np.linalg.norm(polyhedron_field, axis=1), np.linalg.norm(expansion, axis=1)]
    lower, upper = min(m.min() for m in magnitudes), max(m.max() for m in magnitudes)
    for column, (magnitude, model) in enumerate(
            zip(magnitudes, ["polyhedron", "spherical harmonics"])
    ):
        mesh = axes[row, column].pcolormesh(
            longitude_edges, latitude_edges, magnitude.reshape(map_shape), vmin=lower,
            vmax=upper, cmap="viridis", rasterized=True,
        )
        axes[row, column].set_title(f"{model}, {title}", fontsize=9)
    fig.colorbar(mesh, ax=axes[row, :], label=r"$|a|$ [m/s$^2$]")
for axis in axes[-1, :]:
    axis.set_xlabel("Longitude [deg]")
for axis in axes[:, 0]:
    axis.set_ylabel("Latitude [deg]")
fig.savefig(output_dir / "acceleration_magnitude_maps.svg", dpi=300, bbox_inches="tight")

fig, axes = plt.subplots(
    len(radii), 2, figsize=(11, 2.6 * len(radii)), sharex=True, sharey=True,
    constrained_layout=True,
)
for column, (differences, colour_label) in enumerate([
    (absolute_differences, r"$|a_{SH} - a_{poly}|$ [m/s$^2$]"),
    (relative_differences, r"$|a_{SH} - a_{poly}| \;/\; |a_{poly}|$ [-]"),
]):
    positive = np.concatenate(differences)
    positive = positive[positive > 0]
    norm = LogNorm(vmin=positive.min(), vmax=positive.max())
    for row, (title, difference) in enumerate(zip(row_titles, differences)):
        mesh = axes[row, column].pcolormesh(
            longitude_edges, latitude_edges,
            np.maximum(difference, positive.min()).reshape(map_shape), norm=norm,
            cmap="magma", rasterized=True,
        )
        axes[row, column].set_title(title, fontsize=9)
    fig.colorbar(mesh, ax=axes[:, column], label=colour_label, location="bottom", shrink=0.8)
for axis in axes[-1, :]:
    axis.set_xlabel("Longitude [deg]")
for axis in axes[:, 0]:
    axis.set_ylabel("Latitude [deg]")
fig.savefig(output_dir / "acceleration_difference_maps.svg", dpi=300, bbox_inches="tight")


# %%
