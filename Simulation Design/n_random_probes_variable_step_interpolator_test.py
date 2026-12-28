"""Tests for error due to state interpolation with n random probes and a variable step integrator.

This script tests the position error due to state interpolation for n random hopping probes
around a small body, propagated with a variable step integrator, as a function of the integrator's
maximum time step.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.dynamics.simulator import create_dynamics_simulator

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels, merge_all_arcs_state_history
from ASGARD.simulation.scenario_bodies import DefaultScenarioBodies, add_scenario_body_settings
from ASGARD.simulation.simulation_inputs import get_rnd_surface_initial_states

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument(
    "-b", "--body", choices=[body.value.name for body in DefaultScenarioBodies], default="Bennu"
)
arg_parser.add_argument("-n", "--number_of_probes", type=int, default=400)
# Integration steps at the end of each arc left out of the statistics and plots (0 keeps all)
arg_parser.add_argument("-e", "--arc_end_points_ignored", type=int, default=0)
# Depth below the surface at which the arcs end, as a fraction of the reference radius. The ephemeris
# interpolator uses a natural cubic spline over the last two integration steps, so propagating past
# the surface moves those steps below it, where no observation is taken. Errors are only evaluated
# above the surface. (Claude, 2026-12-05)
arg_parser.add_argument("-d", "--termination_depth", type=float, default=0.1)
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

load_all_spice_kernels()

# %%
# ============================================================================
# EASILY MODIFIABLE PARAMETERS
# ============================================================================

# Simulation parameters, as in Bennu_01
scenario_body = DefaultScenarioBodies[argument_dict["body"].upper()].value
small_body_name = scenario_body.name
# Apophis: gravity field of the radar shape model at the enclosing-sphere radius R_B, which replaces
# the reference radius (launch sphere, shape, scaling), as in the Apophis case studies
APOPHIS_SPHERICAL_HARMONIC_FILE = DATA_DIR / "Apophis_SH_v233s7_deg20.txt"
if small_body_name == "Apophis":
    scenario_body = dataclasses.replace(
        scenario_body,
        reference_radius=float(np.loadtxt(APOPHIS_SPHERICAL_HARMONIC_FILE, max_rows=1)[1]),
    )
base_frame_origin = small_body_name
base_frame_orientation = "J2000"
t_init = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
simulation_min_duration = 24 * 3600  # seconds

# Small body parameters, as in Bennu_01
gravitational_parameter = scenario_body.gravitational_parameter  # m^3/s^2
reference_radius = scenario_body.reference_radius  # m
gravity_field_degree = 20
gravity_field_order = 20
gravity_field_seed = 2003

# Probe parameters, as in Bennu_01
number_of_probes = argument_dict["number_of_probes"]
time_separation_between_probes = 150.111111  # seconds
time_until_first_launch = 10.0  # seconds
probe_mass = 0.2  # kg
probe_reference_area = np.pi * 0.03**2  # m^2
probe_radiation_pressure_coefficient = 1.2
probe_launch_seed = 2028

# Benchmark
benchmark_time_step = 5  # seconds
benchmark_integrator = propagation_setup.integrator.rkf_56
benchmark_order = propagation_setup.integrator.OrderToIntegrate.higher

# Variable step integrator, chosen with n_random_probes_variable_step_integrator_test
integrator_to_use = propagation_setup.integrator.rkdp_87
relative_tolerance = 1e-10
minimum_time_step = 1  # seconds

maximum_time_steps_to_test = [50, 100, 200, 500, np.inf]
# Maximum time step shown on its own in the second plot
maximum_time_step_to_inspect = 200

# Integration steps at the end of each arc left out of the plot, where the ephemeris interpolator
# degrades at the arc boundary
arc_end_points_ignored_in_plot = argument_dict["arc_end_points_ignored"]
termination_depth = argument_dict["termination_depth"] * reference_radius  # m

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Numerical_Analysis" / "n_random_probes_variable_step_interpolator_test"
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

# %%
# ============================================================================
# SETUP
# ============================================================================

t_final = t_init + max(
    simulation_min_duration,
    time_separation_between_probes * (number_of_probes - 1) + 2 * 3600,
)

probes = [f"Probe-{i+1:03d}" for i in range(number_of_probes)]

escape_velocity = np.sqrt(2 * gravitational_parameter / reference_radius)

probe_initial_states = {
    probe: probe_initial_state
    for probe, probe_initial_state in zip(
        probes,
        get_rnd_surface_initial_states(
            number_of_initial_states=number_of_probes,
            surface_radius=reference_radius + 5,
            latitude_range=(-90, 90),
            longitude_range=(-180, 180),
            speed_mean=0.1 * scenario_body.speed_scale,
            speed_std=0.03 * scenario_body.speed_scale,
            speed_min=0.02 * scenario_body.speed_scale,
            speed_max=0.9 * escape_velocity,
            flight_path_angle_range=(30, 90),
            seed=probe_launch_seed,
        ),
    )
}

probe_initial_times = {
    probe: t_init + time_until_first_launch + i * time_separation_between_probes
    for i, probe in enumerate(probes)
}

acceleration_settings = {
    small_body_name: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            gravity_field_degree, gravity_field_order
        )
    ],
    "Sun": [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure(),
    ],
}

termination_settings = {probe: propagation_setup.propagator.hybrid_termination([
    propagation_setup.propagator.time_termination(t_final),
    propagation_setup.propagator.dependent_variable_termination(
            propagation_setup.dependent_variable.relative_distance(probe, small_body_name),
            reference_radius - termination_depth,
            use_as_lower_limit=True,
    )
],
fulfill_single_condition=True) for probe in probes}

# %%
# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

bodies_settings = environment_setup.get_default_body_settings(
    ["Sun"],
    base_frame_origin,
    base_frame_orientation,
)

# Small body: ephemeris, rotation and Kaula gravity field (Kaula draw as in Bennu_01)
add_scenario_body_settings(
    bodies_settings,
    scenario_body,
    t_init,
    gravity_field_degree,
    gravity_field_order,
    gravity_field_seed,
    global_frame_orientation=base_frame_orientation,
)
if small_body_name == "Apophis":
    bodies_settings.get(small_body_name).gravity_field_settings = (
        environment_setup.gravity_field.from_file_spherical_harmonic(
            str(APOPHIS_SPHERICAL_HARMONIC_FILE), gravity_field_degree,
            gravity_field_order, small_body_name,
        )
    )

for probe in probes:
    bodies_settings.add_empty_settings(probe)
    probe_settings = bodies_settings.get(probe)
    probe_settings.rigid_body_settings = (
        environment_setup.rigid_body.constant_rigid_body_properties(mass=probe_mass)
    )
    probe_settings.radiation_pressure_target_settings = (
        environment_setup.radiation_pressure.cannonball_radiation_target(
            reference_area=probe_reference_area,
            radiation_pressure_coefficient=probe_radiation_pressure_coefficient,
            per_source_occulting_bodies={"Sun": [small_body_name]},
        )
    )

# %%
# ============================================================================
# BENCHMARK PROPAGATION
# ============================================================================

print("Running benchmark propagation...")

benchmark_bodies = environment_setup.create_system_of_bodies(bodies_settings)

benchmark_acceleration_models = {probe:propagation_setup.create_acceleration_models(
    benchmark_bodies,
    {probe: acceleration_settings},
    bodies_to_propagate=[probe],
    central_bodies=[small_body_name]
) for probe in probes}

integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_time_step, benchmark_integrator, benchmark_order
)

benchmark_propagator_settings = propagation_setup.propagator.multi_arc(
    [
        propagation_setup.propagator.translational(
            [small_body_name],
            benchmark_acceleration_models[probe],
            [probe],
            probe_initial_states[probe],
            probe_initial_times[probe],
            integrator_settings,
            termination_settings[probe],
            propagation_setup.propagator.cowell,
        )
        for probe in probes
    ],
)
benchmark_propagator_settings.processing_settings.set_integrated_result = True

benchmark_dynamics_simulator = create_dynamics_simulator(
    benchmark_bodies,
    benchmark_propagator_settings,
)
benchmark_state_history_per_body = merge_all_arcs_state_history(
    benchmark_dynamics_simulator.propagation_results,
    multi_arc_bodies_per_arc=[[probe] for probe in probes]
)

# %%
# ============================================================================
# TEST DIFFERENT MAXIMUM TIME STEPS
# ============================================================================

system_of_bodies_per_maximum_time_step: dict[float, SystemOfBodies] = {}
position_interpolation_errors_per_method: dict[float, dict[str, np.ndarray]] = {}
plotted_errors_count_per_method: dict[float, dict[str, int]] = {}
arc_epochs_per_method: dict[float, dict[str, np.ndarray]] = {}
benchmark_times_per_method: dict[float, dict[str, np.ndarray]] = {}

for maximum_time_step in maximum_time_steps_to_test:
    print(f"  Maximum time step: {maximum_time_step} s")

    bodies = environment_setup.create_system_of_bodies(bodies_settings)

    acceleration_models = {probe: propagation_setup.create_acceleration_models(
        bodies,
        {probe: acceleration_settings},
        bodies_to_propagate=[probe],
        central_bodies=[small_body_name]
    ) for probe in probes}

    integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
        initial_time_step=minimum_time_step,
        coefficient_set=integrator_to_use,
        step_size_control_settings=(
            propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance(
                1e-10,
                1e-10,
            )
        ),
        step_size_validation_settings=propagation_setup.integrator.step_size_validation(
            minimum_step=minimum_time_step,
            maximum_step=maximum_time_step,
            minimum_step_size_handling=propagation_setup.integrator.set_to_minimum_step_silently,
        ),
    )

    propagator_settings = propagation_setup.propagator.multi_arc(
        [
            propagation_setup.propagator.translational(
                [small_body_name],
                acceleration_models[probe],
                [probe],
                probe_initial_states[probe],
                probe_initial_times[probe],
                integrator_settings,
                termination_settings[probe],
                propagation_setup.propagator.cowell,
            )
            for probe in probes
        ],
    )
    propagator_settings.processing_settings.set_integrated_result = True

    dynamics_simulator = create_dynamics_simulator(
        bodies,
        propagator_settings,
    )

    system_of_bodies_per_maximum_time_step[maximum_time_step] = bodies

    # Compute interpolation errors
    position_interpolation_errors_per_method[maximum_time_step] = {}
    plotted_errors_count_per_method[maximum_time_step] = {}
    arc_epochs_per_method[maximum_time_step] = {}
    benchmark_times_per_method[maximum_time_step] = {}

    for i, probe in enumerate(probes):
        arc_epochs = list(
            dynamics_simulator.propagation_results.single_arc_results[i].state_history.keys()
        )
        # The variable step arc can stop before the benchmark arc, its last step crossing the
        # surface may be shorter than the remaining benchmark steps past impact.
        benchmark_times = np.array(
            list(benchmark_state_history_per_body[probe].keys())
        )
        benchmark_times = benchmark_times[benchmark_times <= arc_epochs[-1]]
        arc_epochs_per_method[maximum_time_step][probe] = np.array(arc_epochs)
        benchmark_times_per_method[maximum_time_step][probe] = benchmark_times
        plotted_errors_count_per_method[maximum_time_step][probe] = np.count_nonzero(
            benchmark_times
            <= arc_epochs[max(len(arc_epochs) - arc_end_points_ignored_in_plot - 1, 0)]
        )
        position_interpolation_errors_per_method[maximum_time_step][probe] = np.array([
            np.linalg.norm(
                benchmark_state_history_per_body[probe][epoch][:3]
                - bodies.get(probe).ephemeris.cartesian_position(epoch)
            )
            for epoch in benchmark_times
        ])

# %%
# ============================================================================
# PLOTTING
# ============================================================================

# Every benchmark arc is sampled every benchmark_time_step from its own launch, so the errors
# share a time-since-launch grid; probes that have already impacted are NaN from then on.
longest_arc_length = max(
    len(benchmark_state_history_per_body[probe]) for probe in probes
)
time_since_launch = np.arange(longest_arc_length) * benchmark_time_step

errors_matrix_per_method: dict[float, np.ndarray] = {}

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

for maximum_time_step in maximum_time_steps_to_test:
    errors_matrix = np.full((len(probes), longest_arc_length), np.nan)
    for i, probe in enumerate(probes):
        plotted_count = plotted_errors_count_per_method[maximum_time_step][probe]
        probe_errors = position_interpolation_errors_per_method[maximum_time_step][probe][:plotted_count]
        # Only where the probe is above the surface, where it can be observed, and only for arcs that
        # end below the surface: an arc stopped by the end of the simulation ends in the air, with the
        # interpolator's boundary spline above the surface. In the case studies every arc ends below
        # the surface. (Claude, 2026-12-05)
        if arc_epochs_per_method[maximum_time_step][probe][-1] >= t_final - 1.0:
            continue
        above_surface = np.array([
            np.linalg.norm(benchmark_state_history_per_body[probe][epoch][:3]) >= reference_radius
            for epoch in benchmark_times_per_method[maximum_time_step][probe][:plotted_count]
        ], dtype=bool)
        errors_matrix[i, :probe_errors.size] = np.where(above_surface, probe_errors, np.nan)

    # Zero error (at launch) has no place on a log axis.
    errors_matrix[errors_matrix == 0.0] = np.nan
    errors_matrix_per_method[maximum_time_step] = errors_matrix
    valid_time_mask = np.any(~np.isnan(errors_matrix), axis=0)

    line = ax.plot(
        time_since_launch[valid_time_mask],
        np.nanmedian(errors_matrix[:, valid_time_mask], axis=0),
        linewidth=1.5,
        label=f"dt_max={maximum_time_step}s",
    )[0]
    ax.fill_between(
        time_since_launch[valid_time_mask],
        np.nanmin(errors_matrix[:, valid_time_mask], axis=0),
        np.nanmax(errors_matrix[:, valid_time_mask], axis=0),
        color=line.get_color(),
        alpha=0.25,
    )

ax.set_title("Position error due to interpolation across probes (median, min-max spread)")
ax.set_xlabel("Time since launch (s)")
ax.set_ylabel("Position error (m)")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="best")

fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "interpolation_error_spread.svg", dpi=300)
fig.savefig(CASE_STUDY_OUTPUT / "interpolation_error_spread.png", dpi=500)

summary_lines = [
    f"{small_body_name}: {number_of_probes} probes, launch speed {0.1 * scenario_body.speed_scale:.4f} +- "
    f"{0.03 * scenario_body.speed_scale:.4f} m/s (v_esc {scenario_body.escape_velocity:.4f} m/s), "
    f"rkdp87 at {relative_tolerance:.0e}, benchmark rkf56 higher at {benchmark_time_step} s, "
    f"last {arc_end_points_ignored_in_plot} steps of each arc left out, "
    f"arcs end {termination_depth:.2f} m below the surface, errors only where the probe is above the surface",
    "maximum time step s | max position error m | p99 m | median m",
]
for maximum_time_step, errors_matrix in errors_matrix_per_method.items():
    errors = errors_matrix[~np.isnan(errors_matrix)]
    summary_lines.append(
        f"{maximum_time_step} | {errors.max():.3e} | {np.percentile(errors, 99):.3e} | "
        f"{np.median(errors):.3e}"
    )
# Error at the end of the arcs, when the last k integration steps are left out. The steps before
# impact are not short: the probes fall nearly radially, so the last steps take one to a few minutes
summary_lines += [
    f"End of the arcs, maximum time step {maximum_time_step_to_inspect} s: max error over all probes "
    "when the last k integration steps are left out, and the time they cover before impact",
    "k | max position error m | p99 m | median duration of the last k steps s | max duration s",
]
for k in (0, 1, 2, 3, 4, 6, 10):
    errors_kept = []
    durations = []
    for probe in probes:
        arc_epochs = arc_epochs_per_method[maximum_time_step_to_inspect][probe]
        times = benchmark_times_per_method[maximum_time_step_to_inspect][probe]
        errors = position_interpolation_errors_per_method[maximum_time_step_to_inspect][probe]
        cutoff = arc_epochs[max(len(arc_epochs) - k - 1, 0)]
        errors_kept.append(errors[times <= cutoff])
        durations.append(arc_epochs[-1] - cutoff)
    errors_kept = np.concatenate(errors_kept)
    summary_lines.append(
        f"{k} | {errors_kept.max():.3e} | {np.percentile(errors_kept, 99):.3e} | "
        f"{np.median(durations):.1f} | {np.max(durations):.1f}"
    )
# Error distribution inside the last k integration steps, sampled every benchmark_time_step, as a
# stand-in for the observations taken there (Claude, 2026-12-05)
summary_lines += [
    f"Inside the last k integration steps, maximum time step {maximum_time_step_to_inspect} s: "
    f"errors sampled every {benchmark_time_step} s over all probes",
    "k | samples | median m | p90 m | p99 m | max m | share > 1 cm | share > 3 cm | share > 10 cm",
]
for k in (1, 2, 6):
    errors_inside = []
    for probe in probes:
        arc_epochs = arc_epochs_per_method[maximum_time_step_to_inspect][probe]
        times = benchmark_times_per_method[maximum_time_step_to_inspect][probe]
        errors = position_interpolation_errors_per_method[maximum_time_step_to_inspect][probe]
        errors_inside.append(errors[times > arc_epochs[max(len(arc_epochs) - k - 1, 0)]])
    errors_inside = np.concatenate(errors_inside)
    summary_lines.append(
        f"{k} | {errors_inside.size} | {np.median(errors_inside):.3e} | "
        f"{np.percentile(errors_inside, 90):.3e} | {np.percentile(errors_inside, 99):.3e} | "
        f"{errors_inside.max():.3e} | {np.mean(errors_inside > 0.01):.3f} | "
        f"{np.mean(errors_inside > 0.03):.3f} | {np.mean(errors_inside > 0.1):.3f}"
    )
# Errors only where the probe is above the surface, where it can be observed, and the depth the
# probes fall in their last two integration steps (Claude, 2026-12-05)
summary_lines += [
    f"Above the surface only, maximum time step {maximum_time_step_to_inspect} s: errors sampled every "
    f"{benchmark_time_step} s over all probes",
    "samples | median m | p99 m | max m | share > 1 cm | share > 3 cm | max in the last 2 steps above the surface m",
]
errors_above, errors_above_last_two = [], []
drop_in_last_two_steps = []
arcs_ending_at_final_time = 0
for probe in probes:
    arc_epochs = arc_epochs_per_method[maximum_time_step_to_inspect][probe]
    if arc_epochs[-1] >= t_final - 1.0:
        arcs_ending_at_final_time += 1
        continue
    times = benchmark_times_per_method[maximum_time_step_to_inspect][probe]
    errors = position_interpolation_errors_per_method[maximum_time_step_to_inspect][probe]
    above = np.array([
        np.linalg.norm(benchmark_state_history_per_body[probe][epoch][:3]) >= reference_radius
        for epoch in times
    ])
    errors_above.append(errors[above])
    errors_above_last_two.append(errors[above & (times > arc_epochs[max(len(arc_epochs) - 3, 0)])])
    benchmark_epochs = np.array(sorted(benchmark_state_history_per_body[probe]))
    radii = np.array([np.linalg.norm(benchmark_state_history_per_body[probe][epoch][:3]) for epoch in benchmark_epochs])
    start_of_last_two = arc_epochs[max(len(arc_epochs) - 3, 0)]
    drop_in_last_two_steps.append(
        np.interp(start_of_last_two, benchmark_epochs, radii) - np.interp(arc_epochs[-1], benchmark_epochs, radii)
    )
errors_above = np.concatenate(errors_above)
errors_above_last_two = np.concatenate(errors_above_last_two)
summary_lines.append(
    f"{errors_above.size} | {np.median(errors_above):.3e} | {np.percentile(errors_above, 99):.3e} | "
    f"{errors_above.max():.3e} | {np.mean(errors_above > 0.01):.4f} | {np.mean(errors_above > 0.03):.4f} | "
    f"{errors_above_last_two.max() if errors_above_last_two.size else 0.0:.3e} "
    f"({errors_above_last_two.size} samples)"
)
summary_lines.append(
    f"Arcs that end at the end of the simulation, above the surface, left out of this table and of the "
    f"plots: {arcs_ending_at_final_time} of {len(probes)}"
)
summary_lines.append(
    f"Radial distance fallen in the last 2 integration steps: median {np.median(drop_in_last_two_steps):.1f} m, "
    f"p99 {np.percentile(drop_in_last_two_steps, 99):.1f} m, max {np.max(drop_in_last_two_steps):.1f} m"
)
(CASE_STUDY_OUTPUT / "summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))

# %%
errors_matrix = errors_matrix_per_method[maximum_time_step_to_inspect]
valid_time_mask = np.any(~np.isnan(errors_matrix), axis=0)

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

line = ax.plot(
    time_since_launch[valid_time_mask],
    np.nanmedian(errors_matrix[:, valid_time_mask], axis=0),
    linewidth=1.5,
    label="median",
)[0]
ax.fill_between(
    time_since_launch[valid_time_mask],
    np.nanmin(errors_matrix[:, valid_time_mask], axis=0),
    np.nanmax(errors_matrix[:, valid_time_mask], axis=0),
    color=line.get_color(),
    alpha=0.25,
    label="min-max spread",
)

ax.set_title(
    "Position error due to interpolation across probes, "
    f"dt_max={maximum_time_step_to_inspect}s"
)
ax.set_xlabel("Time since launch (s)")
ax.set_ylabel("Position error (m)")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="best")

fig.tight_layout()
fig.show()
fig.savefig(
    CASE_STUDY_OUTPUT / f"interpolation_error_spread_dt_max_{maximum_time_step_to_inspect}.svg",
    dpi=300,
)
fig.savefig(
    CASE_STUDY_OUTPUT / f"interpolation_error_spread_dt_max_{maximum_time_step_to_inspect}.png",
    dpi=500,
)

# %%
