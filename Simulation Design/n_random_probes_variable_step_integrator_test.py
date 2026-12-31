"""Test variable step integrator settings for n random probes propagation.

This script tests multiple variable step integrators and relative tolerances for propagation
of n random hopping probes around a small body, against the 1 s fixed step benchmark used in
n_random_probes_interpolator_test.py.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import create_dynamics_simulator
from tudatpy.math import interpolators

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels
from ASGARD.simulation.scenario_bodies import DefaultScenarioBodies, add_scenario_body_settings
from ASGARD.simulation.simulation_inputs import get_rnd_surface_initial_states

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument(
    "-b", "--body", choices=[body.value.name for body in DefaultScenarioBodies], default="Bennu"
)
arg_parser.add_argument("-n", "--number_of_probes", type=int, default=400)
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

load_all_spice_kernels()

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

# Benchmark, as in n_random_probes_interpolator_test
benchmark_time_step = 1  # seconds
benchmark_integrator = propagation_setup.integrator.rkf_56
benchmark_order = propagation_setup.integrator.OrderToIntegrate.higher
benchmark_interpolation_points = 8

# Variable step integrators to test, the minimum step is bound by the benchmark time step
integrators_to_test = {
    "RKF4(5)": propagation_setup.integrator.rkf_45,
    "RKF5(6)": propagation_setup.integrator.rkf_56,
    "RKF7(8)": propagation_setup.integrator.rkf_78,
    "RKDP8(7)": propagation_setup.integrator.rkdp_87,
    "RKF8(9)": propagation_setup.integrator.rkf_89,
}
relative_tolerances_to_test = np.logspace(-14, -6, 9)
minimum_time_step = benchmark_time_step  # seconds
maximum_time_step = np.inf  # seconds

# Integrator setting circled in red on the plots, None to disable
highlighted_integrator = {"name": "RKF7(8)", "relative_tolerance": 1e-10}

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Numerical_Analysis" / "n_random_probes_variable_step_integrator_test"
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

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
            reference_radius,
            use_as_lower_limit=True,
    )
],
fulfill_single_condition=True) for probe in probes}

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

bodies = environment_setup.create_system_of_bodies(bodies_settings)

# ============================================================================
# BENCHMARK PROPAGATION
# ============================================================================

print("Running benchmark propagation...")

benchmark_acceleration_models = {probe: propagation_setup.create_acceleration_models(
    bodies,
    {probe: acceleration_settings},
    bodies_to_propagate=[probe],
    central_bodies=[small_body_name]
) for probe in probes}

benchmark_integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
    benchmark_time_step, benchmark_integrator, benchmark_order
)

benchmark_propagator_settings = propagation_setup.propagator.multi_arc(
    [
        propagation_setup.propagator.translational(
            central_bodies=[small_body_name],
            acceleration_models=benchmark_acceleration_models[probe],
            bodies_to_integrate=[probe],
            initial_states=probe_initial_states[probe],
            initial_time=probe_initial_times[probe],
            integrator_settings=benchmark_integrator_settings,
            termination_settings=termination_settings[probe],
            propagator=propagation_setup.propagator.cowell,
        )
        for probe in probes
    ],
)

benchmark_results = create_dynamics_simulator(
    bodies, benchmark_propagator_settings
).propagation_results

# The last benchmark state is below the surface, where the spherical harmonics diverge; it is
# dropped so it does not corrupt the interpolation of the final second before impact.
benchmark_state_history_per_body = {
    probe: dict(list(benchmark_results.single_arc_results[i].state_history.items())[:-1])
    for i, probe in enumerate(probes)
}

# Variable step epochs do not fall on the benchmark grid, so the benchmark is interpolated. Only
# the Lagrange interval free of boundary effects is used, Tudat's cubic spline fallback at the
# edges has a natural end condition with errors far above the integration errors.
benchmark_interpolator_per_body = {
    probe: interpolators.create_one_dimensional_vector_interpolator(
        benchmark_state_history_per_body[probe],
        interpolators.lagrange_interpolation(
            benchmark_interpolation_points,
            lagrange_boundary_handling=interpolators.lagrange_no_boundary_interpolation,
        ),
    )
    for probe in probes
}
benchmark_valid_interval_per_body = {
    probe: (
        list(benchmark_state_history_per_body[probe])[benchmark_interpolation_points // 2 - 1],
        list(benchmark_state_history_per_body[probe])[-(benchmark_interpolation_points // 2)],
    )
    for probe in probes
}

# ============================================================================
# PROPAGATION TESTS
# ============================================================================

# Results are reduced right after each propagation; keeping every dense low-tolerance
# history for all integrators at once does not fit in memory.
max_position_error_per_integrator: dict[str, list[float]] = {}
max_velocity_error_per_integrator: dict[str, list[float]] = {}
function_evaluations_per_integrator: dict[str, list[int]] = {}

for integrator_name, coefficient_set in integrators_to_test.items():
    print(f"\nTesting integrator: {integrator_name}")
    max_position_error_per_integrator[integrator_name] = []
    max_velocity_error_per_integrator[integrator_name] = []
    function_evaluations_per_integrator[integrator_name] = []

    for relative_tolerance in relative_tolerances_to_test:
        print(f"  Relative tolerance: {relative_tolerance:.0e}")

        integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
            initial_time_step=minimum_time_step,
            coefficient_set=coefficient_set,
            step_size_control_settings=(
                propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance(
                    relative_tolerance,
                    relative_tolerance,
                )
            ),
            step_size_validation_settings=propagation_setup.integrator.step_size_validation(
                minimum_step=minimum_time_step,
                maximum_step=maximum_time_step,
                minimum_step_size_handling=(
                    propagation_setup.integrator.set_to_minimum_step_silently
                ),
            ),
        )

        acceleration_models = {probe: propagation_setup.create_acceleration_models(
            bodies,
            {probe: acceleration_settings},
            bodies_to_propagate=[probe],
            central_bodies=[small_body_name]
        ) for probe in probes}
        propagator_settings = propagation_setup.propagator.multi_arc(
            [
                propagation_setup.propagator.translational(
                    central_bodies=[small_body_name],
                    acceleration_models=acceleration_models[probe],
                    bodies_to_integrate=[probe],
                    initial_states=probe_initial_states[probe],
                    initial_time=probe_initial_times[probe],
                    integrator_settings=integrator_settings,
                    termination_settings=termination_settings[probe],
                    propagator=propagation_setup.propagator.cowell,
                )
                for probe in probes
            ],
        )

        all_results = create_dynamics_simulator(
            bodies, propagator_settings
        ).propagation_results.single_arc_results

        all_position_errors = []
        all_velocity_errors = []
        for i, probe in enumerate(probes):
            state_history = all_results[i].state_history
            valid_start, valid_end = benchmark_valid_interval_per_body[probe]
            for epoch in [epoch for epoch in state_history if valid_start <= epoch <= valid_end]:
                state_error = (
                    state_history[epoch]
                    - benchmark_interpolator_per_body[probe].interpolate(epoch)
                )
                all_position_errors.append(np.linalg.norm(state_error[:3]))
                all_velocity_errors.append(np.linalg.norm(state_error[3:]))

        max_position_error_per_integrator[integrator_name].append(
            np.nanmax(all_position_errors)
        )
        max_velocity_error_per_integrator[integrator_name].append(
            np.nanmax(all_velocity_errors)
        )
        function_evaluations_per_integrator[integrator_name].append(
            sum(result.total_number_of_function_evaluations for result in all_results)
        )
        print(
            f"    max position error: {max_position_error_per_integrator[integrator_name][-1]:.3e}"
            f" m, function evaluations: {function_evaluations_per_integrator[integrator_name][-1]}"
        )

benchmark_function_evaluations = sum(
    result.total_number_of_function_evaluations
    for result in benchmark_results.single_arc_results
)

summary_lines = [
    f"{small_body_name}: {number_of_probes} probes, launch speed {0.1 * scenario_body.speed_scale:.4f} +- "
    f"{0.03 * scenario_body.speed_scale:.4f} m/s (v_esc {scenario_body.escape_velocity:.4f} m/s), "
    f"benchmark rkf56 higher at {benchmark_time_step} s ({benchmark_function_evaluations} function evaluations)",
    "integrator | relative and absolute tolerance | max position error m | max velocity error m/s | function evaluations",
]
for integrator_name in integrators_to_test:
    for i, relative_tolerance in enumerate(relative_tolerances_to_test):
        summary_lines.append(
            f"{integrator_name} | {relative_tolerance:.0e} | "
            f"{max_position_error_per_integrator[integrator_name][i]:.3e} | "
            f"{max_velocity_error_per_integrator[integrator_name][i]:.3e} | "
            f"{function_evaluations_per_integrator[integrator_name][i]}"
        )
(CASE_STUDY_OUTPUT / "summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))

# %% ============================================================================
# PLOTTING
# ============================================================================

if highlighted_integrator is not None:
    highlighted_name = highlighted_integrator["name"]
    highlighted_index = np.flatnonzero(
        np.isclose(relative_tolerances_to_test, highlighted_integrator["relative_tolerance"])
    )[0]
    highlighted_label = (
        f"{highlighted_name}, tol={highlighted_integrator['relative_tolerance']:.0e}"
    )
    highlighted_marker_style = {
        "s": 250, "facecolors": "none", "edgecolors": "red", "linewidths": 2, "zorder": 3
    }

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

if highlighted_integrator is not None:
    for ax, highlighted_errors in zip(
        axs, [max_position_error_per_integrator, max_velocity_error_per_integrator]
    ):
        ax.scatter(
            function_evaluations_per_integrator[highlighted_name][highlighted_index],
            highlighted_errors[highlighted_name][highlighted_index],
            label=highlighted_label,
            **highlighted_marker_style,
        )

for integrator_name, max_position_errors in max_position_error_per_integrator.items():
    axs[0].plot(
        function_evaluations_per_integrator[integrator_name],
        max_position_errors,
        label=integrator_name,
        marker="o",
    )
    axs[1].plot(
        function_evaluations_per_integrator[integrator_name],
        max_velocity_error_per_integrator[integrator_name],
        label=integrator_name,
        marker="o",
    )

for ax, quantity in zip(axs, ["position error (m)", "velocity error (m/s)"]):
    ax.axvline(
        benchmark_function_evaluations, color="k", linestyle="--", label="Benchmark"
    )
    ax.set_xlabel("Number of function evaluations")
    ax.set_ylabel(f"Max {quantity}")
    ax.set_title(f"Max {quantity.split(' (')[0]} vs number of function evaluations")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid()

fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "max_error_vs_function_evaluations.svg", dpi=300)

# %%
fig, axs = plt.subplots(1, 2, figsize=(14, 6))

if highlighted_integrator is not None:
    for ax, highlighted_values in zip(
        axs, [max_position_error_per_integrator, function_evaluations_per_integrator]
    ):
        ax.scatter(
            relative_tolerances_to_test[highlighted_index],
            highlighted_values[highlighted_name][highlighted_index],
            label=highlighted_label,
            **highlighted_marker_style,
        )

for integrator_name, max_position_errors in max_position_error_per_integrator.items():
    axs[0].plot(
        relative_tolerances_to_test, max_position_errors, label=integrator_name, marker="o"
    )
    axs[1].plot(
        relative_tolerances_to_test,
        function_evaluations_per_integrator[integrator_name],
        label=integrator_name,
        marker="o",
    )

axs[1].axhline(benchmark_function_evaluations, color="k", linestyle="--", label="Benchmark")

axs[0].set_ylabel("Max position error (m)")
axs[0].set_title("Max position error vs relative tolerance")
axs[1].set_ylabel("Number of function evaluations")
axs[1].set_title("Number of function evaluations vs relative tolerance")
for ax in axs:
    ax.set_xlabel("Relative tolerance")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid()

fig.tight_layout()
fig.show()
fig.savefig(CASE_STUDY_OUTPUT / "max_error_vs_relative_tolerance.svg", dpi=300)

# %%
