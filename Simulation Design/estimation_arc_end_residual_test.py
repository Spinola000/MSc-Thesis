"""Noise-free residuals of the estimation model at the true parameters, near the end of each arc.

Runs a case-study script up to its simulated observations, simulates the same observations again
without noise, and computes their residuals with the estimation propagator started from the true
arc initial states, observer states and gravity field. Any residual left is numerical: integration
and ephemeris interpolation in the truth and in the estimation model. Tudat interpolates the
propagated states with a natural cubic spline over the last two integration steps of an arc, so an
estimation arc that ends at its last observation puts that spline on its last observations. The
test is repeated for each `arc_end_margin` of `create_optical_arcs_propagator` (0 ends each arc at
its last observation). The summary also counts the simulated observations in the last integration
steps of each truth arc and those of targets already below the surface. (Claude, 2026-12-05)
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from ASGARD import OUTPUT_DIR

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
arg_parser.add_argument("-s", "--script", default="Bennu_01_single_case.py")
arg_parser.add_argument("-m", "--margins", type=float, nargs="+", default=[0.0, 400.0])
parsed_args, script_args = arg_parser.parse_known_args(sys.argv[1:])

script_path = Path(__file__).resolve().parents[1] / "Case Studies" / parsed_args.script
output_dir = Path(parsed_args.output_dir) if parsed_args.output_dir else (
    OUTPUT_DIR / "Numerical_Analysis" / ("estimation_arc_end_residual_test_" + script_path.stem)
)
output_dir.mkdir(parents=True, exist_ok=True)

# Run the case-study script up to its observation simulation (the IOD cell is the first one after)
source = script_path.read_text()
cut = source.index("# Initial Orbit Determination - gravitational parameter")
source = source[:source.rindex("# %%", 0, cut)]
sys.argv = [str(script_path), "-o", str(output_dir / "case_output"), *script_args]
case = {"__name__": "__main__", "__file__": str(script_path)}
exec(compile(source, str(script_path), "exec"), case)  # noqa: S102

from tudatpy.dynamics import parameters_setup  # noqa: E402
from tudatpy.estimation import estimation_analysis, observable_models_setup  # noqa: E402
from tudatpy.estimation.observations import (  # noqa: E402
    compute_residuals_and_dependent_variables,
    observations_processing,
)

from ASGARD.data_processing.data_handling import OpticalObservationCollectionManager  # noqa: E402
from ASGARD.simulation.simulation_inputs import create_optical_arcs_propagator  # noqa: E402

# Same observations without noise (tudat refuses a zero standard deviation)
camera_per_observer = case["camera_per_observer"]
noise_free_observations = case["camera_pixels_simulator"].simulate_observations(
    noise_level={observer: 1e-12 for observer in camera_per_observer},
    time_between_observations=case["TIME_BETWEEN_OBSERVATIONS"],
    camera_sensor_size={
        observer: camera["sensor_size"] for observer, camera in camera_per_observer.items()
    },
    noise_level_observer_positions=1e-12,
    observation_times_buffer=case["LIGHT_TIME_BUFFER"],
    time_between_position_observations=case["TIME_BETWEEN_CARTESIAN_OBSERVATIONS"],
)
manager = OpticalObservationCollectionManager(observation_collection=noise_free_observations)
manager.split_arcs(
    time_threshold=case["TIME_BETWEEN_OBSERVATIONS"] * 5,
    minimum_number_of_observations=case["MIN_NUMBER_OF_OBSERVATIONS"],
    split_original=True,
)

# True states, read before any estimation propagation overwrites the target ephemerides
bodies = case["bodies"]
true_arc_initial_states = {
    arc_id: bodies.get(arc.observed_body).ephemeris.cartesian_state(arc.arc_start_time)
    for arc_id, arc in manager.arc_dict.items()
}
arcs_per_target: dict[str, list[tuple[float, float]]] = {}
for arc in manager.arc_dict.values():
    arcs_per_target.setdefault(arc.observed_body, []).append((arc.arc_start_time, arc.arc_end_time))

pixel_parser = observations_processing.observation_parser(
    observable_models_setup.model_settings.pixel_coordinates_type
)
bins = [(0.0, 100.0), (100.0, 200.0), (200.0, 400.0), (400.0, np.inf)]
lines = [
    (f"{script_path.name} {' '.join(script_args)}: noise-free pixel residuals with the estimation "
    "model at the true parameters, divided by the pixel noise of each camera"),
    f"{len(manager.arc_dict)} arcs",
]

# Simulated observations in the last integration steps of each target arc, where the interpolated
# truth ephemeris is least accurate, and of targets already below the surface (between the surface
# crossing and the end of the integration step that crosses it; the occultation check does not
# reject a target inside the body on the side facing the camera)
state_history_per_body = case["state_history_per_body"]
times_per_target: dict[str, list[float]] = {target: [] for target in case["target_list"]}
for observation_set in case["original_simulated_observations"].get_single_observation_sets(
    pixel_parser
):
    target = observation_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.transmitter
    ).body_name
    if target in times_per_target:
        times_per_target[target].extend(
            epoch.to_float() for epoch in observation_set.observation_times
        )

last_steps = (1, 2, 6)
counts = {k: 0 for k in last_steps}
arcs_with_observations = {k: 0 for k in last_steps}
durations: dict[int, list[float]] = {k: [] for k in last_steps}
total = impact_arcs = below_surface = arcs_with_below_surface = 0
for target, times in times_per_target.items():
    epochs = np.array(sorted(state_history_per_body[target]), dtype=float)
    times = np.asarray(times, dtype=float)
    total += len(times)
    impact_arcs += epochs[-1] < case["sim_end"] - 1.0
    if len(times) > 0:
        # Cubic Hermite interpolation between the integration epochs; a straight line lies
        # centimetres inside the curved fall and flags observations just above the surface
        states = np.array([np.asarray(state_history_per_body[target][epoch], dtype=float)[:6]
                           for epoch in sorted(state_history_per_body[target])])
        index = np.clip(np.searchsorted(epochs, times, side="right") - 1, 0, len(epochs) - 2)
        h = (epochs[index + 1] - epochs[index])[:, None]
        u = ((times - epochs[index]) / h[:, 0])[:, None]
        positions = (
            (2 * u**3 - 3 * u**2 + 1) * states[index, :3]
            + (u**3 - 2 * u**2 + u) * h * states[index, 3:]
            + (-2 * u**3 + 3 * u**2) * states[index + 1, :3]
            + (u**3 - u**2) * h * states[index + 1, 3:]
        )
        inside = int(np.sum(np.linalg.norm(positions, axis=1) < case["small_body_radius"]))
        below_surface += inside
        arcs_with_below_surface += inside > 0
    for k in last_steps:
        if len(epochs) <= k:
            continue
        durations[k].append(epochs[-1] - epochs[-1 - k])
        in_last_steps = int(np.sum(times > epochs[-1 - k]))
        counts[k] += in_last_steps
        arcs_with_observations[k] += in_last_steps > 0

lines.append(
    f"Simulated pixel observations in the last integration steps of the target arcs "
    f"({len(times_per_target)} arcs, {impact_arcs} end at the surface, {total} pixel observations, "
    f"counted per observer link)"
)
for k in last_steps:
    lines.append(
        f"  last {k} step(s): {counts[k]} observations ({100 * counts[k] / max(total, 1):.2f} %), "
        f"in {arcs_with_observations[k]} arcs, "
        f"{counts[k] / max(len(times_per_target), 1):.2f} per arc; "
        f"duration median {np.median(durations[k]):.1f} s, max {np.max(durations[k]):.1f} s"
    )
lines.append(
    f"  target below the surface: {below_surface} observations "
    f"({100 * below_surface / max(total, 1):.2f} %), in {arcs_with_below_surface} arcs"
)

results = {}
for margin in parsed_args.margins:
    propagator_settings = create_optical_arcs_propagator(
        optical_observations_manager=manager,
        bodies=bodies,
        central_body=case["SMALL_BODY_NAME"],
        acceleration_settings=case["observer_acceleration_settings_est"],
        acceleration_settings_targets=case["optical_target_acceleration_settings_est"],
        integrator_settings_multi_arcs=case["integrator_settings_multi_arcs"],
        integrator_settings_single_arc=case["integrator_settings_single_arc"],
        targets_initial_states=true_arc_initial_states,
        observers_initial_states=case["observer_initial_states"],
        light_time_buffer=case["LIGHT_TIME_BUFFER"],
        arc_end_margin=margin,
    )
    parameters = parameters_setup.create_parameter_set(
        parameters_setup.initial_states(propagator_settings, bodies), bodies
    )
    estimator = estimation_analysis.Estimator(
        bodies,
        estimated_parameters=parameters,
        observation_settings=case["camera_pixels_simulator"].observation_settings,
        propagator_settings=propagator_settings,
    )
    compute_residuals_and_dependent_variables(
        manager.observation_collection, estimator.observation_simulators, bodies
    )
    time_to_end, normalised = [], []
    for observation_set in manager.observation_collection.get_single_observation_sets(pixel_parser):
        link = observation_set.link_definition
        target = link.link_end_id(observable_models_setup.links.LinkEndType.transmitter).body_name
        observer = link.link_end_id(observable_models_setup.links.LinkEndType.receiver).body_name
        times = np.array([epoch.to_float() for epoch in observation_set.observation_times])
        residuals = np.asarray(observation_set.concatenated_residuals, dtype=float).reshape(-1, 2)
        ends = np.full(times.shape, np.nan)
        for start, end in arcs_per_target.get(target, []):
            ends[(times >= start - 1e-3) & (times <= end + 1e-3)] = end
        keep = np.isfinite(ends)
        time_to_end.append(ends[keep] - times[keep])
        normalised.append(
            np.linalg.norm(residuals[keep], axis=1) / camera_per_observer[observer]["noise_std"]
        )
    time_to_end = np.concatenate(time_to_end)
    normalised = np.concatenate(normalised)
    results[margin] = (time_to_end, normalised)
    lines.append(f"arc_end_margin {margin:.0f} s: {normalised.size} pixel observations")
    lines.append(
        "time before the last observation of the arc s | observations | median | p99 | max"
    )
    for low, high in bins:
        selection = normalised[(time_to_end >= low) & (time_to_end < high)]
        if selection.size:
            lines.append(
                f"[{low:.0f}, {high:.0f}) | {selection.size} | {np.median(selection):.2e} | "
                f"{np.percentile(selection, 99):.2e} | {selection.max():.2e}"
            )
    lines.append(
        f"all | {normalised.size} | {np.median(normalised):.2e} | "
        f"{np.percentile(normalised, 99):.2e} | {normalised.max():.2e}"
    )

print("\n".join(lines))
(output_dir / "summary.txt").write_text("\n".join(lines) + "\n")

fig, ax = plt.subplots(figsize=(8, 4.5))
for margin, (time_to_end, normalised) in results.items():
    ax.scatter(
        np.maximum(time_to_end, 1.0), np.maximum(normalised, 1e-6), s=2, alpha=0.4,
        label=f"arcs end {margin:.0f} s after the last observation" if margin > 0
        else "arcs end at the last observation",
    )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Time before the last observation of the arc [s]")
ax.set_ylabel("Noise-free residual / pixel noise [-]")
ax.grid(True, which="both", alpha=0.3)
ax.legend(markerscale=4)
fig.tight_layout()
fig.savefig(output_dir / "residuals_before_arc_end.svg", dpi=300)
