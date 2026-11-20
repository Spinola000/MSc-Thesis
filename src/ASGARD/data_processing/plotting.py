""" Plotting module for ASGARD tool

Contains functions for plotting the results of the estimation process.
"""

import numpy as np
from cycler import cycler
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    cartesian_to_spherical,
    keplerian_to_cartesian,
)
from tudatpy.astro.two_body_dynamics import propagate_kepler_orbit
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.estimation import estimation_analysis, observable_models_setup
from tudatpy.estimation.estimation_analysis import CovarianceAnalysisOutput
from tudatpy.estimation.observations import ObservationCollection, observations_processing
from tudatpy.plotting import trajectory_3d as tudat_trajectory_3d  # noqa: F401

from ASGARD.data_processing.data_handling import (
    CovarianceRecord,
    EstimationRecord,
    HarmonicBlockIndices,
    OpticalObservationArcInfo,
    OpticalObservationCollectionManager,
    ParameterIndices,
    get_arc_short_string,
    get_harmonic_magnitudes_per_degree,
    get_pixel_residual_components_per_arc,
    get_state_history_per_body,
)
from ASGARD.estimation.initial_orbit_determination import IOD_Result


def _plot_bodies_on_3d_ax(
    ax: plt.Axes,
    state_history_per_body: dict[str, dict[float, np.ndarray]],
    bodies: list[str],
    mark_size: int,
) -> None:
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    first_markers_added = False
    for i, body in enumerate(bodies):
        body_history = state_history_per_body.get(body, {})
        if not body_history:
            continue
        positions = np.array([s[:3] for s in body_history.values()])
        color = color_cycle[i % len(color_cycle)] if color_cycle else None
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label=body, color=color)
        start_label: str | None = "Initial time" if not first_markers_added else None
        end_label: str | None = "Final time" if not first_markers_added else None
        ax.scatter(*positions[0], color="g", marker="o", s=mark_size, label=start_label)
        ax.scatter(*positions[-1], color="r", marker="x", s=mark_size, label=end_label)
        first_markers_added = True


def trajectory_3d(
    state_history: dict[str, np.ndarray] | dict[str, dict[float, np.ndarray]],
    central_body_name: str,
    mark_size: int = 50,
    *,
    full_body_list: list[str] | None = None,
    bodies_to_plot: list[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    # Convert combined format to per-body if needed
    first_value = next(iter(state_history.values()))
    if isinstance(first_value, dict):
        state_history_per_body = state_history
    else:
        state_history_per_body = get_state_history_per_body(state_history, full_body_list)

    bodies = bodies_to_plot if bodies_to_plot is not None else list(state_history_per_body.keys())

    fig = plt.figure(dpi=200)
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(0, 0, 0, color="k", s=mark_size * 2, label=central_body_name)
    _plot_bodies_on_3d_ax(ax, state_history_per_body, bodies, mark_size)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()

    return fig, ax


def trajectory_3d_no_identification(
    state_history: dict[str, np.ndarray] | dict[str, dict[float, np.ndarray]],
    bodies_to_identify: list[str],
    central_body_name: str,
    mark_size: int = 50,
    full_body_list: list[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    # Convert combined format to per-body if needed
    first_value = next(iter(state_history.values()))
    if isinstance(first_value, dict):
        state_history_per_body = state_history
    else:
        state_history_per_body = get_state_history_per_body(state_history, full_body_list)

    all_bodies = list(state_history_per_body.keys())
    identified_bodies = [b for b in all_bodies if b in bodies_to_identify]
    other_bodies = [b for b in all_bodies if b not in bodies_to_identify]

    fig = plt.figure(dpi=200)
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(0, 0, 0, color="k", s=mark_size * 2, label=central_body_name)
    _plot_bodies_on_3d_ax(ax, state_history_per_body, identified_bodies, mark_size)

    other_bodies_color = "tab:cyan"
    other_bodies_label = "Probes"
    for body in other_bodies:
        positions = np.array([s[:3] for s in state_history_per_body[body].values()])
        if positions.size > 0:
            ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                    color=other_bodies_color, linestyle="--", linewidth=0.5, alpha=0.5,
                    label=other_bodies_label)
            other_bodies_label = "_nolegend_"

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")

    handles, labels = ax.get_legend_handles_labels()
    filtered = [(h, l) for h, l in zip(handles, labels) if l and l != "_nolegend_"]
    if filtered:
        ax.legend(*zip(*filtered))

    return fig, ax

def _kepler_deviation_over_arc(
    body_history: dict,
    arc_start_time: float,
    arc_end_time: float,
    mu: float,
) -> dict[str, np.ndarray]:
    """Elapsed times since the arc start, position and velocity deviations from a pure
    Keplerian orbit, and the true distances to the central body and speeds, for every state
    history epoch inside the arc.

    The Keplerian orbit is initialized on the first state history epoch inside the arc, so the
    last entry is the deviation accumulated over the full arc.
    """
    times = np.array([float(epoch) for epoch in body_history])
    states = np.array(list(body_history.values()))

    in_arc = (times >= arc_start_time) & (times <= arc_end_time)
    if np.count_nonzero(in_arc) < 2:
        raise RuntimeError(
            "Not enough state history points inside the arc to compute Keplerian deviation."
        )
    times = times[in_arc]
    states = states[in_arc]

    elapsed_times = times - times[0]
    initial_kepler_elements = cartesian_to_keplerian(states[0], mu)
    kepler_states = np.array([
        keplerian_to_cartesian(
            propagate_kepler_orbit(initial_kepler_elements, elapsed_time, mu), mu
        )
        for elapsed_time in elapsed_times
    ])
    return {
        "elapsed_times": elapsed_times,
        "position_deviations": np.linalg.norm(states[:, :3] - kepler_states[:, :3], axis=1),
        "velocity_deviations": np.linalg.norm(states[:, 3:] - kepler_states[:, 3:], axis=1),
        "radii": np.linalg.norm(states[:, :3], axis=1),
        "speeds": np.linalg.norm(states[:, 3:], axis=1),
    }


def plot_kepler_deviation_per_arc(
    state_history_per_body: dict[str, dict],
    optical_observations_manager: OpticalObservationCollectionManager,
    bodies: SystemOfBodies,
    central_body_name: str,
    *,
    relative_to_radius: bool = False,
    show_full_history: bool = True,
    reference_time: float | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot how far each observed arc drifts from a pure Keplerian orbit, versus arc length.

    Position deviation on the left, velocity deviation on the right, one dot per arc,
    propagating a Keplerian orbit from the first to the last state history epoch inside the
    arc. Read at a given elapsed time, the velocity panel bounds the velocity mismatch at the
    end of a Keplerian (e.g. patched Lambert) segment of that length.

    Args:
        state_history_per_body: True state history per body, relative to the central body.
        optical_observations_manager: Manager holding the observation arcs to evaluate.
        bodies: System of bodies, used for the central body gravitational parameter.
        central_body_name: Name of the central body.
        relative_to_radius: Normalize each position deviation by the true distance to the
            central body, and each velocity deviation by the true speed.
        show_full_history: Also draw, per arc, the deviation as a function of the time elapsed
            since the start of the arc, ending on the dot.
        reference_time: If set, mark this elapsed time [s] (e.g. a patched Lambert segment
            length) and give the median and 90th percentile of the deviation reached there
            by the arcs that last that long, interpolated in each arc's history.

    Returns:
        The figure and its two axes (position, velocity).
    """
    mu = bodies.get_body(central_body_name).gravitational_parameter

    deviations_per_arc = []
    for arc in optical_observations_manager:
        deviations = _kepler_deviation_over_arc(
            state_history_per_body[arc.observed_body], arc.arc_start_time, arc.arc_end_time, mu
        )
        if relative_to_radius:
            deviations["position_deviations"] = (
                deviations["position_deviations"] / deviations["radii"]
            )
            deviations["velocity_deviations"] = (
                deviations["velocity_deviations"] / deviations["speeds"]
            )
        deviations_per_arc.append(deviations)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=150)
    for ax, quantity, name, unit in (
        (axes[0], "position_deviations", "Position", "[m]"),
        (axes[1], "velocity_deviations", "Velocity", "[m/s]"),
    ):
        if show_full_history:
            for deviations in deviations_per_arc:
                ax.plot(
                    deviations["elapsed_times"][1:], deviations[quantity][1:],
                    color="tab:blue", linewidth=0.7, alpha=0.4,
                )
        ax.scatter(
            [deviations["elapsed_times"][-1] for deviations in deviations_per_arc],
            [deviations[quantity][-1] for deviations in deviations_per_arc],
            color="tab:blue", s=25, alpha=0.8,
        )
        if reference_time is not None:
            at_reference = np.array([
                np.interp(reference_time, deviations["elapsed_times"], deviations[quantity])
                for deviations in deviations_per_arc
                if deviations["elapsed_times"][-1] >= reference_time
            ])
            if at_reference.size:
                ax.axvline(
                    reference_time, color="k", linestyle="--", linewidth=1.0,
                    label=(
                        f"At {reference_time:.0f} s ({at_reference.size} arcs): median "
                        f"{np.median(at_reference):.2e}, p90 {np.percentile(at_reference, 90):.2e}"
                    ),
                )
                ax.legend(loc="upper left")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time since start of arc [s]" if show_full_history else "Arc length [s]")
        ax.set_ylabel(
            f"{name} deviation from Keplerian orbit "
            + ("[-]" if relative_to_radius else unit)
        )
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"Departure from two-body motion around {central_body_name} over each arc")

    return fig, axes


def plot_straight_line_deviation_per_arc(
    state_history_per_body: dict[str, dict],
    optical_observations_manager: OpticalObservationCollectionManager,
    central_body_name: str,
    *,
    relative_to_radius: bool = False,
    show_full_history: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot how far each observed arc drifts from straight-line motion, versus arc length.

    One dot per arc, propagating r0 + v0 * t from the first to the last state history epoch
    inside the arc.

    Args:
        state_history_per_body: True state history per body, relative to the central body.
        optical_observations_manager: Manager holding the observation arcs to evaluate.
        central_body_name: Name of the central body.
        relative_to_radius: Normalize each deviation by the true distance to the central body.
        show_full_history: Also draw, per arc, the deviation as a function of the time elapsed
            since the start of the arc, ending on the dot.
    """
    history_per_arc = {}
    for i, arc in enumerate(optical_observations_manager):
        body_history = state_history_per_body[arc.observed_body]
        times = np.array([float(epoch) for epoch in body_history])
        states = np.array(list(body_history.values()))
        in_arc = (times >= arc.arc_start_time) & (times <= arc.arc_end_time)
        if np.count_nonzero(in_arc) < 2:
            raise RuntimeError(
                "Not enough state history points inside the arc to compute straight-line "
                "deviation."
            )
        times = times[in_arc]
        states = states[in_arc]

        elapsed_times = times - times[0]
        straight_line_positions = states[0, :3] + elapsed_times[:, None] * states[0, 3:6]
        deviations = np.linalg.norm(states[:, :3] - straight_line_positions, axis=1)
        if relative_to_radius:
            deviations = deviations / np.linalg.norm(states[:, :3], axis=1)
        history_per_arc[get_arc_short_string(arc, i + 1)] = (elapsed_times, deviations)

    arc_lengths = np.array([elapsed_times[-1] for elapsed_times, _ in history_per_arc.values()])
    deviations = np.array([arc_deviations[-1] for _, arc_deviations in history_per_arc.values()])

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    if show_full_history:
        for elapsed_times, arc_deviations in history_per_arc.values():
            ax.plot(
                elapsed_times[1:], arc_deviations[1:], color="tab:blue", linewidth=0.7, alpha=0.4
            )
    ax.scatter(arc_lengths, deviations, color="tab:blue", s=25, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time since start of arc [s]" if show_full_history else "Arc length [s]")
    ax.set_ylabel(
        "Deviation from straight-line motion [-]" if relative_to_radius
        else "Deviation from straight-line motion [m]"
    )
    ax.set_title(f"Departure from straight-line motion near {central_body_name} over each arc")
    ax.grid(True, which="both", alpha=0.3)

    return fig, ax


def plot_IOD_errors_per_arc_length(
    iod_result: IOD_Result,
    optical_observations_manager: OpticalObservationCollectionManager,
    bodies: SystemOfBodies,
    *,
    plot_both_lambert_solutions: bool = False,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot the IOD state errors against the arc length, before and after refinement.

    Before refinement, each arc shows the Lambert solution the refinement kept: the two-range
    Gooding state (ranges at the first and last observation) or the patched-Lambert state
    (ranges at every knot). An arc whose refinement failed shows the Gooding state.

    Args:
        iod_result: Output of `IOD_N_Gooding`.
        optical_observations_manager: Manager holding the arcs the IOD was run on.
        bodies: System of bodies, used for the true probe states.
        plot_both_lambert_solutions: Draw the Gooding and patched-Lambert states as two
            series, for every arc, instead of only the one the refinement kept.
    """
    if plot_both_lambert_solutions:
        states_per_stage = {
            "Gooding, first and last range": (
                iod_result.final_states_N_Good_per_arc, "tab:blue"
            ),
            "Patched Lambert, knot ranges": (
                iod_result.patched_lambert_states_per_arc, "tab:green"
            ),
        }
    else:
        kept_lambert_states = {
            identifier: (
                iod_result.patched_lambert_states_per_arc[identifier]
                if iod_result.refinement_candidate_per_arc.get(identifier) == "patched Lambert"
                else gooding_state
            )
            for identifier, gooding_state in iod_result.final_states_N_Good_per_arc.items()
        }
        states_per_stage = {"Lambert, kept for refinement": (kept_lambert_states, "tab:blue")}
    states_per_stage["Refined"] = (iod_result.initial_states_per_arc, "tab:orange")
    arc_dict = optical_observations_manager.arc_dict

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), dpi=150, sharex=True)
    for label, (states_per_arc, color) in states_per_stage.items():
        errors = []
        for identifier, state in states_per_arc.items():
            arc = arc_dict[identifier]
            true_state = bodies.get(arc.observed_body).ephemeris.cartesian_state(
                iod_result.initial_times_per_arc[identifier]
            )
            errors.append([
                arc.length,
                np.linalg.norm(state[:3] - true_state[:3]),
                np.linalg.norm(state[3:] - true_state[3:]),
            ])
        if not errors:
            continue
        errors = np.array(errors)
        ax[0].scatter(errors[:, 0], errors[:, 1], color=color, s=25, alpha=0.7, label=label)
        ax[1].scatter(errors[:, 0], errors[:, 2], color=color, s=25, alpha=0.7, label=label)
    ax[0].set_ylabel("Position error [m]")
    ax[1].set_ylabel("Velocity error [m/s]")
    ax[1].set_xlabel("Arc length [s]")
    for axis in ax:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(loc="best")
    ax[0].set_title("IOD errors per stage")

    return fig, ax


def plot_pixel_coordinates(
    simulated_observations: ObservationCollection,
    color_skip: int = 0,
    *,
    bodies_to_plot: list[str] | None = None,
    observers_to_plot: list[str] | None = None,
    plot_computed_observations: bool = False
) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
    )
    simulated_pixels_observations = simulated_observations.get_single_observation_sets(
        pixels_parser
    )

    # Phase 1: Organize observations by observer and observed body
    observations_by_observer: dict[str, dict[str, np.ndarray]] = {}

    for observation_set in simulated_pixels_observations:
        if plot_computed_observations:
            observations = np.array(observation_set.computed_observations)
        else:
            observations = np.array(observation_set.list_of_observations)
        observed_body = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        observer = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).body_name

        if bodies_to_plot is not None and observed_body not in bodies_to_plot:
            continue

        if observer not in observations_by_observer:
            observations_by_observer[observer] = {}

        if observed_body not in observations_by_observer[observer]:
            observations_by_observer[observer][observed_body] = observations
        else:
            observations_by_observer[observer][observed_body] = np.vstack(
                (observations_by_observer[observer][observed_body], observations)
            )

    # Phase 2: Filter observers and determine grid layout
    unique_observers = list(observations_by_observer.keys())
    if observers_to_plot is not None:
        unique_observers = [o for o in unique_observers if o in observers_to_plot]

    unique_observers.sort()  # For consistent ordering
    num_observers = len(unique_observers)

    if num_observers == 0:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
        ax.text(0.5, 0.5, 'No observations to plot', ha='center', va='center',
                transform=ax.transAxes)
        return fig, ax

    # Determine grid: single plot for 1, n by 2 for multiple
    if num_observers == 1:
        nrows, ncols = 1, 1
    else:
        ncols = 2
        nrows = (num_observers + 1) // 2

    fig_width = 10 * ncols + 4  # Extra space for legend on the right
    fig_height = 8 * nrows


    fig, axs = plt.subplots(
        nrows, ncols,
        figsize=(fig_width, fig_height),
        constrained_layout=False,
        dpi=100
    )

    # Normalize axs to 2D array for uniform indexing
    if num_observers == 1:
        axs = np.array([[axs]])
    elif nrows == 1:
        axs = axs.reshape(1, -1)
    else:
        axs = axs.reshape(nrows, ncols)

    # Hide unused subplots
    for i in range(num_observers, nrows * ncols):
        row = i // ncols
        col = i % ncols
        axs[row, col].set_visible(False)

    # Phase 3: Plot data for each observer
    default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])

    for plot_idx, observer in enumerate(unique_observers):
        row = plot_idx // ncols
        col = plot_idx % ncols
        ax = axs[row, col]

        # Set color cycle
        if default_colors:
            color_offset = max(0, color_skip) % len(default_colors)
            shifted_colors = default_colors[color_offset:] + default_colors[:color_offset]
            ax.set_prop_cycle(color=shifted_colors)

        # Plot pixel tracks for each observed body
        for observed_body in sorted(observations_by_observer[observer].keys()):
            observations = observations_by_observer[observer][observed_body]
            if observations.size != 0:
                u = observations[:, 0]
                v = observations[:, 1]
                ax.scatter(u, v, label=observed_body, s=10)

        # Mark first and last observations for all bodies, label only once
        first_label_added = False
        last_label_added = False
        for observed_body in sorted(observations_by_observer[observer].keys()):
            observations = observations_by_observer[observer][observed_body]
            if observations.size > 0:
                u = observations[:, 0]
                v = observations[:, 1]

                first_label = "First obs" if not first_label_added else None
                last_label = "Last obs" if not last_label_added else None

                ax.scatter(u[0], v[0], color="g", marker="o", s=50,
                          label=first_label, zorder=5)
                ax.scatter(u[-1], v[-1], color="r", marker="x", s=50,
                          label=last_label, zorder=5)

                if first_label:
                    first_label_added = True
                if last_label:
                    last_label_added = True

        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.set_title(f"Observer: {observer}")
        ax.grid(True)

        # Configure legend with appropriate column count, positioned to the right
        handles, labels = ax.get_legend_handles_labels()
        num_items = len(labels)
        ncol_legend = max(1, (num_items + 4) // 30)  # Fewer columns for vertical layout
        ax.legend(fontsize="small", loc="center left",
                 bbox_to_anchor=(1.02, 0.5), ncol=ncol_legend,
                 framealpha=0.95, frameon=True)

    fig.suptitle("Pixel tracks in image plane", fontsize=14, fontweight='bold')

    # Adjust layout with space for legends to the right
    fig.subplots_adjust(left=0.06, right=0.88, top=0.91, bottom=0.06, hspace=0.3, wspace=0.35)

    return fig, axs

def plot_arc_pixel_coordinates_with_gradient(
    optical_observations_manager: OpticalObservationCollectionManager,
    gradient_value_per_arc: dict[str, float],
    colorbar_label: str = "",
    colormap: str = "viridis",
) -> tuple[plt.Figure, np.ndarray]:
    """Pixel tracks per observer, each arc coloured by its value in `gradient_value_per_arc`."""
    full_arc_dict = optical_observations_manager.full_arc_dict
    tracks_per_observer: dict[str, list[dict]] = {}
    for arc_id, gradient_value in gradient_value_per_arc.items():
        for observation_set in full_arc_dict[arc_id].observation_sets:
            observer = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            tracks_per_observer.setdefault(observer, []).append({
                "pixels": np.array(observation_set.list_of_observations).reshape(-1, 2),
                "gradient_value": gradient_value,
            })

    observers = sorted(tracks_per_observer)
    ncols = min(len(observers), 2)
    nrows = -(-len(observers) // ncols)
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(9 * ncols + 2, 8 * nrows), dpi=100,
        squeeze=False, constrained_layout=True,
    )
    for ax in axs.flat[len(observers):]:
        ax.set_visible(False)

    values = np.array(list(gradient_value_per_arc.values()))
    norm = plt.Normalize(vmin=values.min(), vmax=values.max())
    cmap = plt.get_cmap(colormap)
    for ax, observer in zip(axs.flat, observers):
        for track in tracks_per_observer[observer]:
            ax.scatter(
                track["pixels"][:, 0], track["pixels"][:, 1], s=10,
                color=cmap(norm(track["gradient_value"])),
            )
        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.set_title(f"Observer: {observer}")
        ax.grid(True)

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, label=colorbar_label)
    fig.suptitle("Pixel tracks in image plane", fontsize=14, fontweight="bold")

    return fig, axs


def plot_pixel_coordinates_accepted_rejected(
    simulated_observations: ObservationCollection,
    accepted_probes: list[str],
    rejected_probes: list[str],
    *,
    observers_to_plot: list[str] | None = None,
) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
    )
    simulated_pixels_observations = simulated_observations.get_single_observation_sets(
        pixels_parser
    )
    bodies_to_plot = accepted_probes + rejected_probes

    # Phase 1: Organize observations by observer and observed body
    observations_by_observer: dict[str, dict[str, np.ndarray]] = {}

    for observation_set in simulated_pixels_observations:
        observations = np.array(observation_set.list_of_observations)
        observed_body = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        observer = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).body_name

        if bodies_to_plot is not None and observed_body not in bodies_to_plot:
            continue

        if observer not in observations_by_observer:
            observations_by_observer[observer] = {}

        if observed_body not in observations_by_observer[observer]:
            observations_by_observer[observer][observed_body] = observations
        else:
            observations_by_observer[observer][observed_body] = np.vstack(
                (observations_by_observer[observer][observed_body], observations)
            )

    # Phase 2: Filter observers and determine grid layout
    unique_observers = list(observations_by_observer.keys())
    if observers_to_plot is not None:
        unique_observers = [o for o in unique_observers if o in observers_to_plot]

    unique_observers.sort()  # For consistent ordering
    num_observers = len(unique_observers)

    if num_observers == 0:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
        ax.text(0.5, 0.5, 'No observations to plot', ha='center', va='center',
                transform=ax.transAxes)
        return fig, ax

    # Determine grid: single plot for 1, n by 2 for multiple
    if num_observers == 1:
        nrows, ncols = 1, 1
    else:
        ncols = 2
        nrows = (num_observers + 1) // 2

    fig_width = 10 * ncols + 4  # Extra space for legend on the right
    fig_height = 8 * nrows


    fig, axs = plt.subplots(
        nrows, ncols,
        figsize=(fig_width, fig_height),
        constrained_layout=False,
        dpi=100
    )

    # Normalize axs to 2D array for uniform indexing
    if num_observers == 1:
        axs = np.array([[axs]])
    elif nrows == 1:
        axs = axs.reshape(1, -1)
    else:
        axs = axs.reshape(nrows, ncols)

    # Hide unused subplots
    for i in range(num_observers, nrows * ncols):
        row = i // ncols
        col = i % ncols
        axs[row, col].set_visible(False)

    # Phase 3: Plot data for each observer

    for plot_idx, observer in enumerate(unique_observers):
        row = plot_idx // ncols
        col = plot_idx % ncols
        ax = axs[row, col]

        # Plot pixel tracks for each observed body
        for observed_body in sorted(observations_by_observer[observer].keys()):
            observations = observations_by_observer[observer][observed_body]
            if observations.size != 0:
                u = observations[:, 0]
                v = observations[:, 1]
                ax.scatter(
                    u, v, s=10,
                    color='tab:green' if observed_body in accepted_probes else 'tab:red'
                )

        # Mark first and last observations for all bodies, label only once
        first_label_added = False
        last_label_added = False
        for observed_body in sorted(observations_by_observer[observer].keys()):
            observations = observations_by_observer[observer][observed_body]
            if observations.size > 0:
                u = observations[:, 0]
                v = observations[:, 1]

                first_label = "First obs" if not first_label_added else None
                last_label = "Last obs" if not last_label_added else None

                ax.scatter(u[0], v[0], color="g", marker="o", s=50,
                          label=first_label, zorder=5)
                ax.scatter(u[-1], v[-1], color="r", marker="x", s=50,
                          label=last_label, zorder=5)

                if first_label:
                    first_label_added = True
                if last_label:
                    last_label_added = True

        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.set_title(f"Observer: {observer}")
        ax.grid(True)

        # Configure legend with appropriate column count, positioned to the right
        handles, labels = ax.get_legend_handles_labels()
        num_items = len(labels)
        ncol_legend = max(1, (num_items + 4) // 30)  # Fewer columns for vertical layout
        ax.legend(fontsize="small", loc="center left",
                 bbox_to_anchor=(1.02, 0.5), ncol=ncol_legend,
                 framealpha=0.95, frameon=True)

    fig.suptitle("Pixel tracks in image plane", fontsize=14, fontweight='bold')

    # Adjust layout with space for legends to the right
    fig.subplots_adjust(left=0.06, right=0.88, top=0.91, bottom=0.06, hspace=0.3, wspace=0.35)

    return fig, axs

def plot_pixel_coordinates_accepted_rejected_arcs(
    accepted_arcs: list[OpticalObservationArcInfo],
    rejected_arcs: list[OpticalObservationArcInfo],
    sup_title: str = "Pixel tracks in image plane",
) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
    grouped_arcs = {
        "Accepted": (accepted_arcs, "tab:green"),
        "Rejected": (rejected_arcs, "tab:red"),
    }
    return plot_pixel_coordinates_grouped_arcs(grouped_arcs, sup_title=sup_title)


def plot_pixel_coordinates_grouped_arcs(
    grouped_arcs: dict[str, tuple[list[OpticalObservationArcInfo], str]],
    sup_title: str = "Pixel tracks in image plane",
) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
    # Phase 1: Organise observations by observer and group, one array per arc so each arc keeps
    # its own first and last observation.
    # The key includes the group name so the same observed body can appear in multiple
    # groups while still being rendered with the requested legend entry and color.
    observations_by_observer: dict[str, dict[str, list[np.ndarray]]] = {}
    group_colors: dict[str, str] = {}

    for group_label, (arcs, color) in grouped_arcs.items():
        group_colors[group_label] = color
        for arc in arcs:
            arc_observations_per_observer: dict[str, list[np.ndarray]] = {}
            for observation_set in arc.observation_sets:
                observations = np.array(observation_set.list_of_observations)
                if observations.size == 0:
                    continue
                observer = observation_set.link_definition.link_end_id(
                    observable_models_setup.links.LinkEndType.receiver
                ).body_name
                arc_observations_per_observer.setdefault(observer, []).append(observations)

            for observer, arc_observations in arc_observations_per_observer.items():
                observations_by_observer.setdefault(observer, {}).setdefault(
                    group_label, []
                ).append(np.vstack(arc_observations))

    # Phase 2: Determine grid layout
    unique_observers = sorted(observations_by_observer.keys())
    num_observers = len(unique_observers)

    if num_observers == 0:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
        ax.text(0.5, 0.5, "No observations to plot", ha="center", va="center",
                transform=ax.transAxes)
        return fig, ax

    if num_observers == 1:
        nrows, ncols = 1, 1
    else:
        ncols = 2
        nrows = (num_observers + 1) // 2

    fig_width = 10 * ncols + 4
    fig_height = 8 * nrows

    fig, axs = plt.subplots(
        nrows, ncols,
        figsize=(fig_width, fig_height),
        constrained_layout=False,
        dpi=100
    )

    if num_observers == 1:
        axs = np.array([[axs]])
    elif nrows == 1:
        axs = axs.reshape(1, -1)
    else:
        axs = axs.reshape(nrows, ncols)

    for i in range(num_observers, nrows * ncols):
        axs[i // ncols, i % ncols].set_visible(False)

    # Phase 3: Plot per observer
    for plot_idx, observer in enumerate(unique_observers):
        row = plot_idx // ncols
        col = plot_idx % ncols
        ax = axs[row, col]

        all_arc_observations = []
        for group_label in sorted(observations_by_observer[observer].keys()):
            arc_observations = observations_by_observer[observer][group_label]
            observations = np.vstack(arc_observations)
            ax.scatter(
                observations[:, 0],
                observations[:, 1],
                s=10,
                color=group_colors[group_label],
                label=group_label,
            )
            all_arc_observations.extend(arc_observations)

        # One scatter per marker type, so every arc is marked under a single legend entry
        first_observations = np.array([observations[0] for observations in all_arc_observations])
        last_observations = np.array([observations[-1] for observations in all_arc_observations])
        ax.scatter(
            first_observations[:, 0], first_observations[:, 1],
            color="g", marker="o", s=50, label="First obs", zorder=5,
        )
        ax.scatter(
            last_observations[:, 0], last_observations[:, 1],
            color="r", marker="x", s=50, label="Last obs", zorder=5,
        )

        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.set_title(f"Observer: {observer}")
        ax.grid(True)

        handles, labels = ax.get_legend_handles_labels()
        num_items = len(labels)
        ncol_legend = max(1, (num_items + 4) // 30)
        ax.legend(fontsize="small", loc="center left",
                  bbox_to_anchor=(1.02, 0.5), ncol=ncol_legend,
                  framealpha=0.95, frameon=True)

    fig.suptitle(sup_title, fontsize=14, fontweight='bold')
    fig.subplots_adjust(left=0.06, right=0.88, top=0.91, bottom=0.06, hspace=0.3, wspace=0.35)

    return fig, axs


def plot_covariance_matrix(
    covariance_output: CovarianceAnalysisOutput | CovarianceRecord,
    *,
    index_start: int = 0,
    size: int | None = None
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 6))
    if size is not None:
        covariance_mat = covariance_output.correlations[
            index_start:index_start+size, index_start:index_start+size
        ]
    else:
        covariance_mat = covariance_output.correlations[index_start:, index_start:]
    plt.imshow((np.abs(covariance_mat)), aspect='auto', interpolation='none')
    plt.colorbar()

    plt.title("Correlation Matrix")
    plt.xlabel("Index - Estimated Parameter")
    plt.ylabel("Index - Estimated Parameter")

    plt.tight_layout()
    return fig, ax

def plot_pixels_residuals_history(
    estimation_output: estimation_analysis.EstimationOutput,
    simulated_observations: ObservationCollection,
) -> tuple[plt.Figure, np.ndarray]:
    residuals_history = estimation_output.residual_history
    number_of_iterations = residuals_history.shape[1]

    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
        )

    # Compute offset from non-pixel observation sets
    first_index_skip = 0
    pixel_sets = set(simulated_observations.get_single_observation_sets(pixels_parser))
    for observation_set in simulated_observations.get_single_observation_sets():
        if observation_set not in pixel_sets:
            first_index_skip += observation_set.computed_observations[0].size * len(
                observation_set.computed_observations
                )

    # Find earliest observation time
    first_observation_time = np.inf
    for observation_set in simulated_observations.get_single_observation_sets(pixels_parser):
        if len(observation_set.computed_observations) != 0:
            if observation_set.observation_times[0].to_float() < first_observation_time:
                first_observation_time = observation_set.observation_times[0].to_float()

    # Build label_segments: label -> list of (absolute_offset, length, times)
    # Multiple observation sets with the same label are grouped so they plot as one series
    label_segments: dict[str, list[tuple[int, int, list[float]]]] = {}
    current_index = first_index_skip
    for observation_set in simulated_observations.get_single_observation_sets(pixels_parser):
        if len(observation_set.computed_observations) != 0:
            observed_body = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.transmitter
                ).body_name
            observer = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
                ).body_name
            label = f"{observer} -> {observed_body}"
            i = 0
            while label in label_segments:
                i += 1
                label = f"{observer} -> {observed_body} ({i})"
            length = 2 * len(observation_set.computed_observations)
            times = [t.to_float() - first_observation_time
                     for t in observation_set.observation_times]
            label_segments.setdefault(label, []).append((current_index, length, times))
            current_index += length

    fig, axs = plt.subplots(
        (number_of_iterations + 1)//2, 2,
        figsize=(14, 5 * ((number_of_iterations + 1)//2)),
        dpi=300,
        constrained_layout=True
        )
    axs = axs.flatten()

    # Hide the last subplot if there's an odd number of iterations
    if number_of_iterations % 2 == 1:
        axs[-1].set_visible(False)

    for i in range(number_of_iterations):
        for label, segments in label_segments.items():
            all_times: list[float] = []
            all_residuals: list[float] = []
            for offset, length, times in segments:
                residuals_u = residuals_history[offset:offset+length:2, i]
                residuals_v = residuals_history[offset+1:offset+length:2, i]
                all_residuals.extend(np.sqrt(residuals_u**2 + residuals_v**2))
                all_times.extend(times)
            axs[i].scatter(all_times, all_residuals, s=10, label=label)
        axs[i].set_title(f"Residuals at iteration {i+1}")
        axs[i].set_xlabel("Time since first observation [s]")
        axs[i].set_ylabel("Residual Value")
        axs[i].grid(True)
        axs[i].set_yscale("log")

    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(1.1, 1),
        fontsize="large",
        title="Observation links"
    )
    fig.tight_layout()
    
    return fig, axs

def plot_pixels_residuals_history_per_arc(
    estimation_output: estimation_analysis.EstimationOutput,
    observation_manager: OpticalObservationCollectionManager,
    *,
    show_legend: bool | None = None,
    maximum_legend_entries: int = 20,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot the pixel residual magnitudes over time, one subplot per estimation iteration.

    Arc-wise counterpart of `plot_pixels_residuals_history`: series are the arcs of
    `observation_manager` rather than the observer -> body links, so a probe seen several times
    is split over its visits and the observers watching one arc share a series. Arcs are colored
    in chronological order, with a legend when there are few enough of them and a colorbar
    otherwise.

    The residual rows are taken from `get_pixel_residual_components_per_arc`, which reads tudat's
    own observation set start indices, so the estimation must have been run on
    `observation_manager.observation_collection` as it stands now.
    """
    components_per_arc = get_pixel_residual_components_per_arc(
        estimation_output, observation_manager
    )
    if not components_per_arc:
        raise ValueError("None of the arcs of the given manager have pixel residuals.")

    number_of_iterations = next(iter(components_per_arc.values()))[0].shape[1]
    first_observation_time = min(times[0] for _, _, times in components_per_arc.values())
    colors = plt.cm.viridis(np.linspace(0, 1, len(components_per_arc)))

    fig, axs = plt.subplots(
        (number_of_iterations + 1)//2, 2,
        figsize=(14, 5 * ((number_of_iterations + 1)//2)),
        dpi=300,
        constrained_layout=True
        )
    axs = np.atleast_1d(axs).flatten()

    # Hide the last subplot if there's an odd number of iterations
    if number_of_iterations % 2 == 1:
        axs[-1].set_visible(False)

    for i in range(number_of_iterations):
        for color, (arc_id, (residuals_u, residuals_v, times)) in zip(
            colors, components_per_arc.items()
        ):
            axs[i].scatter(
                times - first_observation_time,
                np.hypot(residuals_u[:, i], residuals_v[:, i]),
                s=10,
                color=color,
                label=arc_id,
            )
        axs[i].set_title(f"Residuals at iteration {i+1}")
        axs[i].set_xlabel("Time since first observation [s]")
        axs[i].set_ylabel("Residual Value")
        axs[i].grid(True)
        axs[i].set_yscale("log")

    if show_legend is None:
        show_legend = len(components_per_arc) <= maximum_legend_entries

    if show_legend:
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc='upper left',
            bbox_to_anchor=(1.0, 1),
            fontsize="medium",
            title="Arcs"
        )
    else:
        arc_numbering = plt.cm.ScalarMappable(
            cmap="viridis",
            norm=plt.Normalize(1, len(components_per_arc)),
        )
        fig.colorbar(
            arc_numbering,
            ax=axs.tolist(),
            label="Arc, in chronological order",
        )

    return fig, axs

def plot_pixels_residuals_per_arc(
    estimation_output: estimation_analysis.EstimationOutput,
    observation_manager: OpticalObservationCollectionManager,
    iteration: int,
    *,
    show_legend: bool | None = None,
    maximum_legend_entries: int = 20,
) -> tuple[plt.Figure, plt.Axes]:
    """Single-iteration counterpart of `plot_pixels_residuals_history_per_arc`.

    `iteration` is the column of `residual_history`, so `estimation_output.best_iteration` can be
    passed directly; the title numbers it as the history plot does.
    """
    components_per_arc = get_pixel_residual_components_per_arc(
        estimation_output, observation_manager
    )
    if not components_per_arc:
        raise ValueError("None of the arcs of the given manager have pixel residuals.")

    number_of_iterations = next(iter(components_per_arc.values()))[0].shape[1]
    if not 0 <= iteration < number_of_iterations:
        raise ValueError(
            f"Iteration {iteration} is outside the {number_of_iterations} stored iterations."
        )
    first_observation_time = min(times[0] for _, _, times in components_per_arc.values())
    colors = plt.cm.viridis(np.linspace(0, 1, len(components_per_arc)))

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300, constrained_layout=True)
    for color, (arc_id, (residuals_u, residuals_v, times)) in zip(
        colors, components_per_arc.items()
    ):
        ax.scatter(
            times - first_observation_time,
            np.hypot(residuals_u[:, iteration], residuals_v[:, iteration]),
            s=10,
            color=color,
            label=arc_id,
        )
    ax.set_title(f"Residuals at iteration {iteration + 1}")
    ax.set_xlabel("Time since first observation [s]")
    ax.set_ylabel("Residual Value")
    ax.grid(True)
    ax.set_yscale("log")

    if show_legend is None:
        show_legend = len(components_per_arc) <= maximum_legend_entries

    if show_legend:
        ax.legend(
            loc='upper left',
            bbox_to_anchor=(1.0, 1),
            fontsize="medium",
            title="Arcs"
        )
    else:
        arc_numbering = plt.cm.ScalarMappable(
            cmap="viridis",
            norm=plt.Normalize(1, len(components_per_arc)),
        )
        fig.colorbar(arc_numbering, ax=ax, label="Arc, in chronological order")

    return fig, ax

def _check_case_vector_length(
    case: str, vector_name: str, vector: np.ndarray, parameter_count: int
) -> None:
    # Slices are silently clipped by numpy, so mismatched vectors must be caught here
    if len(vector) != parameter_count:
        raise ValueError(
            f"Case '{case}': {vector_name} has {len(vector)} elements but the parameter set has "
            f"{parameter_count}. They likely come from different EstimatableParameterSet objects."
        )


def _harmonic_block(
    parameters: EstimatableParameterSet | ParameterIndices,
    central_body_name: str,
    maximum_degree: int | None,
    maximum_order: int | None,
) -> HarmonicBlockIndices:
    """Harmonic block of a body, taken from either a live parameter set or stored indices."""
    if isinstance(parameters, ParameterIndices):
        block = parameters.harmonic_blocks.get(central_body_name)
        if block is None:
            raise ValueError(
                f"The parameter indices hold no harmonic block for {central_body_name}."
            )
        if (
            (maximum_degree is not None and maximum_degree != block.maximum_degree)
            or (maximum_order is not None and maximum_order != block.maximum_order)
        ):
            raise ValueError(
                f"The stored harmonic block of {central_body_name} covers degree "
                f"{block.maximum_degree} and order {block.maximum_order}, not the requested "
                f"degree {maximum_degree} and order {maximum_order}."
            )
        return block
    if maximum_degree is None or maximum_order is None:
        raise ValueError(
            "maximum_degree and maximum_order are required when a parameter set is given."
        )
    block = HarmonicBlockIndices.from_parameter_set(
        parameters, central_body_name, maximum_degree, maximum_order
    )
    if block is None:
        raise ValueError(
            f"The parameter set holds no harmonic coefficients for {central_body_name}."
        )
    return block


def plot_spherical_harmonics_SNR(
    estimated_parameters_set_per_case: dict[str, EstimatableParameterSet | ParameterIndices],
    noise_per_case: dict[str, np.ndarray],
    truth_parameters: np.ndarray | dict[str, np.ndarray],
    central_body_name: str,
    maximum_degree: int | None = None,
    maximum_order: int | None = None,
    style_per_case: dict[str, dict] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """`truth_parameters` is either shared by all cases or given per case.

    `style_per_case` optionally gives the matplotlib line properties (e.g. color, marker,
    linestyle) of each case, so a property can encode a case parameter. Cases without an entry,
    or all cases when it is None, follow the default colour/marker/line-style cycle.
    """
    if style_per_case is not None and not set(style_per_case) <= set(
        estimated_parameters_set_per_case
    ):
        raise ValueError(
            "The keys of style_per_case must be keys of estimated_parameters_set_per_case."
        )
    if set(estimated_parameters_set_per_case.keys()) != set(noise_per_case.keys()):
        raise ValueError(
            "The keys of estimated_parameters_set_per_case and noise_per_case must be the same."
        )
    if isinstance(truth_parameters, dict) and set(truth_parameters.keys()) != set(
        estimated_parameters_set_per_case.keys()
    ):
        raise ValueError(
            "The keys of truth_parameters and estimated_parameters_set_per_case must be the same."
        )
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), dpi=300, constrained_layout=True)
    # 20 distinct colour/marker/line-style combinations, so cases stay apart past tab10's 10
    style_cycle = (
        cycler(color=plt.cm.tab20.colors)
        + cycler(marker=["o", "s", "^", "D", "v"] * 4)
        + cycler(linestyle=["-", "--", ":", "-."] * 5)
    )
    ax[0].set_prop_cycle(style_cycle)
    ax[1].set_prop_cycle(style_cycle)
    for case, estimated_parameters in estimated_parameters_set_per_case.items():
        parameter_count = estimated_parameters.parameter_set_size
        case_truth = (
            truth_parameters[case]
            if isinstance(truth_parameters, dict)
            else truth_parameters
        )
        _check_case_vector_length(case, "noise vector", noise_per_case[case], parameter_count)
        _check_case_vector_length(case, "truth_parameters", case_truth, parameter_count)

        harmonic_block = _harmonic_block(
            estimated_parameters, central_body_name, maximum_degree, maximum_order
        )
        degrees = range(harmonic_block.minimum_degree, harmonic_block.maximum_degree + 1)
        signal_zonal, signal_tess_sect = get_harmonic_magnitudes_per_degree(
            case_truth, harmonic_block
        )
        noise_zonal, noise_tess_sect = get_harmonic_magnitudes_per_degree(
            noise_per_case[case], harmonic_block
        )
        case_style = style_per_case.get(case, {}) if style_per_case is not None else {}
        ax[0].plot(degrees, np.abs(signal_zonal / noise_zonal), label=case, **case_style)
        ax[1].plot(
            degrees, np.abs(signal_tess_sect / noise_tess_sect), label=case, **case_style
        )

    ax[0].set_title("SNR of zonal coefficients")
    ax[0].set_xlabel("Degree")
    ax[0].set_ylabel("SNR")
    ax[0].set_yscale("log")
    ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].grid(True)

    ax[1].set_title("SNR of tesseral and sectoral coefficients")
    ax[1].set_xlabel("Degree")
    ax[1].set_ylabel("SNR")
    ax[1].set_yscale("log")
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[1].grid(True)

    # both panels draw the same cases in the same order, so they share colours and one legend
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside right center")

    return fig, ax


def plot_coefficient_SNR_per_case_parameter(
    estimated_parameters_set_per_case: dict[
        tuple[float, str], EstimatableParameterSet | ParameterIndices
    ],
    noise_per_case: dict[tuple[float, str], np.ndarray],
    truth_parameters: np.ndarray | dict[tuple[float, str], np.ndarray],
    central_body_name: str,
    parameter_label: str,
    coefficient: tuple[str, int, int] = ("cosine", 2, 0),
    maximum_degree: int | None = None,
    maximum_order: int | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the SNR of a single harmonic coefficient against a parameter varied between cases.

    Cases are keyed by `(parameter value, series)`, one line being drawn per series. Anything
    else varying between cases, such as the number of observed bodies, moves the SNR on its own,
    so it belongs in the series rather than on a single line, where it would be confounded with
    the effect of the parameter.

    Args:
        estimated_parameters_set_per_case: Parameter set, or stored indices, per case key.
        noise_per_case: Error vector (formal errors or true errors) per case key.
        truth_parameters: Truth vector, either shared by all cases or given per case.
        central_body_name: Body whose harmonic block is read.
        parameter_label: Axis label of the parameter, e.g. "Number of observers".
        coefficient: The ("cosine"/"sine", degree, order) coefficient to follow, C(2,0) by default.
        maximum_degree: Maximum degree of the harmonic block, required for a live parameter set.
        maximum_order: Maximum order of the harmonic block, required for a live parameter set.

    Returns:
        The figure and the axes.
    """
    if set(estimated_parameters_set_per_case.keys()) != set(noise_per_case.keys()):
        raise ValueError(
            "The keys of estimated_parameters_set_per_case and noise_per_case must be the same."
        )
    if isinstance(truth_parameters, dict) and set(truth_parameters.keys()) != set(
        estimated_parameters_set_per_case.keys()
    ):
        raise ValueError(
            "The keys of truth_parameters and estimated_parameters_set_per_case must be the same."
        )

    snr_per_series: dict[str, dict[float, float]] = {}
    for (
        parameter_value,
        series,
    ), estimated_parameters in estimated_parameters_set_per_case.items():
        case = f"{parameter_label} {parameter_value} - {series}"
        case_key = (parameter_value, series)
        case_truth = (
            truth_parameters[case_key]
            if isinstance(truth_parameters, dict)
            else truth_parameters
        )
        parameter_count = estimated_parameters.parameter_set_size
        _check_case_vector_length(case, "noise vector", noise_per_case[case_key], parameter_count)
        _check_case_vector_length(case, "truth_parameters", case_truth, parameter_count)

        harmonic_block = _harmonic_block(
            estimated_parameters, central_body_name, maximum_degree, maximum_order
        )
        index = harmonic_block.index_per_coefficient.get(coefficient)
        if index is None:
            raise ValueError(
                f"Case '{case}': the harmonic block of {central_body_name} holds no "
                f"{coefficient} coefficient."
            )
        snr_per_series.setdefault(series, {})[parameter_value] = (
            np.abs(case_truth[index]) / np.abs(noise_per_case[case_key][index])
        )

    coefficient_type, degree, order = coefficient
    coefficient_label = f"{'C' if coefficient_type == 'cosine' else 'S'}$_{{{degree},{order}}}$"

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300, constrained_layout=True)
    for series in sorted(snr_per_series):
        snr_per_parameter_value = snr_per_series[series]
        parameter_values = sorted(snr_per_parameter_value)
        ax.plot(
            parameter_values,
            [snr_per_parameter_value[value] for value in parameter_values],
            marker="o",
            label=series,
        )

    ax.set_title(f"SNR of {coefficient_label} against the {parameter_label.lower()}")
    ax.set_xlabel(parameter_label)
    ax.set_ylabel("SNR")
    ax.set_yscale("log")
    ax.set_xticks(sorted({value for value, _ in estimated_parameters_set_per_case}))
    ax.grid(True)
    ax.legend()

    return fig, ax


def plot_information_gain_per_degree(
    observation_manager: OpticalObservationCollectionManager,
    information_gain_per_arc: dict[str, dict[int, float]],
    *,
    log_scale: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the information gain per harmonic degree of each arc, kept arcs against removed ones.

    Args:
        observation_manager: Manager holding the arcs, tagged or already stripped of removed arcs.
        information_gain_per_arc: Gain per degree per arc id, as returned by
            get_information_gain_ratio_per_degree_per_arc.
        log_scale: Use a logarithmic gain axis, natural for a multiplicative ratio.

    Returns:
        The figure and the axes.
    """
    # arc ids are re-enumerated on removal, the original manager keeps the ids the gains were
    # computed with; the to_remove flag lives on the tagged arc objects themselves
    removed_arcs = {
        (arc.observed_body, arc.arc_start_time)
        for arc in observation_manager.all_arcs_info if arc.to_remove
    }
    arc_per_id = observation_manager.original_manager.arc_dict
    unknown_ids = set(information_gain_per_arc) - set(arc_per_id)
    if unknown_ids:
        raise ValueError(
            f"Arc ids {sorted(unknown_ids)} are absent from the original manager. The gains must "
            "come from the same manager, split with split_original=True."
        )

    degrees = sorted({
        degree for gain_per_degree in information_gain_per_arc.values()
        for degree in gain_per_degree
    })

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    labelled = set()
    for arc_id, gain_per_degree in information_gain_per_arc.items():
        arc = arc_per_id[arc_id]
        is_removed = (arc.observed_body, arc.arc_start_time) in removed_arcs
        label = "Removed arcs" if is_removed else "Kept arcs"
        ax.plot(
            degrees,
            [gain_per_degree[degree] for degree in degrees],
            color="tab:red" if is_removed else "tab:blue",
            alpha=0.6,
            linewidth=1.0,
            marker="o",
            markersize=3,
            label=label if label not in labelled else None,
        )
        labelled.add(label)

    ax.axhline(1.0, color="k", linewidth=0.8, linestyle="--", label="No contribution")
    if log_scale:
        ax.set_yscale("log")
    ax.set_xticks(degrees)
    ax.set_xlabel("Degree")
    ax.set_ylabel("Variance inflation without the arc [-]")
    ax.set_title("Information gain per arc and harmonic degree")
    ax.grid(True, alpha=0.3)
    if labelled:
        ax.legend()

    return fig, ax


def plot_spherical_harmonics_true_to_formal_error_ratio(
    estimated_parameters_set_per_case: dict[str, EstimatableParameterSet | ParameterIndices],
    true_errors_per_case: dict[str, np.ndarray],
    formal_errors_per_case: dict[str, np.ndarray],
    central_body_name: str,
    maximum_degree: int | None = None,
    maximum_order: int | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """True-to-formal error ratio per degree, zonal and tesseral/sectoral.

    A ratio near 1 means the covariance is consistent with the actual estimation error;
    ratios well above 1 mean the formal errors are optimistic.
    """
    if not (
        set(estimated_parameters_set_per_case.keys())
        == set(true_errors_per_case.keys())
        == set(formal_errors_per_case.keys())
    ):
        raise ValueError(
            "The keys of estimated_parameters_set_per_case, true_errors_per_case and "
            "formal_errors_per_case must be the same."
        )
    fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=300, constrained_layout=True)
    for case, estimated_parameters in estimated_parameters_set_per_case.items():
        parameter_count = estimated_parameters.parameter_set_size
        _check_case_vector_length(
            case, "true error vector", true_errors_per_case[case], parameter_count
        )
        _check_case_vector_length(
            case, "formal error vector", formal_errors_per_case[case], parameter_count
        )

        harmonic_block = _harmonic_block(
            estimated_parameters, central_body_name, maximum_degree, maximum_order
        )
        degrees = range(harmonic_block.minimum_degree, harmonic_block.maximum_degree + 1)
        true_zonal, true_tess_sect = get_harmonic_magnitudes_per_degree(
            true_errors_per_case[case], harmonic_block
        )
        formal_zonal, formal_tess_sect = get_harmonic_magnitudes_per_degree(
            formal_errors_per_case[case], harmonic_block
        )
        ax[0].plot(degrees, true_zonal / formal_zonal, label=case, marker="o")
        ax[1].plot(degrees, true_tess_sect / formal_tess_sect, label=case, marker="o")

    for axis, title in (
        (ax[0], "True-to-formal error ratio of zonal coefficients"),
        (ax[1], "True-to-formal error ratio of tesseral and sectoral coefficients"),
    ):
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Consistent covariance")
        axis.set_title(title)
        axis.set_xlabel("Degree")
        axis.set_ylabel("True error / formal error")
        axis.set_yscale("log")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(True)
        axis.legend()

    return fig, ax

def plot_zonal_coefficients_per_iteration(
    estimation_output: estimation_analysis.EstimationOutput | EstimationRecord,
    estimated_parameters: EstimatableParameterSet | ParameterIndices,
    truth_parameters: np.ndarray,
    central_body_name: str,
    maximum_degree: int | None = None,
    maximum_order: int | None = None,
    *,
    formal_errors: np.ndarray | None = None,
    symlog: bool = False,
    show_formal_errors: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the zonal coefficients (C_n0) per degree, one line per estimation iteration.

    Args:
        estimation_output: Output of the least-squares estimation; its `parameter_history` holds
            the pre-estimation vector in column 0 and iteration i in column i + 1.
        estimated_parameters: Parameter set the estimation was run with, used to locate the
            spherical-harmonic block in the parameter vector.
        truth_parameters: True parameter vector, drawn as a reference line.
        central_body_name: Name of the body whose gravity field is estimated.
        maximum_degree: Maximum estimated degree.
        maximum_order: Maximum estimated order.
        symlog: Use a symmetric log y-axis, useful when C20 dwarfs the higher degrees.
        show_formal_errors: Draw the 1-sigma formal-error band around the truth.

    Returns:
        The figure and the axes.
    """
    parameter_history = np.asarray(estimation_output.parameter_history)
    parameter_count = estimated_parameters.parameter_set_size
    _check_case_vector_length(
        "parameter history", "each column", parameter_history[:, 0], parameter_count
    )
    _check_case_vector_length(
        "parameter history", "truth_parameters", truth_parameters, parameter_count
    )

    harmonic_block = _harmonic_block(
        estimated_parameters, central_body_name, maximum_degree, maximum_order
    )
    index_per_coefficient = harmonic_block.index_per_coefficient
    degrees = np.arange(harmonic_block.minimum_degree, harmonic_block.maximum_degree + 1)
    indices = np.array([index_per_coefficient[("cosine", degree, 0)] for degree in degrees])

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200, constrained_layout=True)
    number_of_columns = parameter_history.shape[1]
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, number_of_columns))
    for column in range(number_of_columns):
        ax.plot(
            degrees,
            parameter_history[indices, column],
            marker="o",
            markersize=4,
            linewidth=1,
            color=colors[column],
            label="Pre-estimation" if column == 0 else f"Iteration {column}",
        )

    best_iteration = int(estimation_output.best_iteration)
    ax.plot(
        degrees,
        parameter_history[indices, best_iteration],
        marker="D",
        markersize=6,
        linewidth=2.5,
        color="darkorange",
        zorder=5,
        label=f"Best iteration ({best_iteration})",
    )

    ax.plot(
        degrees,
        truth_parameters[indices],
        marker="s",
        markersize=5,
        linewidth=1.5,
        color="black",
        linestyle="--",
        label="Truth",
    )

    if show_formal_errors:
        if formal_errors is None:
            formal_errors = np.asarray(estimation_output.formal_errors)
        _check_case_vector_length(
            "parameter history", "formal error vector", formal_errors, parameter_count
        )
        truth = truth_parameters[indices]
        one_sigma = formal_errors[indices]
        ax.plot(
            degrees,
            truth + one_sigma,
            color="crimson",
            linestyle=":",
            linewidth=1.5,
            label=r"Truth $\pm 1\sigma$ (formal)",
        )
        ax.plot(degrees, truth - one_sigma, color="crimson", linestyle=":", linewidth=1.5)
        ax.fill_between(degrees, truth - one_sigma, truth + one_sigma, color="crimson", alpha=0.12)

    if symlog:
        nonzero_truth = np.abs(truth_parameters[indices])
        nonzero_truth = nonzero_truth[nonzero_truth > 0.0]
        ax.set_yscale("symlog", linthresh=float(nonzero_truth.min()))

    ax.set_xticks(degrees)
    ax.set_xticklabels([f"$C_{{{degree},0}}$" for degree in degrees])
    ax.set_xlabel("Degree")
    ax.set_ylabel("Coefficient value [-]")
    ax.set_title(f"Zonal coefficients of {central_body_name} per estimation iteration")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small", loc="center left", bbox_to_anchor=(1.02, 0.5))

    return fig, ax

def plot_arc_orbit_data_historiogram(
    optical_observations_manager: OpticalObservationCollectionManager,
    arc_initial_states: dict[str, np.ndarray],
    arcs_per_group: dict[str, list[str]],
    gravitational_parameter: float,
    central_body_radius: float,
    number_of_bins: int = 20,
    consider_ungrouped_arcs: bool = False,
    colors_per_group: dict[str, str] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Stacked histograms of per-arc orbit data, each bar split by arc group.

    Apoapsis altitude is undefined for unbound arcs (e >= 1), which are left out of that panel.
    `colors_per_group` sets a group's colour; groups left out (and "Ungrouped") follow the
    default colour cycle.
    """
    full_arc_dict = optical_observations_manager.full_arc_dict
    data_per_arc = {}
    for arc_id, initial_state in arc_initial_states.items():
        keplerian_elements = cartesian_to_keplerian(initial_state, gravitational_parameter)
        spherical_elements = cartesian_to_spherical(initial_state)
        semi_major_axis, eccentricity = keplerian_elements[0], keplerian_elements[1]
        data_per_arc[arc_id] = {
            "Lifetime [h]": full_arc_dict[arc_id].length / 3600.0,
            "Apoapsis altitude [m]": (
                semi_major_axis * (1.0 + eccentricity) - central_body_radius
                if eccentricity < 1.0 else np.nan
            ),
            "Eccentricity [-]": eccentricity,
            "Hop velocity [cm/s]": spherical_elements[3] * 100,
            "Azimuth [deg]": np.degrees(spherical_elements[5]),
            "Launch elevation [deg]": np.degrees(spherical_elements[4]),
            "Inclination [deg]": np.degrees(keplerian_elements[2]),
            "Right ascension of ascending node [deg]": np.degrees(keplerian_elements[4]),
        }

    grouped_arcs = {group: list(arc_ids) for group, arc_ids in arcs_per_group.items()}
    if consider_ungrouped_arcs:
        ungrouped_arcs = [
            arc_id for arc_id in arc_initial_states
            if not any(arc_id in arc_ids for arc_ids in arcs_per_group.values())
        ]
        if ungrouped_arcs:
            grouped_arcs["Ungrouped"] = ungrouped_arcs

    default_colors = iter(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    colors = [
        (colors_per_group or {}).get(group) or next(default_colors) for group in grouped_arcs
    ]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8), dpi=200, constrained_layout=True)
    for ax, quantity in zip(axes.flat, next(iter(data_per_arc.values()))):
        values_per_group = []
        for arc_ids in grouped_arcs.values():
            values = np.array([
                data_per_arc[arc_id][quantity] for arc_id in arc_ids if arc_id in data_per_arc
            ])
            values_per_group.append(values[np.isfinite(values)])
        ax.hist(
            values_per_group,
            bins=number_of_bins,
            stacked=True,
            label=list(grouped_arcs),
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_xlabel(quantity)
        ax.set_ylabel("Number of arcs")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.3)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", title="Arc group")
    fig.suptitle("Arc orbit data at arc start")

    return fig, axes
