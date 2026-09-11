""" Plotting module for NABOO tool

Contains functions for plotting the results of the estimation process.
"""

import numpy as np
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

from NABOO.data_processing.data_handling import (
    CovarianceRecord,
    EstimationRecord,
    HarmonicBlockIndices,
    OpticalObservationArcInfo,
    OpticalObservationCollectionManager,
    ParameterIndices,
    get_arc_short_string,
    get_pixel_residual_components_per_arc,
    get_state_history_per_body,
)
from NABOO.estimation.initial_orbit_determination import IOD_Result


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
    for body in other_bodies:
        positions = np.array([s[:3] for s in state_history_per_body[body].values()])
        if positions.size > 0:
            ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                    color=other_bodies_color, linestyle="--", linewidth=0.5, alpha=0.5)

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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elapsed times since the arc start, position deviations from a pure Keplerian orbit,
    and true distances to the central body, for every state history epoch inside the arc.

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
    kepler_positions = np.array([
        keplerian_to_cartesian(
            propagate_kepler_orbit(initial_kepler_elements, elapsed_time, mu), mu
        )[:3]
        for elapsed_time in elapsed_times
    ])
    return (
        elapsed_times,
        np.linalg.norm(states[:, :3] - kepler_positions, axis=1),
        np.linalg.norm(states[:, :3], axis=1),
    )


def plot_kepler_deviation_per_arc(
    state_history_per_body: dict[str, dict],
    optical_observations_manager: OpticalObservationCollectionManager,
    bodies: SystemOfBodies,
    central_body_name: str,
    *,
    relative_to_radius: bool = False,
    show_full_history: bool = True,
) -> tuple[plt.Figure, plt.Axes, dict[str, tuple[float, float]]]:
    """Plot how far each observed arc drifts from a pure Keplerian orbit, versus arc length.

    One dot per arc, propagating a Keplerian orbit from the first to the last state history
    epoch inside the arc.

    Args:
        state_history_per_body: True state history per body, relative to the central body.
        optical_observations_manager: Manager holding the observation arcs to evaluate.
        bodies: System of bodies, used for the central body gravitational parameter.
        central_body_name: Name of the central body.
        relative_to_radius: Normalize each deviation by the true distance to the central body.
        show_full_history: Also draw, per arc, the deviation as a function of the time elapsed
            since the start of the arc, ending on the dot.

    Returns:
        The figure, the axes, and the (arc length, deviation) of each arc.
    """
    mu = bodies.get_body(central_body_name).gravitational_parameter

    deviation_per_arc = {}
    history_per_arc = {}
    for i, arc in enumerate(optical_observations_manager):
        body_history = state_history_per_body[arc.observed_body]
        elapsed_times, deviations, radii = _kepler_deviation_over_arc(
            body_history, arc.arc_start_time, arc.arc_end_time, mu
        )
        if relative_to_radius:
            deviations = deviations / radii
        identifier = get_arc_short_string(arc, i + 1)
        history_per_arc[identifier] = (elapsed_times, deviations)
        deviation_per_arc[identifier] = (float(elapsed_times[-1]), float(deviations[-1]))

    arc_lengths = np.array([values[0] for values in deviation_per_arc.values()])
    deviations = np.array([values[1] for values in deviation_per_arc.values()])

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    if show_full_history:
        for elapsed_times, arc_deviations in history_per_arc.values():
            ax.plot(elapsed_times[1:], arc_deviations[1:], color="tab:blue", linewidth=0.7, alpha=0.4)
    ax.scatter(arc_lengths, deviations, color="tab:blue", s=25, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time since start of arc [s]" if show_full_history else "Arc length [s]")
    ax.set_ylabel(
        "Deviation from Keplerian orbit [-]" if relative_to_radius
        else "Deviation from Keplerian orbit [m]"
    )
    ax.set_title(f"Departure from two-body motion around {central_body_name} over each arc")
    ax.grid(True, which="both", alpha=0.3)

    return fig, ax


def plot_IOD_errors_per_arc_length(
    iod_result: IOD_Result,
    optical_observations_manager: OpticalObservationCollectionManager,
    bodies: SystemOfBodies,
) -> tuple[plt.Figure, np.ndarray, dict[str, tuple[float, float, float, float, float]]]:
    """Plot the N-Gooding state errors, before and after refinement, against the arc length.

    Args:
        iod_result: Output of `IOD_N_Gooding`.
        optical_observations_manager: Manager holding the arcs the IOD was run on.
        bodies: System of bodies, used for the true probe states.

    Returns:
        The figure, the axes, and the (arc length, position and velocity errors before
        refinement, position and velocity errors after refinement) of each arc.
    """
    errors_per_arc = {}
    arc_dict = optical_observations_manager.arc_dict
    for identifier, initial_time in iod_result.initial_times_per_arc.items():
        arc = arc_dict[identifier]
        true_state = bodies.get(arc.observed_body).ephemeris.cartesian_state(initial_time)
        gooding_error = iod_result.final_states_N_Good_per_arc[identifier] - true_state
        refined_error = iod_result.initial_states_per_arc[identifier] - true_state
        errors_per_arc[identifier] = (
            arc.length,
            float(np.linalg.norm(gooding_error[:3])),
            float(np.linalg.norm(gooding_error[3:])),
            float(np.linalg.norm(refined_error[:3])),
            float(np.linalg.norm(refined_error[3:])),
        )

    errors = np.array(list(errors_per_arc.values()))

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), dpi=150, sharex=True)
    for row, label, color in ((1, "Before refinement", "tab:blue"), (3, "After refinement", "tab:orange")):  # noqa: E501
        ax[0].scatter(errors[:, 0], errors[:, row], color=color, s=25, alpha=0.8, label=label)
        ax[1].scatter(errors[:, 0], errors[:, row + 1], color=color, s=25, alpha=0.8, label=label)
    ax[0].set_ylabel("Position error [m]")
    ax[1].set_ylabel("Velocity error [m/s]")
    ax[1].set_xlabel("Arc length [s]")
    for axis in ax:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(loc="best")
    ax[0].set_title("N-Gooding IOD errors")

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
    # Phase 1: Organise observations by observer and group.
    # The key includes the group name so the same observed body can appear in multiple
    # groups while still being rendered with the requested legend entry and color.
    observations_by_observer: dict[str, dict[str, np.ndarray]] = {}
    group_colors: dict[str, str] = {}

    for group_label, (arcs, color) in grouped_arcs.items():
        group_colors[group_label] = color
        for arc in arcs:
            for observation_set in arc.observation_sets:
                observations = np.array(observation_set.list_of_observations)
                if observations.size == 0:
                    continue
                observer = observation_set.link_definition.link_end_id(
                    observable_models_setup.links.LinkEndType.receiver
                ).body_name

                if observer not in observations_by_observer:
                    observations_by_observer[observer] = {}

                if group_label not in observations_by_observer[observer]:
                    observations_by_observer[observer][group_label] = observations
                else:
                    observations_by_observer[observer][group_label] = np.vstack(
                        (observations_by_observer[observer][group_label], observations)
                    )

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

        first_obs_label_added = False
        last_obs_label_added = False

        for group_label in sorted(observations_by_observer[observer].keys()):
            observations = observations_by_observer[observer][group_label]
            color = group_colors[group_label]

            u = observations[:, 0]
            v = observations[:, 1]

            ax.scatter(u, v, s=10, color=color, label=group_label)

            first_label = "First obs" if not first_obs_label_added else None
            last_label = "Last obs" if not last_obs_label_added else None

            ax.scatter(u[0], v[0], color="g", marker="o", s=50, label=first_label, zorder=5)
            ax.scatter(u[-1], v[-1], color="r", marker="x", s=50, label=last_label, zorder=5)

            if first_label:
                first_obs_label_added = True
            if last_label:
                last_obs_label_added = True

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


def _spherical_harmonics_magnitudes_per_degree(
    values: np.ndarray,
    harmonic_block: HarmonicBlockIndices,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-degree zonal magnitude and tesseral/sectoral RMS of a flat parameter vector."""
    cosine_start = harmonic_block.cosine_start
    sine_start = harmonic_block.sine_start
    maximum_degree = harmonic_block.maximum_degree
    maximum_order = harmonic_block.maximum_order
    zonal = np.full(maximum_degree - 1, np.nan)
    tesseral_sectoral = np.full(maximum_degree - 1, np.nan)
    for degree in range(2, maximum_degree + 1):
        degree_index = degree - 2
        order_count = min(degree, maximum_order)
        cosine_offset = sum(min(k, maximum_order) + 1 for k in range(2, degree))
        zonal[degree_index] = np.abs(values[cosine_start + cosine_offset])

        if sine_start is not None:
            sine_offset = sum(min(k, maximum_order) for k in range(2, degree))
            cosine_slice = slice(
                cosine_start + cosine_offset + 1,
                cosine_start + cosine_offset + order_count + 1,
            )
            sine_slice = slice(sine_start + sine_offset, sine_start + sine_offset + order_count)
            tesseral_sectoral[degree_index] = np.sqrt(np.mean(
                values[cosine_slice] ** 2 + values[sine_slice] ** 2
            ) / 2)
    return zonal, tesseral_sectoral


def plot_spherical_harmonics_SNR(
    estimated_parameters_set_per_case: dict[str, EstimatableParameterSet | ParameterIndices],
    noise_per_case: dict[str, np.ndarray],
    truth_parameters: np.ndarray | dict[str, np.ndarray],
    central_body_name: str,
    maximum_degree: int | None = None,
    maximum_order: int | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """`truth_parameters` is either shared by all cases or given per case."""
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
    fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=300, constrained_layout=True)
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
        signal_zonal, signal_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            case_truth, harmonic_block
        )
        noise_zonal, noise_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            noise_per_case[case], harmonic_block
        )
        ax[0].plot(degrees, np.abs(signal_zonal / noise_zonal), label=case, marker="o")
        ax[1].plot(degrees, np.abs(signal_tess_sect / noise_tess_sect), label=case, marker="o")

    ax[0].set_title("SNR of zonal coefficients")
    ax[0].set_xlabel("Degree")
    ax[0].set_ylabel("SNR")
    ax[0].set_yscale("log")
    ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].grid(True)
    ax[0].legend()

    ax[1].set_title("SNR of tesseral and sectoral coefficients")
    ax[1].set_xlabel("Degree")
    ax[1].set_ylabel("SNR")
    ax[1].set_yscale("log")
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[1].grid(True)
    ax[1].legend()

    return fig, ax


def plot_coefficient_SNR_per_number_of_observers(
    estimated_parameters_set_per_case: dict[
        tuple[int, str], EstimatableParameterSet | ParameterIndices
    ],
    noise_per_case: dict[tuple[int, str], np.ndarray],
    truth_parameters: np.ndarray | dict[tuple[int, str], np.ndarray],
    central_body_name: str,
    coefficient: tuple[str, int, int] = ("cosine", 2, 0),
    maximum_degree: int | None = None,
    maximum_order: int | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the SNR of a single harmonic coefficient against the number of observers.

    Cases are keyed by `(number of observers, series)`, one line being drawn per series. The
    number of observed bodies moves the SNR on its own, so it belongs in the series rather than
    on a single line, where it would be confounded with the effect of adding observers; anything
    else varying between cases belongs there too.

    Args:
        estimated_parameters_set_per_case: Parameter set, or stored indices, per case key.
        noise_per_case: Error vector (formal errors or true errors) per case key.
        truth_parameters: Truth vector, either shared by all cases or given per case.
        central_body_name: Body whose harmonic block is read.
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

    snr_per_series: dict[str, dict[int, float]] = {}
    for (
        number_of_observers,
        series,
    ), estimated_parameters in estimated_parameters_set_per_case.items():
        case = f"{number_of_observers} observers - {series}"
        case_key = (number_of_observers, series)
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
        snr_per_series.setdefault(series, {})[number_of_observers] = (
            np.abs(case_truth[index]) / np.abs(noise_per_case[case_key][index])
        )

    coefficient_type, degree, order = coefficient
    coefficient_label = f"{'C' if coefficient_type == 'cosine' else 'S'}$_{{{degree},{order}}}$"

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300, constrained_layout=True)
    for series in sorted(snr_per_series):
        snr_per_observer_count = snr_per_series[series]
        observer_counts = sorted(snr_per_observer_count)
        ax.plot(
            observer_counts,
            [snr_per_observer_count[count] for count in observer_counts],
            marker="o",
            label=series,
        )

    ax.set_title(f"SNR of {coefficient_label} against the number of observers")
    ax.set_xlabel("Number of observers")
    ax.set_ylabel("SNR")
    ax.set_yscale("log")
    ax.set_xticks(sorted({observers for observers, _ in estimated_parameters_set_per_case}))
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
        true_zonal, true_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            true_errors_per_case[case], harmonic_block
        )
        formal_zonal, formal_tess_sect = _spherical_harmonics_magnitudes_per_degree(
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


SOLAR_IRRADIANCE_1AU = 1361.0  # W/m^2
SPEED_OF_LIGHT = 299792458.0  # m/s
ASTRONOMICAL_UNIT = 1.495978707e11  # m


def _perpendicular_component(vectors: np.ndarray, line_of_sight: np.ndarray) -> np.ndarray:
    """Component of each row of `vectors` perpendicular to the matching line-of-sight row."""
    along = np.sum(vectors * line_of_sight, axis=1)[:, None] * line_of_sight
    return vectors - along


def _linear_fit_residual_and_sagitta(
    times: np.ndarray,
    values: np.ndarray,
) -> tuple[float, float]:
    """Return (linear-fit RMS residual, quadratic sagitta) of a 1D pixel time series."""
    if times.size < 3 or times[-1] <= times[0]:
        return 0.0, 0.0
    normalized_times = (times - times[0]) / (times[-1] - times[0])
    linear_fit = np.polyfit(normalized_times, values, 1)
    linear_residual = values - np.polyval(linear_fit, normalized_times)
    # Sagitta of A*tau**2 over tau in [0, 1] is A/4; the real-time T**2/8 already absorbs
    # the 1/2 of the acceleration, this fit does not.
    quadratic_fit = np.polyfit(normalized_times, values, 2)
    return float(np.sqrt(np.mean(linear_residual**2))), float(abs(quadratic_fit[0]) / 4.0)


def _arc_observability_metrics(
    arc: OpticalObservationArcInfo,
    bodies: SystemOfBodies,
    mu: float,
    focal_length: float,
    pixel_noise: float,
    srp_area_over_mass: float | None,
    radiation_pressure_coefficient: float,
    number_of_samples: int = 41,
) -> dict[str, float] | None:
    """Observability metrics of a single arc, from the true ephemerides and the pixel track.

    With angles-only observations from a single observer, (r0, v0) -> (k*r0, k*v0) about the
    observer leaves the pixel track unchanged whenever the relative acceleration vanishes.
    The arc scale is only observable through the plane-of-sky deflection produced by gravity
    and by observer parallax, which is what these metrics quantify.

    The visible part of the gravity is mu*rho/r**3, with rho the plane-of-sky separation from
    the central body (what the pixel distance to the image centre measures) and
    r = sqrt(rho**2 + z**2) the true distance, z being the unobserved along-line-of-sight
    offset. Both rho and z are reported, since neither predicts the signal on its own.
    """
    duration = float(arc.arc_end_time - arc.arc_start_time)
    if duration <= 0.0 or not arc.observation_sets:
        return None

    observer_name = arc.observer_list[0][0]
    times = np.linspace(arc.arc_start_time, arc.arc_end_time, number_of_samples)
    probe_states = np.array([
        bodies.get_body(arc.observed_body).ephemeris.cartesian_state(t) for t in times
    ])
    observer_positions = np.array([
        bodies.get_body(observer_name).ephemeris.cartesian_state(t)[:3] for t in times
    ])

    probe_positions = probe_states[:, :3]
    relative_positions = probe_positions - observer_positions
    ranges = np.linalg.norm(relative_positions, axis=1)
    line_of_sight = relative_positions / ranges[:, None]
    mean_range = float(np.mean(ranges))

    # Split the probe position about the central body into the plane-of-sky separation the
    # camera measures and the along-line-of-sight offset it cannot.
    probe_radii = np.linalg.norm(probe_positions, axis=1)
    along_los_offset = np.sum(probe_positions * line_of_sight, axis=1)
    plane_of_sky_separation = np.linalg.norm(
        _perpendicular_component(probe_positions, line_of_sight), axis=1
    )

    observer_radii = np.linalg.norm(observer_positions, axis=1)
    probe_gravity = -mu * probe_positions / probe_radii[:, None]**3
    observer_gravity = -mu * observer_positions / observer_radii[:, None]**3
    relative_gravity = probe_gravity - observer_gravity
    perpendicular_gravity = _perpendicular_component(relative_gravity, line_of_sight)
    perpendicular_gravity_norm = np.linalg.norm(perpendicular_gravity, axis=1)

    number_of_observations = arc.number_of_observations or 0
    effective_noise = pixel_noise / np.sqrt(max(number_of_observations, 1))

    # Sagitta of a quadratic deflection over the arc, converted to pixels.
    gravity_sagitta_px = float(
        focal_length * np.mean(perpendicular_gravity_norm) * duration**2 / (8.0 * mean_range)
    )

    # Observer displacement perpendicular to the line of sight: the parallax lever arm.
    observer_displacement = observer_positions - observer_positions[0]
    parallax_px = float(
        focal_length
        * np.linalg.norm(
            _perpendicular_component(observer_displacement, line_of_sight), axis=1
        ).max()
        / mean_range
    )

    metrics = {
        "duration": duration,
        "number_of_observations": float(number_of_observations),
        "mean_range": mean_range,
        "mean_radius": float(np.mean(probe_radii)),
        "plane_of_sky_separation": float(np.mean(plane_of_sky_separation)),
        "along_los_offset": float(np.mean(np.abs(along_los_offset))),
        "mean_speed": float(np.mean(np.linalg.norm(probe_states[:, 3:6], axis=1))),
        "gravity_sagitta_px": gravity_sagitta_px,
        "gravity_curvature_snr": gravity_sagitta_px / effective_noise,
        "perpendicular_gravity_fraction": float(np.mean(
            perpendicular_gravity_norm / np.linalg.norm(relative_gravity, axis=1)
        )),
        "parallax_px": parallax_px,
    }

    if srp_area_over_mass is not None:
        sun_positions = np.array([
            bodies.get_body("Sun").ephemeris.cartesian_state(t)[:3] for t in times
        ])
        probe_to_sun = probe_positions - sun_positions
        sun_distances = np.linalg.norm(probe_to_sun, axis=1)
        srp_magnitude = (
            radiation_pressure_coefficient
            * srp_area_over_mass
            * SOLAR_IRRADIANCE_1AU
            / SPEED_OF_LIGHT
            * (ASTRONOMICAL_UNIT / sun_distances)**2
        )
        srp_acceleration = srp_magnitude[:, None] * probe_to_sun / sun_distances[:, None]
        perpendicular_srp = _perpendicular_component(srp_acceleration, line_of_sight)
        perpendicular_srp_norm = np.linalg.norm(perpendicular_srp, axis=1)

        metrics["srp_to_gravity_ratio"] = float(
            np.mean(srp_magnitude / np.linalg.norm(probe_gravity, axis=1))
        )
        metrics["srp_sagitta_px"] = float(
            focal_length * np.mean(perpendicular_srp_norm) * duration**2 / (8.0 * mean_range)
        )
        # Alignment of the two plane-of-sky accelerations: near 1 makes the radiation
        # pressure coefficient collinear with the arc scale.
        valid = (perpendicular_srp_norm > 0.0) & (perpendicular_gravity_norm > 0.0)
        if np.any(valid):
            metrics["srp_gravity_alignment"] = float(np.mean(np.abs(np.sum(
                perpendicular_srp[valid] * perpendicular_gravity[valid], axis=1
            ) / (perpendicular_srp_norm[valid] * perpendicular_gravity_norm[valid]))))
        else:
            metrics["srp_gravity_alignment"] = np.nan

    observation_times = np.concatenate([
        np.array([t.to_float() for t in observation_set.observation_times])
        for observation_set in arc.observation_sets
    ])
    observed_pixels = np.concatenate([
        np.array(observation_set.list_of_observations).reshape(-1, 2)
        for observation_set in arc.observation_sets
    ])
    order = np.argsort(observation_times)
    observation_times = observation_times[order]
    observed_pixels = observed_pixels[order]

    linear_residual_u, sagitta_u = _linear_fit_residual_and_sagitta(
        observation_times, observed_pixels[:, 0]
    )
    linear_residual_v, sagitta_v = _linear_fit_residual_and_sagitta(
        observation_times, observed_pixels[:, 1]
    )
    measured_sagitta = float(np.hypot(sagitta_u, sagitta_v))

    metrics["track_length_px"] = float(
        np.sum(np.linalg.norm(np.diff(observed_pixels, axis=0), axis=1))
    )
    metrics["linear_fit_residual_px"] = float(np.hypot(linear_residual_u, linear_residual_v))
    metrics["measured_sagitta_px"] = measured_sagitta
    metrics["measured_curvature_snr"] = measured_sagitta / effective_noise
    return metrics


def plot_arc_removal_analysis_single_observer(
    optical_observations_manager: OpticalObservationCollectionManager,
    arcs_initial_states: dict[str, np.ndarray],
    bodies: SystemOfBodies,
    central_body_name: str,
    pixel_noise: float = 0.1,
    srp_area_over_mass: float | None = None,
    radiation_pressure_coefficient: float = 1.0,
    correlation_per_arc: dict[str, float] | None = None,
):
    observation_velocity_per_arc = {}
    mu = bodies.get_body(central_body_name).gravitational_parameter

    def fill_observation_velocity_per_arc(
        identifier: str,
        arc: OpticalObservationArcInfo,
        initial_states: dict[str, np.ndarray],
    ):
        if len(arc.observer_list) != 1:
            raise ValueError(f"Arc {identifier} must have exactly one observer!")
        camera_name = arc.observer_list[0][1]
        observer_name = arc.observer_list[0][0]
        observer = bodies.get_body(observer_name)
        camera = observer.system_models.get_camera(camera_name)
        body_fixed_to_camera = camera.rotation_from_body_fixed_to_camera_frame
        inertial_to_body_fixed = observer.rotation_model.inertial_to_body_fixed_rotation(
            arc.arc_start_time
        )

        velocity_camera_frame = (
            body_fixed_to_camera @
            inertial_to_body_fixed @
            initial_states[identifier][3:6]
        )
        observation_velocity_per_arc[identifier] = velocity_camera_frame[:2]

    for identifier, arc in optical_observations_manager.arc_dict.items():
        fill_observation_velocity_per_arc(identifier, arc, arcs_initial_states)
    for identifier, arc in optical_observations_manager.removed_arc_dict.items():
        fill_observation_velocity_per_arc(identifier, arc, arcs_initial_states)

    fig_pixels, ax_pixels = plt.subplots(figsize=(10, 8), dpi=150)
    fig_orbit, ax_orbit = plt.subplots(figsize=(10, 8), dpi=150)
    fig_angles, ax_angles = plt.subplots(figsize=(10, 8), dpi=150)
    fig_latlon, ax_latlon = plt.subplots(figsize=(10, 8), dpi=150)
    fig_obs_speed_pix, ax_obs_speed_pix = plt.subplots(figsize=(10, 8), dpi=150)
    fig_speed_elev_dist = plt.figure(figsize=(10, 8), dpi=150)
    ax_speed_elev_dist = fig_speed_elev_dist.add_subplot(111, projection="3d")
    fig_obs_sma, ax_obs_sma = plt.subplots(figsize=(10, 8), dpi=150)
    fig_obs_dist, ax_obs_dist = plt.subplots(figsize=(10, 8), dpi=150)
    fig_obs_speed, ax_obs_speed = plt.subplots(figsize=(10, 8), dpi=150)
    fig_sma_ecc, ax_sma_ecc = plt.subplots(figsize=(10, 8), dpi=150)
    fig_dist_ecc, ax_dist_ecc = plt.subplots(figsize=(10, 8), dpi=150)
    fig_elev_az, ax_elev_az = plt.subplots(figsize=(10, 8), dpi=150)

    legend_label_used_added = False
    legend_label_removed_added = False
    vector_length_px = 30.0

    def plot_arc(
        identifier: str,
        arc: OpticalObservationArcInfo,
        color: str,
        removed: bool,
    ) -> None:
        nonlocal legend_label_used_added, legend_label_removed_added
        if not arc.observation_sets:
            return
        if identifier not in arcs_initial_states:
            return

        first_set = arc.observation_sets[0]
        observations = np.array(first_set.list_of_observations)
        if observations.size == 0:
            return

        first_obs = observations[0]
        first_u = float(first_obs[0])
        first_v = float(first_obs[1])

        velocity = np.array(observation_velocity_per_arc[identifier], dtype=float)
        velocity_norm = np.linalg.norm(velocity)
        if velocity_norm > 0.0:
            direction = velocity / velocity_norm
            du = vector_length_px * direction[0]
            dv = vector_length_px * direction[1]
        else:
            du = 0.0
            dv = 0.0

        legend_label = "Removed arc" if removed else "Used arc"
        label_to_use = None
        if removed and not legend_label_removed_added:
            label_to_use = legend_label
            legend_label_removed_added = True
        if (not removed) and not legend_label_used_added:
            label_to_use = legend_label
            legend_label_used_added = True

        ax_pixels.scatter(
            first_u,
            first_v,
            color=color,
            marker="o",
            s=50,
            zorder=5,
            label=label_to_use,
        )
        ax_pixels.quiver(
            first_u,
            first_v,
            du,
            dv,
            angles="xy",
            scale_units="xy",
            scale=0.3,
            color=color,
            width=0.003,
            zorder=4,
        )
        
        keplerian_state = cartesian_to_keplerian(arcs_initial_states[identifier], mu)
        sma_km = float(keplerian_state[0]) / 1.0e3
        eccentricity = float(keplerian_state[1])
        number_of_observations = sum(
            len(np.array(observation_set.list_of_observations))
            for observation_set in arc.observation_sets
        )
        spherical_state = cartesian_to_spherical(arcs_initial_states[identifier])
        speed = float(spherical_state[3])
        ax_orbit.scatter(
            sma_km,
            speed,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_obs_sma.scatter(
            sma_km,
            number_of_observations,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_sma_ecc.scatter(
            sma_km,
            eccentricity,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )

        latitude_deg = np.rad2deg(float(spherical_state[1]))
        longitude_deg = np.rad2deg(float(spherical_state[2]))
        elevation_deg = np.rad2deg(float(spherical_state[4]))
        azimuth_deg = np.rad2deg(float(spherical_state[5]))
        ax_angles.scatter(
            speed,
            elevation_deg,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_latlon.scatter(
            longitude_deg,
            latitude_deg,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )

        observer_name = arc.observer_list[0][0]
        camera_name = arc.observer_list[0][1]
        observer = bodies.get_body(observer_name)
        camera = observer.system_models.get_camera(camera_name)
        optical_center_u, optical_center_v = camera.optical_center
        pixel_distance_to_center = np.sqrt(
            (first_u - optical_center_u)**2 + (first_v - optical_center_v)**2
        )

        ax_obs_speed_pix.scatter(
            pixel_distance_to_center,
            speed,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_speed_elev_dist.scatter(
            speed,
            elevation_deg,
            pixel_distance_to_center,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_obs_dist.scatter(
            number_of_observations,
            pixel_distance_to_center,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_obs_speed.scatter(
            number_of_observations,
            speed,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_dist_ecc.scatter(
            pixel_distance_to_center,
            eccentricity,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )
        ax_elev_az.scatter(
            azimuth_deg,
            elevation_deg,
            color=color,
            s=40,
            alpha=0.85,
            label=label_to_use,
        )

    for identifier, arc in optical_observations_manager.arc_dict.items():
        plot_arc(identifier, arc, "tab:green", removed=False)

    for identifier, arc in optical_observations_manager.removed_arc_dict.items():
        plot_arc(identifier, arc, "tab:red", removed=True)

    ax_pixels.set_xlabel("u [px]")
    ax_pixels.set_ylabel("v [px]")
    ax_pixels.set_xlim(0, 2700)
    ax_pixels.set_ylim(0, 2700)
    ax_pixels.set_title("First observation and direction per arc")
    ax_pixels.grid(True)

    ax_orbit.set_xlabel("Semi-major axis [km]")
    ax_orbit.set_ylabel("Speed [m/s]")
    ax_orbit.set_title("Arc initial orbit: semi-major axis vs speed")
    ax_orbit.grid(True)

    ax_angles.set_xlabel("Speed [m/s]")
    ax_angles.set_ylabel("Elevation angle [deg]")
    ax_angles.set_title("Arc initial direction: speed vs elevation")
    ax_angles.grid(True)

    ax_latlon.set_xlabel("Longitude [deg]")
    ax_latlon.set_ylabel("Latitude [deg]")
    ax_latlon.set_title("Classical latitude vs longitude")
    ax_latlon.grid(True)

    ax_obs_speed_pix.set_xlabel("Distance to pixel center [px]")
    ax_obs_speed_pix.set_ylabel("Speed [m/s]")
    ax_obs_speed_pix.set_title("Distance to pixel center vs speed")
    ax_obs_speed_pix.grid(True)

    ax_speed_elev_dist.set_xlabel("Speed [m/s]")
    ax_speed_elev_dist.set_ylabel("Elevation angle [deg]")
    ax_speed_elev_dist.set_zlabel("Distance to pixel center [px]")
    ax_speed_elev_dist.set_title("Speed vs elevation angle vs distance to center")

    ax_obs_sma.set_xlabel("Semi-major axis [km]")
    ax_obs_sma.set_ylabel("Number of observations [-]")
    ax_obs_sma.set_title("Number of observations vs semi-major axis")
    ax_obs_sma.grid(True)

    ax_obs_dist.set_xlabel("Number of observations [-]")
    ax_obs_dist.set_ylabel("Distance to pixel center [px]")
    ax_obs_dist.set_title("Number of observations vs distance to pixel center")
    ax_obs_dist.grid(True)

    ax_obs_speed.set_xlabel("Number of observations [-]")
    ax_obs_speed.set_ylabel("Speed [m/s]")
    ax_obs_speed.set_title("Number of observations vs speed")
    ax_obs_speed.grid(True)

    ax_sma_ecc.set_xlabel("Semi-major axis [km]")
    ax_sma_ecc.set_ylabel("Eccentricity [-]")
    ax_sma_ecc.set_title("Semi-major axis vs eccentricity")
    ax_sma_ecc.grid(True)

    ax_dist_ecc.set_xlabel("Distance to pixel center [px]")
    ax_dist_ecc.set_ylabel("Eccentricity [-]")
    ax_dist_ecc.set_title("Distance to pixel center vs eccentricity")
    ax_dist_ecc.grid(True)

    ax_elev_az.set_xlabel("Azimuth [deg]")
    ax_elev_az.set_ylabel("Elevation [deg]")
    ax_elev_az.set_title("Elevation vs azimuth")
    ax_elev_az.grid(True)

    handles, labels = ax_pixels.get_legend_handles_labels()
    if handles and labels:
        ax_pixels.legend(loc="best")

    handles, labels = ax_orbit.get_legend_handles_labels()
    if handles and labels:
        ax_orbit.legend(loc="best")

    handles, labels = ax_angles.get_legend_handles_labels()
    if handles and labels:
        ax_angles.legend(loc="best")

    handles, labels = ax_latlon.get_legend_handles_labels()
    if handles and labels:
        ax_latlon.legend(loc="best")

    handles, labels = ax_obs_speed_pix.get_legend_handles_labels()
    if handles and labels:
        ax_obs_speed_pix.legend(loc="best")

    handles, labels = ax_speed_elev_dist.get_legend_handles_labels()
    if handles and labels:
        ax_speed_elev_dist.legend(loc="best")

    handles, labels = ax_obs_sma.get_legend_handles_labels()
    if handles and labels:
        ax_obs_sma.legend(loc="best")

    handles, labels = ax_obs_dist.get_legend_handles_labels()
    if handles and labels:
        ax_obs_dist.legend(loc="best")

    handles, labels = ax_obs_speed.get_legend_handles_labels()
    if handles and labels:
        ax_obs_speed.legend(loc="best")

    handles, labels = ax_sma_ecc.get_legend_handles_labels()
    if handles and labels:
        ax_sma_ecc.legend(loc="best")

    handles, labels = ax_dist_ecc.get_legend_handles_labels()
    if handles and labels:
        ax_dist_ecc.legend(loc="best")

    handles, labels = ax_elev_az.get_legend_handles_labels()
    if handles and labels:
        ax_elev_az.legend(loc="best")

    # Observability metrics: what actually breaks the angles-only scale degeneracy.
    metrics_per_arc = {}
    removed_identifiers = set(optical_observations_manager.removed_arc_dict)
    for identifier, arc in (
        optical_observations_manager.arc_dict | optical_observations_manager.removed_arc_dict
    ).items():
        if len(arc.observer_list) != 1:
            continue
        observer_name, camera_name = arc.observer_list[0]
        focal_lengths = np.array(
            bodies.get_body(observer_name).system_models.get_camera(camera_name).focal_lengths,
            dtype=float,
        )
        if focal_lengths.ndim == 2:
            focal_lengths = np.diag(focal_lengths)
        metrics = _arc_observability_metrics(
            arc,
            bodies,
            mu,
            float(np.mean(focal_lengths[focal_lengths != 0.0])),
            pixel_noise,
            srp_area_over_mass,
            radiation_pressure_coefficient,
        )
        if metrics is not None:
            metrics_per_arc[identifier] = metrics

    identifiers = list(metrics_per_arc)
    colors = [
        "tab:red" if identifier in removed_identifiers else "tab:green"
        for identifier in identifiers
    ]

    def metric_array(name: str) -> np.ndarray:
        return np.array([metrics_per_arc[i].get(name, np.nan) for i in identifiers])

    def scatter_metrics(ax, x, y, **kwargs) -> None:
        for label, color in (("Used arc", "tab:green"), ("Removed arc", "tab:red")):
            mask = np.array([c == color for c in colors])
            if np.any(mask):
                ax.scatter(x[mask], y[mask], color=color, s=40, alpha=0.85, label=label, **kwargs)
        ax.grid(True)
        ax.legend(loc="best")

    curvature_snr = metric_array("gravity_curvature_snr")
    observability_figures = {}

    # Ranked curvature SNR: the single scalar that should separate the two populations.
    fig_snr_rank, ax_snr_rank = plt.subplots(figsize=(10, 8), dpi=150)
    order = np.argsort(curvature_snr)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    scatter_metrics(ax_snr_rank, ranks.astype(float), curvature_snr)
    ax_snr_rank.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="SNR = 1")
    ax_snr_rank.set_yscale("log")
    ax_snr_rank.set_xlabel("Arc rank by curvature SNR [-]")
    ax_snr_rank.set_ylabel("Gravity curvature SNR [-]")
    ax_snr_rank.set_title("Plane-of-sky gravity deflection over the arc, versus pixel noise")
    observability_figures["snr_rank"] = (fig_snr_rank, ax_snr_rank)

    # The variable missing from every geometric plot: the along-line-of-sight offset.
    fig_rho_z, ax_rho_z = plt.subplots(figsize=(10, 8), dpi=150)
    scatter_metrics(
        ax_rho_z,
        metric_array("plane_of_sky_separation"),
        metric_array("along_los_offset"),
    )
    ax_rho_z.set_xscale("log")
    ax_rho_z.set_yscale("log")
    ax_rho_z.set_xlabel(r"Plane-of-sky separation $\rho$ [m]")
    ax_rho_z.set_ylabel(r"Along-line-of-sight offset $|z|$ [m]")
    ax_rho_z.set_title(r"Visible gravity is $\mu\rho/r^3$: $\rho$ alone cannot predict it")
    observability_figures["rho_vs_z"] = (fig_rho_z, ax_rho_z)

    # How much of the bending happens in the image plane at all.
    fig_snr_frac, ax_snr_frac = plt.subplots(figsize=(10, 8), dpi=150)
    scatter_metrics(ax_snr_frac, metric_array("perpendicular_gravity_fraction"), curvature_snr)
    ax_snr_frac.set_yscale("log")
    ax_snr_frac.set_xlabel("Perpendicular fraction of relative gravity [-]")
    ax_snr_frac.set_ylabel("Gravity curvature SNR [-]")
    ax_snr_frac.set_title("Only the plane-of-sky part of the gravity is observable")
    observability_figures["snr_vs_perpendicular_fraction"] = (fig_snr_frac, ax_snr_frac)

    # Data-driven cross-check of the analytic sagitta, straight from the pixel tracks.
    fig_measured, ax_measured = plt.subplots(figsize=(10, 8), dpi=150)
    measured_snr = metric_array("measured_curvature_snr")
    scatter_metrics(ax_measured, curvature_snr, measured_snr)
    limits = [
        np.nanmin(np.concatenate([curvature_snr, measured_snr])),
        np.nanmax(np.concatenate([curvature_snr, measured_snr])),
    ]
    ax_measured.plot(limits, limits, "k--", linewidth=1.0)
    ax_measured.set_xscale("log")
    ax_measured.set_yscale("log")
    ax_measured.set_xlabel("Analytic gravity curvature SNR [-]")
    ax_measured.set_ylabel("Measured pixel-track curvature SNR [-]")
    ax_measured.set_title("Predicted versus observed track curvature")
    observability_figures["measured_vs_analytic"] = (fig_measured, ax_measured)

    # Parallax is the other way the scale degeneracy is broken.
    fig_parallax, ax_parallax = plt.subplots(figsize=(10, 8), dpi=150)
    scatter_metrics(ax_parallax, metric_array("parallax_px"), curvature_snr)
    ax_parallax.set_xscale("log")
    ax_parallax.set_yscale("log")
    ax_parallax.set_xlabel("Observer parallax over the arc [px]")
    ax_parallax.set_ylabel("Gravity curvature SNR [-]")
    ax_parallax.set_title("Parallax versus gravity as the source of scale information")
    observability_figures["parallax"] = (fig_parallax, ax_parallax)

    if srp_area_over_mass is not None:
        # Estimating C_r restores the scale degeneracy when SRP dominates and is aligned
        # with the plane-of-sky gravity.
        fig_srp, ax_srp = plt.subplots(figsize=(10, 8), dpi=150)
        scatter_metrics(
            ax_srp,
            metric_array("srp_to_gravity_ratio"),
            metric_array("srp_gravity_alignment"),
        )
        ax_srp.set_xscale("log")
        ax_srp.set_xlabel("SRP to gravity acceleration ratio [-]")
        ax_srp.set_ylabel("Plane-of-sky SRP/gravity alignment [-]")
        ax_srp.set_title(r"Collinearity of $C_r$ with the arc scale")
        observability_figures["srp_degeneracy"] = (fig_srp, ax_srp)

    if correlation_per_arc is not None:
        correlations = np.array([
            np.max(np.abs(np.asarray(correlation_per_arc[i], dtype=float)))
            if i in correlation_per_arc else np.nan
            for i in identifiers
        ])
        fig_corr, ax_corr = plt.subplots(figsize=(10, 8), dpi=150)
        scatter_metrics(ax_corr, curvature_snr, correlations)
        ax_corr.set_xscale("log")
        ax_corr.set_xlabel("Gravity curvature SNR [-]")
        ax_corr.set_ylabel("Arc correlation metric [-]")
        ax_corr.set_title("Correlation against a priori observability")
        observability_figures["correlation_vs_snr"] = (fig_corr, ax_corr)

    return (
        fig_pixels,
        ax_pixels,
        fig_orbit,
        ax_orbit,
        fig_angles,
        ax_angles,
        fig_latlon,
        ax_latlon,
        fig_obs_speed_pix,
        ax_obs_speed_pix,
        fig_speed_elev_dist,
        ax_speed_elev_dist,
        fig_obs_sma,
        ax_obs_sma,
        fig_obs_dist,
        ax_obs_dist,
        fig_obs_speed,
        ax_obs_speed,
        fig_sma_ecc,
        ax_sma_ecc,
        fig_dist_ecc,
        ax_dist_ecc,
        fig_elev_az,
        ax_elev_az,
        observability_figures,
        metrics_per_arc,
    )
