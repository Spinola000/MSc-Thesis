""" Plotting module for NABOO tool

Contains functions for plotting the results of the estimation process.
"""

from tudatpy.estimation import estimation_analysis
from tudatpy.plotting import trajectory_3d as tudat_trajectory_3d  # noqa: F401
from tudatpy.estimation.observations import observations_processing, ObservationCollection
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.estimation_analysis import CovarianceAnalysisOutput
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics import parameters_setup

from NABOO.data_processing.data_handling import get_state_history_per_body, OpticalObservationArcInfo

import numpy as np
from matplotlib import pyplot as plt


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
    names_bodies: list[str],
    central_body_name: str,
    mark_size: int = 50,
    *,
    bodies_to_plot: list[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    # Convert combined format to per-body if needed
    first_value = next(iter(state_history.values()))
    if isinstance(first_value, dict):
        state_history_per_body = state_history
    else:
        state_history_per_body = get_state_history_per_body(state_history, names_bodies)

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
    name_bodies: list[str],
    bodies_to_identify: list[str],
    central_body_name: str,
    mark_size: int = 50,
) -> tuple[plt.Figure, plt.Axes]:
    # Convert combined format to per-body if needed
    first_value = next(iter(state_history.values()))
    if isinstance(first_value, dict):
        state_history_per_body = state_history
    else:
        state_history_per_body = get_state_history_per_body(state_history, name_bodies)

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
    covariance_output: CovarianceAnalysisOutput,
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

def _check_case_vector_length(
    case: str, vector_name: str, vector: np.ndarray, parameter_count: int
) -> None:
    # Slices are silently clipped by numpy, so mismatched vectors must be caught here
    if len(vector) != parameter_count:
        raise ValueError(
            f"Case '{case}': {vector_name} has {len(vector)} elements but the parameter set has "
            f"{parameter_count}. They likely come from different EstimatableParameterSet objects."
        )


def _spherical_harmonic_block_starts(
    estimated_parameters: EstimatableParameterSet,
    central_body_name: str,
    maximum_degree: int,
    maximum_order: int,
) -> tuple[int, int | None]:
    cosine_start = estimated_parameters.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
        , (central_body_name, "")))[0][0]
    sine_start = None
    if maximum_order >= 1 and maximum_degree >= 2:
        sine_start = estimated_parameters.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
            , (central_body_name, "")))[0][0]
    return cosine_start, sine_start


def _spherical_harmonics_magnitudes_per_degree(
    values: np.ndarray,
    cosine_start: int,
    sine_start: int | None,
    maximum_degree: int,
    maximum_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-degree zonal magnitude and tesseral/sectoral RMS of a flat parameter vector."""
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
    estimated_parameters_set_per_case: dict[str, EstimatableParameterSet],
    noise_per_case: dict[str, np.ndarray],
    thruth_parameters: np.ndarray,
    central_body_name: str,
    maximum_degree: int,
    maximum_order: int,
) -> tuple[plt.Figure, np.ndarray]:
    if set(estimated_parameters_set_per_case.keys()) != set(noise_per_case.keys()):
        raise ValueError(
            "The keys of estimated_parameters_set_per_case and noise_per_case must be the same."
        )
    fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=300, constrained_layout=True)
    for case, estimated_parameters in estimated_parameters_set_per_case.items():
        parameter_count = len(estimated_parameters.parameter_vector)
        _check_case_vector_length(case, "noise vector", noise_per_case[case], parameter_count)
        _check_case_vector_length(case, "thruth_parameters", thruth_parameters, parameter_count)

        cosine_start, sine_start = _spherical_harmonic_block_starts(
            estimated_parameters, central_body_name, maximum_degree, maximum_order
        )
        signal_zonal, signal_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            thruth_parameters, cosine_start, sine_start, maximum_degree, maximum_order
        )
        noise_zonal, noise_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            noise_per_case[case], cosine_start, sine_start, maximum_degree, maximum_order
        )
        ax[0].plot(range(2, maximum_degree + 1), signal_zonal / noise_zonal, label=case, marker="o")
        ax[1].plot(range(2, maximum_degree + 1), signal_tess_sect / noise_tess_sect, label=case, marker="o")

    ax[0].set_title("SNR of zonal coefficients")
    ax[0].set_xlabel("Degree")
    ax[0].set_ylabel("SNR")
    ax[0].set_yscale("log")
    ax[0].grid(True)
    ax[0].legend()
    
    ax[1].set_title("SNR of tesseral and sectoral coefficients")
    ax[1].set_xlabel("Degree")
    ax[1].set_ylabel("SNR")
    ax[1].set_yscale("log")
    ax[1].grid(True)
    ax[1].legend()

    return fig, ax


def plot_spherical_harmonics_true_to_formal_error_ratio(
    estimated_parameters_set_per_case: dict[str, EstimatableParameterSet],
    true_errors_per_case: dict[str, np.ndarray],
    formal_errors_per_case: dict[str, np.ndarray],
    central_body_name: str,
    maximum_degree: int,
    maximum_order: int,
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
        parameter_count = len(estimated_parameters.parameter_vector)
        _check_case_vector_length(
            case, "true error vector", true_errors_per_case[case], parameter_count
        )
        _check_case_vector_length(
            case, "formal error vector", formal_errors_per_case[case], parameter_count
        )

        cosine_start, sine_start = _spherical_harmonic_block_starts(
            estimated_parameters, central_body_name, maximum_degree, maximum_order
        )
        true_zonal, true_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            true_errors_per_case[case], cosine_start, sine_start, maximum_degree, maximum_order
        )
        formal_zonal, formal_tess_sect = _spherical_harmonics_magnitudes_per_degree(
            formal_errors_per_case[case], cosine_start, sine_start, maximum_degree, maximum_order
        )
        ax[0].plot(range(2, maximum_degree + 1), true_zonal / formal_zonal, label=case, marker="o")
        ax[1].plot(
            range(2, maximum_degree + 1), true_tess_sect / formal_tess_sect, label=case, marker="o"
        )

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
