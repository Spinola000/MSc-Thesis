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

from NABOO.data_processing.data_handling import get_state_history_per_body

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
    bodies_to_plot: list[str] | None = None
) -> tuple[plt.Figure, plt.Axes]:
    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
        )
    simulated_pixels_observations = simulated_observations.get_single_observation_sets(
        pixels_parser
    )
    number_of_observations = len(simulated_pixels_observations)

    fig, ax = plt.subplots(1, 1, figsize=(16 + 2*number_of_observations//30, 14), constrained_layout=True, dpi=100)

    default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if default_colors:
        color_offset = max(0, color_skip) % len(default_colors)
        shifted_colors = default_colors[color_offset:] + default_colors[:color_offset]
        ax.set_prop_cycle(color=shifted_colors)

    # Pixel evolution in time
    for observation_set in simulated_pixels_observations:
        observations = np.array(observation_set.computed_observations)
        observed_body = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
            ).body_name
        observer = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
            ).body_name
        
        if observations.size != 0:
            u = observations[:, 0]
            v = observations[:, 1]
        else:
            u = np.array([])
            v = np.array([])

        # Pixel track in image plane
        if bodies_to_plot is None or (observed_body in bodies_to_plot):
            ax.scatter(u, v, label=f"{observer} -> {observed_body}", s=10)

    first_obs_label_added = False
    last_obs_label_added = False
    for observation_set in simulated_pixels_observations:
        observations = np.array(observation_set.computed_observations)
        observed_body = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        if observations.size == 0 or (bodies_to_plot is not None and observed_body not in bodies_to_plot):
            continue

        u = observations[:, 0]
        v = observations[:, 1]
        first_label = "First observation" if not first_obs_label_added else None
        last_label = "Last observation" if not last_obs_label_added else None
        ax.scatter(u[0], v[0], color="g", marker="o", s=50, label=first_label, zorder=5)
        ax.scatter(u[-1], v[-1], color="r", marker="x", s=50, label=last_label, zorder=5)
        first_obs_label_added = True
        last_obs_label_added = True

    ax.set_xlabel("u [px]")
    ax.set_ylabel("v [px]")
    ax.set_title("Pixel track in image plane")
    ax.grid(True)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize="medium",
        title="Observation links",
        ncol=number_of_observations//30 + 1,
    )

    return fig, ax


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

    lengths = {}
    first_observation_time = np.inf
    observation_times = []
    for observation_set in simulated_observations.get_single_observation_sets(pixels_parser):
        if len(observation_set.computed_observations) != 0:
            observed_body = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.transmitter
                ).body_name
            observer = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
                ).body_name
            lengths[f"{observer} -> {observed_body}"] = 2*len(observation_set.computed_observations)
            if observation_set.observation_times[0].to_float() < first_observation_time:
                first_observation_time = observation_set.observation_times[0].to_float()
    
    for observation_set in simulated_observations.get_single_observation_sets(pixels_parser):
            observation_times.append(
                [time.to_float() - first_observation_time
                for time in observation_set.observation_times]
            )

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

    first_index_skip = 0
    for observation_set in simulated_observations.get_single_observation_sets():
        if observation_set not in simulated_observations.get_single_observation_sets(pixels_parser):
            first_index_skip += observation_set.computed_observations[0].size * len(
                observation_set.computed_observations
                )
    for i in range(number_of_iterations):
        first_index = first_index_skip
        for j, (label, length) in enumerate(lengths.items()):
            residuals_u = residuals_history[first_index:first_index+length:2, i]
            residuals_v = residuals_history[first_index+1:first_index+length:2, i]
            residuals = np.sqrt(residuals_u**2 + residuals_v**2)

            axs[i].scatter(observation_times[j], residuals, s=10, label=label)
            first_index += length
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
        
        cosine_indices  =estimated_parameters.indices_for_parameter_type((
                parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
                , (central_body_name, "")))[0]
        if maximum_order >= 1 and maximum_degree >= 2:
            sine_indices = estimated_parameters.indices_for_parameter_type((
                parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
                , (central_body_name, "")))[0]
        signal_zonal = np.empty(maximum_degree - 1)
        noise_zonal = np.empty(maximum_degree - 1)
        signal_tess_sect = np.empty(maximum_degree - 1)
        noise_tess_sect = np.empty(maximum_degree - 1)
        for degree in range(2, maximum_degree + 1):
            degree_index = degree - 2
            order_count = min(degree, maximum_order)
            cosine_offset = sum(min(k, maximum_order) + 1 for k in range(2, degree))
            signal_zonal[degree_index] = np.abs(thruth_parameters[cosine_indices[0] + cosine_offset])
            noise_zonal[degree_index] = np.abs(noise_per_case[case][cosine_indices[0] + cosine_offset])

            if degree >= 2 and maximum_order >= 1:
                sine_offset = sum(min(k, maximum_order) for k in range(2, degree))
                cosine_slice = slice(
                    cosine_indices[0] + cosine_offset + 1,
                    cosine_indices[0] + cosine_offset + order_count + 1,
                )
                sine_slice = slice(
                    sine_indices[0] + sine_offset,
                    sine_indices[0] + sine_offset + order_count,
                )
                signal_tess_sect[degree - 2] = np.sqrt(np.mean(
                    thruth_parameters[cosine_slice] ** 2 + thruth_parameters[sine_slice] ** 2
                ))
                noise_tess_sect[degree - 2] = np.sqrt(np.mean(
                    noise_per_case[case][cosine_slice] ** 2 + noise_per_case[case][sine_slice] ** 2
                ))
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
    
