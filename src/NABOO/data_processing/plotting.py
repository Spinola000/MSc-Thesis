""" Plotting module for NABOO tool

Contains functions for plotting the results of the estimation process.
"""

from tudatpy.estimation import estimation_analysis
from tudatpy.plotting import trajectory_3d as tudat_trajectory_3d  # noqa: F401
from tudatpy.estimation.observations import observations_processing, ObservationCollection
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.estimation_analysis import CovarianceAnalysisOutput

import numpy as np
from matplotlib import pyplot as plt

def trajectory_3d(
    state_history: dict[str, np.ndarray],
    names_bodies: list[str],
    central_body_name: str,
    mark_size: int = 50
    ) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = tudat_trajectory_3d(
        state_history,
        names_bodies,
        central_body_name=central_body_name,
    )
    fig.set_dpi(200)

    states = np.array(list(state_history.values()))
    
    for i in range(len(names_bodies)):
        body_states = states[:, i * 6 : i * 6 + 6]
        if not np.all(np.isnan(body_states)):
            start_index = np.where(~np.isnan(body_states))[0][0]
        else:
            continue
        start = body_states[start_index, :3]
        end = body_states[-1, :3]

        if i == 0:
            ax.scatter(*start, color="g", marker="o", s=mark_size, label="Initial time")
            ax.scatter(*end, color="r", marker="x", s=mark_size, label="Final time")
        else:
            ax.scatter(*start, color="g", marker="o", s=mark_size)
            ax.scatter(*end, color="r", marker="x", s=mark_size)

    ax.legend()
    return fig, ax


def plot_pixel_coordinates(
    simulated_observations: ObservationCollection,
    color_skip: int = 0,
) -> tuple[plt.Figure, plt.Axes]:
    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.camera_pixels_type
        )
    simulated_pixels_observations = simulated_observations.get_single_observation_sets(
        pixels_parser
        )

    fig, ax = plt.subplots(2, 1, figsize=(8, 10), dpi = 100)

    default_colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if default_colors:
        color_offset = max(0, color_skip) % len(default_colors)
        shifted_colors = default_colors[color_offset:] + default_colors[:color_offset]
        ax[1].set_prop_cycle(color=shifted_colors)

    # Pixel evolution in time
    for observation_set in simulated_pixels_observations:
        observations = np.array(observation_set.computed_observations)
        if observations.size == 0:
            t_rel = []
        else:
            t_rel = [
                time.to_float() - observation_set.observation_times[0]
                .to_float() for time in observation_set.observation_times
                ]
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
        ax[0].plot(t_rel, u, label=f"u [px] ({observer} -> {observed_body})")
        ax[0].plot(t_rel, v, label=f"v [px] ({observer} -> {observed_body})")

        # Pixel track in image plane
        ax[1].scatter(u, v, label=f"{observer} -> {observed_body}", s=10)

    first_obs_label_added = False
    last_obs_label_added = False
    for observation_set in simulated_pixels_observations:
        observations = np.array(observation_set.computed_observations)
        if observations.size == 0:
            continue

        u = observations[:, 0]
        v = observations[:, 1]
        first_label = "First observation" if not first_obs_label_added else None
        last_label = "Last observation" if not last_obs_label_added else None
        ax[1].scatter(u[0], v[0], color="g", marker="o", s=50, label=first_label, zorder=5)
        ax[1].scatter(u[-1], v[-1], color="r", marker="x", s=50, label=last_label, zorder=5)
        first_obs_label_added = True
        last_obs_label_added = True

    ax[0].set_xlabel("Time since first observation [s]")
    ax[0].set_ylabel("Pixel coordinate [px]")
    ax[0].set_title("Pixel coordinates vs time")
    ax[0].grid(True)
    ax[0].legend(
                loc="upper left",
                bbox_to_anchor=(1.01, 1),
                fontsize="medium",
                title="Observation links"
                )

    ax[1].set_xlabel("u [px]")
    ax[1].set_ylabel("v [px]")
    ax[1].set_title("Pixel track in image plane")
    ax[1].grid(True)
    ax[1].legend(
                loc="upper left",
                bbox_to_anchor=(1.01, 1),
                fontsize="medium",
                title="Observation links"
        )


    plt.tight_layout()
    return fig, ax

def plot_covariance_matrix(
    covariance_output: CovarianceAnalysisOutput
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 6))

    plt.imshow((np.abs(covariance_output.correlations)), aspect='auto', interpolation='none')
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
        observable_models_setup.model_settings.camera_pixels_type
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
            observation_times.append(
                [time.to_float() - first_observation_time
                for time in observation_set.observation_times]
            )

    fig, axs = plt.subplots(
        (number_of_iterations + 1)//2, 2, figsize=(8, 4 * ((number_of_iterations + 1)//2)), dpi=100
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
        axs[i].legend()
        axs[i].set_yscale("log")

    fig.tight_layout()
    
    return fig, axs
