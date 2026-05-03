""" Plotting module for NABOO tool

Contains functions for plotting the results of the estimation process.
"""

from tudatpy.plotting import trajectory_3d  # noqa: F401
from tudatpy.estimation.observations import observations_processing, ObservationCollection
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.estimation_analysis import CovarianceAnalysisOutput

import numpy as np
from matplotlib import pyplot as plt

def plot_pixel_coordinates(simulated_observations: ObservationCollection) -> None:
    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.camera_pixels_type
        )
    simulated_pixels_observations = simulated_observations.get_single_observation_sets(pixels_parser)

    fig, ax = plt.subplots(2, 1, figsize=(8, 10))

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
            observable_models_setup.links.LinkEndType.observed_body
            ).body_name
        observer = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.observer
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
    plt.show()

def plot_covariance_matrix(covariance_output: CovarianceAnalysisOutput) -> None:
    plt.figure(figsize=(8, 6))

    plt.imshow((np.abs(covariance_output.correlations)), aspect='auto', interpolation='none')
    plt.colorbar()

    plt.title("Correlation Matrix")
    plt.xlabel("Index - Estimated Parameter")
    plt.ylabel("Index - Estimated Parameter")

    plt.tight_layout()
    plt.show()

