"""Initial Orbit Determination (IOD)

This module contains functions for performing initial orbit determination (IOD)
"""
import numpy as np

from tudatpy.dynamics import environment_setup, propagation_setup, parameters_setup
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.observations import observations_processing
from tudatpy.estimation import estimation_analysis
from tudatpy.estimation.observations import ObservationCollection


def estimate_gravitational_parameter_and_observer_states(
    simulated_observations: ObservationCollection,
    initial_states_guess: np.ndarray,
    initial_guess: float,
    *,
    noise_level_cartesian: float | None = None,
    frame_orientation: str = "J2000",
    integrator_type: propagation_setup.integrator.CoefficientSets = propagation_setup.integrator.rk_4,
    time_step: float = 100,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Estimate the gravitational parameter of a central body from observations.

    Args:
        simulated_observations: Observation collection with position measurements
        initial_states_guess: Initial state guess for the first observer (6 elements)
        initial_guess: Initial guess for the gravitational parameter
        noise_level_cartesian: Noise level in cartesian coordinates. If provided,
            weighting is applied to observations. If None, assumes weighting is already applied.
        frame_orientation: Reference frame orientation (default "J2000")
        integrator_type: Integrator type to use (default rk_4)
        time_step: Integration time step in seconds (default 100)

    Returns:
        Tuple of (estimated_gravitational_parameter, formal_error)
    """
    cartesian_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.position_observable_type
    )
    observation_sets = list(simulated_observations.get_single_observation_sets(cartesian_parser))
    observation_sets = [
        obs_set for obs_set in observation_sets
        if obs_set.observable_type == observable_models_setup.model_settings.position_observable_type
    ]

    # Collect all observation times and create body names
    all_observation_times = []
    observer_names = []
    link_definitions = []

    for i, obs_set in enumerate(observation_sets):
        observer_name = obs_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.observed_body
        ).body_name
        observer_names.append(observer_name)
        link_definitions.append(obs_set.link_definition)

        obs_times = np.array([obs_time.to_float() for obs_time in obs_set.observation_times])
        all_observation_times.extend(obs_times)

    all_observation_times = np.array(all_observation_times)
    t_init = np.min(all_observation_times)
    t_final = np.max(all_observation_times)

    central_body_name = "CentralBody"

    body_settings = environment_setup.get_default_body_settings(
        [],
        central_body_name,
        frame_orientation,
    )

    body_settings.add_empty_settings(central_body_name)
    central_body_settings = body_settings.get(central_body_name)
    central_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.central(initial_guess)
    )
    central_body_settings.ephemeris_settings = environment_setup.ephemeris.constant(np.zeros(6), frame_orientation = frame_orientation)

    # Create a body for each observer
    for observer_name in observer_names:
        body_settings.add_empty_settings(observer_name)

    bodies = environment_setup.create_system_of_bodies(body_settings)

    acceleration_settings = {
        central_body_name: [propagation_setup.acceleration.point_mass_gravity()],
    }

    acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        {observer_name: acceleration_settings for observer_name in observer_names},
        bodies_to_propagate=observer_names,
        central_bodies=[central_body_name] * len(observer_names),
    )

    integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
        time_step, integrator_type
    )

    termination_settings = propagation_setup.propagator.time_termination(t_final)

    propagator_settings = propagation_setup.propagator.translational(
        central_bodies=[central_body_name] * len(observer_names),
        acceleration_models=acceleration_models,
        bodies_to_integrate=observer_names,
        initial_states=initial_states_guess,
        initial_time=t_init,
        integrator_settings=integrator_settings,
        termination_settings=termination_settings,
        propagator=propagation_setup.propagator.cowell,
    )

    parameter_settings = parameters_setup.initial_states(propagator_settings, bodies)
    parameter_settings += [parameters_setup.gravitational_parameter(central_body_name)]
    parameters_to_estimate = parameters_setup.create_parameter_set(
        parameter_settings, bodies
    )

    if noise_level_cartesian is not None:
        simulated_observations.set_constant_weight(1 / noise_level_cartesian**2)

    # Filter observations to only cartesian position type
    from tudatpy.estimation import observations
    simulated_observations = observations.create_new_observation_collection(
        simulated_observations,
        observation_parser=cartesian_parser,
    )

    observation_settings = [
        observable_models_setup.model_settings.cartesian_position(link_ends=link_def)
        for link_def in link_definitions
    ]

    estimator = estimation_analysis.Estimator(
        bodies,
        parameters_to_estimate,
        observation_settings,
        propagator_settings,
    )

    minimum_residual_change = (
        noise_level_cartesian * 1e-2
        if noise_level_cartesian is not None
        else 1e-6
    )

    convergence_checker = estimation_analysis.estimation_convergence_checker(
        maximum_iterations=20,
        number_of_iterations_without_improvement=3,
        minimum_residual_change=minimum_residual_change,
    )

    estimation_input = estimation_analysis.EstimationInput(
        simulated_observations,
        convergence_checker=convergence_checker,
    )

    estimation_input.define_estimation_settings(
        reintegrate_variational_equations=True,
        save_state_history_per_iteration=False,
    )

    estimation_output = estimator.perform_estimation(estimation_input)

    grav_param_index = parameters_to_estimate.indices_for_parameter_type(
        (
            parameters_setup.EstimatableParameterTypes.gravitational_parameter_type,
            (central_body_name, ""),
        )
    )[0][0]

    estimated_grav_param = parameters_to_estimate.parameter_vector[grav_param_index]
    formal_error_grav = estimation_output.formal_errors[grav_param_index]
    initial_state_estimate = parameters_to_estimate.parameter_vector[:-1]
    initial_state_formal_errors = estimation_output.formal_errors[:-1]

    return estimated_grav_param, formal_error_grav, initial_state_estimate, initial_state_formal_errors
