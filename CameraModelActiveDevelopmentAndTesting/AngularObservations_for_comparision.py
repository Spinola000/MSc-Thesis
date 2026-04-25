from tudatpy.astro.time_representation import DateTime
from tudatpy.astro.element_conversion import keplerian_to_cartesian
import tudatpy.dynamics.environment_setup as es
import tudatpy.dynamics.propagation_setup as ps
from tudatpy.dynamics import parameters_setup, simulator
from tudatpy.estimation import observable_models_setup, observations_setup, estimation_analysis, observations
from tudatpy.interface import spice
import numpy as np
import matplotlib.pyplot as plt

spice.load_standard_kernels()

t_init = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
t_final = DateTime(2026, 4, 14 , 13, 30, 0).to_epoch()

a = 7000.0e3
e = 0.01
i = 0.0
raan = 0.0
arg_periapsis = np.pi/2
true_anomaly = 0
keplerian_elements_1 = np.array([a, e, i, arg_periapsis, raan, true_anomaly])
initial_state_1 = keplerian_to_cartesian(keplerian_elements_1, spice.get_body_gravitational_parameter("Earth"))

a_2 = 10000.0e3
i_2 = np.pi/2
true_anomaly_2 = 0.0
keplerian_elements_2 = np.array([a_2, e, i_2, arg_periapsis, raan, true_anomaly_2])
initial_state_2 = keplerian_to_cartesian(keplerian_elements_2, spice.get_body_gravitational_parameter("Earth"))

bodies_included = ["Earth", "Sun"]

global_frame_origin = "Earth"
global_frame_orientation = "ECLIPJ2000"

body_settings = es.get_default_body_settings(
    bodies_included,
    global_frame_origin,
    global_frame_orientation
    )

body_settings.add_empty_settings("spacecraft")
body_settings.add_empty_settings("spacecraft_2")

# add rotational model settings to spacecraft
orientation = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])
body_settings.get("spacecraft_2").rotation_model_settings = es.rotation_model.simple("ECLIPJ2000", "spacecraft_fixed", orientation, 0.0, 0.0)

body_settings.get("spacecraft_2").ephemeris_settings = es.ephemeris.constant(initial_state_2, global_frame_origin, global_frame_orientation)

bodies = es.create_system_of_bodies(body_settings)

bodies_to_propagate = ["spacecraft"]
central_bodies = ["Earth"]

acceleration_spacecraft = {
    "Earth": [ps.acceleration.point_mass_gravity()]
}

acceleration_settings = {"spacecraft": acceleration_spacecraft}

acceleration_models = ps.create_acceleration_models(
    bodies,
    acceleration_settings,
    bodies_to_propagate,
    central_bodies
)

integrator_settings = ps.integrator.runge_kutta_fixed_step_size(0.1, ps.integrator.CoefficientSets.rkdp_87)

termination_settings = ps.propagator.time_termination(t_final)

propagator_settings = ps.propagator.translational(
    central_bodies,
    acceleration_models,
    bodies_to_propagate,
    initial_state_1,
    t_init,
    integrator_settings,
    termination_settings
)

linkEnds = {
    observable_models_setup.links.LinkEndType.transmitter: observable_models_setup.links.body_origin_link_end_id("spacecraft"),
    observable_models_setup.links.LinkEndType.receiver: observable_models_setup.links.body_origin_link_end_id("spacecraft_2"),
}

# Create link and observation settings for each observable
link_definition = observable_models_setup.links.LinkDefinition(linkEnds)
observation_settings_list = [observable_models_setup.model_settings.angular_position(link_definition)]

# Define observation simulation times for each link (separated by steps of 1 minute)
buffer = 60.0
observation_times = np.arange(t_init + buffer, t_final, 60)
observation_simulation_settings = observations_setup.observations_simulation_settings.tabulated_simulation_settings(
    observable_models_setup.model_settings.angular_position_type,
    link_definition,
    observation_times,
    observable_models_setup.links.LinkEndType.receiver
)

# Setup parameters settings to propagate the state transition matrix
parameter_settings = parameters_setup.initial_states(propagator_settings, bodies)

parameters_to_estimate = parameters_setup.create_parameter_set(parameter_settings, bodies)

estimator = estimation_analysis.Estimator(
    bodies,
    parameters_to_estimate,
    observation_settings_list,
    propagator_settings)

angular_parser = observations.observations_processing.observation_parser(observable_models_setup.model_settings.angular_position_type)

simulated_observations = observations_setup.observations_wrapper.simulate_observations(
    [observation_simulation_settings],
    estimator.observation_simulators,
    bodies)

simulated_angular_observations = simulated_observations.get_single_observation_sets(angular_parser)[0]

angular_coordinates = np.array(simulated_angular_observations.computed_observations)

times = np.array([time.to_float() for time in simulated_angular_observations.observation_times])

dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagator_settings)
state_history = dynamics_simulator.state_history

times_1 = np.array(list(state_history.keys()))
states_1 = np.array(list(state_history.values()))

# Define weighting of the observations in the inversion
noise_level = 1.0  # pixel noise level in pixels
weights_per_observable = { angular_parser: noise_level ** -2}
simulated_observations.set_constant_weight_per_observation_parser(weights_per_observable)

# Create input object for covariance analysis
covariance_input = estimation_analysis.CovarianceAnalysisInput(
    simulated_observations)

# Set methodological options
covariance_input.define_covariance_settings(
    reintegrate_variational_equations=False)

# Perform the covariance analysis
covariance_output = estimator.compute_covariance(covariance_input)

# Print the covariance matrix
formal_errors = covariance_output.formal_errors
print(f'Formal Errors:\n{formal_errors}')


plt.figure(figsize=(8, 6))

plt.imshow((np.abs(covariance_output.correlations)), aspect='auto', interpolation='none')
plt.colorbar()

plt.title("Correlation Matrix")
plt.xlabel("Index - Estimated Parameter")
plt.ylabel("Index - Estimated Parameter")

plt.tight_layout()
plt.show()