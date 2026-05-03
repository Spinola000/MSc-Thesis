""" Basic test of the camera estimation pipline.
This script performs the following steps:
- Creation of a camera and its addition to a body
- Simulation of pixel observations of a spacecraft by the camera
- Estimation of the spacecraft's initial state from the simulated observations
"""
from tudatpy.dynamics.environment_setup.vehicle_systems import pinhole_camera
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

camera_settings = pinhole_camera("camera_1", np.array([np.pi/2, 0.0, 0.0]), (1000, 1000), (2000,2000))
body_settings = es.get_default_body_settings(
    bodies_included,
    global_frame_origin,
    global_frame_orientation
    )

body_settings.add_empty_settings("spacecraft")
body_settings.add_empty_settings("spacecraft_2")

# add camera settings to spacecraft
body_settings.get("spacecraft_2").camera_settings = [camera_settings]

# add rotational model settings to spacecraft
orientation = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])
body_settings.get("spacecraft_2").rotation_model_settings = es.rotation_model.simple("ECLIPJ2000", "spacecraft_fixed", orientation, 0.0, 0.0)

body_settings.get("spacecraft_2").ephemeris_settings = es.ephemeris.constant(initial_state_2, global_frame_origin, global_frame_orientation)

bodies = es.create_system_of_bodies(body_settings)

# Other ways to add camera settings to spacecraft
camera_settings_2 = pinhole_camera("camera_2", np.array([0.0, -np.pi/2, 0.0]), focal_lengths=(1000, 1000), optical_center=(2000,2000))
es.add_camera(bodies.get("spacecraft_2"), camera_settings_2)

observable_position = bodies.get("spacecraft_2").system_models.get_camera("camera_1").calculateObservableBodyFixedPosition(np.array([-1,1,1]))
print(observable_position)
observable_position_2 = bodies.get("spacecraft_2").system_models.get_camera("camera_2").calculateObservableInertialPosition(np.array([-1,1,1]), 0.0)
print(observable_position_2)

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
    observable_models_setup.links.LinkEndType.observer: observable_models_setup.links.body_component_link_end_id("spacecraft_2", "camera_2"),
    observable_models_setup.links.LinkEndType.observed_body: observable_models_setup.links.body_origin_link_end_id("spacecraft"),
}

# Create link and observation settings for each observable
link_definition = observable_models_setup.links.LinkDefinition(linkEnds)
observation_settings_list = [observable_models_setup.model_settings.camera_pixels(link_definition)]

# Define observation simulation times for each link (separated by steps of 1 minute)
buffer = 60.0
observation_times = np.arange(t_init + buffer, t_final, 60)
observation_simulation_settings = observations_setup.observations_simulation_settings.tabulated_simulation_settings(
    observable_models_setup.model_settings.camera_pixels_type,
    link_definition,
    observation_times,
    observable_models_setup.links.LinkEndType.observer
)

# Add Gaussian noise to the simulated observations
noise_level = 1 # px
observations_setup.random_noise.add_gaussian_noise_to_observable(
    [observation_simulation_settings],
    noise_level,
    observable_models_setup.model_settings.camera_pixels_type,
)

# Create viability settings
viability_setting = observations_setup.viability.observation_boundaries_viability(
    ["spacecraft_2", "camera_2"],
    [(0, 2600), (0, 2600)]
    )
observations_setup.viability.add_viability_check_to_all(
    [observation_simulation_settings],
    [viability_setting]
)

# Setup parameters settings to propagate the state transition matrix
parameter_settings = parameters_setup.initial_states(propagator_settings, bodies)
parameter_settings += [parameters_setup.gravitational_parameter("Earth")]

parameters_to_estimate = parameters_setup.create_parameter_set(parameter_settings, bodies)

estimator = estimation_analysis.Estimator(
    bodies,
    parameters_to_estimate,
    observation_settings_list,
    propagator_settings)

pixels_parser = observations.observations_processing.observation_parser(observable_models_setup.model_settings.camera_pixels_type)

simulated_observations = observations_setup.observations_wrapper.simulate_observations(
    [observation_simulation_settings],
    estimator.observation_simulators,
    bodies)

simulated_pixels_observations = simulated_observations.get_single_observation_sets(pixels_parser)[0]

pixel_coordinates = np.array(simulated_pixels_observations.computed_observations)

times = np.array([time.to_float() for time in simulated_pixels_observations.observation_times])

dynamics_simulator = simulator.create_dynamics_simulator(bodies, propagator_settings)
state_history = dynamics_simulator.state_history

times_1 = np.array(list(state_history.keys()))
states_1 = np.array(list(state_history.values()))

# Define weighting of the observations in the inversion
weights_per_observable = { pixels_parser: noise_level ** -2}
simulated_observations.set_constant_weight_per_observation_parser(weights_per_observable)

# Save the true parameters to later analyse the error
truth_parameters = parameters_to_estimate.parameter_vector

# Perturb the initial state estimate from the truth (10 m in position; 0.1 m/s in velocity)
perturbed_parameters = truth_parameters.copy( )
for i in range(3):
    perturbed_parameters[i] += 1e5
    perturbed_parameters[i+3] += 1e1

perturbed_parameters[6] += 1e6
parameters_to_estimate.parameter_vector = perturbed_parameters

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


# Create input object for the estimation
convergence_checker = estimation_analysis.estimation_convergence_checker(maximum_iterations=6)
estimation_input = estimation_analysis.EstimationInput(
    simulated_observations,
    convergence_checker=convergence_checker)

# Set methodological options
estimation_input.define_estimation_settings(
    reintegrate_variational_equations=True)

# Print the formal errors (diagonal entries of the covariance matrix) and the true-to-formal-errors.
# Perform the estimation
estimation_output = estimator.perform_estimation(estimation_input)
formal_errors = estimation_output.formal_errors #formal errors
print(f'Formal Errors:\n\n{formal_errors}\n')

true_errors = truth_parameters - parameters_to_estimate.parameter_vector #true_parameters - estimated_parameters = true error
print(f'True Errors:\n\n{true_errors}\n')

true_to_formal_ratio = true_errors/formal_errors #true-to-formal-error ratio
print(f'True-To-Formal-Error Ratio:\n\n{true_to_formal_ratio}\n')


# 3D plot: propagated spacecraft (times_1, states_1), Earth, and fixed spacecraft_2

r_sc1 = states_1[:, :3]         # propagated spacecraft position [m]
r_sc2 = initial_state_2[:3]     # fixed spacecraft_2 position [m]

fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(111, projection="3d")

# Spacecraft 1 trajectory (colored by time)
t_rel = times_1 - times_1[0]
pts = ax.scatter(r_sc1[:, 0], r_sc1[:, 1], r_sc1[:, 2], c=t_rel, cmap="viridis", s=10, label="spacecraft")
ax.plot(r_sc1[:, 0], r_sc1[:, 1], r_sc1[:, 2], color="gray", alpha=0.5, linewidth=1)
cbar = plt.colorbar(pts, ax=ax, pad=0.08)
cbar.set_label("Time since start [s]")

# Fixed spacecraft_2
ax.scatter(r_sc2[0], r_sc2[1], r_sc2[2], c="orange", s=90, marker="^", label="spacecraft_2 (fixed)")

# Earth sphere at origin
R_earth = 6378.1363e3
u = np.linspace(0, 2*np.pi, 64)
v = np.linspace(0, np.pi, 32)
x = R_earth * np.outer(np.cos(u), np.sin(v))
y = R_earth * np.outer(np.sin(u), np.sin(v))
z = R_earth * np.outer(np.ones_like(u), np.cos(v))
ax.plot_surface(x, y, z, color="royalblue", alpha=0.35, linewidth=0)

# Equal axis scaling
all_pts = np.vstack((r_sc1, r_sc2.reshape(1, 3), np.zeros((1, 3))))
center = all_pts.mean(axis=0)
half = np.max(np.ptp(all_pts, axis=0)) * 0.55
if half == 0:
    half = R_earth
ax.set_xlim(center[0] - half, center[0] + half)
ax.set_ylim(center[1] - half, center[1] + half)
ax.set_zlim(center[2] - half, center[2] + half)

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_zlabel("z [m]")
ax.set_title("3D plot: spacecraft trajectory, Earth, and fixed spacecraft_2")
ax.legend()
plt.tight_layout()
plt.show()

# --- Pixel coordinates plot ---
pix = np.asarray(pixel_coordinates)

# Robust shape handling: expected Nx2
if pix.ndim == 1:
    pix = pix.reshape(-1, 2)
elif pix.ndim > 2:
    pix = pix.reshape(pix.shape[0], -1)[:, :2]

u = pix[:, 0]
v = pix[:, 1]
t_rel = times - times[0]

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Pixel evolution in time
ax[0].plot(t_rel, u, label="u [px]")
ax[0].plot(t_rel, v, label="v [px]")
ax[0].set_xlabel("Time since first observation [s]")
ax[0].set_ylabel("Pixel coordinate [px]")
ax[0].set_title("Pixel coordinates vs time")
ax[0].grid(True)
ax[0].legend()

# Pixel track in image plane
sc = ax[1].scatter(u, v, c=t_rel, cmap="viridis", s=18)
ax[1].set_xlabel("u [px]")
ax[1].set_ylabel("v [px]")
ax[1].set_title("Pixel track in image plane")
ax[1].grid(True)
cbar = plt.colorbar(sc, ax=ax[1])
cbar.set_label("Time since first observation [s]")

plt.tight_layout()
plt.show()

# residuals history plot
residual_history = estimation_output.residual_history

fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(9, 9))
subplots_list = [ax1, ax2, ax3, ax4, ax5, ax6]
for i in range(6):
    res_u = residual_history[0::2, i]
    res_v = residual_history[1::2, i]
    subplots_list[i].scatter(t_rel, res_u, color="steelblue", s=12, label="u")
    subplots_list[i].scatter(t_rel, res_v, color="tomato", s=12, label="v")
    subplots_list[i].axhline(1, color="red", linestyle="--", linewidth=1)
    subplots_list[i].axhline(-1, color="red", linestyle="--", linewidth=1)
    subplots_list[i].set_ylabel("Observation Residual [px]")
    subplots_list[i].set_title("Iteration " + str(i + 1))
    subplots_list[i].legend()

ax5.set_xlabel("Time since start [s]")
ax6.set_xlabel("Time since start [s]")
plt.tight_layout()
plt.show()
