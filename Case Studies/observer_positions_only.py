"""File to test orbit determination with observer positions only

This file serves the purpose of testing orbit determination when there
are no optical observations.
This aims to ensure that most information is not coming from the observer
position observations.
"""

import numpy as np
import matplotlib.pyplot as plt

from tudatpy.astro.time_representation import DateTime
from tudatpy.astro.element_conversion import keplerian_to_cartesian_elementwise
from tudatpy.interface import spice
from tudatpy.dynamics.simulator import create_variational_equations_solver
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.dynamics import parameters_setup

from tudatpy.estimation import observable_models_setup, observations_setup
from tudatpy.estimation import estimation_analysis

from NABOO import DATA_DIR
from NABOO.data_processing.data_handling import (
    load_all_spice_kernels,
    get_data_per_harmonic_parameter,
)
from NABOO.data_processing.plotting import (
    plot_covariance_matrix,
    trajectory_3d,
    plot_spherical_harmonics_SNR,
)
from NABOO.estimation.estimation_input import (
    perturb_parameter_set,
    get_inverse_apriori_covariance_matrix,
    get_kaula_rule_coefficients,
)

load_all_spice_kernels()

rng = np.random.default_rng(seed=2003)

small_body_name = "Bennu"

t_init = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
t_final = t_init + 3600*24

time_between_observations = 10*60
noise_level = 5.0 #m
maximum_degree_to_estimate = 4
maximum_order_to_estimate = 4

gravitational_parameter = 4.89044967462

observer_initial_state = keplerian_to_cartesian_elementwise(
    semi_major_axis=4000, # m
    eccentricity=0.1,
    inclination=np.deg2rad(62), # rad
    argument_of_periapsis=np.deg2rad(97.15), # rad
    longitude_of_ascending_node=np.deg2rad(164), # rad
    true_anomaly=np.deg2rad(111), # rad
    gravitational_parameter=gravitational_parameter
)
bodies_to_create = ["Sun", "Earth", "Jupiter"]

global_frame_origin = small_body_name
global_frame_orientation = "J2000"

body_settings = environment_setup.get_default_body_settings(
    bodies_to_create,
    global_frame_origin,
    global_frame_orientation
)

body_settings.add_empty_settings(small_body_name)
bennu_settings = body_settings.get(small_body_name) 

# Bennu Ephemeris
bennu_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
    frame_orientation="J2000"
    )

# Bennu Rotation model - Simple rotation model
bennu_settings.rotation_model_settings = environment_setup.rotation_model.simple_from_spice(
    "J2000",
    small_body_name,
    "IAU_Bennu",
    t_init
)

bennu_settings.gravity_field_settings = (
    environment_setup.gravity_field.from_file_spherical_harmonic(
    str(DATA_DIR / "bennu_SH.txt"), 10, 10, small_body_name
))

# %% Settings for observer spacecraft - This can also be transfered to some other module.
body_settings.add_empty_settings("Observer")
observer_settings = body_settings.get("Observer")

# %% Finally create the system of bodies.
bodies = environment_setup.create_system_of_bodies(body_settings)

# %% Probe acceleration settings for simulation.
simulation_body_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
}

# %% integrator settings - these are shared between all arcs
integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=10,
    coefficient_set=propagation_setup.integrator.rk_4
)

acceleration_models = propagation_setup.create_acceleration_models(
    bodies,
    {"Observer": simulation_body_acceleration_settings},
    bodies_to_propagate=["Observer"],
    central_bodies=[small_body_name]
)

termination_settings = propagation_setup.propagator.time_termination(t_final)

propagator_settings = propagation_setup.propagator.translational(
    central_bodies = [small_body_name],
    acceleration_models = acceleration_models,
    bodies_to_integrate = ["Observer"],
    initial_states =  observer_initial_state,
    initial_time = t_init,
    integrator_settings = integrator_settings,
    termination_settings = termination_settings,
    propagator = propagation_setup.propagator.cowell,
)

propagator_settings.processing_settings.set_integrated_result = True

parameter_settings = parameters_setup.initial_states(propagator_settings, bodies)
parameter_settings += [parameters_setup.gravitational_parameter("Bennu")]
parameters_for_covariance_propagation = parameters_setup.create_parameter_set(
    parameter_settings,
    bodies,
)

variational_equations_solver = create_variational_equations_solver(
    bodies,
    propagator_settings,
    parameters_for_covariance_propagation
)

fig, axs = trajectory_3d(
    variational_equations_solver.state_history,
    small_body_name,
    full_body_list=["Observer"]
)

true_states = np.array(list(variational_equations_solver.state_history.values()))
true_state_times = np.array(list(variational_equations_solver.state_history.keys()))



# %% Estimation

link_ends = {
    observable_models_setup.links.LinkEndType.observed_body:
    observable_models_setup.links.body_origin_link_end_id("Observer"),
}

link_defenition = observable_models_setup.links.LinkDefinition(link_ends)

observation_settings = observable_models_setup.model_settings.cartesian_position(
    link_ends=link_defenition
)

observation_times = np.arange(t_init, t_final, time_between_observations)

observation_simulation_settings = observations_setup.observations_simulation_settings.tabulated_simulation_settings(
    observable_type = observable_models_setup.model_settings.ObservableType.position_observable_type,
    link_ends = link_defenition,
    simulation_times = observation_times,
    reference_link_end_type = observable_models_setup.links.LinkEndType.observed_body,
)

observations_setup.random_noise.add_gaussian_noise_to_observable(
    [observation_simulation_settings],
    noise_amplitude = noise_level,
    observable_type = observable_models_setup.model_settings.ObservableType.position_observable_type
)

observations_simulator = observations_setup.observations_simulation_settings.create_observation_simulators(
    [observation_settings],
    bodies,
)

simulated_observations = observations_setup.observations_wrapper.simulate_observations(
    [observation_simulation_settings],
    observations_simulator,
    bodies
)

simulated_observations.set_constant_weight(1/noise_level**2)
# %% Estimation side
estimator_body_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(maximum_degree_to_estimate, maximum_order_to_estimate)],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
}

estimator_acceleration_models = propagation_setup.create_acceleration_models(
    bodies,
    {"Observer": estimator_body_acceleration_settings},
    bodies_to_propagate=["Observer"],
    central_bodies=[small_body_name]
)

estimator_propagator_settings = propagation_setup.propagator.translational(
    central_bodies = [small_body_name],
    acceleration_models = estimator_acceleration_models,
    bodies_to_integrate = ["Observer"],
    initial_states =  observer_initial_state,
    initial_time = t_init,
    integrator_settings = integrator_settings,
    termination_settings = termination_settings,
    propagator = propagation_setup.propagator.cowell,
)
estimator_propagator_settings.processing_settings.set_integrated_result = True

parameter_settings = parameters_setup.initial_states(estimator_propagator_settings, bodies)
parameter_settings += [parameters_setup.gravitational_parameter("Bennu")]
if maximum_degree_to_estimate >= 2 and maximum_order_to_estimate >= 0:
    parameter_settings += [parameters_setup.spherical_harmonics_c_coefficients(
        small_body_name,
        minimum_degree=2,
        maximum_degree=maximum_degree_to_estimate,
        minimum_order=0,
        maximum_order=maximum_order_to_estimate,
    )]
if maximum_degree_to_estimate >= 2 and maximum_order_to_estimate >= 1:
    parameter_settings += [parameters_setup.spherical_harmonics_s_coefficients(
        small_body_name,
        minimum_degree=2,
        maximum_degree=maximum_degree_to_estimate,
        minimum_order=1,
        maximum_order=maximum_order_to_estimate,
    )]
parameters_to_estimate = parameters_setup.create_parameter_set(
    parameter_settings,
    bodies,
)

truth_parameters = parameters_to_estimate.parameter_vector.copy()
initial_states_perturb = [5, 5, 5, 0.005, 0.005, 0.005] # m and m/s
perturbations = {
    parameters_setup.EstimatableParameterTypes.initial_body_state_type:
        lambda: rng.normal(loc=0.0, scale=np.array(initial_states_perturb), size=6),
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type:
        lambda: rng.normal(loc=0.0, scale=0.01, size=1), # m^3/s^2
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type:
        lambda: rng.normal(loc=0.0, scale=0, size=1),
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type:
        lambda: rng.normal(loc=0.0, scale=0, size=1),
}
perturb_parameter_set(
    parameters_to_estimate,
    perturbations,
)
initial_perturbations = parameters_to_estimate.parameter_vector - truth_parameters

cosine_indices =parameters_to_estimate.indices_for_parameter_type((
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
    , (small_body_name, "")))[0]

parameter_vector = parameters_to_estimate.parameter_vector.copy()
parameter_vector[cosine_indices[0]: cosine_indices[0] + cosine_indices[1]] = 0

if maximum_order_to_estimate > 0 and maximum_degree_to_estimate >= 2:
    sine_indices = parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
        , (small_body_name, "")))[0]
    parameter_vector[sine_indices[0]: sine_indices[0] + sine_indices[1]] = 0
parameters_to_estimate.parameter_vector = parameter_vector
print(parameters_to_estimate.parameter_vector[cosine_indices[0]: cosine_indices[0] + cosine_indices[1]])

inverse_apriori_covariance_per_type = {
    #parameters_setup.EstimatableParameterTypes.initial_body_state_type: lambda: [(5)**-2]*3 + [(0.005)**-2]*3,
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type: lambda: [1**-2],
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type:
        lambda: get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=0.026, # All values from Hockman et al., 2022 - Gravity Poppers
            alpha_rms=2.01,
            K_zonal=0.084,
            alpha_zonal=2.08,
            minimum_degree=2,
            minimum_order=0,
        )**-2,
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type:
        lambda: get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=0.026,
            alpha_rms=2.01,
            K_zonal=0.084,
            alpha_zonal=2.08,
            minimum_degree=2,
            minimum_order=1,
        )**-2,
}

inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
    parameters_to_estimate,
    inverse_apriori_covariance_per_type,
)

estimator = estimation_analysis.Estimator(
    bodies,
    parameters_to_estimate,
    [observation_settings],
    estimator_propagator_settings
)

# %% Perform covariance analysis
covariance_input = estimation_analysis.CovarianceAnalysisInput(
    simulated_observations,
    inverse_apriori_covariance=inverse_apriori_covariance,
)

covariance_input.define_covariance_settings(
    reintegrate_variational_equations=False,
)

covariance_output = estimator.compute_covariance(covariance_input)

# %% Formal errors and covariance matrix
formal_errors = covariance_output.formal_errors
print(f'Formal Errors:\n{formal_errors}')

fig, ax = plot_covariance_matrix(covariance_output)
fig.show()

# %% Create the estimation input
convergence_checker = estimation_analysis.estimation_convergence_checker(
    maximum_iterations=5,
    number_of_iterations_without_improvement=2
)
estimation_input = estimation_analysis.EstimationInput(
    simulated_observations,
    convergence_checker=convergence_checker,
    inverse_apriori_covariance=inverse_apriori_covariance
    )

# Set methodological options
estimation_input.define_estimation_settings(
    reintegrate_variational_equations=True,
    save_state_history_per_iteration=True,  
)

# %% Perform estimation
estimation_output = estimator.perform_estimation(estimation_input)
state_history_per_iteration = estimation_output.simulation_results_per_iteration[-1].dynamics_results.state_history
est_states = np.array(list(state_history_per_iteration.values()))
#%% Print estimation resultss
formal_errors = estimation_output.formal_errors
print(f'Formal Errors:\n\n{formal_errors}\n')


true_errors = truth_parameters - parameters_to_estimate.parameter_vector
print(f'True Errors:\n\n{true_errors}\n')

true_to_formal_ratio = true_errors/formal_errors
print(f'True-To-Formal-Error Ratio:\n\n{true_to_formal_ratio}\n')

index_gravitational_parameter = parameters_to_estimate.indices_for_parameter_type((
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type, (small_body_name,"")))[0][0]
print(f'True error for gravitational parameter: {true_errors[index_gravitational_parameter]}')
print(f'Value of gravitational parameter:'
    f'{parameters_to_estimate.parameter_vector[index_gravitational_parameter]}')

true_errors_harmonic_parameters = get_data_per_harmonic_parameter(
    parameters_to_estimate,
    true_errors,
    small_body_name,
    maximum_degree_to_estimate,
    maximum_order_to_estimate
)
true_values_of_harmonic_parameters = get_data_per_harmonic_parameter(
    parameters_to_estimate,
    truth_parameters,
    small_body_name,
    maximum_degree_to_estimate,
    maximum_order_to_estimate,
)

for parameter, true_error in true_errors_harmonic_parameters.items():
    print(
        f'True error for {"C" if parameter[0] == "cosine" else "S"}'
        f'_{parameter[1]}_{parameter[2]}: {true_error}')
    print(
        f"Value of {'C' if parameter[0] == 'cosine' else 'S'}_{parameter[1]}_{parameter[2]}"
        f": {true_values_of_harmonic_parameters[parameter]}"
    )
# %% Plot signal to noise ration for this specific case
fig, ax = plot_spherical_harmonics_SNR(
    estimated_parameters_set_per_case={
        f"Observer only": parameters_to_estimate
    },
    noise_per_case={
        f"Observer only": true_errors
    },
    thruth_parameters=truth_parameters,
    central_body_name=small_body_name,
    maximum_degree=maximum_degree_to_estimate,
    maximum_order=maximum_order_to_estimate
)



# %%
# Covariance propagation

state_transition_matrix_history = variational_equations_solver.state_transition_matrix_history
covariance_times = np.array(list(state_transition_matrix_history.keys()))
times = covariance_times - t_init
state_transition_matrices = np.array(list(state_transition_matrix_history.values()))
sensivity_matrix_history = variational_equations_solver.sensitivity_matrix_history
sensivity_matrices = np.array(list(sensivity_matrix_history.values()))

uncertainty_in_states = np.einsum("ijk,k->ij", state_transition_matrices, formal_errors[:6])
maximum_uncertainty_in_states = np.max(np.linalg.norm(uncertainty_in_states[:, :3], axis = 1))
uncertainty_in_states_gravity_parameter = sensivity_matrices* formal_errors[index_gravitational_parameter]
# %% Plot position uncertainty over time
position_uncertainty_norm = np.linalg.norm(uncertainty_in_states[:, :3], axis=1)

# Ensure time and uncertainty arrays are consistently ordered for plotting.
sort_indices = np.argsort(times)
times_hours = times[sort_indices] / 3600.0
position_uncertainty_norm = position_uncertainty_norm[sort_indices]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(times_hours, position_uncertainty_norm, linewidth=1.8)
average_position_uncertainty = np.mean(position_uncertainty_norm)
ax.axhline(
    average_position_uncertainty,
    color="tab:red",
    linestyle="--",
    linewidth=1.5,
)
ax.text(
    times_hours[0],
    average_position_uncertainty,
    f"Avg: {average_position_uncertainty:.3f} m",
    color="tab:red",
    va="bottom",
    ha="left",
    fontsize=9,
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7},
)
ax.set_xlabel("Time since initial epoch [h]")
ax.set_ylabel("Position uncertainty norm [m]")
ax.set_title("Observer Position Uncertainty Norm Over Time")
ax.grid(True, linestyle="--", alpha=0.6)
fig.tight_layout()
fig.show()

# %% Plot actual position error over time
actual_position_error = true_states[:, :3] - est_states[:, :3]
actual_position_error_norm = np.linalg.norm(actual_position_error, axis=1)
actual_error_times_hours = (true_state_times - t_init) / 3600.0

sort_indices_actual_error = np.argsort(actual_error_times_hours)
actual_error_times_hours = actual_error_times_hours[sort_indices_actual_error]
actual_position_error_norm = actual_position_error_norm[sort_indices_actual_error]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(actual_error_times_hours, actual_position_error_norm, linewidth=1.8, color="tab:blue")
average_actual_error = np.mean(actual_position_error_norm)
ax.axhline(
    average_actual_error,
    color="tab:red",
    linestyle="--",
    linewidth=1.5,
)
ax.text(
    actual_error_times_hours[0],
    average_actual_error,
    f"Avg: {average_actual_error:.3f} m",
    color="tab:red",
    va="bottom",
    ha="left",
    fontsize=9,
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7},
)
ax.set_xlabel("Time since initial epoch [h]")
ax.set_ylabel("Actual position error norm [m]")
ax.set_title("Observer Actual Position Error Norm Over Time")
ax.grid(True, linestyle="--", alpha=0.6)
fig.tight_layout()
fig.show()

