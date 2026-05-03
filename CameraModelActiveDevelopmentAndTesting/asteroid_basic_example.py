""" Asteroid basic example

The purpose of this file is to test the basic functionality of the estimation pipeline
for the case of a simple asteroid.
"""
# %% Imports
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.dynamics import parameters_setup
from tudatpy.estimation import estimation_analysis
from tudatpy.dynamics import simulator
from tudatpy.dynamics.environment_setup.vehicle_systems import pinhole_camera
from tudatpy.astro import element_conversion
from tudatpy.interface import spice
from tudatpy.astro.time_representation import DateTime
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation import observations_setup
from tudatpy.estimation.observations import observations_processing

from NABOO.data_processing.plotting import (
    trajectory_3d,
    plot_pixel_coordinates,
    plot_covariance_matrix
)
from NABOO import DATA_DIR
import numpy as np
import numpy.random as rnd

# %% Define environment and propagation

rand_gen = rnd.default_rng( seed=2003 )

spice.load_standard_kernels()
spice.load_kernel(str(DATA_DIR / "spice_kernels/bennu_v17.tpc"))
spice.load_kernel(str(DATA_DIR / "spice_kernels/sb-101955-118_long.bsp"))
spice.load_kernel(str(DATA_DIR / "spice_kernels/orx_190809_191015_191004_od187-N-M2R-L-M5R_v1.bsp"))


t_init = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
t_final = DateTime(2026, 4, 15 , 12, 0, 0).to_epoch()

t_orbital_c = DateTime(2019, 9, 1 , 12, 0, 0).to_epoch()

R_bennu = spice.get_average_radius("Bennu")

# Define number of probes
num_probes = 8

probes = [f"Probe-{i+1}" for i in range(num_probes)]

# Probe initial states
probe_initial_states = []
for probe in probes:
    initial_state = element_conversion.spherical_to_cartesian_elementwise(
        radial_distance=R_bennu + 1,
        latitude=np.deg2rad(rand_gen.uniform(-30, 30)),
        longitude=np.deg2rad(rand_gen.uniform(-30, 30)),
        speed=rand_gen.normal(0.1, 0.02),
        flight_path_angle=np.deg2rad(rand_gen.uniform(10, 30)),
        heading_angle=np.deg2rad(rand_gen.uniform(0, 360))
    )
    probe_initial_states.append(initial_state)

observer_initial_state = spice.get_body_cartesian_state_at_epoch(
    "ORX",
    "Bennu",
    "J2000",
    "NONE",
    t_orbital_c
    )

bodies_to_create = ["Sun", "Earth"]

global_frame_origin = "Bennu"
global_frame_orientation = "J2000"

body_settings = environment_setup.get_default_body_settings(
    bodies_to_create, global_frame_origin, global_frame_orientation
)

## Add Bennu
body_settings.add_empty_settings("Bennu")
bennu_settings = body_settings.get("Bennu") 

## Bennu Ephemeris
bennu_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(frame_orientation="J2000")

## Bennu Rotation model - Simple rotation model
bennu_settings.rotation_model_settings = environment_setup.rotation_model.simple_from_spice(
    "J2000",
    "Bennu",
    "IAU_Bennu",
    t_init
)

# Bennu Gravity field, from (Chesley et al., 2020)
bennu_settings.gravity_field_settings = environment_setup.gravity_field.from_file_spherical_harmonic(str(DATA_DIR / "bennu_SH.txt"), 5, 5, "Bennu")

# Settings for observer spacecraft
body_settings.add_empty_settings("Observer")
observer_settings = body_settings.get("Observer")

# set up a pinhole camera for the observer
camera_settings = pinhole_camera(
    camera_name="Camera",
    boresight_euler_angles=np.array([
        np.deg2rad(180),  # RA
        np.deg2rad(25),  # DEC
        np.deg2rad(0)   # Twist
    ]),
    focal_lengths=(85/(6.5e-3), 85/(6.5e-3)),  # px
    optical_center=(1296.0, 1096.0), # px
)
observer_settings.camera_settings = [camera_settings]

# Set up the rotation model for the observer. 
orientation = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])
observer_settings.rotation_model_settings = environment_setup.rotation_model.simple(
    global_frame_orientation, "Observer", orientation, 0.0, 0.0
    )

# Settings for seven probes
for probe in probes:
    body_settings.add_empty_settings(probe)

bodies = environment_setup.create_system_of_bodies(body_settings)

bodies_to_propagate = probes + ["Observer"]
central_bodies = ["Bennu"] * (len(probes) + 1)

# Define the accelerations acting on the probes.
probe_acceleration_settings = {
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Bennu": [propagation_setup.acceleration.spherical_harmonic_gravity(5, 5)]
}

observer_acceleration_settings = {
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Bennu": [propagation_setup.acceleration.spherical_harmonic_gravity(5, 5)]
}

acceleration_settings = {
    probe: probe_acceleration_settings for probe in probes
}

acceleration_settings["Observer"] = observer_acceleration_settings

acceleration_models = propagation_setup.create_acceleration_models(
    bodies,
    acceleration_settings,
    bodies_to_propagate,
    central_bodies,
)

# Integrator and termination settings
integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step_size(
    0.1, propagation_setup.integrator.CoefficientSets.rkdp_87
    )

dependent_variables = [
    propagation_setup.dependent_variable.relative_distance(probe, "Bennu") for probe in probes
]

termination_settings = propagation_setup.propagator.hybrid_termination(
    [
        propagation_setup.propagator.time_termination(t_final)
    ] + [
        propagation_setup.propagator.dependent_variable_termination(
            propagation_setup.dependent_variable.relative_distance(probe, "Bennu"), 
            R_bennu,
            use_as_lower_limit=True
        ) for probe in probes
    ],
    fulfill_single_condition=True
)

initial_state = np.concatenate(probe_initial_states + [observer_initial_state])

propagator_settings = propagation_setup.propagator.translational(
    central_bodies,
    acceleration_models,
    bodies_to_propagate,
    initial_state,
    t_init,
    integrator_settings,
    termination_settings
)
propagator_settings.processing_settings.set_integrated_result = True

dynamics_simulator = simulator.create_dynamics_simulator(
    bodies, propagator_settings
)

times = np.array(list(dynamics_simulator.state_history.keys()))

termination_settings_estimator = propagation_setup.propagator.time_termination(times[-1])

propagator_settings_estimator = propagation_setup.propagator.translational(
    central_bodies,
    acceleration_models,
    bodies_to_propagate,
    initial_state,
    t_init,
    integrator_settings,
    termination_settings_estimator
)

# %% Plotting
fig, ax = trajectory_3d(
    dynamics_simulator.state_history,
    bodies_to_propagate,
    central_body_name="Bennu",
)

# Add spherical grid representing Bennu
u = np.linspace(0, 2 * np.pi, 60)
v = np.linspace(0, np.pi, 30)
x = R_bennu * np.outer(np.cos(u), np.sin(v))
y = R_bennu * np.outer(np.sin(u), np.sin(v))
z = R_bennu * np.outer(np.ones_like(u), np.cos(v))
ax.plot_wireframe(x, y, z, color="gray", alpha=0.3, linewidth=0.5)

fig.show()
# %% Estimation
# Define link ends

linkEnds = [
    {
        observable_models_setup.links.LinkEndType.observer: observable_models_setup.links.body_component_link_end_id("Observer", "Camera"),
        observable_models_setup.links.LinkEndType.observed_body: observable_models_setup.links.body_origin_link_end_id(probe)
    } for probe in probes
]

link_defenitions = [
    observable_models_setup.links.LinkDefinition(linkEnd) for linkEnd in linkEnds
]

observation_settings = [
    observable_models_setup.model_settings.camera_pixels(
        link_defenition
    ) for link_defenition in link_defenitions
]

# Define observation simulation times for each link (separated by steps of 1 minute)
buffer = 30 # seconds
observation_frequency = 10 # seconds
observation_times = np.arange(t_init + buffer, times[-1], observation_frequency)

observation_simulation_settings = [
    observations_setup.observations_simulation_settings.tabulated_simulation_settings(
        observable_models_setup.model_settings.camera_pixels_type,
        link_definition,
        observation_times,
        observable_models_setup.links.LinkEndType.observer
    ) for link_definition in link_defenitions
]

# Add Gaussian noise to the simulated observations
noise_level = 0.1 # px
observations_setup.random_noise.add_gaussian_noise_to_observable(
    observation_simulation_settings,
    noise_level,
    observable_models_setup.model_settings.camera_pixels_type,
)

# Create viability settings
viability_setting = observations_setup.viability.observation_boundaries_viability(
    ["Observer", "Camera"],
    [(0, 2592), (0, 2192)]
    )

observations_setup.viability.add_viability_check_to_all(
    observation_simulation_settings,
    [viability_setting]
)

# Setup parameters settings to propagate the state transition matrix
consider_parameters = []
parameter_settings = []
parameter_settings += parameters_setup.initial_states(propagator_settings, bodies)
parameter_settings += [
    parameters_setup.gravitational_parameter("Bennu"),
    parameters_setup.spherical_harmonics_c_coefficients_block(
        "Bennu", [(2,0)]
    #    #"Bennu", [(2, 0), (2,1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3)]
    )
] # Maybe create a parameters manager

parameters_to_estimate = parameters_setup.create_parameter_set(
    parameter_settings,
    bodies,
    #consider_parameters_names=consider_parameters,
    )

observation_simulators = observations_setup.observations_simulation_settings.create_observation_simulators(
    observation_settings,
    bodies,
)

simulated_observations = observations_setup.observations_wrapper.simulate_observations(
    observation_simulation_settings,
    observation_simulators,
    bodies)

estimator = estimation_analysis.Estimator(
    bodies,
    parameters_to_estimate,
    observation_settings,
    propagator_settings_estimator)

pixels_parser = observations_processing.observation_parser(observable_models_setup.model_settings.camera_pixels_type)
simulated_pixels_observations = simulated_observations.get_single_observation_sets(pixels_parser)

# Define weighting of the observations in the inversion
weights_per_observable = { pixels_parser: noise_level ** -2}
simulated_observations.set_constant_weight_per_observation_parser(weights_per_observable)

# Save the true parameters to later analyse the error
truth_parameters = parameters_to_estimate.parameter_vector.copy()

# Perturb the initial state estimate from the truth (10 m in position; 0.1 m/s in velocity)
perturbation_list = []
for setting in parameter_settings:
    identifier = setting.parameter_identifier
    if identifier[0] == parameters_setup.initial_body_state_type:
        perturbation_list += [10, 10, 10, 0.01, 0.01, 0.01] if identifier[1][0] != "Observer" else [0.0] * 6
    elif identifier[0] == parameters_setup.gravitational_parameter_type:
        perturbation_list += [1.0]
    elif identifier[0] == parameters_setup.spherical_harmonics_cosine_coefficient_block_type:
        perturbation_list += [1e-2]

parameters_to_estimate.parameter_vector = truth_parameters + np.array(perturbation_list)

plot_pixel_coordinates(simulated_observations)

inverse_apriori_covariance_list = []
for setting in parameter_settings:
    identifier = setting.parameter_identifier
    if identifier[0] == parameters_setup.initial_body_state_type:
        inverse_apriori_covariance_list += [1e-20] * 3 + [1e-20] * 3  if identifier[1][0] != "Observer" else [1e6] * 3 + [1e12] * 3
    elif identifier[0] == parameters_setup.gravitational_parameter_type:
        inverse_apriori_covariance_list += [1e-20]
    elif identifier[0] == parameters_setup.spherical_harmonics_cosine_coefficient_block_type:
        inverse_apriori_covariance_list += [1e-20]

inverse_apriori_covariance = np.diag(inverse_apriori_covariance_list)

covariance_input = estimation_analysis.CovarianceAnalysisInput(
    simulated_observations,
    inverse_apriori_covariance=inverse_apriori_covariance
    )

# Set methodological options
covariance_input.define_covariance_settings(
    reintegrate_variational_equations=True)

# Perform the covariance analysis
covariance_output = estimator.compute_covariance(covariance_input)

# Print the covariance matrix
formal_errors = covariance_output.formal_errors
print(f'Formal Errors:\n{formal_errors}')

plot_covariance_matrix(covariance_output)

# %% Estimation
# Create input object for the estimation
convergence_checker = estimation_analysis.estimation_convergence_checker(maximum_iterations=6)
estimation_input = estimation_analysis.EstimationInput(
    simulated_observations,
    convergence_checker=convergence_checker,
    inverse_apriori_covariance=inverse_apriori_covariance
    )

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

# %%
