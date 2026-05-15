""" Asteroid J2 estimation with multiple probes and camera observations.

Test the estimation pipeline for estimating J2 of an asteroid, while helping the
development of the NABOO tool.
"""
# %% Imports
import numpy as np

from tudatpy.astro.time_representation import DateTime
from tudatpy.interface import spice
from tudatpy.dynamics import environment_setup
from tudatpy.dynamics import propagation_setup
from tudatpy.dynamics import parameters_setup
from tudatpy.dynamics.environment_setup.vehicle_systems import pinhole_camera
from tudatpy.dynamics.simulator import create_dynamics_simulator

from tudatpy.estimation import observable_models_setup
from tudatpy.estimation import observations_setup
from tudatpy.estimation.observations import observations_processing
from tudatpy.estimation import estimation_analysis

from NABOO import DATA_DIR
from NABOO.data_processing.data_handling import (
    load_all_spice_kernels, merge_all_arcs_state_history, get_intial_final_epochs_per_arc
)
from NABOO.simulation.simulation_inputs import gen_rnd_surface_initial_states
from NABOO.data_processing.plotting import (
    plot_covariance_matrix, plot_pixel_coordinates,
    plot_pixels_residuals_history,
    trajectory_3d,
)
from NABOO.estimation.estimation_input import (
    perturb_parameter_set, get_inverse_apriori_covariance_matrix
)
# %% Create a random generator
rng = np.random.default_rng(seed=2003)
# %% Loading all kernels from data folder and tudat standard kernels.
load_all_spice_kernels()

# Define the small body
small_body_name = "Bennu"

# Initial and final epochs of the simulation.
t_init = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
t_final = DateTime(2026, 4, 14 , 20, 0, 0).to_epoch()

# Get initial state for observer as if it was OSITIS-Rex at the beguining of orbital
# phase C, from SPICE kernels.
t_orbital_c = DateTime(2019, 9, 1 , 12, 0, 0).to_epoch()
observer_initial_state = spice.get_body_cartesian_state_at_epoch(
    "ORX",
    "Bennu",
    "J2000",
    "NONE",
    t_orbital_c
    )

# Radius of Bennu, necessary for now for termination condition,
# I will later define whose responsability is it to define the termination condition.
R_small_body = spice.get_average_radius(small_body_name)

# Settings for PROBES/Optical targets.
number_of_random_hopping_targets = 8

probes = [f"Probe-{i+1}" for i in range(number_of_random_hopping_targets)]

probe_initial_states = gen_rnd_surface_initial_states(
    number_of_initial_states=number_of_random_hopping_targets,
    surface_radius=R_small_body, # 10 m above the surface
    seed=2003
)
probe_initial_times = [t_init + 1 + i for i in range(number_of_random_hopping_targets)]

# %% General settings for environment. Environment can be shared between estimation and simulation.
bodies_to_create = ["Sun", "Earth"]

global_frame_origin = small_body_name # Should be a generic small body.
global_frame_orientation = "J2000" # We can allways use J2000 or ECLIPJ2000 should be the same,
# anyways can be choosen by the user.

body_settings = environment_setup.get_default_body_settings(
    bodies_to_create,
    global_frame_origin,
    global_frame_orientation
)

# %% Add Bennu - This responsability of setting up the small body can be transfered to some
#  other module.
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

# Bennu Shape model - Spherical shape model
bennu_settings.shape_settings = environment_setup.shape.spherical(R_small_body)

# Bennu Gravity field, from (Chesley et al., 2020)
bennu_settings.gravity_field_settings = (
    environment_setup.gravity_field.from_file_spherical_harmonic(
    str(DATA_DIR / "bennu_SH.txt"), 5, 5, small_body_name
)
)

# %% Settings for observer spacecraft - This can also be transfered to some other module.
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

# %% body settings for probes
for probe in probes:
    body_settings.add_empty_settings(probe)

# %% Finally create the system of bodies.
bodies = environment_setup.create_system_of_bodies(body_settings)

# %% Probe acceleration settings for simulation.
simulation_body_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(5, 5)],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()]
}

probe_arcs_acceleration_settings_list = [
    {probe: simulation_body_acceleration_settings} for probe in probes
]

probe_arcs_acceleration_models_list = [
    propagation_setup.create_acceleration_models(
        bodies,
        probe_arcs_acceleration_settings_list[i],
        bodies_to_propagate=[probes[i]],
        central_bodies=[small_body_name]
    ) for i in range(number_of_random_hopping_targets)
]

# %% Acceleration settings for the observer.
observer_arcs_acceleration_settings = simulation_body_acceleration_settings
observer_arcs_acceleration_models = propagation_setup.create_acceleration_models(
    bodies,
    { "Observer": observer_arcs_acceleration_settings },
    bodies_to_propagate=["Observer"],
    central_bodies=[small_body_name]
)

# %% integrator settings - these are shared between all arcs
integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=1.0,
    coefficient_set=propagation_setup.integrator.rkdp_87
)

# %% Define termination settings for probe arcs.
probe_arcs_termination_settings_list = [propagation_setup.propagator.hybrid_termination([
    propagation_setup.propagator.time_termination(t_final),
    propagation_setup.propagator.dependent_variable_termination(
        dependent_variable_settings=propagation_setup.dependent_variable.relative_distance(
        small_body_name, probe
        ),
        limit_value=R_small_body, # 10 m above the surface
        use_as_lower_limit=True
    )],
    fulfill_single_condition=True
    ) for probe in probes
]

# %% Define termination settings for observer arc.
observer_arc_termination_settings = propagation_setup.propagator.time_termination(t_final)

# %% Create the propagator settings for the probe arcs.
probe_arcs_propagator_settings_list = [
    propagation_setup.propagator.translational(
        central_bodies = [small_body_name],
        acceleration_models = probe_arcs_acceleration_models_list[i],
        bodies_to_integrate=[probes[i]],
        initial_states = probe_initial_states[i],
        initial_time = probe_initial_times[i],
        integrator_settings = integrator_settings,
        termination_settings = probe_arcs_termination_settings_list[i],
    ) for i in range(number_of_random_hopping_targets)
]

probe_arcs_propagator_settings = propagation_setup.propagator.multi_arc(
    probe_arcs_propagator_settings_list
)

# %% Create the propagator settings for the observer arc.
observer_arc_propagator_settings = propagation_setup.propagator.translational(
    central_bodies = [small_body_name],
    acceleration_models = observer_arcs_acceleration_models,
    bodies_to_integrate = ["Observer"],
    initial_states = observer_initial_state,
    initial_time = t_init,
    integrator_settings = integrator_settings,
    termination_settings = observer_arc_termination_settings
)
observer_arc_propagator_settings.processing_settings.set_integrated_result = True

# %% Create global hybrid propagator settings for the whole simulation, with all arcs.
propagator_settings = propagation_setup.propagator.hybrid_arc(
    observer_arc_propagator_settings,
    probe_arcs_propagator_settings
)

propagator_settings.processing_settings.set_integrated_result = True

# %% Create the dynamics simulator and propagate the system.
dynamics_simulator = create_dynamics_simulator(
    bodies, propagator_settings
)

# %% Plot all trajectories in 3D, to check if everything went ok with the propagation.
state_history = merge_all_arcs_state_history(dynamics_simulator.propagation_results)

fig, ax = trajectory_3d(
    state_history,
    ["Observer"] + probes,
    central_body_name=small_body_name,
    mark_size=25
)
# Add spherical grid representing Bennu
u = np.linspace(0, 2 * np.pi, 60)
v = np.linspace(0, np.pi, 30)
x = R_small_body * np.outer(np.cos(u), np.sin(v))
y = R_small_body * np.outer(np.sin(u), np.sin(v))
z = R_small_body * np.outer(np.ones_like(u), np.cos(v))
ax.plot_wireframe(x, y, z, color="gray", alpha=0.3, linewidth=0.5)

fig.show()

# %% Link Ends Definiton:
observer_position_observations_available = False

linkEnds = [
    {
        observable_models_setup.links.LinkEndType.receiver:
        observable_models_setup.links.body_reference_point_link_end_id("Observer", "Camera"),
        observable_models_setup.links.LinkEndType.transmitter:
        observable_models_setup.links.body_origin_link_end_id(probe),
    } for probe in probes
]

if observer_position_observations_available:
    linkEnds += [
        {
            observable_models_setup.links.LinkEndType.observed_body:
            observable_models_setup.links.body_origin_link_end_id("Observer"),
        }
    ]

link_defenitions = [
    observable_models_setup.links.LinkDefinition(linkEnd) for linkEnd in linkEnds
]
# %% Observation settings
observation_settings = [
    observable_models_setup.model_settings.pixel_coordinates(
        link_defenitions[i]
    ) for i in range(number_of_random_hopping_targets)
]
if observer_position_observations_available:
    observation_settings += [
        observable_models_setup.model_settings.cartesian_position(
            link_defenitions[-1]
        )
    ]
# %% Observation Simulation Times
buffer = 20.0 # seconds
time_between_observations = 10.0 # seconds

arc_initial_and_final_epochs = [
        (if_times[0].to_float(), if_times[1].to_float()) for if_times in
        get_intial_final_epochs_per_arc(dynamics_simulator.propagation_results)[1:]
    ]
observation_times = [
    np.arange(if_times[0]+buffer, if_times[1]-buffer, time_between_observations)
    for if_times in arc_initial_and_final_epochs
    ]

# %% Create tabulated observation simulation settings
observations_simulation_settings = [
    observations_setup.observations_simulation_settings.tabulated_simulation_settings(
        observable_models_setup.model_settings.pixel_coordinates_type,
        link_defenitions[i],
        observation_times[i],
        observable_models_setup.links.LinkEndType.receiver
    ) for i in range(number_of_random_hopping_targets)
]

if observer_position_observations_available:
    observations_simulation_settings += [
        observations_setup.observations_simulation_settings.tabulated_simulation_settings(
            observable_models_setup.model_settings.position_observable_type,
            link_defenitions[-1],
            np.arange(t_init, t_final, time_between_observations),
            observable_models_setup.links.LinkEndType.observed_body
        )
    ]

# %% Add gaussian noise to the observations
noise_level_pixels = 0.1 # px
observations_setup.random_noise.add_gaussian_noise_to_observable(
    observations_simulation_settings,
    noise_level_pixels,
    observable_models_setup.model_settings.pixel_coordinates_type,
)

noise_level_cartesian = 0.1 # m
observations_setup.random_noise.add_gaussian_noise_to_observable(
    observations_simulation_settings,
    noise_level_cartesian,
    observable_models_setup.model_settings.position_observable_type,
)

# %% Create viability settings
sensor_size_viability_setting = observations_setup.viability.observation_boundaries_viability(
    ["Observer", "Camera"],
    [(0, 2592), (0, 2192)]
    )

body_occultation_viability_setting = observations_setup.viability.body_occultation_viability(
    ["Observer", "Camera"],
    occulting_body="Bennu"
)

observations_setup.viability.add_viability_check_to_all(
    observations_simulation_settings,
    [sensor_size_viability_setting, body_occultation_viability_setting]
)

# %% Create observations simulator and simulate the observations.
observation_simulators = \
    observations_setup.observations_simulation_settings.create_observation_simulators(
    observation_settings,
    bodies,
)

simulated_observations = observations_setup.observations_wrapper.simulate_observations(
    observations_simulation_settings,
    observation_simulators,
    bodies)

# %% Plot the pixel coordinates of the simulated observations.
fig, ax = plot_pixel_coordinates(simulated_observations, color_skip=1)
fig.show()
# %% Add weights to the observations, for the estimation.
pixels_parser = observations_processing.observation_parser(
    observable_models_setup.model_settings.pixel_coordinates_type)

cartesian_parser = observations_processing.observation_parser(
    observable_models_setup.model_settings.position_observable_type)

# Define weighting of the observations in the inversion
weights_per_observable = {
    pixels_parser: noise_level_pixels ** -2,
    cartesian_parser: noise_level_cartesian ** -2
    }
simulated_observations.set_constant_weight_per_observation_parser(weights_per_observable)

# %% Define propagator settings for the estimator
estimator_body_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(5, 5)],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()]
}

estimator_probe_arcs_acceleration_settings_list = [
    {probe: estimator_body_acceleration_settings} for probe in probes
]

estimator_probe_arcs_acceleration_models_list = [
    propagation_setup.create_acceleration_models(
        bodies,
        estimator_probe_arcs_acceleration_settings_list[i],
        bodies_to_propagate=[probes[i]],
        central_bodies=[small_body_name]
    ) for i in range(number_of_random_hopping_targets)
]

estimator_probe_arcs_termination_settings_list = [
    propagation_setup.propagator.time_termination(
        single_observation_set.observation_times[-1].to_float() + 10
        ) if len(single_observation_set.observation_times) > 0
        else propagation_setup.propagator.time_termination(t_init + 60)
    for single_observation_set in simulated_observations.get_single_observation_sets(pixels_parser)
]

estimator_probe_arcs_propagator_settings_list = [
    propagation_setup.propagator.translational(
        central_bodies = [small_body_name],
        acceleration_models = estimator_probe_arcs_acceleration_models_list[i],
        bodies_to_integrate=[probes[i]],
        initial_states = probe_initial_states[i],
        initial_time = probe_initial_times[i],
        integrator_settings = integrator_settings,
        termination_settings = estimator_probe_arcs_termination_settings_list[i],
    ) for i in range(number_of_random_hopping_targets)
]

estimator_probe_arcs_propagator_settings = propagation_setup.propagator.multi_arc(
    estimator_probe_arcs_propagator_settings_list
)

estimator_observer_arcs_acceleration_models = propagation_setup.create_acceleration_models(
    bodies,
    { "Observer": estimator_body_acceleration_settings },
    bodies_to_propagate=["Observer"],
    central_bodies=[small_body_name]
)

estimator_observer_arc_propagator_settings = propagation_setup.propagator.translational(
    central_bodies = [small_body_name],
    acceleration_models = estimator_observer_arcs_acceleration_models,
    bodies_to_integrate = ["Observer"],
    initial_states = observer_initial_state,
    initial_time = t_init,
    integrator_settings = integrator_settings,
    termination_settings = observer_arc_termination_settings
)

estimator_propagator_settings = propagation_setup.propagator.hybrid_arc(
    estimator_observer_arc_propagator_settings,
    estimator_probe_arcs_propagator_settings
)
estimator_propagator_settings.processing_settings.set_integrated_result = True
# %% Choose parameters to estimate
parameter_settings = parameters_setup.initial_states(estimator_propagator_settings, bodies)
parameter_settings += [
    parameters_setup.gravitational_parameter("Bennu"),
    parameters_setup.spherical_harmonics_c_coefficients(
        small_body_name,
        minimum_degree=2,
        maximum_degree=2,
        minimum_order=0,
        maximum_order=0,
    )
] # Maybe create a parameters manager

parameters_to_estimate = parameters_setup.create_parameter_set(
    parameter_settings,
    bodies,
    )

# %% Save truth parameters and add perturbations.
truth_parameters = parameters_to_estimate.parameter_vector.copy()
initial_states_perturb = [10, 10, 10, 0.01, 0.01, 0.01] # m and m/s
perturbations = {
    parameters_setup.EstimatableParameterTypes.initial_body_state_type:
        lambda: rng.normal(loc=0.0, scale=initial_states_perturb, size=6)*1e-2,
    parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type:
        lambda: rng.normal(loc=0.0, scale=initial_states_perturb, size=6),
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type:
        lambda: rng.normal(loc=0.0, scale=1, size=1), # m^3/s^2
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type:
        lambda: rng.normal(loc=0.0, scale=2e-2, size=1),
}
perturb_parameter_set(
    parameters_to_estimate,
    perturbations,
    perturb_observers=observer_position_observations_available,
    observer_names=["Observer"],
    )



# %% Create estimator
estimator = estimation_analysis.Estimator(
    bodies,
    parameters_to_estimate,
    observation_settings,
    estimator_propagator_settings
)

# %% Get apriori covariance matrix for the estimation.

inverse_apriori_covariance_per_type = {
    parameters_setup.EstimatableParameterTypes.initial_body_state_type: lambda: [1e-20]*6,
    parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type: lambda: [1e-20]*6,
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type: lambda: [0],
}

inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
    parameters_to_estimate,
    inverse_apriori_covariance_per_type,
    observer_high_confidence=not observer_position_observations_available,
    observer_names=["Observer"],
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
convergence_checker = estimation_analysis.estimation_convergence_checker(maximum_iterations=8)
estimation_input = estimation_analysis.EstimationInput(
    simulated_observations,
    convergence_checker=convergence_checker,
    inverse_apriori_covariance=inverse_apriori_covariance
    )

# Set methodological options
estimation_input.define_estimation_settings(
    reintegrate_variational_equations=True)

# %% Perform estimation
estimation_output = estimator.perform_estimation(estimation_input)
formal_errors = estimation_output.formal_errors
print(f'Formal Errors:\n\n{formal_errors}\n')

true_errors = truth_parameters - parameters_to_estimate.parameter_vector
print(f'True Errors:\n\n{true_errors}\n')

true_to_formal_ratio = true_errors/formal_errors
print(f'True-To-Formal-Error Ratio:\n\n{true_to_formal_ratio}\n')

# %% Plot residuals history
fig, ax = plot_pixels_residuals_history(estimation_output, simulated_observations)
fig.show()
# %%
