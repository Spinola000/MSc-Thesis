""" Asteroid J2 estimation with multiple probes and camera observations.

Test the estimation pipeline for estimating J2 of an asteroid, while helping the
development of the NABOO tool.
"""
# %% Imports
from time import time

import numpy as np
from scipy.stats import shapiro  # type: ignore[import-untyped]
from tudatpy.astro.element_conversion import (
    cartesian_to_keplerian,
    keplerian_to_cartesian_elementwise,
)
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, parameters_setup, propagation_setup
from tudatpy.dynamics.environment_setup.vehicle_systems import pinhole_camera
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observations import observations_processing
from tudatpy.interface import spice

from NABOO import DATA_DIR
from NABOO.data_processing.data_handling import (
    OpticalObservationCollectionManager,
    get_arc_short_string,
    get_data_per_harmonic_parameter,
    get_pixel_residual_components_per_probe,
    get_pixel_residuals_per_probe,
    load_all_spice_kernels,
)
from NABOO.data_processing.plotting import (
    plot_arc_removal_analysis_single_observer,
    plot_covariance_matrix,
    plot_IOD_errors_per_arc_length,
    plot_kepler_deviation_per_arc,
    plot_pixel_coordinates,
    plot_pixel_coordinates_accepted_rejected_arcs,
    plot_pixel_coordinates_grouped_arcs,
    plot_pixels_residuals_history,
    plot_spherical_harmonics_SNR,
    plot_spherical_harmonics_true_to_formal_error_ratio,
    plot_zonal_coefficients_per_iteration,
    trajectory_3d,
    trajectory_3d_no_identification,
)
from NABOO.estimation.estimation_input import (
    get_inverse_apriori_covariance_matrix,
    get_kaula_rule_coefficients,
    perturb_parameter_set,
)
from NABOO.estimation.initial_orbit_determination import (
    IOD_N_Gooding,
    estimate_gravitational_parameter_and_observer_states,
)
from NABOO.simulation.observation_simulators import SimpleCameraPixelsSimulator
from NABOO.simulation.simulation_inputs import (
    create_single_acceleration_propagator_settings,
    gen_rnd_surface_initial_states,
)

start_time = time()
# %% Create a random generator
rng = np.random.default_rng(seed=42)
# %% Loading all kernels from data folder and tudat standard kernels.
load_all_spice_kernels()

# Small body related inputs
small_body_name = "Bennu"
gravitational_parameter = 4.89044967462

# Camera properties related inputs
camera_sensor_size = (2592, 2192)
pixel_size = 6.5e-3 # mm
focal_length_mm = 85 # mm
focal_lengths = (focal_length_mm/pixel_size, focal_length_mm/pixel_size) # px
optical_center = (1296.0, 1096.0) # px

# Settings for PROBES/Optical targets.
number_of_random_hopping_targets = 100
n_observers = 1
time_separation_between_probes = 150.1111111 # seconds
time_until_first_launch = 10 # seconds, due to interpolation errors
minimum_number_of_observations = 50

# Radiation pressure related settings
consider_srp = True
solar_radiation_pressure_coefficient = 1.2
reference_area = np.pi * 0.1**2 # m^2
probe_mass = 0.1
discard_eclipse_percentage = 0.8 # Eclipse percentage threshold to not estimate SRP coefficient

# Settings for parameters to estimate.
maximum_degree_to_estimate = 10
maximum_order_to_estimate = 10

# Initial and final epochs of the simulation.
t_init = DateTime(2026, 4, 14 , 12, 0, 0).to_epoch()
duration =  max((number_of_random_hopping_targets -1) * time_separation_between_probes + 2*3600, 86400)
t_final = t_init + duration

# Get initial state for observer as if it was OSITIS-Rex at the beguining of orbital
# phase C, from SPICE kernels.
t_orbital_c = DateTime(2019, 9, 1 , 12, 0, 0).to_epoch()

#observer_initial_state = spice.get_body_cartesian_state_at_epoch(
#    "ORX",
#    "Bennu",
#    "J2000",
#    "NONE",
#    t_orbital_c
#)

observer_initial_states = {
    f"Observer-{i+1}": keplerian_to_cartesian_elementwise(
        semi_major_axis=4000, # m
        eccentricity=0.1,
        inclination=np.deg2rad(62), # rad
        argument_of_periapsis=np.deg2rad(97.15), # rad
        longitude_of_ascending_node=np.deg2rad(164), # rad
        true_anomaly=np.deg2rad(111 + 20*i), # rad
        gravitational_parameter=gravitational_parameter
    ) for i in range(n_observers)
}

# Radius of Bennu, necessary for now for termination condition,
# I will later define whose responsability is it to define the termination condition.
R_small_body = spice.get_average_radius(small_body_name) + 30

probes = [f"Probe-{i+1:0{int(np.log10(number_of_random_hopping_targets))+1}d}"
    for i in range(number_of_random_hopping_targets)]

probe_initial_times = {
    probe: t_init + time_until_first_launch + i*time_separation_between_probes
    for i, probe in enumerate(probes)
}

# %% General settings for environment. Environment can be shared between estimation and simulation.
bodies_to_create = ["Sun"]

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
    str(DATA_DIR / "bennu_SH.txt"), 10, 10, small_body_name
))

# %% Settings for observer spacecraft - This can also be transfered to some other module.
# set up a pinhole camera for the observer
camera_settings = pinhole_camera(
    camera_name="Camera",
    boresight_euler_angles=np.array([
        np.deg2rad(0),  # RA
        np.deg2rad(0),  # DEC
        np.deg2rad(0)   # Twist
    ]),
    focal_lengths=focal_lengths,  # px
    optical_center=optical_center, # px
)
for observer, state in observer_initial_states.items():
    body_settings.add_empty_settings(observer)
    observer_settings = body_settings.get(observer)
    observer_settings.camera_settings = [camera_settings]
    kepler_ephemeris_settings = environment_setup.ephemeris.keplerian(
        initial_keplerian_state = cartesian_to_keplerian(
            state,
            gravitational_parameter=body_settings.get(small_body_name).gravity_field_settings.gravitational_parameter
        ),
        initial_state_epoch = t_init,
        central_body_gravitational_parameter=body_settings.get(small_body_name).gravity_field_settings.gravitational_parameter,
        frame_origin=global_frame_origin,
        frame_orientation=global_frame_orientation,
    )
    observer_settings.ephemeris_settings = environment_setup.ephemeris.tabulated_from_existing(
        ephemeris_settings=kepler_ephemeris_settings,
        start_time = t_init,
        end_time = t_final,
        time_step = 10.0,
    )
    # Set up the rotation model for the observer. 
    orientation = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])
    observer_settings.rotation_model_settings = environment_setup.rotation_model.synchronous(
        small_body_name, global_frame_orientation, observer,
    )

# %% body settings for probes
for probe in probes:
    body_settings.add_empty_settings(probe)
    body_settings.get(probe).rigid_body_settings = (
        environment_setup.rigid_body.constant_rigid_body_properties(mass=probe_mass)
    )
    if consider_srp:
        body_settings.get(probe).radiation_pressure_target_settings = (
            environment_setup.radiation_pressure.cannonball_radiation_target(
                reference_area=reference_area,
                radiation_pressure_coefficient=solar_radiation_pressure_coefficient,
                per_source_occulting_bodies={
                    "Sun": [small_body_name]
                }
            )
        )

# %% Finally create the system of bodies.
bodies = environment_setup.create_system_of_bodies(body_settings)

# %%
# Create probe initial states
probe_initial_states = {probe: probe_initial_state
for probe, probe_initial_state in zip(probes, gen_rnd_surface_initial_states(
    number_of_initial_states=number_of_random_hopping_targets,
    surface_radius=R_small_body,
    latitude_range=(-90, 90), # degrees
    longitude_range=(-180, 180), # degrees
    speed_mean=0.06, # m/s
    speed_std=0.04, # m/s
    speed_min = 0.02,
    flight_path_angle_range=(30, 90), # degrees
    seed=2003,
    first_obs_visible=True,
    sensor_size=(camera_sensor_size[0], camera_sensor_size[1]),
    list_of_observers=[bodies.get(observer) for observer in observer_initial_states.keys()],
    initial_times=list(probe_initial_times.values()),
))}

# %% Probe acceleration settings for simulation.
general_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
}

optical_target_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(10, 10)],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()] if not consider_srp else [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure()
    ],
}

# %% integrator settings - these are shared between all arcs
integrator_settings_multi_arcs = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=20.0,
    coefficient_set=propagation_setup.integrator.rkf_45,
    order_to_use = propagation_setup.integrator.OrderToIntegrate.higher
)
integrator_settings_single_arc = propagation_setup.integrator.runge_kutta_fixed_step_size(
    initial_time_step=100.0,
    coefficient_set=propagation_setup.integrator.rkf_45,
    order_to_use = propagation_setup.integrator.OrderToIntegrate.higher
)

# %% Create Simple Camera Pixels Simulator.
# %% Link Ends Definiton:
camera_pixels_simulator = SimpleCameraPixelsSimulator(
    bodies=bodies,
    central_body_name=small_body_name,
    global_initial_time=t_init,
    global_final_time=t_final,
    optical_targets_initial_times=probe_initial_times,
    optical_targets_initial_states=probe_initial_states,
    observers_initial_states=observer_initial_states,
    general_acceleration_settings=general_acceleration_settings,
    integrator_settings_multi_arcs=integrator_settings_multi_arcs,
    integrator_settings_single_arc=integrator_settings_single_arc,
    observer_positions_available=True,
    optical_target_acceleration_settings=optical_target_acceleration_settings
)

# %% Plot all trajectories in 3D, to check if everything went ok with the propagation.
state_history_per_body = camera_pixels_simulator.state_history_per_body

fig, ax = trajectory_3d(
    state_history_per_body,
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

fig, ax = trajectory_3d_no_identification(
    state_history_per_body,
    bodies_to_identify=list(observer_initial_states.keys()),
    central_body_name=small_body_name,
    mark_size=25
)

# %% Observation Simulation Times
time_between_observations = 10.0 # seconds
time_between_position_observations = 10*60 # seconds

# %% Select gaussian noise levels
noise_level_pixels = 0.1 # px
noise_level_cartesian = 5 # m

# %% Simulate observations with the camera pixels simulator
original_simulated_observations = camera_pixels_simulator.simulate_observations(
    noise_level=noise_level_pixels,
    time_between_observations=time_between_observations,
    camera_sensor_size= camera_sensor_size,
    noise_level_observer_positions=noise_level_cartesian,
    time_between_position_observations=time_between_position_observations,
)

optical_observations_manager = OpticalObservationCollectionManager(
    observation_collection=original_simulated_observations
)

# %% Departure from two-body motion over each observed arc
fig, ax = plot_kepler_deviation_per_arc(
    state_history_per_body,
    optical_observations_manager,
    bodies,
    central_body_name=small_body_name,
)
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
original_simulated_observations.set_constant_weight_per_observation_parser(weights_per_observable)

pixel_observations = optical_observations_manager.optical_collection
cartesian_observations = optical_observations_manager.non_optical_collection

time_until_first_observation = {
    single_obs_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.transmitter
    ).body_name: single_obs_set.observation_times[0].to_float() - probe_initial_times[single_obs_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.transmitter
    ).body_name]
     for single_obs_set in pixel_observations.get_single_observation_sets()
}

max_time_between_observations = {
    single_obs_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.transmitter
    ).body_name: np.max(np.diff([t.to_float() for t in single_obs_set.observation_times])) if single_obs_set.number_of_observables > 1 else 0
     for single_obs_set in pixel_observations.get_single_observation_sets()
}

number_of_observations_per_probe = {
    single_obs_set.link_definition.link_end_id(
        observable_models_setup.links.LinkEndType.transmitter
    ).body_name: single_obs_set.number_of_observables
    for single_obs_set in pixel_observations.get_single_observation_sets()
}



# %% Define propagator settings for the estimator
estimator_optical_target_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(
        maximum_degree=maximum_degree_to_estimate,
        maximum_order=maximum_order_to_estimate,
        )],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()] if not consider_srp else [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure(
            target_type=environment_setup.radiation_pressure.RadiationPressureTargetModelType.cannonball_target,
        ),
    ],
}

estimator_single_arc_acceleration_settings = {
    small_body_name: [propagation_setup.acceleration.spherical_harmonic_gravity(
        maximum_degree=maximum_degree_to_estimate,
        maximum_order=maximum_order_to_estimate,
        )],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
}

# %%
# Organize the observations to be used.

optical_observations_manager.split_arcs(
    time_threshold=time_between_observations * 10,
    minimum_number_of_observations=minimum_number_of_observations,
    split_original=True,
)

probes_to_remove = [
]
arcs_to_remove_higher_res = [
]
arcs_to_remove_corr = [
    #'Arc 15: (Probe-015 -> Observer-1 (Camera))',
    #'Arc 16: (Probe-016 -> Observer-1 (Camera))',
    #'Arc 18: (Probe-018 -> Observer-1 (Camera))',
    #'Arc 21: (Probe-021 -> Observer-1 (Camera))',
    #'Arc 31: (Probe-032 -> Observer-1 (Camera))',
    'Arc 33: (Probe-034 -> Observer-1 (Camera))',
    #'Arc 35: (Probe-016 -> Observer-1 (Camera))',
    #'Arc 36: (Probe-036 -> Observer-1 (Camera))',
    'Arc 42: (Probe-042 -> Observer-1 (Camera))',
    #'Arc 52: (Probe-052 -> Observer-1 (Camera))',
    'Arc 53: (Probe-054 -> Observer-1 (Camera))',
    #'Arc 54: (Probe-055 -> Observer-1 (Camera))',
    #'Arc 56: (Probe-057 -> Observer-1 (Camera))',
    #'Arc 57: (Probe-058 -> Observer-1 (Camera))',
    #'Arc 63: (Probe-064 -> Observer-1 (Camera))',
    #'Arc 69: (Probe-070 -> Observer-1 (Camera))',
    #'Arc 70: (Probe-071 -> Observer-1 (Camera))',
    #'Arc 78: (Probe-081 -> Observer-1 (Camera))',
    'Arc 80: (Probe-083 -> Observer-1 (Camera))',
    #'Arc 81: (Probe-084 -> Observer-1 (Camera))',
    #'Arc 82: (Probe-085 -> Observer-1 (Camera))',
    'Arc 84: (Probe-087 -> Observer-1 (Camera))',
    #'Arc 88: (Probe-091 -> Observer-1 (Camera))',
    #'Arc 89: (Probe-092 -> Observer-1 (Camera))',
    #'Arc 91: (Probe-093 -> Observer-1 (Camera))',
    #'Arc 95: (Probe-096 -> Observer-1 (Camera))',
    #'Arc 96: (Probe-097 -> Observer-1 (Camera))',
    'Arc 97: (Probe-098 -> Observer-1 (Camera))',
    #'Arc 100: (Probe-001 -> Observer-1 (Camera))',
    'Arc 102: (Probe-065 -> Observer-1 (Camera))',
    #'Arc 103: (Probe-100 -> Observer-1 (Camera))',
]

arcs_to_remove_IOD_stab = [
]

arcs_to_remove = (
    arcs_to_remove_corr +
    arcs_to_remove_IOD_stab +
    arcs_to_remove_higher_res
)

remove_trough_probes = False
remove_trough_arcs = True

for identifier, arc in optical_observations_manager.arc_dict.items():
    if remove_trough_probes and arc.observed_body in probes_to_remove:
        arc.to_remove = True
        probes_to_remove.remove(arc.observed_body)
    if remove_trough_arcs and identifier in arcs_to_remove:
        arc.to_remove = True
        arcs_to_remove.remove(identifier)

if remove_trough_probes:
    if len(probes_to_remove) > 0:
        print(f"Warning: Some probes were not found in the arcs: {probes_to_remove}")
    else:
        print("All probes to remove were found in the arcs.")
if remove_trough_arcs:
    if len(arcs_to_remove) > 0:
        print(f"Warning: Some arcs were not found in the arcs: {arcs_to_remove}")
    else:
        print("All arcs to remove were found in the arcs.")

optical_observations_manager.remove_tagged_arcs()

true_arc_initial_states = {}
for identifier, arc in optical_observations_manager.arc_dict.items():
    true_arc_initial_states[identifier] = bodies.get(arc.observed_body).ephemeris.cartesian_state(
        arc.arc_start_time
    )
for identifier, arc in optical_observations_manager.removed_arc_dict.items():
    true_arc_initial_states[identifier] = bodies.get(arc.observed_body).ephemeris.cartesian_state(
        arc.arc_start_time
    )

if n_observers == 1:
    *_, observability_figures, observability_metrics_per_arc = (
        plot_arc_removal_analysis_single_observer(
            optical_observations_manager,
            true_arc_initial_states,
            bodies,
            small_body_name,
            pixel_noise=noise_level_pixels,
            srp_area_over_mass=reference_area / probe_mass if consider_srp else None,
            radiation_pressure_coefficient=solar_radiation_pressure_coefficient,
        )
    )


# Update the pixel and cartesian observations after removing arcs.
pixel_observations = optical_observations_manager.optical_collection
cartesian_observations = optical_observations_manager.non_optical_collection

# %% Plot the pixel coordinates of the simulated observations.
fig, ax = plot_pixel_coordinates(
    optical_observations_manager.observation_collection, color_skip=n_observers
)
fig.show()

# %% Propagation settings for the estimator
buffer_time = 1
probe_initial_final_times = {}
percentage_of_arc_observed_per_probe = {}
observed_probes = []
for arc in optical_observations_manager:
    observed_body = arc.observed_body
    if (
        observed_body not in probe_initial_final_times
    ):
        observed_probes.append(observed_body)
        probe_initial_final_times[observed_body] = [(
            arc.arc_start_time - buffer_time,
            arc.arc_end_time + buffer_time
        )]
        percentage_of_arc_observed_per_probe[observed_body] = (
            (arc.arc_end_time - arc.arc_start_time)
            / (list(state_history_per_body[observed_body].keys())[-1]
            - list(state_history_per_body[observed_body].keys())[0])
        )
    else:
        probe_initial_final_times[observed_body] += [(
            arc.arc_start_time - buffer_time,
            arc.arc_end_time + buffer_time,
        )]
        percentage_of_arc_observed_per_probe[observed_body] += (
            (arc.arc_end_time - arc.arc_start_time)
            / (list(state_history_per_body[observed_body].keys())[-1]
            - list(state_history_per_body[observed_body].keys())[0])
        )

# %%
# Save true initial states and IOD N Gooding
true_probe_initial_states = {}
for probe, arc_times in probe_initial_final_times.items():
    true_probe_initial_states[probe] = np.concatenate([
        bodies.get(probe).ephemeris.cartesian_state(i_f_times[0])
        for i_f_times in arc_times
    ])

results_N_Gooding_IOD = IOD_N_Gooding(
    optical_observations_manager,
    bodies,
    gravitational_parameter,
    R_small_body,
    enable_occlusion_penalty=True,
    maximum_gooding_duration=10000.0,
    reference_area_srp=reference_area,
    initial_guess_J2=-0.019,
    estimate_spherical_harmonics=True,
    maximum_degree_to_estimate=3,
    maximum_order_to_estimate=3,
    assume_surface_departure=True,
    use_triangulated_endpoints=True,
)

probe_initial_states = {}
for arc_label, arc in optical_observations_manager.arc_dict.items():
    probe = arc.observed_body
    if probe not in probe_initial_states:
        probe_initial_states[probe] = np.empty(len(probe_initial_final_times[probe])*6)
    i = optical_observations_manager.probe_arcs_dict[probe].index(arc)
    probe_initial_states[probe][i*6:(i+1)*6] = (
        results_N_Gooding_IOD.initial_states_per_arc[arc_label]
    )

IOD_errors_per_arc = {}
IOD_N_Gooding_errors_per_arc = {}
for arc_label, arc in optical_observations_manager.arc_dict.items():
    probe = arc.observed_body
    i = optical_observations_manager.probe_arcs_dict[probe].index(arc)
    IOD_errors_per_arc[arc_label] = (
        results_N_Gooding_IOD.initial_states_per_arc[arc_label]
        - true_probe_initial_states[probe][i*6:(i+1)*6]
    )
    IOD_N_Gooding_errors_per_arc[arc_label] = (
        results_N_Gooding_IOD.final_states_N_Good_per_arc[arc_label]
        - true_probe_initial_states[probe][i*6:(i+1)*6]
    )

IOD_errors_per_arc_mags = {
    arc_label: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
    for arc_label, error in IOD_errors_per_arc.items()
}
IOD_N_Gooding_errors_per_arc_mags = {
    arc_label: (np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
    for arc_label, error in IOD_N_Gooding_errors_per_arc.items()
}

fig, ax, IOD_errors_and_lengths_per_arc = plot_IOD_errors_per_arc_length(
    results_N_Gooding_IOD,
    optical_observations_manager,
    bodies,
)
fig.show()

# %% Define propagator settings for the estimator and covariance analysis

estimator_propagator_settings = create_single_acceleration_propagator_settings(
    bodies=bodies,
    central_body=small_body_name,
    multi_arc_bodies_initial_states={
        probe: probe_initial_states[probe] for probe in observed_probes
    },
    single_arc_bodies_initial_states=observer_initial_states,
    body_acceleration_settings=estimator_optical_target_acceleration_settings,
    global_initial_time=t_init,
    global_final_time=t_final,
    initial_final_times_per_body_multi_arc=probe_initial_final_times,
    integrator_settings_multi_arcs=integrator_settings_multi_arcs,
    integrator_settings_single_arc=integrator_settings_single_arc,
    multi_arc_terminate_on_collision=False,
    single_arc_acceleration_settings = estimator_single_arc_acceleration_settings,
)
covariance_propagator_settings = create_single_acceleration_propagator_settings(
    bodies=bodies,
    central_body=small_body_name,
    multi_arc_bodies_initial_states={
        probe: true_probe_initial_states[probe] for probe in observed_probes
    },
    single_arc_bodies_initial_states=observer_initial_states,
    body_acceleration_settings=estimator_optical_target_acceleration_settings,
    global_initial_time=t_init,
    global_final_time=t_final,
    initial_final_times_per_body_multi_arc=probe_initial_final_times,
    integrator_settings_multi_arcs=integrator_settings_multi_arcs,
    integrator_settings_single_arc=integrator_settings_single_arc,
    multi_arc_terminate_on_collision=False,
    single_arc_acceleration_settings = estimator_single_arc_acceleration_settings,
)
# %% Choose parameters to estimate
parameter_settings = parameters_setup.initial_states(estimator_propagator_settings, bodies)
parameter_settings += [parameters_setup.gravitational_parameter(small_body_name)]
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

eclipse_percentage_per_arc = results_N_Gooding_IOD.percentage_of_eclipse_per_arc
probes_to_estimate_srp = set()
if consider_srp:
    for arc_label, arc in optical_observations_manager.arc_dict.items():
        if eclipse_percentage_per_arc[arc_label] < discard_eclipse_percentage:
            probes_to_estimate_srp.add(arc.observed_body)
for probe in probes_to_estimate_srp:
    parameter_settings += [parameters_setup.radiation_pressure_coefficient(probe)]

parameters_to_estimate = parameters_setup.create_parameter_set(
    parameter_settings,
    bodies,
)

covariance_parameter_settings = parameters_setup.initial_states(covariance_propagator_settings, bodies)
covariance_parameter_settings += [parameters_setup.gravitational_parameter(small_body_name)]
if maximum_degree_to_estimate >= 2 and maximum_order_to_estimate >= 0:
    covariance_parameter_settings += [parameters_setup.spherical_harmonics_c_coefficients(
        small_body_name,
        minimum_degree=2,
        maximum_degree=maximum_degree_to_estimate,
        minimum_order=0,
        maximum_order=maximum_order_to_estimate,
    )]
if maximum_degree_to_estimate >= 2 and maximum_order_to_estimate >= 1:
    covariance_parameter_settings += [parameters_setup.spherical_harmonics_s_coefficients(
        small_body_name,
        minimum_degree=2,
        maximum_degree=maximum_degree_to_estimate,
        minimum_order=1,
        maximum_order=maximum_order_to_estimate,
    )]

for probe in probes_to_estimate_srp:
    covariance_parameter_settings += [parameters_setup.radiation_pressure_coefficient(probe)]

covariance_parameters_to_estimate = parameters_setup.create_parameter_set(
    covariance_parameter_settings,
    bodies,
)


# %% Create estimator for covariance
covariance_estimator = estimation_analysis.Estimator(
    bodies,
    covariance_parameters_to_estimate,
    camera_pixels_simulator.observation_settings,
    covariance_propagator_settings,
)

# %% Perform covariance analysis
covariance_input = estimation_analysis.CovarianceAnalysisInput(
    optical_observations_manager.observation_collection,
)

covariance_input.define_covariance_settings(
    reintegrate_variational_equations=False,
)

covariance_output = covariance_estimator.compute_covariance(covariance_input)

# %% Save truth parameters and add perturbations.
truth_parameters = parameters_to_estimate.parameter_vector.copy()
initial_states_perturb = [5, 5, 5, 0.005, 0.005, 0.005] # m and m/s
perturbations = {
    parameters_setup.EstimatableParameterTypes.initial_body_state_type:
        lambda: rng.normal(loc=0.0, scale=np.array(initial_states_perturb)*1e0, size=6),
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type:
        lambda: rng.normal(loc=0.0, scale=0.01, size=1), # m^3/s^2
}
perturb_parameter_set(
    parameters_to_estimate,
    perturbations,
)

parameter_vector = parameters_to_estimate.parameter_vector.copy()
cosine_indices = parameters_to_estimate.indices_for_parameter_type((
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
    , (small_body_name, "")))[0]

parameter_vector[cosine_indices[0]: cosine_indices[0] + cosine_indices[1]] = 0

if maximum_order_to_estimate > 0 and maximum_degree_to_estimate >= 2:
    sine_indices = parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
        , (small_body_name, "")))[0]
    parameter_vector[sine_indices[0]: sine_indices[0] + sine_indices[1]] = 0


# %% Initial Orbit Determination

gravitational_paramter_index = parameters_to_estimate.indices_for_parameter_type((
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type, (small_body_name, "")
))[0][0]

total_observers_initial_state = np.concatenate([
    state + perturbations[parameters_setup.EstimatableParameterTypes.initial_body_state_type]()
    for state in observer_initial_states.values()
])

gravitational_parameter_IOD = estimate_gravitational_parameter_and_observer_states(
    cartesian_observations,
    total_observers_initial_state ,
    2,
    central_body_ephemeris = bodies.get(small_body_name).ephemeris,
    central_body_name = small_body_name,
)

print(
    "Initial Orbit Determination estimate of gravitational parameter: "
    f"{gravitational_parameter_IOD[0]}"
)

parameter_vector[gravitational_paramter_index] = (
    gravitational_parameter_IOD[0]
)

i = 0
for observer in observer_initial_states.keys():
    observer_indices = parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.initial_body_state_type, (observer, "")
    ))[0]
    assert observer_indices[1] == 6, "Observer initial state should have 6 elements."
    parameter_vector[observer_indices[0]: observer_indices[0] + 6] = (
        gravitational_parameter_IOD[2][i*6: (i+1)*6]
    )
    i += 1

parameters_to_estimate.parameter_vector = parameter_vector


for observer in observer_initial_states.keys():
    bodies.get(observer).ephemeris = gravitational_parameter_IOD[-1][observer]

# %% Formal errors and covariance matrix
# Per-arc conditioning metrics. The condition numbers and worst-direction sigmas are
# frame-invariant, unlike the correlation entries, which depend on how the arc's weak
# direction happens to lie relative to the J2000 axes.
conditioning_per_arc = {}
covariance_matrix = covariance_output.covariance
absolute_correlations = np.abs(covariance_output.correlations)


def state_conditioning(state_covariance: np.ndarray, velocity_timescale: float):
    """Eigen-decomposition of a 6x6 state covariance made dimensionally consistent.

    A raw 6x6 condition number mixes m with m/s and therefore changes with the time unit.
    Multiplying the velocity block by a timescale puts every component in metres. Scaling
    position by |r| and velocity by |v| is this same operation with |r|/|v| as timescale,
    up to an overall factor that leaves the condition number unchanged.
    """
    scaling = np.concatenate([np.ones(3), np.full(3, velocity_timescale)])
    eigenvalues, eigenvectors = np.linalg.eigh(state_covariance * np.outer(scaling, scaling))
    return eigenvalues, eigenvectors


for probe, arcs in optical_observations_manager.probe_arcs_dict.items():
    indices_groups = covariance_parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type,
        (probe, "")
    ))
    for j, arc in enumerate(arcs):
        arc_identifier = get_arc_short_string(
            arc,
            optical_observations_manager.arcs_info.index(arc) + 1
        )
        i = indices_groups[0][0] + j*6

        position_eigenvalues, position_eigenvectors = np.linalg.eigh(
            covariance_matrix[i:i + 3, i:i + 3]
        )
        velocity_eigenvalues = np.linalg.eigvalsh(covariance_matrix[i + 3:i + 6, i + 3:i + 6])
        state_covariance = np.array(covariance_matrix[i:i + 6, i:i + 6], dtype=float)

        probe_state = bodies.get(probe).ephemeris.cartesian_state(arc.arc_start_time)
        trajectory_timescale = float(
            np.linalg.norm(probe_state[:3]) / np.linalg.norm(probe_state[3:6])
        )
        arc_duration = float(arc.arc_end_time - arc.arc_start_time)

        # Same metric under two different clocks: the observation window, and the
        # trajectory's own timescale.
        duration_eigenvalues, duration_eigenvectors = state_conditioning(
            state_covariance, arc_duration
        )
        relative_eigenvalues, _ = state_conditioning(state_covariance, trajectory_timescale)
        raw_state_eigenvalues = np.linalg.eigvalsh(state_covariance)

        # Line of sight at arc start: the direction the angles-only scale degeneracy lies along.
        observer_name = arc.observer_list[0][0]
        relative_position = (
            probe_state[:3]
            - bodies.get(observer_name).ephemeris.cartesian_state(arc.arc_start_time)[:3]
        )
        line_of_sight = relative_position / np.linalg.norm(relative_position)
        weakest_state_direction = duration_eigenvectors[:, -1]

        conditioning_per_arc[arc_identifier] = {
            "position_condition_number": float(
                position_eigenvalues[-1] / position_eigenvalues[0]
            ),
            "velocity_condition_number": float(
                velocity_eigenvalues[-1] / velocity_eigenvalues[0]
            ),
            "state_condition_number": float(
                raw_state_eigenvalues[-1] / raw_state_eigenvalues[0]
            ),
            "duration_scaled_state_condition_number": float(
                duration_eigenvalues[-1] / duration_eigenvalues[0]
            ),
            "relative_state_condition_number": float(
                relative_eigenvalues[-1] / relative_eigenvalues[0]
            ),
            "position_worst_sigma": float(np.sqrt(position_eigenvalues[-1])),
            "velocity_worst_sigma": float(np.sqrt(velocity_eigenvalues[-1])),
            "trajectory_timescale": trajectory_timescale,
            "arc_duration": arc_duration,
            "position_los_alignment": float(
                np.abs(np.dot(position_eigenvectors[:, -1], line_of_sight))
            ),
            "position_correlation": float(
                np.average(absolute_correlations[i:i + 3, i:i + 3])*3/2 - 1/2
            ),
            "velocity_correlation": float(
                np.average(absolute_correlations[i + 3:i + 6, i + 3:i + 6])*3/2 - 1/2
            ),
            "position_velocity_correlation": float(
                np.average(absolute_correlations[i:i + 6, i + 3:i + 6])*6/5 - 1/5
            ),
        }

corr_per_arc = {
    identifier: [(
        metrics["position_correlation"],
        metrics["velocity_correlation"],
        metrics["position_velocity_correlation"],
    )]
    for identifier, metrics in conditioning_per_arc.items()
}

formal_errors_covariance_analysis = covariance_output.formal_errors
print(f'Formal Errors:\n{formal_errors_covariance_analysis}\n')

cov_formal_errors_per_probe = {}

pre_estimation_true_errors = truth_parameters - parameters_to_estimate.parameter_vector
print(f'True Errors:\n\n{pre_estimation_true_errors}\n')

for probe in observed_probes:
    # Get the index range for this probe's initial state
    indices = covariance_parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type,
        (probe, "")
    ))
    if indices:  # If this probe has an arc-wise parameter
        idx_start, idx_length = indices[0]
        cov_formal_errors_per_probe[probe] = formal_errors_covariance_analysis[idx_start: idx_start + idx_length]

formal_norm = {}
for probe, formal_error in cov_formal_errors_per_probe.items():
    formal_norm[probe] = (
        np.linalg.norm(formal_error[:3]),
        np.linalg.norm(formal_error[3:])
    )


fig, ax = plot_covariance_matrix(covariance_output)
fig.show()

# %% Get apriori covariance matrix for the estimation.
inverse_apriori_covariance_per_type = {
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type: lambda: [((gravitational_parameter_IOD[1]*1e1)**-2)],
    parameters_setup.EstimatableParameterTypes.initial_body_state_type: lambda: ((gravitational_parameter_IOD[3][:6]*1e-3)**-2),
    parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type:
        lambda: [100**-2]*3 + [0.1**-2]*3,
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type:
        lambda: (1e-0*get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=0.026, # All values from Hockman et al., 2022 - Gravity Poppers
            alpha_rms=2.01,
            K_zonal=0.084,
            alpha_zonal=2.08,
            minimum_degree=2,
            minimum_order=0,
        ))**-2,
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type:
        lambda: (1e-0*get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=0.026,
            alpha_rms=2.01,
            K_zonal=0.084,
            alpha_zonal=2.08,
            minimum_degree=2,
            minimum_order=1,
        ))**-2,
    parameters_setup.EstimatableParameterTypes.radiation_pressure_coefficient_type:
        lambda: [0.2**-2],
}

inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
    parameters_to_estimate,
    inverse_apriori_covariance_per_type,
)
# %% Create the estimator for the estimation
estimator = estimation_analysis.Estimator(
    bodies,
    parameters_to_estimate,
    camera_pixels_simulator.observation_settings,
    estimator_propagator_settings
)
# %% Create the estimation input
initial_simulated_observations = optical_observations_manager.collection_copy
residual_filter = observations_processing.observation_filter(
    filter_type = observations_processing.ObservationFilterType.residual_filtering,
    filter_value = 20,
    filter_out = True,
)

observation_splitter = observations_processing.observation_set_splitter(
    splitter_type = observations_processing.ObservationSetSplitterType.time_interval_splitter,
    splitter_value = time_between_observations*10, # seconds
    min_number_observations = minimum_number_of_observations
)

observations.compute_residuals_and_dependent_variables(
    initial_simulated_observations,
    estimator.observation_simulators,
    bodies,
)
initial_simulated_observations.filter_observations(
    observation_filters=residual_filter,
    observation_parser=pixels_parser,
    save_filtered_observations=False,
)
initial_simulated_observations.split_observation_sets(
    observation_splitter,
    pixels_parser,
)
convergence_checker = estimation_analysis.estimation_convergence_checker(
    maximum_iterations=10,
    number_of_iterations_without_improvement=2
)
estimation_input = estimation_analysis.EstimationInput(
    initial_simulated_observations,
    convergence_checker=convergence_checker,
    inverse_apriori_covariance=inverse_apriori_covariance,
    apply_final_parameter_correction=True,
)

# Set methodological options
estimation_input.define_estimation_settings(
    reintegrate_variational_equations=True,
    save_state_history_per_iteration=False,  
)

est_out = estimator.perform_estimation(estimation_input)

parameters_to_estimate.parameter_vector = est_out.final_parameters

res_per_probe_ini = get_pixel_residuals_per_probe(
    est_out,
    initial_simulated_observations,
)

res_per_probe_ini_avg = {}
for probe, res in res_per_probe_ini.items():
    res_per_probe_ini_avg[probe] = np.average(res, axis = 0)[est_out.best_iteration]/np.sqrt(2)
# %% Get apriori covariance matrix for the estimation.
inverse_apriori_covariance_per_type[parameters_setup.EstimatableParameterTypes.initial_body_state_type] = lambda: ((gravitational_parameter_IOD[3][:6]*1e1)**-2)
inverse_apriori_covariance_per_type[parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type] = lambda: [100**-2]*3 + [0.1**-2]*3
inverse_apriori_covariance_per_type[
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type
] = lambda: [((gravitational_parameter_IOD[1]*1e3)**-2)]
inverse_apriori_covariance_per_type[
    parameters_setup.EstimatableParameterTypes.radiation_pressure_coefficient_type
] = lambda: [0.2**-2]
inverse_apriori_covariance_per_type[
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
] = lambda: (1e0*get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=0.026, # All values from Hockman et al., 2022 - Gravity Poppers
            alpha_rms=2.01,
            K_zonal=0.084,
            alpha_zonal=2.08,
            minimum_degree=2,
            minimum_order=0,
))**-2

inverse_apriori_covariance_per_type[
    parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
] = lambda: (1e0*get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=0.026,
            alpha_rms=2.01,
            K_zonal=0.084,
            alpha_zonal=2.08,
            minimum_degree=2,
            minimum_order=1,
))**-2

inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
    parameters_to_estimate,
    inverse_apriori_covariance_per_type,
)

THIGHTNING_FACTOR = 1e0
inverse_apriori_covariance *= THIGHTNING_FACTOR

# %%
# Now we can perform the final estimation with the full set of observations
convergence_checker = estimation_analysis.estimation_convergence_checker(
    maximum_iterations=20,
    number_of_iterations_without_improvement=2,
)
estimation_input = estimation_analysis.EstimationInput(
    optical_observations_manager.observation_collection,
    convergence_checker=convergence_checker,
    inverse_apriori_covariance=inverse_apriori_covariance,
    apply_final_parameter_correction=False,
)
estimation_input.define_estimation_settings(
    reintegrate_variational_equations=True,
    save_state_history_per_iteration=False,
)

# %% Perform estimation
estimation_output = estimator.perform_estimation(estimation_input)

res_per_probe = get_pixel_residuals_per_probe(
    estimation_output,
    optical_observations_manager.observation_collection,
)


res_per_probe_avg = {}
for probe, res in res_per_probe.items():
    res_per_probe_avg[probe] = np.average(res, axis = 0)[estimation_output.best_iteration]/np.sqrt(2)

res_per_probe_std = {}
for probe, res in res_per_probe.items():
    res_per_probe_std[probe] = np.std(res, axis = 0)[estimation_output.best_iteration]/np.sqrt(2)


max_res_per_probe_per_iter = {}
for probe, res_history in res_per_probe.items():
    max_res_per_probe_per_iter[probe] = np.max(res_history, axis=0)

# %% Are the residuals normally distributed? One Shapiro-Wilk p-value per observed arc.
# A small p-value means the residuals of that arc are not drawn from a normal distribution,
# which is what an unmodelled systematic looks like.
residual_components_per_probe = get_pixel_residual_components_per_probe(
    estimation_output,
    optical_observations_manager.observation_collection,
)

best_iteration = estimation_output.best_iteration
residual_normality_p_value_per_probe = {}
for probe, (
    horizontal_residuals_per_iteration,
    vertical_residuals_per_iteration,
    observation_times,
) in residual_components_per_probe.items():
    residual_normality_p_value_per_probe[probe] = min(
        shapiro(horizontal_residuals_per_iteration[:, best_iteration]).pvalue,
        shapiro(vertical_residuals_per_iteration[:, best_iteration]).pvalue,
    )

# %% Are the residuals independent? Lag-one autocorrelation, as a z-score, per observed arc.
# For white noise the lag-one autocorrelation is distributed as N(0, 1/sqrt(n)), so scaling
# by sqrt(n) gives a z-score directly. A large value means each residual predicts the next,
# which is what a slow unmodelled drift through the arc looks like.
residual_serial_correlation_z_score_per_probe = {}
for probe, (
    horizontal_residuals_per_iteration,
    vertical_residuals_per_iteration,
    observation_times,
) in residual_components_per_probe.items():
    residual_serial_correlation_z_score_per_probe[probe] = max(
        np.corrcoef(residuals[:-1], residuals[1:])[0, 1] * np.sqrt(residuals.size)
        for residuals in (
            horizontal_residuals_per_iteration[:, best_iteration],
            vertical_residuals_per_iteration[:, best_iteration],
        )
    )

parameter_vector = estimation_output.final_parameters
parameters_to_estimate.parameter_vector = parameter_vector

#%% Print estimation resultss

formal_errors = estimation_output.formal_errors
print(f'Formal Errors:\n\n{formal_errors}\n')
true_errors = truth_parameters - parameter_vector
print(f'True Errors:\n\n{true_errors}\n')

formal_errors_per_probe = {}
true_errors_per_probe = {}

for probe in observed_probes:
    # Get the index range for this probe's initial state
    indices = parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type,
        (probe, "")
    ))
    if indices:  # If this probe has an arc-wise parameter
        idx_start, idx_length = indices[0]
        formal_errors_per_probe[probe] = formal_errors[idx_start: idx_start + idx_length]
        true_errors_per_probe[probe] = parameter_vector[idx_start: idx_start + idx_length] - true_probe_initial_states[probe]
true_errors_per_probe_mags = {}
true_to_formal_error_ratio_per_probe = {}
for probe, error in true_errors_per_probe.items():
    number_initial_states = error.size//6
    true_errors_per_probe_mags[probe] = []
    true_to_formal_error_ratio_per_probe[probe] = []
    for i in range(number_initial_states):
        true_errors_per_probe_mags[probe] += [(
            np.linalg.norm(error[i*6:i*6+3]),
            np.linalg.norm(error[i*6 + 3:i*6 + 6])
        )]
        true_to_formal_error_ratio_per_probe[probe] += [(
            np.linalg.norm(true_errors_per_probe[probe][i*6:i*6+3]/cov_formal_errors_per_probe[probe][i*6:i*6+3]),
            np.linalg.norm(true_errors_per_probe[probe][i*6+3:i*6+6]/cov_formal_errors_per_probe[probe][i*6+3:i*6+6])
        )]

true_errors_per_arc_mags = {}
true_to_formal_error_ratio_per_arc = {}
for (probe, arcs) in optical_observations_manager.probe_arcs_dict.items():
    for i, arc in enumerate(arcs):
        arc_identifier = get_arc_short_string(
            arc,
            optical_observations_manager.arcs_info.index(arc) + 1
        )
        true_errors_per_arc_mags[arc_identifier] = true_errors_per_probe_mags[probe][i]
        true_to_formal_error_ratio_per_arc[arc_identifier] = (
            true_to_formal_error_ratio_per_probe[probe][i]
        )


true_to_formal_ratio = true_errors/formal_errors
print(f'True-To-Formal-Error Ratio:\n\n{true_to_formal_ratio}\n')

index_gravitational_parameter = parameters_to_estimate.indices_for_parameter_type((
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type, (small_body_name,"")))[0][0]
cov_index_gravitational_parameter = covariance_parameters_to_estimate.indices_for_parameter_type((
    parameters_setup.EstimatableParameterTypes.gravitational_parameter_type, (small_body_name,"")))[0][0]
print(f'True error for gravitational parameter: {true_errors[index_gravitational_parameter]}')
print(f'Formal error for gravitational parameter: {formal_errors_covariance_analysis[cov_index_gravitational_parameter]}')
print(f'Value of gravitational parameter:'
    f'{truth_parameters[index_gravitational_parameter]}')
print(f'True-to-formal error ratio for gravitational parameter:'
    f'{np.abs(true_errors[index_gravitational_parameter]/formal_errors_covariance_analysis[cov_index_gravitational_parameter])} \n')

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
estimated_values_of_harmonic_parameters = get_data_per_harmonic_parameter(
    parameters_to_estimate,
    parameters_to_estimate.parameter_vector,
    small_body_name,
    maximum_degree_to_estimate,
    maximum_order_to_estimate
)
formal_errors_harmonic_parameters = get_data_per_harmonic_parameter(
    covariance_parameters_to_estimate,
    formal_errors_covariance_analysis,
    small_body_name,
    maximum_degree_to_estimate,
    maximum_order_to_estimate
)

for parameter, true_error in true_errors_harmonic_parameters.items():
    print(
        f"Value of {'C' if parameter[0] == 'cosine' else 'S'}_{parameter[1]}_{parameter[2]}"
        f": {true_values_of_harmonic_parameters[parameter]}"
    )
    print(
        f"Estimated value of {'C' if parameter[0] == 'cosine' else 'S'}_{parameter[1]}_{parameter[2]}"
        f": {estimated_values_of_harmonic_parameters[parameter]}"
    )
    print(
        f'True error for {"C" if parameter[0] == "cosine" else "S"}'
        f'_{parameter[1]}_{parameter[2]}: {true_error}')
    print(
        f"Formal error for {'C' if parameter[0] == 'cosine' else 'S'}"
        f'_{parameter[1]}_{parameter[2]}: {formal_errors_harmonic_parameters[parameter]}'
    )
    print(
        f'True-to-formal error ratio for {"C" if parameter[0] == "cosine" else "S"}'
        f'_{parameter[1]}_{parameter[2]}: {np.abs(true_error/formal_errors_harmonic_parameters[parameter])} \n'
    )

estimated_pressure_coefficients_per_probe = {}
true_errors_pressure_coefficients_per_probe = {}
formal_errors_pressure_coefficients_per_probe = {}
true_to_formal_error_ratio_pressure_coefficients_per_probe = {}
true_values_pressure_coefficients_per_probe = {}
for probe in observed_probes:
    indices = parameters_to_estimate.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.radiation_pressure_coefficient_type, (probe, "")
    ))
    if indices:  # If this probe has a radiation pressure coefficient parameter
        idx = indices[0][0]
        estimated_pressure_coefficients_per_probe[probe] = parameter_vector[idx]
        true_errors_pressure_coefficients_per_probe[probe] = true_errors[idx]
        formal_errors_pressure_coefficients_per_probe[probe] = formal_errors_covariance_analysis[idx]
        true_to_formal_error_ratio_pressure_coefficients_per_probe[probe] = (
            np.abs(true_errors_pressure_coefficients_per_probe[probe]/formal_errors_pressure_coefficients_per_probe[probe])
        )
        true_values_pressure_coefficients_per_probe[probe] = truth_parameters[idx]


# %% Plot residuals history
fig, ax = plot_pixels_residuals_history(
    estimation_output, optical_observations_manager.observation_collection
)
fig.show()
# %% Plot signal to noise ration for this specific case
fig, ax = plot_spherical_harmonics_SNR(
    estimated_parameters_set_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": parameters_to_estimate
    },
    noise_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": true_errors
    },
    thruth_parameters=truth_parameters,
    central_body_name=small_body_name,
    maximum_degree=maximum_degree_to_estimate,
    maximum_order=maximum_order_to_estimate
)
fig.suptitle(f"True Errors SNR for {optical_observations_manager.number_of_arcs} arcs")

formal_errors_adapted_cov = formal_errors_covariance_analysis.copy()
fig, ax = plot_spherical_harmonics_SNR(
    estimated_parameters_set_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": parameters_to_estimate
    },
    noise_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": formal_errors_adapted_cov
    },
    thruth_parameters=truth_parameters,
    central_body_name=small_body_name,
    maximum_degree=maximum_degree_to_estimate,
    maximum_order=maximum_order_to_estimate
)
fig.suptitle(f"Formal Errors SNR for {optical_observations_manager.number_of_arcs} arcs")

# %% Plot true-to-formal error ratio of the gravity coefficients
fig, ax = plot_spherical_harmonics_true_to_formal_error_ratio(
    estimated_parameters_set_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": parameters_to_estimate
    },
    true_errors_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": true_errors
    },
    formal_errors_per_case={
        f"{optical_observations_manager.number_of_arcs} arcs": formal_errors_adapted_cov
    },
    central_body_name=small_body_name,
    maximum_degree=maximum_degree_to_estimate,
    maximum_order=maximum_order_to_estimate
)
fig.suptitle(
    f"True-to-formal error ratio for {optical_observations_manager.number_of_arcs} arcs"
)

# %% Plot the convergence of the zonal coefficients over the estimation iterations
fig, ax = plot_zonal_coefficients_per_iteration(
    estimation_output,
    parameters_to_estimate,
    truth_parameters,
    small_body_name,
    maximum_degree_to_estimate,
    maximum_order_to_estimate,
    symlog=True,
)
fig.show()

print("Probes with residuals greater than 1 at the end of the estimation:")
for probe, res in max_res_per_probe_per_iter.items():
    if res[estimation_output.best_iteration] > 1:
        print(f"{probe}: {res[estimation_output.best_iteration]}") 

# %%
# Plot observations of probes with high true to formal error ratio
high_true_to_formal = []
low_true_to_formal = []
arcs_per_probe = {}
for arc in optical_observations_manager:
    probe = arc.observed_body
    if probe not in arcs_per_probe:
        arcs_per_probe[probe] = 1
    else:
        arcs_per_probe[probe] += 1
    ratios = true_to_formal_error_ratio_per_probe[probe][arcs_per_probe[probe]-1]
    if ratios[0] > 10 or ratios[1] > 10:
        high_true_to_formal += [arc]
    else:
        low_true_to_formal += [arc]

fig, ax = plot_pixel_coordinates_accepted_rejected_arcs(
    low_true_to_formal,
    high_true_to_formal,
    sup_title = "Low and high true to formal error ratio arcs"
)

fig.show()

fig, ax = plot_pixel_coordinates_accepted_rejected_arcs(
    optical_observations_manager.arcs_info,
    optical_observations_manager.removed_arcs_info,
    sup_title = "Used arcs vs removed arcs"
)

fig.show()

# %% Plot removed-arc categories from the full original arc list.
all_arcs = optical_observations_manager.original_manager.arcs_info
arcs_to_remove_corr_set = set(arcs_to_remove_corr)
arcs_to_remove_iod_stab_set = set(arcs_to_remove_IOD_stab)
arcs_to_remove_higher_res_set = set(arcs_to_remove_higher_res)
arcs_removed_any_reason_set = (
    arcs_to_remove_corr_set
    | arcs_to_remove_iod_stab_set
    | arcs_to_remove_higher_res_set
)

removed_due_to_high_corr = []
removed_due_to_iod_stability = []
removed_due_to_high_residuals = []
not_removed = []

for i, arc in enumerate(all_arcs):
    arc_identifier = get_arc_short_string(arc, i + 1)
    if arc_identifier in arcs_to_remove_corr_set:
        removed_due_to_high_corr.append(arc)
    if arc_identifier in arcs_to_remove_iod_stab_set:
        removed_due_to_iod_stability.append(arc)
    if arc_identifier in arcs_to_remove_higher_res_set:
        removed_due_to_high_residuals.append(arc)
    if arc_identifier not in arcs_removed_any_reason_set:
        not_removed.append(arc)

fig, ax = plot_pixel_coordinates_grouped_arcs(
    {
        "Not removed": (not_removed, "tab:green"),
        "Removed - High correlations": (removed_due_to_high_corr, "tab:red"),
        "Removed - IOD stability": (removed_due_to_iod_stability, "tab:orange"),
        "Removed - High residuals": (removed_due_to_high_residuals, "tab:purple"),
    },
    sup_title="Removed arcs by reason",
)

fig.show()

# %%
run_time = time() - start_time
print(f"Total run time: {run_time/60:.2f} minutes")

# %%
