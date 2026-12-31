""" Module with tools related to simulation setup of optical targets

This module contains tools related to setting up the simulation of optical
targets.

Currently available functions:

"""
import numpy as np
import numpy.random as rnd
from tudatpy.astro import element_conversion
from tudatpy.dynamics import propagation_setup
from tudatpy.dynamics.environment import Body, SystemOfBodies
from tudatpy.dynamics.propagation_setup.acceleration import AccelerationSettings
from tudatpy.dynamics.propagation_setup.integrator import IntegratorSettings
from tudatpy.dynamics.propagation_setup.propagator import (
    PropagatorSettings,
)

from ASGARD.data_processing.data_handling import OpticalObservationCollectionManager


def get_rnd_surface_initial_states(
    number_of_initial_states: int,
    surface_radius: float,
    *,
    latitude_range: tuple[float, float] = (-30, 30),
    longitude_range: tuple[float, float] = (-30, 30),
    speed_mean: float = 0.1,
    speed_std: float = 0.02,
    speed_min: float = 0.01,
    speed_max: float|None = None,
    flight_path_angle_range: tuple[float, float] = (10, 30),
    heading_angle_range: tuple[float, float] = (0, 360),
    seed: int|None = None,
    first_obs_visible: bool = False,
    sensor_size: tuple[float, float]|list[tuple[float, float]]|None = None,
    list_of_observers: list[Body] = [],
    initial_times: list[float]|None = None,
    visible_to_first_observer_only: bool = False,
    minimum_visible_duration: float = 0.0,
) -> list[np.ndarray]:
    if first_obs_visible and not list_of_observers:
        raise ValueError("List of observers must be provided if first_obs_visible is True")
    if first_obs_visible and initial_times is None:
        raise ValueError("Initial times must be provided if first_obs_visible is True")
    if first_obs_visible and sensor_size is None:
        raise ValueError("Sensor size must be provided if first_obs_visible is True")
    # One sensor size for all observers, or one per observer in list_of_observers order
    if first_obs_visible and np.ndim(sensor_size) == 1:
        sensor_size = [sensor_size] * len(list_of_observers)
    # Keeps the accepted population independent of the other observers
    if first_obs_visible and visible_to_first_observer_only:
        list_of_observers = list_of_observers[:1]
        sensor_size = sensor_size[:1]
    rand_gen = rnd.default_rng(seed)
    initial_states = []
    for i in range(number_of_initial_states):
        initial_state_accepted = False
        while not initial_state_accepted:
            latitude = np.arcsin(rand_gen.uniform(
                np.sin(np.deg2rad(latitude_range[0])),
                np.sin(np.deg2rad(latitude_range[1]))
            )) * np.sign(rand_gen.uniform(-1, 1))
            initial_state = element_conversion.spherical_to_cartesian_elementwise(
                radial_distance=surface_radius,
                latitude=latitude,
                longitude=np.deg2rad(rand_gen.uniform(*longitude_range)),
                speed=np.clip(rand_gen.normal(speed_mean, speed_std), speed_min, speed_max),
                flight_path_angle=np.arcsin(rand_gen.uniform(
                    np.sin(np.deg2rad(flight_path_angle_range[0])),
                    np.sin(np.deg2rad(flight_path_angle_range[1]))
                    )),
                heading_angle=np.deg2rad(rand_gen.uniform(*heading_angle_range))
            )
            if not first_obs_visible:
                initial_state_accepted = True
            else:
                for observer, observer_sensor_size in zip(list_of_observers, sensor_size):
                    camera = list(observer.system_models.camera_dict.values())[0]
                    # Straight line, observer held fixed: the projected path is a segment and the
                    # side-of-asteroid dot product is linear, so both ends visible means all of it.
                    visible_at_check_times = []
                    for time_after_launch in (0.0, minimum_visible_duration):
                        time = initial_times[i] + time_after_launch
                        pos = initial_state[:3] + time_after_launch * initial_state[3:]
                        observer_pos = observer.ephemeris.cartesian_position(time)
                        camera_observation = camera.calculateObservableBodyFixedPosition(
                            observer.rotation_model.inertial_to_body_fixed_rotation(time)
                            @ (pos - observer_pos)
                        )
                        visible_at_check_times.append(
                            0 < camera_observation[0] < observer_sensor_size[0]
                            and 0 < camera_observation[1] < observer_sensor_size[1]
                            and np.dot(pos, observer_pos) > 0 # Target on observer side
                        )
                    if all(visible_at_check_times):
                        initial_state_accepted = True
                        break # Observed by at least one observer.

                
        initial_states.append(initial_state)

    return initial_states

def get_maximum_reachable_radius(
    gravitational_parameter: float,
    launch_radius: float,
    maximum_launch_speed: float,
    energy_margin: float = 0.1,
) -> float:
    """Farthest distance from the central body that a probe launched from `launch_radius` at
    no more than `maximum_launch_speed` can reach under point-mass gravity, climbing straight up
    until its kinetic energy is spent.

    Args:
        gravitational_parameter: Gravitational parameter of the central body.
        launch_radius: Distance of the launch point from the body centre [m].
        maximum_launch_speed: Launch speed cap [m/s].
        energy_margin: Fraction of the launch energy's magnitude added to it, for the forces
            the point mass leaves out (higher harmonics, radiation pressure).

    Raises:
        ValueError: If the launch speed cap reaches escape, so no radius bounds the probes.
    """
    allowed_energy = (
        0.5 * maximum_launch_speed**2 - gravitational_parameter / launch_radius
    ) * (1 - energy_margin)
    if allowed_energy >= 0:
        raise ValueError("The launch speed cap reaches escape: the probes are not bounded.")
    return -gravitational_parameter / allowed_energy


def get_rnd_kaula_coeff_matrices(
    max_degree: int,
    max_order: int,
    K_rms: float,
    alpha_rms: float,
    K_zonal: float,
    alpha_zonal: float,
    *,
    std_K_rms: float = 0.0,
    std_alpha_rms: float = 0.0,
    std_K_zonal: float = 0.0,
    std_alpha_zonal: float = 0.0,
    min_degree: int = 2,
    seed: int|None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Random normalized cosine and sine coefficient matrices drawn from a Kaula power law.

    The four power-law parameters are drawn once, so the whole field follows a single rule -
    their standard deviations are the 1 sigma of the fit across the 250 perturbed Bennu shapes
    of McMahon et al. (2018), The OSIRIS-REx Radio Science Experiment at Bennu, Table 4, and so
    describe the body rather than any one degree. Left out, the parameters are used as given.
    Every coefficient is then drawn from a normal distribution centred on zero whose standard
    deviation is its degree's rule value, which makes the per-degree RMS follow the rule in
    expectation.

    Both matrices come from one call because they are two halves of the same field and have to
    share the same draw of the parameters.

    The constants belong to the reference radius the field is given at; see
    `ASGARD.estimation.estimation_input.get_kaula_rule_coefficients` for why they cannot be
    converted to another one.
    """
    rand_gen = rnd.default_rng(seed)
    K_zonal_value = rand_gen.normal(K_zonal, std_K_zonal)
    alpha_zonal_value = rand_gen.normal(alpha_zonal, std_alpha_zonal)
    K_rms_value = rand_gen.normal(K_rms, std_K_rms)
    alpha_rms_value = rand_gen.normal(alpha_rms, std_alpha_rms)

    cosine_matrix = np.zeros((max_degree + 1, max_order + 1))
    sine_matrix = np.zeros((max_degree + 1, max_order + 1))
    cosine_matrix[0, 0] = 1.0
    for n in range(min_degree, max_degree + 1):
        cosine_matrix[n, 0] = rand_gen.normal(
            0.0, K_zonal_value / (n ** alpha_zonal_value)
        )
        sigma_rms = K_rms_value / (n ** alpha_rms_value)
        for m in range(1, min(n, max_order) + 1):
            cosine_matrix[n, m] = rand_gen.normal(0.0, sigma_rms)
            sine_matrix[n, m] = rand_gen.normal(0.0, sigma_rms)
    return cosine_matrix, sine_matrix

def create_single_acceleration_propagator_settings(
        bodies: SystemOfBodies,
        central_body: str,
        multi_arc_bodies_initial_states: dict[str, np.ndarray],
        single_arc_bodies_initial_states: dict[str, np.ndarray],
        body_acceleration_settings: dict[str, AccelerationSettings],
        global_initial_time: float,
        global_final_time: float,
        initial_final_times_per_body_multi_arc: dict[str, float | tuple[float, float]],
        integrator_settings_multi_arcs: IntegratorSettings,
        integrator_settings_single_arc: IntegratorSettings,
        *,
        multi_arc_terminate_on_collision: bool = True,
        multi_arc_termination_depth: float = 0.1,
        single_arc_acceleration_settings: dict[str, list[AccelerationSettings]]|None = None,
        multi_arc_acceleration_settings: dict[str, list[AccelerationSettings]]|None = None
        ) -> PropagatorSettings:
    """Creates hybrid or multi-arc propagator settings with the same accelerations on all bodies.

    Also supports different acceleration settings for single-arc and multi-arc bodies.

    With `multi_arc_terminate_on_collision`, the multi-arc bodies are propagated until they are
    `multi_arc_termination_depth` times the central body radius below its surface. Tudat
    interpolates the propagated states with a 6-point Lagrange interpolator that switches to a
    natural cubic spline over the last two integration steps of an arc, which gives centimetre
    errors just before impact. Ending the arcs below the surface moves those steps to where no
    observation is taken.
     
    ## Attention!
    The observations themselves should stop at the surface crossing
    (SingleBodyCameraPixelsSimulator).

    Args:
        bodies: System of bodies holding the propagated bodies and the central body.
        central_body: Body the states are relative to, whose surface the multi-arc bodies hit.
        multi_arc_bodies_initial_states: Cartesian initial states of each multi-arc body, one
            6-element state per arc, concatenated.
        single_arc_bodies_initial_states: Cartesian initial state of each single-arc body at
            `global_initial_time`.
        body_acceleration_settings: Accelerations on every propagated body, keyed by the body
            exerting them.
        global_initial_time: Start of the single-arc propagation.
        global_final_time: End of the single-arc propagation, and of the multi-arc bodies given
            only a start time.
        initial_final_times_per_body_multi_arc: Per multi-arc body, either the start time of its
            only arc or a (start, end) time pair per arc.
        integrator_settings_multi_arcs: Integrator settings of every multi-arc arc.
        integrator_settings_single_arc: Integrator settings of the single arc.
        multi_arc_terminate_on_collision: End the multi-arc arcs below the central body surface.
        multi_arc_termination_depth: Depth below the surface at which a multi-arc arc ends, as a
            fraction of the central body average radius.
        single_arc_acceleration_settings: Replaces `body_acceleration_settings` for the
            single-arc bodies.
        multi_arc_acceleration_settings: Replaces `body_acceleration_settings` for the
            multi-arc bodies.

    Returns:
        Hybrid-arc propagator settings, or multi-arc settings if there are no single-arc bodies.
    """
    assert not set(multi_arc_bodies_initial_states) & set(single_arc_bodies_initial_states),(
        "Bodies cannot be in both multi-arc and single-arc lists"
    )
    assert (
    set(multi_arc_bodies_initial_states) |
    set(initial_final_times_per_body_multi_arc) == set(
        multi_arc_bodies_initial_states
    )),(
        "Initial times for multi-arc bodies must be provided for all multi-arc bodies"
    )
    if multi_arc_acceleration_settings is None:
        multi_arc_acceleration_settings = body_acceleration_settings
    if single_arc_acceleration_settings is None:
        single_arc_acceleration_settings = body_acceleration_settings

    multi_arc_bodies = list(multi_arc_bodies_initial_states.keys())
    single_arc_bodies = list(single_arc_bodies_initial_states.keys())

    multi_arc_acceleration_models = [propagation_setup.create_acceleration_models(
        bodies,
        {body: multi_arc_acceleration_settings},
        bodies_to_propagate=[body],
        central_bodies=[central_body]
    ) for body in multi_arc_bodies]
    
    multi_arc_propagator_settings_list = []
    arc_start_times = []

    for i in range(len(multi_arc_bodies)):
        arcs_per_body = multi_arc_bodies_initial_states[multi_arc_bodies[i]].size//6
        for j in range(
            arcs_per_body
        ):
            multi_arc_termination_settings = (propagation_setup.propagator.hybrid_termination([
                propagation_setup.propagator.time_termination(
                    initial_final_times_per_body_multi_arc[multi_arc_bodies[i]][j][1]
                    if isinstance(initial_final_times_per_body_multi_arc[multi_arc_bodies[i]], (tuple, list))
                    else global_final_time
                ),
                propagation_setup.propagator.dependent_variable_termination(
                    dependent_variable_settings=propagation_setup.dependent_variable.relative_distance(
                        central_body,
                        multi_arc_bodies[i],
                    ),
                    limit_value = bodies.get(central_body).shape_model.average_radius
                    * (1.0 - multi_arc_termination_depth),
                    use_as_lower_limit = True,
                )],
                fulfill_single_condition=True
                ) if multi_arc_terminate_on_collision else 
                propagation_setup.propagator.time_termination(
                    initial_final_times_per_body_multi_arc[multi_arc_bodies[i]][j][1]
                    if isinstance(initial_final_times_per_body_multi_arc[multi_arc_bodies[i]], (tuple, list))
                    else global_final_time
                ))
            multi_arc_propagator_settings_list.append(
                propagation_setup.propagator.translational(
                    central_bodies = [central_body],
                    acceleration_models = multi_arc_acceleration_models[i],
                    bodies_to_integrate = [multi_arc_bodies[i]],
                    initial_states = multi_arc_bodies_initial_states[multi_arc_bodies[i]][6*j:6*(j+1)],
                    initial_time = initial_final_times_per_body_multi_arc[multi_arc_bodies[i]][j][0]
                    if isinstance(initial_final_times_per_body_multi_arc[multi_arc_bodies[i]], (tuple, list))
                    else initial_final_times_per_body_multi_arc[multi_arc_bodies[i]],
                    integrator_settings = integrator_settings_multi_arcs,
                    termination_settings = multi_arc_termination_settings
            ))
            arc_start_times += [initial_final_times_per_body_multi_arc[multi_arc_bodies[i]][j][0]
            if isinstance(initial_final_times_per_body_multi_arc[multi_arc_bodies[i]], (tuple, list))
            else initial_final_times_per_body_multi_arc[multi_arc_bodies[i]]]
    time_setting_pairs = list(zip(arc_start_times, multi_arc_propagator_settings_list))
    time_setting_pairs.sort(key=lambda pair: pair[0])
    multi_arc_propagator_settings_list = [pair[1] for pair in time_setting_pairs]

    #for propagator_settings in multi_arc_propagator_settings_list:
        #propagator_settings.print_settings.print_initial_and_final_conditions = True

    multi_arc_propagator_settings = propagation_setup.propagator.multi_arc(
        multi_arc_propagator_settings_list
    )

    if len(single_arc_bodies) == 0:
        multi_arc_propagator_settings.processing_settings.set_integrated_result = True
        return multi_arc_propagator_settings
    
    single_arc_termination_settings = propagation_setup.propagator.time_termination(
        global_final_time
    )

    single_arc_acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        {body: single_arc_acceleration_settings for body in single_arc_bodies},
        bodies_to_propagate=single_arc_bodies,
        central_bodies=[central_body]*len(single_arc_bodies)
    )

    single_arc_propagator_settings = propagation_setup.propagator.translational(
        central_bodies=[central_body]*len(single_arc_bodies),
        acceleration_models=single_arc_acceleration_models,
        bodies_to_integrate=single_arc_bodies,
        initial_states=np.concatenate(
            [single_arc_bodies_initial_states[body] for body in single_arc_bodies]
        ),
        initial_time=global_initial_time,
        integrator_settings=integrator_settings_single_arc,
        termination_settings=single_arc_termination_settings
    )
    #single_arc_propagator_settings.print_settings.print_initial_and_final_conditions = True
    hybrid_arc_propagator_settings = propagation_setup.propagator.hybrid_arc(
        single_arc_settings=single_arc_propagator_settings,
        multi_arc_settings=multi_arc_propagator_settings,
    )

    hybrid_arc_propagator_settings.processing_settings.set_integrated_result = True
    return hybrid_arc_propagator_settings

def create_optical_arcs_propagator(
    optical_observations_manager: OpticalObservationCollectionManager,
    bodies: SystemOfBodies,
    central_body: str,
    acceleration_settings: dict[str, list[AccelerationSettings]],
    targets_initial_states: dict[str, np.ndarray],
    observers_initial_states: dict[str, np.ndarray],
    integrator_settings_multi_arcs: IntegratorSettings,
    integrator_settings_single_arc: IntegratorSettings,
    *,
    acceleration_settings_targets: dict[str, list[AccelerationSettings]]|None = None,
    acceleration_settings_observers: dict[str, list[AccelerationSettings]]|None = None,
    light_time_buffer: float = 1e-4,
    arc_end_margin: float = 400.0,
    arc_end_termination_depth: float = 0.1,
) -> PropagatorSettings:
    """Creates hybrid-arc propagator settings for the non-removed arcs of an optical manager.

    The observers share one single arc over the manager's global time span; every target arc is
    its own arc in the multi-arc part.

    Each target arc is propagated past its last observation, until `arc_end_margin` seconds after
    it or, if earlier, until the target is `arc_end_termination_depth` times the central body radius
    below the surface. Tudat interpolates the propagated states with a natural cubic spline over the
    last two integration steps of an arc, which gives larger errors there, so those steps must
    not hold observations.

    Args:
        optical_observations_manager: Manager whose arcs and observers are propagated.
        bodies: System of bodies holding the targets, observers and central body.
        central_body: Body the states are relative to, whose surface ends the target arcs.
        acceleration_settings: Accelerations on every propagated body, keyed by the body
            exerting them.
        targets_initial_states: Cartesian initial state of each arc, keyed by arc identifier.
        observers_initial_states: Cartesian initial state of each observer at the manager's
            global initial time.
        integrator_settings_multi_arcs: Integrator settings of every target arc.
        integrator_settings_single_arc: Integrator settings of the observer arc.
        acceleration_settings_targets: Replaces `acceleration_settings` for the targets.
        acceleration_settings_observers: Replaces `acceleration_settings` for the observers.
        light_time_buffer: Time each target arc starts before its first observation [s], so the
            light-time solution stays inside the propagated interval.
        arc_end_margin: Time a target arc runs past its last observation at most [s].
        arc_end_termination_depth: Depth below the surface, after the last observation, at which a
            target arc ends, as a fraction of the central body average radius.

    Returns:
        Hybrid-arc propagator settings, with the integrated result set.
    """
    if arc_end_margin < 0.0:
        raise ValueError("arc_end_margin must be non-negative")
    if arc_end_termination_depth < 0.0:
        raise ValueError("arc_end_termination_depth must be non-negative")

    if acceleration_settings_targets is None:
        acceleration_settings_targets = acceleration_settings
    if acceleration_settings_observers is None:
        acceleration_settings_observers = acceleration_settings

    multi_arc_propagator_settings_list = []
    for arc_id, arc in optical_observations_manager.arc_dict.items():
        body = arc.observed_body
        acceleration_models = propagation_setup.create_acceleration_models(
            bodies,
            {body: acceleration_settings_targets},
            bodies_to_propagate=[body],
            central_bodies=[central_body]
        )
        termination_settings = propagation_setup.propagator.hybrid_termination(
            [
                propagation_setup.propagator.time_termination(arc.arc_end_time + arc_end_margin),
                propagation_setup.propagator.hybrid_termination(
                    [
                        propagation_setup.propagator.time_termination(arc.arc_end_time),
                        propagation_setup.propagator.dependent_variable_termination(
                            dependent_variable_settings=(
                                propagation_setup.dependent_variable.relative_distance(
                                    central_body, body
                                )
                            ),
                            limit_value=bodies.get(central_body).shape_model.average_radius
                            * (1.0 - arc_end_termination_depth),
                            use_as_lower_limit=True,
                        ),
                    ],
                    fulfill_single_condition=False,
                ),
            ],
            fulfill_single_condition=True,
        ) if arc_end_margin > 0.0 else propagation_setup.propagator.time_termination(
            arc.arc_end_time
        )
        multi_arc_propagator_settings_list.append(
            propagation_setup.propagator.translational(
                central_bodies=[central_body],
                acceleration_models=acceleration_models,
                bodies_to_integrate=[body],
                initial_states=targets_initial_states[arc_id],
                initial_time=arc.arc_start_time - light_time_buffer,
                integrator_settings=integrator_settings_multi_arcs,
                termination_settings=termination_settings,
                propagator=propagation_setup.propagator.cowell,
            )
        )

    multi_arc_propagator_settings = propagation_setup.propagator.multi_arc(
        multi_arc_propagator_settings_list
    )

    # Sorted, not set order: set iteration depends on Python's per-process string hashing, which
    # would otherwise permute the observer states in the parameter vector from one run to the next.
    all_observers = sorted(optical_observations_manager.all_observers)
    single_arc_acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        {body: acceleration_settings_observers for body in all_observers},
        bodies_to_propagate=list(all_observers),
        central_bodies=[central_body]*len(all_observers)
    )

    single_arc_propagator_settings = propagation_setup.propagator.translational(
        central_bodies=[central_body]*len(all_observers),
        acceleration_models=single_arc_acceleration_models,
        bodies_to_integrate=list(all_observers),
        initial_states=np.concatenate(
            [observers_initial_states[body] for body in all_observers]
        ),
        initial_time=optical_observations_manager.global_initial_time,
        integrator_settings=integrator_settings_single_arc,
        termination_settings=propagation_setup.propagator.time_termination(
            optical_observations_manager.global_final_time
        ),
        propagator=propagation_setup.propagator.cowell,
    )

    hybrid_arc_propagator_settings = propagation_setup.propagator.hybrid_arc(
        single_arc_settings=single_arc_propagator_settings,
        multi_arc_settings=multi_arc_propagator_settings,
    )
    hybrid_arc_propagator_settings.processing_settings.set_integrated_result = True
    return hybrid_arc_propagator_settings
