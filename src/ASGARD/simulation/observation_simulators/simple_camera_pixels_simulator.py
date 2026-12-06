"""Simple Camera Pixels observations simulator

This module implements a simple camera pixels observation simulator, which can compute
pixel coordinates of targets as observed by one or more observers.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from tudatpy.dynamics.simulator import create_dynamics_simulator
from tudatpy.estimation import observable_models_setup, observations_setup

from ASGARD.data_processing.data_handling import (
    get_initial_final_epochs_per_arc,
    merge_all_arcs_state_history,
)
from ASGARD.simulation.simulation_inputs import create_single_acceleration_propagator_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tudatpy.dynamics.environment import SystemOfBodies
    from tudatpy.dynamics.propagation_setup.acceleration import AccelerationSettings
    from tudatpy.dynamics.propagation_setup.integrator import IntegratorSettings
    from tudatpy.dynamics.simulator import DynamicsSimulator
    from tudatpy.estimation.observations import ObservationCollection

class SingleBodyCameraPixelsSimulator:
    """Simple Camera Pixels Simulator

    This class implements a simple camera pixels observation simulator, which can compute
    pixel coordinates of targets as observed by one or more observers. Optionally, observers can
    also observe other observers, and their own positions can be observed directly.
    """
    __slots__ = (
        "_propagation_was_run",
        "_state_history_per_body",
        "bodies",
        "central_body_name",
        "dynamics_simulator",
        "initial_states",
        "observation_settings",
        "observer_link_definitions",
        "observer_positions_available",
        "observers",
        "optical_targets",
        "position_link_definitions",
        "propagator_settings",
        "target_link_definitions",
    )
    bodies: SystemOfBodies
    dynamics_simulator: DynamicsSimulator
    initial_states: np.ndarray
    target_link_definitions: list[observable_models_setup.links.LinkDefinition]
    observer_link_definitions: list[observable_models_setup.links.LinkDefinition]
    position_link_definitions: list[observable_models_setup.links.LinkDefinition]
    observation_settings: list
    observer_positions_available: bool
    observers: list[str]
    optical_targets: list[str]
    _propagation_was_run: bool
    _state_history_per_body: dict[str, dict[float, np.ndarray]]

    def __init__(
        self,
        bodies: SystemOfBodies,
        central_body_name: str,
        global_initial_time: float,
        global_final_time: float,
        optical_targets_initial_times: dict[str, float],
        optical_targets_initial_states: dict[str, np.ndarray],
        observers_initial_states: dict[str, np.ndarray],
        general_acceleration_settings: dict[str, list[AccelerationSettings]],
        integrator_settings_multi_arcs: IntegratorSettings,
        integrator_settings_single_arc: IntegratorSettings,
        *,
        observer_positions_available: bool = False,
        optical_target_acceleration_settings: dict[str, list[AccelerationSettings]]|None = None,
        observer_acceleration_settings: dict[str, list[AccelerationSettings]]|None = None,
        observer_observations: Sequence[tuple[str, Sequence[str]]] = (),
        target_termination_depth: float = 0.1,
    ) -> None:
        """Initializes the simple camera pixels simulator.

        Creates the simulation propagator, and all the settings necessary to simulate the
        observations.

        Targets are multi-arc and observers single-arc, as in
        `create_single_acceleration_propagator_settings`. The dynamics are only propagated on
        first use.

        Args:
            bodies: System of bodies holding the targets, the observers, each with a "Camera"
                reference point, and the central body.
            central_body_name: Body the states are relative to, whose surface ends the target arcs.
            global_initial_time: Start of the observer propagation.
            global_final_time: End of the observer propagation, and of the target arcs given only a
                start time.
            optical_targets_initial_times: Per target, either the start time of its only arc or a
                (start, end) time pair per arc.
            optical_targets_initial_states: Cartesian initial states of each target, one 6-element
                state per arc, concatenated.
            observers_initial_states: Cartesian initial state of each observer at
                `global_initial_time`.
            general_acceleration_settings: Accelerations on every propagated body, keyed by the
                body exerting them.
            integrator_settings_multi_arcs: Integrator settings of every target arc.
            integrator_settings_single_arc: Integrator settings of the observers arc.
            observer_positions_available: Also simulate Cartesian position observations of every
                observer.
            optical_target_acceleration_settings: Replaces `general_acceleration_settings` for the
                targets.
            observer_acceleration_settings: Replaces `general_acceleration_settings` for the
                observers.
            observer_observations: Observers that also observe other observers, as
                `(observing observer, [observed observers])` tuples. These pixel observations are
                simulated over the whole observer propagation, not only during the target arcs.
            target_termination_depth: Depth below the surface at which the target arcs end, as a
                fraction of the central body average radius; 0 ends them at the surface.

        Raises:
            ValueError: If the target initial times and states have different keys, a target and
                an observer share a name, or `observer_observations` names a body that is not an
                observer or an observer observing itself.
        """
        if set(optical_targets_initial_times.keys()) != set(optical_targets_initial_states.keys()):
            raise ValueError(
                "Optical targets initial times and states dictionaries must have the same keys."
            )
        if set(optical_targets_initial_times) & set(observers_initial_states):
            raise ValueError(
                "Optical targets and observers cannot have the same names."
            )

        self.bodies = bodies
        self.central_body_name = central_body_name
        self.optical_targets = list(optical_targets_initial_times.keys())
        self.observers = list(observers_initial_states.keys())

        propagator_settings = create_single_acceleration_propagator_settings(
            bodies=bodies,
            central_body=central_body_name,
            multi_arc_bodies_initial_states=optical_targets_initial_states,
            single_arc_bodies_initial_states=observers_initial_states,
            body_acceleration_settings=general_acceleration_settings,
            global_initial_time=global_initial_time,
            global_final_time=global_final_time,
            initial_final_times_per_body_multi_arc=optical_targets_initial_times,
            integrator_settings_multi_arcs=integrator_settings_multi_arcs,
            integrator_settings_single_arc=integrator_settings_single_arc,
            multi_arc_acceleration_settings=optical_target_acceleration_settings,
            single_arc_acceleration_settings=observer_acceleration_settings,
            multi_arc_termination_depth=target_termination_depth,
        )
        
        self.initial_states = propagator_settings.initial_states
        self.dynamics_simulator = create_dynamics_simulator(
            bodies,
            propagator_settings,
            simulate_dynamics_on_creation= False,
        )
        self._propagation_was_run = False
        self._state_history_per_body = None
        self.propagator_settings = propagator_settings

        for observer, observed_observers in observer_observations:
            for observed_observer in observed_observers:
                if observer not in self.observers or observed_observer not in self.observers:
                    raise ValueError(
                        f"Observer observation {observer} -> {observed_observer} uses a body "
                        "that is not an observer."
                    )
                if observed_observer == observer:
                    raise ValueError(f"{observer} cannot observe itself.")

        # Target-major order: the pixel links of target i are [i*n_observers, (i+1)*n_observers)
        self.target_link_definitions = [
            observable_models_setup.links.LinkDefinition(link_ends={
                observable_models_setup.links.LinkEndType.receiver:
                observable_models_setup.links.body_reference_point_link_end_id(
                    observer, "Camera"
                ),
                observable_models_setup.links.LinkEndType.transmitter:
                observable_models_setup.links.body_origin_link_end_id(target),
            })
            for target in self.optical_targets
            for observer in self.observers
        ]
        self.observer_link_definitions = [
            observable_models_setup.links.LinkDefinition(link_ends={
                observable_models_setup.links.LinkEndType.receiver:
                observable_models_setup.links.body_reference_point_link_end_id(
                    observer, "Camera"
                ),
                observable_models_setup.links.LinkEndType.transmitter:
                observable_models_setup.links.body_origin_link_end_id(observed_observer),
            })
            for observer, observed_observers in observer_observations
            for observed_observer in observed_observers
        ]
        self.position_link_definitions = [
            observable_models_setup.links.LinkDefinition(link_ends={
                observable_models_setup.links.LinkEndType.observed_body:
                observable_models_setup.links.body_origin_link_end_id(observer),
            })
            for observer in self.observers
        ] if observer_positions_available else []

        self.observation_settings = [
            observable_models_setup.model_settings.pixel_coordinates(link_ends=link_definition)
            for link_definition in self.target_link_definitions + self.observer_link_definitions
        ] + [
            observable_models_setup.model_settings.cartesian_position(link_ends=link_definition)
            for link_definition in self.position_link_definitions
        ]

        self.observer_positions_available = observer_positions_available

    def simulate_observations(
            self,
            noise_level: float | dict[str, float],
            time_between_observations: float,
            camera_sensor_size: tuple[int, int] | dict[str, tuple[int, int]] = (np.inf, np.inf),
            *,
            noise_level_observer_positions: float = 0.0,
            time_between_position_observations: float | None = None,
            observation_times_buffer: float = 20.0,
            stop_at_surface_crossing: bool = True,
        ) -> ObservationCollection:
        """Simulates the noisy pixel and observer-position observations of the scenario.

        The dynamics are propagated first if they have not been yet. Target pixel observations run
        from `observation_times_buffer` after each arc start to its end, the end of the observer
        propagation, or the surface crossing, whichever comes first.
         
        Epochs more than `MAXIMUM_ANGLE_FROM_BORESIGHT_DEG` from the camera boresight are dropped
        before simulation, since the pixel projection fails behind the camera; the rest must pass
        the sensor-size and central body occultation checks.

        Args:
            noise_level: Pixel noise standard deviation [px], for every observer or per observer
                name; it is set by the receiving observer's camera.
            time_between_observations: Time between pixel observations [s].
            camera_sensor_size: Sensor width and height [px], for every observer or per observer
                name; unbounded by default.
            noise_level_observer_positions: Standard deviation of the noise on the observer
                position observations [m]; 0 leaves them noiseless.
            time_between_position_observations: Time between observer position observations [s];
                `time_between_observations` if None.
            observation_times_buffer: Delay of the first pixel observation after the start of
                each arc and of the observer propagation [s].
            stop_at_surface_crossing: End the target observations where the target goes below the
                central body surface; otherwise they run until the end of the target arcs. The
                occultation check does not reject a target inside the body on the camera's side.

        Returns:
            The simulated observations, with empty observation sets removed.
        """
        if not self._propagation_was_run:
            self._run_propagation()

        buffer = observation_times_buffer #seconds
        arc_initial_final_epochs = get_initial_final_epochs_per_arc(
            self.dynamics_simulator.propagation_results
        )

        observers_initial_epoch, observers_final_epoch = arc_initial_final_epochs[0]

        central_body_radius = self.bodies.get(self.central_body_name).shape_model.average_radius
        surface_crossing_epochs = [
            get_surface_crossing_epoch(self.state_history_per_body[target], central_body_radius)
            if stop_at_surface_crossing else np.inf
            for target in self.optical_targets
        ]
        observation_times = [
            np.arange(
                max(if_times[0], observers_initial_epoch)+buffer,
                min(if_times[1], observers_final_epoch, surface_crossing_epoch),
                time_between_observations
            )
            for if_times, surface_crossing_epoch in zip(
                arc_initial_final_epochs[1:], surface_crossing_epochs
            )
            # skip single arc, which contains only observers.
        ]

        observer_observation_times = np.arange(
            observers_initial_epoch + buffer, observers_final_epoch, time_between_observations
        )

        MAXIMUM_ANGLE_FROM_BORESIGHT_DEG = 80.0
        cos_maximum_angle = np.cos(np.radians(MAXIMUM_ANGLE_FROM_BORESIGHT_DEG))
        histories = {}  # body -> (epochs, positions), sorted once
        for body in self.optical_targets + self.observers:
            history = self.state_history_per_body[body]
            epochs = sorted(history)
            try:
                histories[body] = (
                    np.asarray([float(epoch) for epoch in epochs], dtype=float),
                    np.asarray(
                        [np.asarray(history[epoch], dtype=float)[:3] for epoch in epochs],
                        dtype=float,
                    ).reshape(-1, 3),
                )
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"State history of {body} cannot be read as floats: {len(epochs)} epochs, "
                    f"epoch type {type(epochs[0]) if epochs else None}, state type "
                    f"{type(history[epochs[0]]) if epochs else None}"
                ) from error
        times_per_link = []
        for i in range(len(self.target_link_definitions)):
            target = self.optical_targets[i // len(self.observers)]
            observer = self.observers[i % len(self.observers)]
            times = np.asarray(observation_times[i // len(self.observers)], dtype=float)
            if len(times) == 0:
                times_per_link.append(times)
                continue
            positions = {
                body: np.column_stack([
                    np.interp(times, histories[body][0], histories[body][1][:, k]) for k in range(3)
                ])
                for body in (target, observer)
            }
            line_of_sight = positions[target] - positions[observer]
            boresight = -positions[observer]
            cos_angle = np.einsum("ij,ij->i", line_of_sight, boresight) / (
                np.linalg.norm(line_of_sight, axis=1) * np.linalg.norm(boresight, axis=1)
            )
            times_per_link.append(times[cos_angle > cos_maximum_angle])
        times_per_link += [observer_observation_times] * len(self.observer_link_definitions)
        pixel_link_definitions = [
            link_definition
            for link_definition, times in zip(
                self.target_link_definitions + self.observer_link_definitions, times_per_link
            )
            if len(times) > 0
        ]
        pixel_simulation_settings = [
            observations_setup.observations_simulation_settings.tabulated_simulation_settings(
                observable_models_setup.model_settings.pixel_coordinates_type,
                link_definition,
                times,
                reference_link_end_type=observable_models_setup.links.LinkEndType.receiver,
            )
            for link_definition, times in zip(
                self.target_link_definitions + self.observer_link_definitions, times_per_link
            )
            if len(times) > 0
        ]
        position_simulation_settings = [
            observations_setup.observations_simulation_settings.tabulated_simulation_settings(
                observable_models_setup.model_settings.position_observable_type,
                link_definition,
                np.arange(observers_initial_epoch, observers_final_epoch,
                    time_between_position_observations or time_between_observations),
                observable_models_setup.links.LinkEndType.observed_body
            )
            for link_definition in self.position_link_definitions
        ]

        # The pixel noise is set by the camera of the receiving observer
        if not isinstance(noise_level, dict):
            noise_level = dict.fromkeys(self.observers, noise_level)
        for observer in self.observers:
            observations_setup.random_noise.add_gaussian_noise_to_observable(
                [
                    simulation_settings
                    for simulation_settings, link_definition
                    in zip(pixel_simulation_settings, pixel_link_definitions)
                    if link_definition.link_end_id(
                        observable_models_setup.links.LinkEndType.receiver
                    ).body_name == observer
                ],
                noise_level[observer],
                observable_models_setup.model_settings.pixel_coordinates_type,
            )

        if position_simulation_settings and noise_level_observer_positions > 0.0:
            observations_setup.random_noise.add_gaussian_noise_to_observable(
                position_simulation_settings,
                noise_level_observer_positions,
                observable_models_setup.model_settings.position_observable_type,
            )
        observations_simulation_settings = pixel_simulation_settings + position_simulation_settings

        if not isinstance(camera_sensor_size, dict):
            camera_sensor_size = dict.fromkeys(self.observers, camera_sensor_size)
        sensor_size_viability_settings = [
            observations_setup.viability.observation_boundaries_viability(
            [observer, "Camera"],
            [(0, camera_sensor_size[observer][0]), (0, camera_sensor_size[observer][1])],
            )
        for observer in self.observers]
        body_occultation_viability_settings = [
            observations_setup.viability.body_occultation_viability(
            [observer, "Camera"],
            occulting_body = self.central_body_name,
            )
        for observer in self.observers]
        observations_setup.viability.add_viability_check_to_all(
            observations_simulation_settings,
            sensor_size_viability_settings + body_occultation_viability_settings,
        )

        observation_simulators = \
        observations_setup.observations_simulation_settings.create_observation_simulators(
        self.observation_settings,
        self.bodies,
        )
        simulated_observations = observations_setup.observations_wrapper.simulate_observations(
            observations_simulation_settings,
            observation_simulators,
            self.bodies)
        simulated_observations.remove_empty_observation_sets()
        
        return simulated_observations

    def _run_propagation(self) -> None:
        """Run the propagation of the equations of motion."""
        self.dynamics_simulator.integrate_equations_of_motion(self.initial_states)
        self._propagation_was_run = True
        self._state_history_per_body = merge_all_arcs_state_history(
            self.dynamics_simulator.propagation_results,
            single_arc_bodies=self.observers,
            multi_arc_bodies_per_arc=[[optical_target] for optical_target in self.optical_targets]
        )

    @property
    def state_history_per_body(self) -> dict[str, dict[str, np.ndarray]]:
        """State history of all bodies in the simulation.

        Returns:
            dict[str, dict[str, np.ndarray]]: State history of all bodies in the simulation.
        """
        if not self._propagation_was_run:
            self._run_propagation()

        return self._state_history_per_body
    
def get_surface_crossing_epoch(
        state_history: dict[float, np.ndarray], radius: float, *, iterations: int = 20
) -> float:
    """First epoch at which a propagated body goes below `radius` from the central body.

    The position between the two integration epochs around the crossing is a cubic Hermite
    polynomial of the propagated positions and velocities, and the crossing is found by bisection.
    The result is moved 1 ms earlier, so that no epoch before it is below the surface.

    Args:
        state_history: Cartesian states of the body relative to the central body, keyed by epoch.
        radius: Distance from the central body centre that counts as the surface [m].
        iterations: Bisection iterations on the interval between the two bracketing epochs.

    Returns:
        The crossing epoch, the first epoch if the body starts below `radius`, or np.inf if it
        never goes below.
    """
    epochs = list(state_history)
    states = np.array(list(state_history.values()))

    below = np.flatnonzero(np.linalg.norm(states[:, :3], axis=1) < radius)
    if below.size == 0:
        warnings.warn(
            "The body never goes below the surface, so the arc is not terminated by it. "
            "This may be a poor estimate of the initial state or a too small termination depth."
        )
        return np.inf
    i = int(below[0])
    if i == 0:
        warnings.warn(
            "The body starts below the surface, so the arc is not terminated by it. "
            "This may be a poor estimate of the initial state or a too small termination depth."
        )
        return float(epochs[0])

    t0, t1 = float(epochs[i - 1]), float(epochs[i])
    h = t1 - t0
    p0, v0, p1, v1 = states[i - 1, :3], states[i - 1, 3:], states[i, :3], states[i, 3:]

    lower, upper = 0.0, 1.0
    for _ in range(iterations):
        middle = 0.5 * (lower + upper)
        m2, m3 = middle**2, middle**3
        position = (
            (2 * m3 - 3 * m2 + 1) * p0 + (m3 - 2 * m2 + middle) * h * v0
            + (-2 * m3 + 3 * m2) * p1 + (m3 - m2) * h * v1
        )
        if np.linalg.norm(position) < radius:
            upper = middle
        else:
            lower = middle
    return t0 + lower * h - 1e-3
