"""Simple Camera Pixels observations simulator

This module implements a simple camera pixels observation simulator, which can compute
pixel coordinates of targets as observed by one or more observers.
"""
from __future__ import annotations

import numpy as np
from tudatpy.dynamics.simulator import create_dynamics_simulator
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation import observations_setup

from NABOO.data_processing.data_handling import (
    merge_all_arcs_state_history,
    get_initial_final_epochs_per_arc,
)
from NABOO.simulation.simulation_inputs import create_single_acceleration_propagator_settings

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tudatpy.dynamics.environment import SystemOfBodies
    from tudatpy.dynamics.simulator import DynamicsSimulator
    from tudatpy.dynamics.propagation_setup.acceleration import AccelerationSettings
    from tudatpy.dynamics.propagation_setup.integrator import IntegratorSettings
    from tudatpy.estimation.observations import ObservationCollection

class SimpleCameraPixelsSimulator:
    """Simple Camera Pixels Simulator

    This class implements a simple camera pixels observation simulator, which can compute
    pixel coordinates of targets as observed by one or more observers.
    """
    __slots__ = (
        "bodies",
        "dynamics_simulator",
        "initial_states",
        "link_defenitions",
        "observation_settings",
        "observer_positions_available",
        "observers",
        "optical_targets",
        "propagator_settings",
        "_propagation_was_run",
        "_state_history_per_body",
    )
    bodies: SystemOfBodies
    dynamics_simulator: DynamicsSimulator
    initial_states: np.ndarray
    link_defenitions: list[observable_models_setup.links.LinkDefinition]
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
    ) -> None:
        if set(optical_targets_initial_times.keys()) != set(optical_targets_initial_states.keys()):
            raise ValueError(
                "Optical targets initial times and states dictionaries must have the same keys."
            )
        if set(optical_targets_initial_times) & set(observers_initial_states):
            raise ValueError(
                "Optical targets and observers cannot have the same names."
            )

        self.bodies = bodies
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

        link_ends = []
        for target in self.optical_targets:
            for observer in self.observers:
                link_ends += [{
                    observable_models_setup.links.LinkEndType.receiver:
                    observable_models_setup.links.body_reference_point_link_end_id(
                        observer, "Camera"
                    ),
                    observable_models_setup.links.LinkEndType.transmitter:
                    observable_models_setup.links.body_origin_link_end_id(target),
                }]
        
        if observer_positions_available:
           link_ends += [
                {
                    observable_models_setup.links.LinkEndType.observed_body:
                    observable_models_setup.links.body_origin_link_end_id(observer),
                } for observer in self.observers
            ]
        self.link_defenitions = [
            observable_models_setup.links.LinkDefinition(link_ends=link_end)
            for link_end in link_ends
        ]

        self.observation_settings = [
            observable_models_setup.model_settings.pixel_coordinates(
                link_ends=link_defenition,
            ) for link_defenition in self.link_defenitions[
                :len(self.optical_targets)*len(self.observers)
            ]
        ] + ([
            observable_models_setup.model_settings.cartesian_position(
                link_ends=link_defenition,
            ) for link_defenition in self.link_defenitions[
                len(self.optical_targets)*len(self.observers):
            ]
        ] if observer_positions_available else [])

        self.observer_positions_available = observer_positions_available

    def simulate_observations(
            self,
            noise_level: float,
            time_between_observations: float,
            camera_sensor_size: tuple[int, int] = (np.inf, np.inf),
            *,
            noise_level_observer_positions: float = 0.0,
            time_between_position_observations: float | None = None,
            observation_times_buffer: float = 20.0,
        ) -> ObservationCollection:
        """Simulate observations by integrating the equations of motion."""
        if not self._propagation_was_run:
            self._run_propagation()

        buffer = observation_times_buffer #seconds
        arc_initial_final_epochs = get_initial_final_epochs_per_arc(
            self.dynamics_simulator.propagation_results
        )

        observers_initial_epoch, observers_final_epoch = arc_initial_final_epochs[0]
        observation_times = [
            np.arange(
                max(if_times[0], observers_initial_epoch)+buffer,
                min(if_times[1], observers_final_epoch),
                time_between_observations
            )
            for if_times in arc_initial_final_epochs[1:]
            # skip single arc, which contains only observers.
        ]

        observations_simulation_settings = [
            observations_setup.observations_simulation_settings.tabulated_simulation_settings(
                observable_models_setup.model_settings.pixel_coordinates_type,
                self.link_defenitions[i],
                observation_times[i//len(self.observers)],
                reference_link_end_type=observable_models_setup.links.LinkEndType.receiver,
            ) for i in range(len(self.optical_targets)*len(self.observers))
        ]

        if self.observer_positions_available:
            observations_simulation_settings += [
                observations_setup.observations_simulation_settings.tabulated_simulation_settings(
                    observable_models_setup.model_settings.position_observable_type,
                    self.link_defenitions[len(self.optical_targets)*len(self.observers) + i],
                    np.arange(observers_initial_epoch, observers_final_epoch,
                        time_between_position_observations or time_between_observations),
                    observable_models_setup.links.LinkEndType.observed_body
                )
                for i in range(len(self.observers))
            ]
        
        observations_setup.random_noise.add_gaussian_noise_to_observable(
            observations_simulation_settings,
            noise_level,
            observable_models_setup.model_settings.pixel_coordinates_type,
        )

        if self.observer_positions_available and noise_level_observer_positions > 0.0:
            observations_setup.random_noise.add_gaussian_noise_to_observable(
                observations_simulation_settings[len(self.optical_targets)*len(self.observers):],
                noise_level_observer_positions,
                observable_models_setup.model_settings.position_observable_type,
            )

        sensor_size_viability_settings = [
            observations_setup.viability.observation_boundaries_viability(
            [observer, "Camera"],
            [(0, camera_sensor_size[0]), (0, camera_sensor_size[1])],
            )
        for observer in self.observers]
        body_occultation_viability_settings = [
            observations_setup.viability.body_occultation_viability(
            [observer, "Camera"],
            occulting_body = "Bennu",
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
    


    