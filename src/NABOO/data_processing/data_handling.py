""" Data handling tools for NABOO

This module contains tools for creation or handling data involved in the NABOO tool.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from tudatpy.astro.time_representation import Time
from tudatpy.dynamics import environment, parameters_setup
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics.propagation import HybridArcSimulationResults, MultiArcSimulationResults
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observable_models.observables_simulation import ObservationSimulator
from tudatpy.estimation.observations import ObservationCollection, observations_processing
from tudatpy.interface import spice

from NABOO import DATA_DIR


def load_all_spice_kernels() -> None:
    """ Load standard tudat spice kernels plus data folder spice kernels
    
    This function will load all the standard tudat spice kernels (see
    https://py.api.tudat.space/en/latest/interface/spice.html#tudatpy.interface.spice.load_standard_kernels),
    plus the spice kernels located in the data folder of the NABOO tool.
    """
    spice.load_standard_kernels()
    for kernel in DATA_DIR.glob("spice_kernels/*"):
        spice.load_kernel(str(kernel))

def merge_all_arcs_state_history(
    simulation_results: MultiArcSimulationResults | HybridArcSimulationResults,
    single_arc_bodies: list[str] = [],
    multi_arc_bodies_per_arc: list[list[str]] = [],
) -> dict[str, dict[str, np.ndarray]]:
    """ Merge the state history of all arcs in a single dictionary
    
    This function will merge the state history of all arcs in a single dictionary,
    where the keys are the body names and the values are dictionaries containing the state history
    for each arc. The states are ordered by time, so that the first state in each dictionary
    corresponds to the initial state of the first arc, and the last state corresponds
    to the final state of the last arc.
    
    Parameters
    ----------
    simulation_results : MultiArcSimulationResults | HybridArcSimulationResults
        The results of a multi-arc or hybrid-arc simulation.
    
    Returns
    -------
    dict[str, dict[str, np.ndarray]]
        A dictionary containing the merged state history of all arcs.
    """
    multiple_state_histories = []
    state_histories = {}

    if isinstance(simulation_results, HybridArcSimulationResults):
        state_histories.update(get_state_history_per_body(simulation_results.single_arc_results.state_history, single_arc_bodies))
        for arc_results in simulation_results.multi_arc_results.single_arc_results:
            multiple_state_histories.append(arc_results.state_history)
    else:
        for arc_results in simulation_results.single_arc_results:
            multiple_state_histories.append(arc_results.state_history)

    for i, state_history in enumerate(multiple_state_histories):
        state_histories.update(get_state_history_per_body(state_history, multi_arc_bodies_per_arc[i]))
    
    
    return state_histories

def get_state_history_per_body(
    state_history: dict[str, np.ndarray],
    body_names: list[str]
)-> dict[str, dict[str, np.ndarray]]:
    """ Get the state history of each body in a multi-arc or hybrid-arc simulation

    This function will return a dictionary containing the state history of each body in a multi-arc
    or hybrid-arc simulation. The keys of the dictionary are the body names, and the values are
    dictionaries containing the state history of each body for each arc.
    """
    state_history_per_body = {}
    for i, body_name in enumerate(body_names):
        body_state_history = {}
        for time, state_vector in state_history.items():
            body_state_history[time] = state_vector[i*6:(i+1)*6]
        state_history_per_body[body_name] = body_state_history
    return state_history_per_body

def get_initial_final_epochs_per_arc(
        simulation_results: MultiArcSimulationResults | HybridArcSimulationResults
        ) -> list[tuple[Time, Time]]:
    """Get the initial and final epochs of each arc in a multi-arc or hybrid-arc simulation
    
    This function will return a list of tuples, where each tuple contains the initial
    and final epoch of an arc in a multi-arc or hybrid-arc simulation. The epochs are
    ordered by the same order as the arcs (when using hybrid arcs, the first arc is the single-arc),
    so that the first tuple corresponds to the first arc, and the last tuple corresponds to the
    last arc.

    ATTENTION
    ----------
    The output epochs are tudat Time objects, not float.

    Args:
        simulation_results: The results of a multi-arc or hybrid-arc simulation.

    Returns:
        A list of tuples containing the initial and final epochs of each arc.
    """
    epochs_per_arc = []
    
    if isinstance(simulation_results, HybridArcSimulationResults):
        epochs_per_arc.append(simulation_results.single_arc_results.initial_and_final_times)
        for arc_results in simulation_results.multi_arc_results.single_arc_results:
            epochs_per_arc.append(
                (
                    list(arc_results.state_history.keys())[0],
                    list(arc_results.state_history.keys())[-1]
                )
            )
    else:
        for arc_results in simulation_results.single_arc_results:
            epochs_per_arc.append(
                (
                    list(arc_results.state_history.keys())[0],
                    list(arc_results.state_history.keys())[-1]
                )
            )

    return epochs_per_arc

def get_data_per_harmonic_parameter(
    estimated_parameters: EstimatableParameterSet,
    parameter_data: np.ndarray,
    body_name: str,
    maximum_degree: int,
    maximum_order: int
)-> dict[tuple, list]:
    data_per_harmonic_parameter = {}
    if maximum_degree >= 2:
        cosine_indices =estimated_parameters.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type
            , (body_name, "")))[0]
        for degree in range(2,maximum_degree + 1):
            offset_cosine = sum(min(k, maximum_order) + 1 for k in range(2, degree))
            for order in range(0, min(degree, maximum_order) + 1):
                cosine_index = cosine_indices[0] + offset_cosine + order
                data_per_harmonic_parameter[("cosine",degree, order)] = parameter_data[cosine_index]

    if maximum_order >= 1 and maximum_degree >= 2:
        sine_indices = estimated_parameters.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type
            , (body_name, "")))[0]
        for degree in range(2, maximum_degree + 1):
            offset_sine = sum(min(k, maximum_order) for k in range(2, degree))
            for order in range(1, min(degree, maximum_order) + 1):
                sine_index = sine_indices[0] + offset_sine + (order - 1)
                data_per_harmonic_parameter[("sine", degree, order)] = parameter_data[sine_index]
    return data_per_harmonic_parameter

def get_pixel_residual_components_per_probe(
        estimation_output: estimation_analysis.EstimationOutput,
        simulated_observations: ObservationCollection
        ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the signed pixel residuals per observed body, per estimation iteration.

    The signed components are what carry the information the magnitude destroys: a non-zero
    mean (systematic offset), skewness, and sign structure in time. Keeping the observation
    times alongside them allows a residual block to be matched back to an observation arc.

    The offset of the pixel block inside the concatenated residual vector is taken from the
    collection itself rather than assumed, so a different mix of observable types cannot
    silently misalign the slices.

    Args:
        estimation_output: Output of the estimation; its `residual_history` is shaped
            (number of residuals, number of iterations).
        simulated_observations: The collection the estimation was run on.

    Returns:
        Per label ("<observer> -> <observed body>", suffixed for repeat visits), a tuple of
        the horizontal residuals, the vertical residuals - both shaped (number of
        observations, number of iterations) - and the observation times.
    """
    residuals_history = np.asarray(estimation_output.residual_history)
    pixel_coordinates_type = observable_models_setup.model_settings.pixel_coordinates_type
    pixel_coordinates_parser = observations_processing.observation_parser(
        pixel_coordinates_type
    )
    start_index_and_size_per_observable_type = (
        simulated_observations.observable_type_start_index_and_size
    )
    if pixel_coordinates_type not in start_index_and_size_per_observable_type:
        return {}
    residual_index = start_index_and_size_per_observable_type[pixel_coordinates_type][0]

    components_per_probe = {}
    for observation_set in simulated_observations.get_single_observation_sets(
        pixel_coordinates_parser
    ):
        number_of_observations = len(observation_set.computed_observations)
        if number_of_observations == 0:
            continue
        observed_body = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        observer = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).body_name
        label = f"{observer} -> {observed_body}"
        number_of_earlier_visits = 0
        while label in components_per_probe:
            number_of_earlier_visits += 1
            label = f"{observer} -> {observed_body} ({number_of_earlier_visits})"

        last_residual_index = residual_index + 2 * number_of_observations
        components_per_probe[label] = (
            residuals_history[residual_index:last_residual_index:2, :],
            residuals_history[residual_index + 1:last_residual_index:2, :],
            np.array([time.to_float() for time in observation_set.observation_times]),
        )
        residual_index = last_residual_index
    return components_per_probe

def get_pixel_residuals_per_probe(
        estimation_output: estimation_analysis.EstimationOutput,
        simulated_observations: ObservationCollection
        ) -> dict[str, np.ndarray]:
    """Return the pixel residual magnitudes per observed body, per estimation iteration."""
    return {
        label: np.hypot(horizontal_residuals, vertical_residuals)
        for label, (horizontal_residuals, vertical_residuals, observation_times) in
        get_pixel_residual_components_per_probe(
            estimation_output, simulated_observations
        ).items()
    }

@dataclass(slots=True)
class OpticalObservationArcInfo:
    """Class to store information about an optical observation arc.
    
    Not to be confused with an optical observation set, which is a single set of observations.
    An arc can contain multiple observation sets corresponding to multiple observers.
    """
    arc_start_time: float | int
    arc_end_time: float | int
    observer_list: list[tuple[str, str]]
    observed_body: str
    observation_sets: list[observations.SingleObservationSet] | None = field(
        default=None,
        repr=False
    )
    to_remove: bool = field(
        default=False,
        repr=False
    )

    @property
    def link_ends_list(self) -> list[dict[
        observable_models_setup.links.LinkEndType,
        observable_models_setup.links.LinkEndId
    ]]:
        """Return the link ends of the observation arc."""
        if self.observation_sets is not None:
            return [
                observation_set.link_definition.link_ends
                for observation_set in self.observation_sets
            ]
        return [{
            observable_models_setup.links.LinkEndType.transmitter: 
                observable_models_setup.links.body_origin_link_end_id(self.observed_body),
            observable_models_setup.links.LinkEndType.receiver:
                observable_models_setup.links.body_reference_point_link_end_id(
                    observer[0], observer[1]
                ),
        } for observer in self.observer_list]
    
    @property
    def number_of_observations(self) -> int | None:
        """Return the total number of observations in the arc."""
        if self.observation_sets is not None:
            return sum(
                observation_set.number_of_observables
                for observation_set in self.observation_sets
            )
        return None

    @property
    def length(self) -> float:
        """Return the length of the arc in seconds."""
        return self.arc_end_time - self.arc_start_time

@dataclass(slots=True)
class OpticalObservationCollectionManager:
    """Class to manage a collection of optical observation arcs."""
    observation_collection: ObservationCollection = field(
        init=True,
        repr=False
    )
    arcs_info: list[OpticalObservationArcInfo] = field(
        init=False,
    )
    original_observation_collection: ObservationCollection = field(
        init=False,
        default=None,
        repr=False
    )
    removed_arcs_info: list[OpticalObservationArcInfo] = field(
        init=False,
        default_factory=list,
        repr=False
    )

    def __post_init__(self):
        self.original_observation_collection = observations.create_new_observation_collection(
            self.observation_collection
        )
        self._initialize_arcs_info()

    def _initialize_arcs_info(self):
        """Initialize the arcs_info attribute after the object is created."""
        self.arcs_info = []
        pixels_parser = observations_processing.observation_parser(
            observable_models_setup.model_settings.pixel_coordinates_type
        )
        arcs_per_observed_body = {}
        for observation_set in self.observation_collection.get_single_observation_sets(
            pixels_parser
        ):
            if len(observation_set.computed_observations) != 0:
                arc_start_time = observation_set.observation_times[0].to_float()
                arc_end_time = observation_set.observation_times[-1].to_float()
                observer = (
                    observation_set.link_definition.link_end_id(
                        observable_models_setup.links.LinkEndType.receiver
                    ).body_name,
                    observation_set.link_definition.link_end_id(
                        observable_models_setup.links.LinkEndType.receiver
                    ).station_name,
                )
                observed_body = observation_set.link_definition.link_end_id(
                    observable_models_setup.links.LinkEndType.transmitter
                ).body_name
                arc_info = OpticalObservationArcInfo(
                    arc_start_time=arc_start_time,
                    arc_end_time=arc_end_time,
                    observer_list=[observer],
                    observed_body=observed_body,
                    observation_sets=[observation_set],
                )
                if observed_body not in arcs_per_observed_body:
                    arcs_per_observed_body[observed_body] = []
                arcs_per_observed_body[observed_body].append(arc_info)

        for arcs in arcs_per_observed_body.values():
            arcs.sort(key=lambda arc: arc.arc_start_time)  # Sort arcs by start time per observed body
            new_arcs = []
            for i in range(len(arcs)):
                if i == 0:
                    new_arcs.append(arcs[i])
                elif arcs[i].arc_start_time <= new_arcs[-1].arc_end_time:
                    new_arcs[-1].arc_end_time = max(new_arcs[-1].arc_end_time, arcs[i].arc_end_time)
                    new_arcs[-1].observer_list.extend(arcs[i].observer_list)
                    new_arcs[-1].observation_sets.extend(arcs[i].observation_sets)
                else:
                    new_arcs.append(arcs[i])
            arcs[:] = new_arcs

        for arcs in arcs_per_observed_body.values():
            self.arcs_info.extend(arcs)
        self.arcs_info.sort(key=lambda arc: arc.arc_start_time)  # Sort arcs by start time

    def split_arcs(
            self,
            time_threshold: float,
            minimum_number_of_observations: int,
            split_original: bool = False
        ):
        """Split the arcs into groups based on a time threshold.

        This method splits the arcs into groups where the time difference between
        consecutive arcs is less than or equal to the specified time threshold.

        Args:
            time_threshold (float): The maximum allowed time difference between consecutive arcs in the same group.
            minimum_number_of_observations (int): The minimum number of observations required in each group.
        """
        time_threshold = float(time_threshold)
        observation_splitter = observations_processing.observation_set_splitter(
            splitter_type = observations_processing.ObservationSetSplitterType.time_interval_splitter,
            splitter_value = time_threshold,
            min_number_observations=minimum_number_of_observations
        )
        pixels_parser = observations_processing.observation_parser(
            observable_models_setup.model_settings.pixel_coordinates_type
        )

        self.observation_collection.split_observation_sets(
            observation_splitter,
            observation_parser = pixels_parser
        )

        self.observation_collection.remove_empty_observation_sets()
        
        if split_original:
            self.original_observation_collection.split_observation_sets(
                observation_splitter,
                observation_parser = pixels_parser
            )
            self.original_observation_collection.remove_empty_observation_sets()

        self._initialize_arcs_info() # Reinitialize arcs_info after splitting the observation sets

    def remove_tagged_arcs(self):
        """Remove arcs that are tagged for removal."""
        removed_arcs_parsers = []
        for arc_info in self.arcs_info:
            if arc_info.to_remove:
                self.removed_arcs_info.append(arc_info)
                removed_arcs_parsers.append(get_arc_parser(arc_info))
        combined_parser = observations_processing.observation_parser(
            observation_parsers = removed_arcs_parsers,
            combine_conditions = False # Use logical OR
        )
        self.observation_collection.remove_single_observation_sets(
            observation_parser = combined_parser
        )
        self._initialize_arcs_info() # Reinitialize arcs_info after removing the observation sets

    def get_single_arc_observation_collection(
        self, arc_info: OpticalObservationArcInfo
    ) -> ObservationCollection:
        """Return a new ObservationCollection with only the observations from the specified arc."""
        return observations.create_new_observation_collection(
            self.observation_collection,
            get_arc_parser(arc_info),
        )

    def copy(self) -> "OpticalObservationCollectionManager":
        """Create a copy of the OpticalObservationCollectionManager instance."""
        new_manager = OpticalObservationCollectionManager(
            observation_collection=observations.create_new_observation_collection(self.observation_collection)
        )
        new_manager.original_observation_collection = observations.create_new_observation_collection(
            self.original_observation_collection
        )
        return new_manager
    
    def __iter__(self):
        """Iterate over the arcs_info list."""
        return iter(self.arcs_info)

    @property
    def number_of_arcs(self) -> int:
        """Return the number of arcs in the collection."""
        return len(self.arcs_info)
    
    @property
    def non_optical_collection(self) -> ObservationCollection:
        """Return a new ObservationCollection containing only non-optical observations."""
        anti_pixels_parser = observations_processing.observation_parser(
            observable_models_setup.model_settings.pixel_coordinates_type,
            use_opposite_condition=True,
        )
        new_collection = observations.create_new_observation_collection(
            self.observation_collection,
            anti_pixels_parser,
        )
        return new_collection
    
    @property
    def optical_collection(self) -> ObservationCollection:
        """Return a new ObservationCollection containing only optical observations."""
        pixels_parser = observations_processing.observation_parser(
            observable_models_setup.model_settings.pixel_coordinates_type
        )
        new_collection = observations.create_new_observation_collection(
            self.observation_collection,
            pixels_parser,
        )
        return new_collection
    
    @property
    def collection_copy(self) -> ObservationCollection:
        """Return a new ObservationCollection that is a copy of the current collection."""
        new_collection = observations.create_new_observation_collection(
            self.observation_collection
        )
        return new_collection
    
    @property
    def original_manager(self) -> "OpticalObservationCollectionManager":
        """Return a new OpticalObservationCollectionManager instance containing the original observation collection."""
        new_manager = OpticalObservationCollectionManager(
            observation_collection=observations.create_new_observation_collection(self.original_observation_collection)
        )
        return new_manager
    
    @property
    def arc_dict(self) -> dict[str, OpticalObservationArcInfo]:
        """Return a dictionary mapping arc identifiers to their corresponding OpticalObservationArcInfo."""
        return {
            get_arc_short_string(arc_info, i + 1): arc_info for i, arc_info in 
            enumerate(self.arcs_info)
        }
    
    @property
    def removed_arc_dict(self) -> dict[str, OpticalObservationArcInfo]:
        """Return a dictionary mapping removed arc identifiers to their corresponding OpticalObservationArcInfo."""
        return {
            get_arc_short_string(arc_info, i + 1): arc_info for i, arc_info in 
            enumerate(self.removed_arcs_info)
        }
    
    @property
    def all_arc_info(self) -> list[str]:
        """Return all arcs (including removed arcs) in a list of arc information"""
        return self.arcs_info + self.removed_arcs_info
    
    @property
    def probe_arcs_dict(self) -> dict[str, list[OpticalObservationArcInfo]]:
        """Return a dictionary mapping probes to their corresponding arcs."""
        probe_arcs = {}
        for arc_info in self.arcs_info:
            probe_name = arc_info.observed_body
            if probe_name not in probe_arcs:
                probe_arcs[probe_name] = []
            probe_arcs[probe_name].append(arc_info)
        return probe_arcs
    
def get_arc_parser(
    arc_info: OpticalObservationArcInfo
) -> observations_processing.ObservationCollectionParser:
    """Return a parser matching the observation sets belonging to the given arc."""
    link_ends_parser = observations_processing.observation_parser(
        link_ends_vector = arc_info.link_ends_list,
    )
    time_bounds_parser = observations_processing.observation_parser(
        time_bounds = (arc_info.arc_start_time, arc_info.arc_end_time),
    )
    return observations_processing.observation_parser(
        observation_parsers = [link_ends_parser, time_bounds_parser],
        combine_conditions = True # Use logical AND
    )

def get_arc_full_string(arc_info: OpticalObservationArcInfo) -> str:
    """Return a string representation of the arc information."""
    return (
        f"Arc from {arc_info.arc_start_time} to {arc_info.arc_end_time} "
        f"({arc_info.number_of_observations} observations) "
        f"{', '.join([f'{observer[0]} ({observer[1]})' for observer in arc_info.observer_list])}"
        f"to {arc_info.observed_body}"
    )

def get_arc_short_string(arc_info: OpticalObservationArcInfo, arc_number: int | None = None) -> str:
    """Return a short string representation of the arc information."""
    if arc_number is not None:
        return (
            f"Arc {arc_number}: "
            f"({arc_info.observed_body} -> "
            f"{', '.join([f'{observer[0]} ({observer[1]})' for observer in arc_info.observer_list])})"  # noqa: E501
        )
    return (
        f"{arc_info.observed_body} -> "
        f"{', '.join([f'{observer[0]} ({observer[1]})'for observer in arc_info.observer_list])}"
    )