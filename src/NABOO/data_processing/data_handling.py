""" Data handling tools for NABOO

This module contains tools for creation or handling data involved in the NABOO tool.
"""
import numpy as np
from dataclasses import dataclass, field

from tudatpy.interface import spice
from tudatpy.dynamics.propagation import MultiArcSimulationResults, HybridArcSimulationResults
from tudatpy.astro.time_representation import Time
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics import parameters_setup
from tudatpy.estimation import estimation_analysis
from tudatpy.estimation.observations import observations_processing, ObservationCollection
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation import observations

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
            epochs_per_arc.append(arc_results.initial_and_final_times)
    else:
        for arc_results in simulation_results.single_arc_results:
            epochs_per_arc.append(arc_results.initial_and_final_times)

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

def get_pixel_residuals_per_probe(
        estimation_output: estimation_analysis.EstimationOutput,
        simulated_observations: ObservationCollection
        ) -> dict[str, np.ndarray]:
    residuals_history = estimation_output.residual_history

    pixels_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
    )
    residuals_per_probe = {}
    first_observation_time = np.inf
    first_index = 0
    for observation_set in simulated_observations.get_single_observation_sets():
        if observation_set not in simulated_observations.get_single_observation_sets(pixels_parser):
            first_index += observation_set.computed_observations[0].size * len(
                observation_set.computed_observations
            )

    for observation_set in simulated_observations.get_single_observation_sets(pixels_parser):
        if len(observation_set.computed_observations) != 0:
            observed_body = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.transmitter
            ).body_name
            observer = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            label = f"{observer} -> {observed_body}"
            i = 0
            while label in residuals_per_probe:
                i += 1
                label = f"{observer} -> {observed_body} ({i})"
            
            if observation_set.observation_times[0].to_float() < first_observation_time:
                first_observation_time = observation_set.observation_times[0].to_float()
            
            residuals_u = residuals_history[first_index:first_index+2*len(observation_set.computed_observations):2, :]
            residuals_v = residuals_history[first_index+1:first_index+2*len(observation_set.computed_observations):2, :]
            residuals = np.sqrt(residuals_u**2 + residuals_v**2)
            residuals_per_probe[label] = residuals
            first_index += 2*len(observation_set.computed_observations)
    return residuals_per_probe

@dataclass(slots=True)
class OpticalObservationArcInfo:
    """Class to store information about an optical observation arc."""
    arc_start_time: float | int
    arc_end_time: float | int
    observer: tuple[str, str]
    observed_body: str
    number_of_observations: int | None = field(
        default=None,
    )
    observation_set: observations.SingleObservationSet | None = field(
        default=None,
        repr=False
    )
    to_remove: bool = field(
        default=False,
        repr=False
    )

    @property
    def link_ends(self) -> tuple[tuple[str, str], tuple[str, str]]:
        """Return the link ends of the observation arc."""
        if self.observation_set is not None:
            return self.observation_set.link_definition.link_ends
        return {
            observable_models_setup.links.LinkEndType.transmitter: 
                observable_models_setup.links.body_origin_link_end_id(self.observed_body),
            observable_models_setup.links.LinkEndType.receiver:
                observable_models_setup.links.body_reference_point_link_end_id(
                    self.observer[0], self.observer[1]
                ),
        }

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
    arcs_dict: dict[str, OpticalObservationArcInfo] = field(
        init=False,
        default_factory=dict,
        repr=False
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
                    observer=observer,
                    observed_body=observed_body,
                    observation_set=observation_set,
                    number_of_observations=observation_set.number_of_observables
                )
                self.arcs_info.append(arc_info)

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
        
        if split_original:
            self.original_observation_collection.split_observation_sets(
                observation_splitter,
                observation_parser = pixels_parser
            )

        self._initialize_arcs_info() # Reinitialize arcs_info after splitting the observation sets

    def remove_tagged_arcs(self):
        """Remove arcs that are tagged for removal."""
        removed_arcs_parsers = []
        for arc_info in self.arcs_info:
            if arc_info.to_remove and arc_info.observation_set is not None:
                self.removed_arcs_info.append(arc_info)
                link_ends_to_remove = arc_info.link_ends
                link_ends_parser = observations_processing.observation_parser(
                    link_ends = link_ends_to_remove,
                )
                time_bounds_parser = observations_processing.observation_parser(
                    time_bounds = (arc_info.arc_start_time, arc_info.arc_end_time),
                )
                removed_arcs_parsers.append(observations_processing.observation_parser(
                    observation_parsers = [link_ends_parser, time_bounds_parser],
                    combine_conditions = True # Use logical AND
                ))
        combined_parser = observations_processing.observation_parser(
            observation_parsers = removed_arcs_parsers,
            combine_conditions = False # Use logical OR
        )
        self.observation_collection.remove_single_observation_sets(
            observation_parser = combined_parser
        )
        self._initialize_arcs_info() # Reinitialize arcs_info after removing the observation sets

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
    
def get_arc_full_string(arc_info: OpticalObservationArcInfo) -> str:
    """Return a string representation of the arc information."""
    return (
        f"Arc from {arc_info.arc_start_time} to {arc_info.arc_end_time} "
        f"({arc_info.number_of_observations} observations) "
        f"from {arc_info.observer[0]} ({arc_info.observer[1]}) "
        f"to {arc_info.observed_body}"
    )

def get_arc_short_string(arc_info: OpticalObservationArcInfo, arc_number: int | None = None) -> str:
    """Return a short string representation of the arc information."""
    if arc_number is not None:
        return (
            f"Arc {arc_number}: "
            f"({arc_info.observed_body} -> {arc_info.observer[0]})"
        )
    return (
        f"{arc_info.observed_body} -> {arc_info.observer[0]}"
    )