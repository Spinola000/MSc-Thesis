""" Data handling tools for ASGARD

This module contains tools for creation or handling data involved in the ASGARD tool.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tudatpy.astro.time_representation import Time
from tudatpy.dynamics import environment, parameters_setup
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics.propagation import HybridArcSimulationResults, MultiArcSimulationResults
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observable_models.observables_simulation import ObservationSimulator
from tudatpy.estimation.observations import ObservationCollection, observations_processing
from tudatpy.interface import spice

from ASGARD import DATA_DIR


def load_all_spice_kernels() -> None:
    """ Load standard tudat spice kernels plus data folder spice kernels
    
    This function will load all the standard tudat spice kernels (see
    https://py.api.tudat.space/en/latest/interface/spice.html#tudatpy.interface.spice.load_standard_kernels),
    plus the spice kernels located in the data folder of the ASGARD tool.

    Body name mappings (`*_names.tf`) are loaded last: the last assignment of a name wins, and
    other kernels (e.g. orx_v15.tf) map APOPHIS to the old small-body ID, not to the one of the
    Horizons SPK in the data folder.
    """
    spice.load_standard_kernels()
    for kernel in sorted(
        DATA_DIR.glob("spice_kernels/*"), key=lambda kernel: kernel.name.endswith("_names.tf")
    ):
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

@dataclass(frozen=True, slots=True)
class HarmonicBlockIndices:
    """Where a body's spherical-harmonic coefficients sit in a parameter vector.

    Carries the degree/order range the block was built with, so the coefficient-to-index
    arithmetic lives here alone instead of being repeated by every consumer. Follows the
    convention used throughout this codebase: cosine coefficients start at order 0 and sine
    coefficients at order 1.
    """
    cosine_start: int
    sine_start: int | None
    maximum_degree: int
    maximum_order: int
    minimum_degree: int = 2
    reference_radius: float | None = None

    @property
    def cosine_size(self) -> int:
        return sum(
            min(degree, self.maximum_order) + 1
            for degree in range(self.minimum_degree, self.maximum_degree + 1)
        )

    @property
    def sine_size(self) -> int:
        return sum(
            min(degree, self.maximum_order)
            for degree in range(self.minimum_degree, self.maximum_degree + 1)
        )

    @property
    def index_per_coefficient(self) -> dict[tuple[str, int, int], int]:
        """Index in the parameter vector of every ("cosine"/"sine", degree, order) coefficient."""
        indices = {}
        for degree in range(self.minimum_degree, self.maximum_degree + 1):
            offset = sum(
                min(k, self.maximum_order) + 1
                for k in range(self.minimum_degree, degree)
            )
            for order in range(0, min(degree, self.maximum_order) + 1):
                indices[("cosine", degree, order)] = self.cosine_start + offset + order
        if self.sine_start is not None:
            for degree in range(self.minimum_degree, self.maximum_degree + 1):
                offset = sum(
                    min(k, self.maximum_order)
                    for k in range(self.minimum_degree, degree)
                )
                for order in range(1, min(degree, self.maximum_order) + 1):
                    indices[("sine", degree, order)] = self.sine_start + offset + order - 1
        return indices

    @classmethod
    def from_parameter_set(
        cls,
        parameter_set: EstimatableParameterSet,
        body_name: str,
        maximum_degree: int,
        maximum_order: int,
        minimum_degree: int = 2,
        reference_radius: float | None = None,
    ) -> "HarmonicBlockIndices | None":
        """Locate a body's harmonic blocks, or None if the set holds none for it.

        The block sizes reported by the parameter set are checked against the given degree and
        order, which is the only guard against a set built with different limits than the ones
        the caller assumes.
        """
        if maximum_degree < minimum_degree:
            return None
        types = parameters_setup.EstimatableParameterTypes
        cosine_blocks = parameter_set.indices_for_parameter_type(
            (types.spherical_harmonics_cosine_coefficient_block_type, (body_name, ""))
        )
        if not cosine_blocks:
            return None
        sine_blocks = parameter_set.indices_for_parameter_type(
            (types.spherical_harmonics_sine_coefficient_block_type, (body_name, ""))
        )
        indices = cls(
            cosine_start=int(cosine_blocks[0][0]),
            sine_start=int(sine_blocks[0][0]) if sine_blocks else None,
            maximum_degree=maximum_degree,
            maximum_order=maximum_order,
            minimum_degree=minimum_degree,
            reference_radius=reference_radius,
        )
        if cosine_blocks[0][1] != indices.cosine_size:
            raise ValueError(
                f"The cosine block of {body_name} holds {cosine_blocks[0][1]} coefficients, but "
                f"degrees {minimum_degree}-{maximum_degree} and orders 0-{maximum_order} need "
                f"{indices.cosine_size}."
            )
        if sine_blocks and sine_blocks[0][1] != indices.sine_size:
            raise ValueError(
                f"The sine block of {body_name} holds {sine_blocks[0][1]} coefficients, but "
                f"degrees {minimum_degree}-{maximum_degree} and orders 1-{maximum_order} need "
                f"{indices.sine_size}."
            )
        return indices


@dataclass(frozen=True, slots=True)
class ParameterIndices:
    """Positions of the estimated parameters inside a parameter vector.

    Holds only plain data, so a parameter vector paired with one of these survives pickling
    where an `EstimatableParameterSet` does not. The layout is not reproducible across runs -
    parameters are added per body from unordered collections - so a vector is only meaningful
    next to the indices taken from the same set.
    """
    parameter_set_size: int
    observer_indices: dict[str, int] = field(default_factory=dict)
    arc_initial_state_indices: dict[str, int] = field(default_factory=dict)
    gravitational_parameter_indices: dict[str, int] = field(default_factory=dict)
    harmonic_blocks: dict[str, HarmonicBlockIndices] = field(default_factory=dict)
    radiation_pressure_indices: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_parameter_set(
        cls,
        parameter_set: EstimatableParameterSet,
        optical_observations_manager: "OpticalObservationCollectionManager | None" = None,
        *,
        harmonic_limits: dict[str, tuple[int, int]] | None = None,
        reference_radii: dict[str, float] | None = None,
        minimum_degree: int = 2,
    ) -> "ParameterIndices":
        """Extract every index this codebase needs from a parameter set.

        Args:
            parameter_set: The set the indices are read from.
            optical_observations_manager: Manager whose arcs are mapped to their initial state
                indices; without it the arc indices are left empty.
            harmonic_limits: Per body, the (maximum degree, maximum order) the harmonic blocks
                were created with. Bodies absent from it get no harmonic block.
            minimum_degree: Minimum degree of the harmonic blocks.
        """
        types = parameters_setup.EstimatableParameterTypes
        gravitational_parameter_indices = {}
        radiation_pressure_indices = {}
        for parameter_type, identifier in parameter_set.get_parameter_identifiers():
            body_name = identifier[0]
            if parameter_type == types.gravitational_parameter_type:
                target = gravitational_parameter_indices
            elif parameter_type == types.radiation_pressure_coefficient_type:
                target = radiation_pressure_indices
            else:
                continue
            blocks = parameter_set.indices_for_parameter_type((parameter_type, (body_name, "")))
            if blocks:
                target[body_name] = int(blocks[0][0])

        harmonic_blocks = {}
        for body_name, (maximum_degree, maximum_order) in (harmonic_limits or {}).items():
            block = HarmonicBlockIndices.from_parameter_set(
                parameter_set,
                body_name,
                maximum_degree=maximum_degree,
                maximum_order=maximum_order,
                minimum_degree=minimum_degree,
                reference_radius=reference_radii.get(body_name) if reference_radii else None
            )
            if block is not None:
                harmonic_blocks[body_name] = block

        arc_initial_state_indices = (
            get_arc_indices_from_parameter_set(parameter_set, optical_observations_manager)
            if optical_observations_manager is not None else {}
        )
        observer_indices = (
            get_observer_indices_from_parameter_set(parameter_set, optical_observations_manager)
            if optical_observations_manager is not None else {}
        )
        return cls(
            parameter_set_size=int(parameter_set.parameter_set_size),
            arc_initial_state_indices=arc_initial_state_indices,
            gravitational_parameter_indices=gravitational_parameter_indices,
            harmonic_blocks=harmonic_blocks,
            radiation_pressure_indices=radiation_pressure_indices,
            observer_indices=observer_indices,
        )

    @property
    def parameters_per_indice(self) -> dict[int, str]:
        """Reverse mapping of the indices to a human-readable description of the parameter."""
        parameter_per_indice = {}
        for body_name, index_start in self.arc_initial_state_indices.items():
            for index in range(index_start, index_start + 6):
                parameter_per_indice[index] = f"initial state of {body_name}"
        for body_name, index in self.gravitational_parameter_indices.items():
            parameter_per_indice[index] = f"gravitational parameter of {body_name}"
        for body_name, block in self.harmonic_blocks.items():
            for (coefficient_type, degree, order), index in block.index_per_coefficient.items():
                parameter_per_indice[index] = (
                    f"{coefficient_type} coefficient of degree {degree}, order {order} "
                    f"of {body_name}"
                )
        for body_name, index in self.radiation_pressure_indices.items():
            parameter_per_indice[index] = f"radiation pressure coefficient of {body_name}"
        for observer, index_start in self.observer_indices.items():
            for index in range(index_start, index_start + 3):
                parameter_per_indice[index] = f"observer {observer}"
        return parameter_per_indice


@dataclass(slots=True)
class CovarianceRecord:
    """Picklable stand-in for tudat's `CovarianceAnalysisOutput`.

    Keeps the attribute names of the original so the plotting helpers accept either. The
    design matrix is deliberately absent: it is large, and everything derived from it
    (conditioning, information gain) must be computed while the real output is still alive.
    """
    formal_errors: np.ndarray
    correlations: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def from_covariance_output(
        cls,
        covariance_output: estimation_analysis.CovarianceAnalysisOutput,
        *,
        keep_correlations: bool = True,
    ) -> "CovarianceRecord":
        return cls(
            formal_errors=np.asarray(covariance_output.formal_errors).copy(),
            correlations=(
                np.asarray(covariance_output.correlations).copy() if keep_correlations else None
            ),
        )


@dataclass(slots=True)
class EstimationRecord:
    """Picklable stand-in for tudat's `EstimationOutput`.

    Keeps the attribute names of the original so the plotting helpers accept either. The
    per-iteration simulation results are dropped; residuals are kept only if asked for, as
    the per-arc residuals are usually the useful reduction of them.
    """
    final_parameters: np.ndarray
    parameter_history: np.ndarray
    formal_errors: np.ndarray
    best_iteration: int
    residual_history: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def from_estimation_output(
        cls,
        estimation_output: estimation_analysis.EstimationOutput,
        *,
        keep_residual_history: bool = False,
    ) -> "EstimationRecord":
        return cls(
            final_parameters=np.asarray(estimation_output.final_parameters).copy(),
            parameter_history=np.asarray(estimation_output.parameter_history).copy(),
            formal_errors=np.asarray(estimation_output.formal_errors).copy(),
            best_iteration=int(estimation_output.best_iteration),
            residual_history=(
                np.asarray(estimation_output.residual_history).copy()
                if keep_residual_history else None
            ),
        )


def get_data_per_harmonic_parameter_from_indices(
    harmonic_indices: HarmonicBlockIndices,
    parameter_data: np.ndarray,
) -> dict[tuple, float]:
    """Value held by `parameter_data` at each harmonic coefficient of the block."""
    return {
        coefficient: parameter_data[index]
        for coefficient, index in harmonic_indices.index_per_coefficient.items()
    }

def get_data_per_harmonic_parameter(
    estimated_parameters: EstimatableParameterSet,
    parameter_data: np.ndarray,
    body_name: str,
    maximum_degree: int,
    maximum_order: int
)-> dict[tuple, list]:
    harmonic_indices = HarmonicBlockIndices.from_parameter_set(
        estimated_parameters,
        body_name,
        maximum_degree=maximum_degree,
        maximum_order=maximum_order,
    )
    if harmonic_indices is None:
        return {}
    return get_data_per_harmonic_parameter_from_indices(harmonic_indices, parameter_data)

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
        for label, (horizontal_residuals, vertical_residuals, _) in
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
    """Class to manage a collection of optical observation arcs.

    Pixel observations of an observer seen by another observer are kept apart in
    `observer_arcs_info`. Observers are single-arc bodies, so these arcs have no arc state of their
    own and are never split, removed or passed to the IOD. `arcs_info` only holds the optical
    target arcs. An observed body counts as an observer if it is in `known_observers` or if it
    receives pixel observations itself. Pass `known_observers` whenever observers observe each
    other, since an observer whose camera sees nothing would otherwise be taken for a target.
    """
    observation_collection: ObservationCollection = field(
        init=True,
        repr=False
    )
    known_observers: frozenset[str] = field(
        default=frozenset(),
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
    observer_arcs_info: list[OpticalObservationArcInfo] = field(
        init=False,
        default_factory=list,
        repr=False
    )
    residual_reduced_collecion: ObservationCollection | None = field(
        init=False,
        default=None,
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
        self.observer_arcs_info = []
        pixels_parser = observations_processing.observation_parser(
            observable_models_setup.model_settings.pixel_coordinates_type
        )
        pixel_observation_sets = self.observation_collection.get_single_observation_sets(
            pixels_parser
        )
        observers = set(self.known_observers) | {
            observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            for observation_set in pixel_observation_sets
            if len(observation_set.computed_observations) != 0
        }
        arcs_per_observed_body = {}
        for observation_set in pixel_observation_sets:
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

        for observed_body, arcs in arcs_per_observed_body.items():
            if observed_body in observers:
                self.observer_arcs_info.extend(arcs)
            else:
                self.arcs_info.extend(arcs)
        self.arcs_info.sort(key=lambda arc: arc.arc_start_time)  # Sort arcs by start time
        self.observer_arcs_info.sort(key=lambda arc: arc.arc_start_time)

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
        if self.observer_arcs_info:
            # Only target arcs are split: observer arcs have no arc state, and the minimum number
            # of observations would drop short passes of one observer seen by another.
            pixels_parser = observations_processing.observation_parser(
                observation_parsers = [
                    pixels_parser,
                    observations_processing.observation_parser(
                        link_ends_vector = [
                            link_ends
                            for arc_info in self.observer_arcs_info
                            for link_ends in arc_info.link_ends_list
                        ],
                        use_opposite_condition = True,
                    ),
                ],
                combine_conditions = True # Use logical AND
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
            observation_collection=observations.create_new_observation_collection(self.observation_collection),
            known_observers=self.known_observers,
        )
        new_manager.original_observation_collection = observations.create_new_observation_collection(
            self.original_observation_collection
        )
        return new_manager
    
    def __iter__(self):
        """Iterate over the arcs_info list."""
        return iter(self.arcs_info)

    def get_arc_probe_index(self, arc: OpticalObservationArcInfo) -> int:
        """Return the index of the arc in the arcs_info list."""
        return self.probe_arcs_dict[arc.observed_body].index(arc)

    def get_residual_reduced_observation_collection(
        self,
        max_residual: float,
        min_number_of_observations: int,
        observations_simulators: Sequence[ObservationSimulator],
        bodies: environment.SystemOfBodies,
    ) -> ObservationCollection:
        observation_collection = self.collection_copy
        observations.compute_residuals_and_dependent_variables(
            observation_collection,
            observations_simulators,
            bodies,
        )

        residual_filter = observations_processing.observation_filter(
            filter_type=observations_processing.ObservationFilterType.residual_filtering,
            filter_value=max_residual,
        )
        obs_splitter = observations_processing.observation_set_splitter(
            splitter_type=observations_processing.ObservationSetSplitterType.time_interval_splitter,
            splitter_value=np.inf,
            min_number_observations=min_number_of_observations
        )

        pixels_parser = observations_processing.observation_parser(
            observable_type = observable_models_setup.model_settings.pixel_coordinates_type
        )

        observation_collection.filter_observations(
            observation_filters=residual_filter,
            observation_parser=pixels_parser,
            save_filtered_observations=False
        )
        observation_collection.split_observation_sets(
            observation_set_splitter=obs_splitter,
            observation_parser=pixels_parser,
        )

        self.residual_reduced_collecion = observation_collection

        return observation_collection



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
            observation_collection=observations.create_new_observation_collection(self.original_observation_collection),
            known_observers=self.known_observers,
        )
        return new_manager
    
    @property
    def arc_dict(self) -> dict[str, OpticalObservationArcInfo]:
        """Return a dictionary mapping arc identifiers to their corresponding OpticalObservationArcInfo."""
        arc_dict = {}
        for i, arc_info in enumerate(self.all_arcs_info):
            if arc_info in self.arcs_info:
                arc_dict[get_arc_short_string(arc_info, i + 1)] = arc_info
        return arc_dict
    
    @property
    def removed_arc_dict(self) -> dict[str, OpticalObservationArcInfo]:
        """Return a dictionary mapping removed arc identifiers to their corresponding OpticalObservationArcInfo."""
        removed_arc_dict = {}
        for i, arc_info in enumerate(self.all_arcs_info):
            if arc_info in self.removed_arcs_info:
                removed_arc_dict[get_arc_short_string(arc_info, i + 1)] = arc_info
        return removed_arc_dict

    @property
    def full_arc_dict(self) -> dict[str, OpticalObservationArcInfo]:
        """Return a dictionary mapping all arc identifiers (including removed arcs) to their corresponding OpticalObservationArcInfo."""
        return {
            get_arc_short_string(arc_info, i + 1): arc_info for i, arc_info in 
            enumerate(self.all_arcs_info)
        }
    
    @property
    def all_arcs_info(self) -> list[OpticalObservationArcInfo]:
        """Return all arcs (including removed arcs) in a list of arc information"""
        all_arcs_info = self.arcs_info + self.removed_arcs_info
        all_arcs_info.sort(key=lambda arc: arc.arc_start_time)  # Sort arcs by start time
        return all_arcs_info
    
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

    @property
    def observer_arc_dict(self) -> dict[str, OpticalObservationArcInfo]:
        """Return a dictionary mapping observer arc identifiers to their arc information."""
        return {
            f"Observer arc {i + 1}: ({get_arc_short_string(arc_info)})": arc_info
            for i, arc_info in enumerate(self.observer_arcs_info)
        }

    @property
    def all_observers(self) -> set[str]:
        """Return a set of all unique observers in the collection, including the observers that
        are only observed by other observers."""
        return {
            observer[0]
            for arc_info in self.arcs_info + self.observer_arcs_info
            for observer in arc_info.observer_list
        } | {arc_info.observed_body for arc_info in self.observer_arcs_info}

    @property
    def all_observers_with_cameras(self) -> set[tuple[str, str]]:
        """Return a set of all unique observers with their camera names in the collection."""
        return {
            observer
            for arc_info in self.arcs_info + self.observer_arcs_info
            for observer in arc_info.observer_list
        }

    @property
    def all_observed_bodies(self) -> set[str]:
        """Return a set of all unique observed bodies in the collection."""
        return {arc_info.observed_body for arc_info in self.arcs_info}

    @property
    def global_initial_time(self) -> float:
        """Return the earliest start time of any collection observation."""
        global_initial_time = min(
            arc_info.arc_start_time for arc_info in self.arcs_info[:1] + self.observer_arcs_info
        )
        non_optical_parser = observations_processing.observation_parser(
            observable_models_setup.model_settings.pixel_coordinates_type,
            use_opposite_condition=True,
        )
        for observation_set in self.observation_collection.get_single_observation_sets(
            non_optical_parser
        ):
            if len(observation_set.computed_observations) != 0:
                obs_set_start_time = observation_set.observation_times[0].to_float()
                global_initial_time = min(global_initial_time, obs_set_start_time)
        return global_initial_time

    @property
    def global_final_time(self) -> float:
        """Return the latest end time of any collection observation."""
        global_final_time = -np.inf
        for observation_set in self.observation_collection.get_single_observation_sets():
            if len(observation_set.computed_observations) != 0:
                obs_set_final_time = observation_set.observation_times[-1].to_float()
                global_final_time = max(global_final_time, obs_set_final_time)
            
        return global_final_time

    @property
    def global_length(self,):
        """Length of all arcs combined."""
        return self.global_final_time - self.global_initial_time

    @property
    def pixel_observation_settings(
        self,
    ) -> list[observable_models_setup.model_settings.ObservationModelSettings]:
        """Pixel-coordinate observation model settings for every observed body and camera.

        Built as `SingleBodyCameraPixelsSimulator` builds them (no light-time corrections or biases).
        """
        link_ends = [
            {
                observable_models_setup.links.LinkEndType.receiver:
                observable_models_setup.links.body_reference_point_link_end_id(observer, camera),
                observable_models_setup.links.LinkEndType.transmitter:
                observable_models_setup.links.body_origin_link_end_id(target),
            }
            for target in sorted(self.all_observed_bodies)
            for observer, camera in sorted(self.all_observers_with_cameras)
        ]
        link_definitions = [
            observable_models_setup.links.LinkDefinition(link_ends=link_end)
            for link_end in link_ends
        ]
        return [
            observable_models_setup.model_settings.pixel_coordinates(link_ends=link_definition)
            for link_definition in link_definitions
        ]

    @property
    def observer_pixel_observation_settings(
        self,
    ) -> list[observable_models_setup.model_settings.ObservationModelSettings]:
        """Pixel-coordinate observation model settings for the observers seen by other observers.

        Kept out of `pixel_observation_settings`, which only covers the optical targets and is
        also used to refit single target arcs.
        """
        link_ends = sorted({
            (observer, camera, arc_info.observed_body)
            for arc_info in self.observer_arcs_info
            for observer, camera in arc_info.observer_list
        })
        return [
            observable_models_setup.model_settings.pixel_coordinates(
                link_ends=observable_models_setup.links.LinkDefinition(link_ends={
                    observable_models_setup.links.LinkEndType.receiver:
                    observable_models_setup.links.body_reference_point_link_end_id(
                        observer, camera
                    ),
                    observable_models_setup.links.LinkEndType.transmitter:
                    observable_models_setup.links.body_origin_link_end_id(observed_observer),
                })
            )
            for observer, camera, observed_observer in link_ends
        ]

    @property
    def observation_settings(
        self,
    ) -> list[observable_models_setup.model_settings.ObservationModelSettings]:
        """Observation model settings for the whole collection: the pixel coordinates of the
        targets and of the observers seen by other observers and, when the collection has
        position observations, the observers' Cartesian positions."""
        link_ends = []
        if (
            observable_models_setup.model_settings.position_observable_type
            in self.observation_collection.observable_type_start_index_and_size
        ):
            link_ends = [
                {
                    observable_models_setup.links.LinkEndType.observed_body:
                    observable_models_setup.links.body_origin_link_end_id(observer),
                }
                for observer in sorted(self.all_observers)
            ]
        link_definitions = [
            observable_models_setup.links.LinkDefinition(link_ends=link_end)
            for link_end in link_ends
        ]
        return self.pixel_observation_settings + self.observer_pixel_observation_settings + [
            observable_models_setup.model_settings.cartesian_position(link_ends=link_definition)
            for link_definition in link_definitions
        ]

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

@dataclass(slots=True)
class ArcConditioningInfo:
    """Class to store information about the conditioning of an arc."""
    formal_errors: np.ndarray
    position_condition_number: float
    velocity_condition_number: float
    full_state_condition_number: float
    position_worst_sigma: float
    velocity_worst_sigma: float
    position_sigma_los_alignment: float
    position_correlation_avg: float
    velocity_correlation_avg: float
    position_velocity_correlation_avg: float
    velocity_snr: float | None = field(
        default=None,
    )

def get_conditioning_per_arc(
    covariance_output: estimation_analysis.CovarianceAnalysisOutput,
    parameters_to_estimate: EstimatableParameterSet,
    observation_manager: OpticalObservationCollectionManager,
    arc_initial_states: dict[str, np.ndarray] | None = None
) -> dict[str, ArcConditioningInfo]:
    if parameters_to_estimate.parameter_vector.size != covariance_output.formal_errors.size:
        raise ValueError(
            "Sizes of parameter vector and covariances internal parameter vector do not match. "
        )

    conditioning_per_arc = {}
    
    absolute_correlations = np.abs(covariance_output.correlations)
    for arc_id, arc in observation_manager.arc_dict.items():
        obs_body = arc.observed_body
        indices_groups = parameters_to_estimate.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type,
            (obs_body, "")
        ))
        i = indices_groups[0][0] + observation_manager.get_arc_probe_index(arc) * 6
        arc_formal_errors = covariance_output.formal_errors[i:i+6]
        arc_covariance = covariance_output.covariance[i:i+6, i:i+6]
        if not np.isfinite(arc_covariance).all():
            print(
                f"Warning: non-finite covariance for arc {arc_id} "
                f"({get_arc_short_string(arc)}), its state is unconstrained by the observations"
            )
        pos_condition_number = (
            float(np.linalg.cond(arc_covariance[:3, :3]))
            if np.isfinite(arc_covariance[:3, :3]).all() else np.inf
        )
        vel_condition_number = (
            float(np.linalg.cond(arc_covariance[3:, 3:]))
            if np.isfinite(arc_covariance[3:, 3:]).all() else np.inf
        )
        full_condition_number = (
            float(np.linalg.cond(arc_covariance))
            if np.isfinite(arc_covariance).all() else np.inf
        )
        pos_worst_sigma = np.max(np.sqrt(np.diag(covariance_output.covariance[i:i+3, i:i+3])))
        vel_worst_sigma = np.max(np.sqrt(np.diag(covariance_output.covariance[i+3:i+6, i+3:i+6])))
        pos_los_alignment = np.sqrt(
            covariance_output.covariance[i:i+3, i:i+3].sum() / (np.sqrt(np.diag(covariance_output.covariance[i:i+3, i:i+3]).sum())**2)
        )
        pos_correlation_avg = float(
            np.average(absolute_correlations[i:i + 3, i:i + 3])*3/2 - 1/2
        )

        vel_correlation_avg = float(
            np.average(absolute_correlations[i + 3:i + 6, i + 3:i + 6])*3/2 - 1/2
        )

        pos_vel_correlation_avg = float(
            np.average(absolute_correlations[i:i + 6, i + 3:i + 6])*6/5 - 1/5
        )

        vel_snr = (
            arc_initial_states[arc_id][3:6] / covariance_output.formal_errors[i+3:i+6] 
            if arc_initial_states is not None else None
        )
        conditioning_per_arc[arc_id] = ArcConditioningInfo(
            formal_errors=arc_formal_errors,
            position_condition_number=pos_condition_number,
            velocity_condition_number=vel_condition_number,
            full_state_condition_number=full_condition_number,
            position_worst_sigma=pos_worst_sigma,
            velocity_worst_sigma=vel_worst_sigma,
            position_sigma_los_alignment=pos_los_alignment,
            position_correlation_avg=pos_correlation_avg,
            velocity_correlation_avg=vel_correlation_avg,
            position_velocity_correlation_avg=pos_vel_correlation_avg,
            velocity_snr=vel_snr,
        )
    return conditioning_per_arc

def get_observation_indices_per_arc(
    observation_manager: OpticalObservationCollectionManager,
    *,
    use_residual_reduced_observations: bool = False,
) -> dict[str, np.ndarray]:
    """Return per arc id the indices of its observations in the full observation vector."""
    collection = (
        observation_manager.observation_collection if not use_residual_reduced_observations
        else observation_manager.residual_reduced_collecion
    )
    start_and_size = collection.observation_set_start_index_and_size
    indices_per_arc = {arc_id: [] for arc_id in observation_manager.arc_dict}
    for observable_type, sets_per_link in collection.sorted_observation_sets.items():
        if observable_type != observable_models_setup.model_settings.pixel_coordinates_type:
            continue
        for link_index, observation_sets in sets_per_link.items():
            for k, observation_set in enumerate(observation_sets):
                observed_body = observation_set.link_definition.link_end_id(
                    observable_models_setup.links.LinkEndType.transmitter
                ).body_name
                first_time = observation_set.observation_times[0].to_float()
                for arc_id, arc in observation_manager.arc_dict.items():
                    if (
                        arc.observed_body == observed_body
                        and arc.arc_start_time <= first_time <= arc.arc_end_time
                    ):
                        start, size = start_and_size[observable_type][link_index][k]
                        indices_per_arc[arc_id].extend(range(start, start + size))
                        break
    return {arc_id: np.asarray(indices) for arc_id, indices in indices_per_arc.items()}

def get_information_gain_ratio_per_degree_per_arc(
    covariance_output: estimation_analysis.CovarianceAnalysisOutput,
    parameters_to_estimate: EstimatableParameterSet,
    observation_manager: OpticalObservationCollectionManager,
    body_name: str,
    maximum_degree: int,
    maximum_order: int,
    *,
    coefficients: tuple[tuple[str, int, int], ...] = (),
    per_observed_body: bool = False,
) -> dict[str, dict[int | tuple[str, int, int], float]]:
    """Leave-one-out information gain of each arc about each harmonic degree.

    Expressed as the ratio of covariance determinants of Crassidis and Junkins Eq. 2.219, taken
    between the solution without the arc and the full solution, and reduced to a per-coefficient
    factor by the Nth root. The value is how much a typical coefficient of that degree would have
    its variance inflated without the arc: 1 means the arc adds nothing, and it never drops below 1
    (Fisher's inequality). Halve its base-2 logarithm for the equivalent in bits per coefficient.

    Each of the single `coefficients`, given as (cosine/sine, degree, order), is added under its own
    key with the inflation of its variance alone. With `per_observed_body`, all arcs of an observed
    body are left out together and the results are keyed by body name, which keeps them comparable
    between cases whose arcs are split differently.
    """
    harmonic_indices = get_data_per_harmonic_parameter(
        parameters_to_estimate,
        np.arange(parameters_to_estimate.parameter_vector.size),
        body_name,
        maximum_degree,
        maximum_order,
    )
    indices_per_degree: dict[int, list[int]] = {}
    for (_, degree, _), index in harmonic_indices.items():
        indices_per_degree.setdefault(degree, []).append(int(index))
    all_indices = sorted(int(index) for index in harmonic_indices.values())
    position = {index: k for k, index in enumerate(all_indices)}

    # determinant ratios of matching blocks are invariant to the diagonal normalization,
    # so everything runs in normalized space
    information_total = covariance_output.inverse_normalized_covariance
    weighted_design = covariance_output.weighted_normalized_design_matrix
    covariance = covariance_output.normalized_covariance

    rows_per_key = get_observation_indices_per_arc(observation_manager)
    if per_observed_body:
        rows_per_body: dict[str, list[np.ndarray]] = {}
        for arc_id, rows in rows_per_key.items():
            body = observation_manager.arc_dict[arc_id].observed_body
            rows_per_body.setdefault(body, []).append(rows)
        rows_per_key = {body: np.concatenate(rows) for body, rows in rows_per_body.items()}

    gain_per_arc = {}
    for arc_id, rows in rows_per_key.items():
        arc_design = weighted_design[rows]
        information_without_arc = information_total - arc_design.T @ arc_design
        # drop parameters left without information (the arc's own initial state)
        keep = np.diag(information_without_arc) > 1e-10 * np.diag(information_total)
        keep[all_indices] = True
        keep_indices = np.flatnonzero(keep)
        harmonic_positions = [int(np.searchsorted(keep_indices, index)) for index in all_indices]
        rhs = np.zeros((keep_indices.size, len(all_indices)))
        rhs[harmonic_positions, np.arange(len(all_indices))] = 1.0
        covariance_without_arc = np.linalg.solve(
            information_without_arc[np.ix_(keep_indices, keep_indices)], rhs
        )[harmonic_positions, :]

        gain_per_degree = {}
        for degree, indices in indices_per_degree.items():
            positions = [position[index] for index in indices]
            _, logdet_with = np.linalg.slogdet(covariance[np.ix_(indices, indices)])
            _, logdet_without = np.linalg.slogdet(
                covariance_without_arc[np.ix_(positions, positions)]
            )
            gain_per_degree[degree] = float(
                np.exp((logdet_without - logdet_with) / len(indices))
            )
        for coefficient in coefficients:
            index = int(harmonic_indices[coefficient])
            gain_per_degree[coefficient] = float(
                covariance_without_arc[position[index], position[index]] / covariance[index, index]
            )
        gain_per_arc[arc_id] = gain_per_degree
    return gain_per_arc

def get_pixel_residual_components_per_arc(
        estimation_output: estimation_analysis.EstimationOutput,
        observation_manager: OpticalObservationCollectionManager,
        *,
        use_residual_reduced_observations: bool = False,
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the signed pixel residuals per arc, per estimation iteration.

    Arc-wise counterpart of `get_pixel_residual_components_per_probe`: a probe that is seen
    several times gets one entry per visit, keyed by the same arc identifiers used everywhere
    else, instead of a repeated label. Observations of the same arc taken by different observers
    are merged and ordered in time.

    Rows of the residual vector are laid out by tudat with the same start indices as the
    observation vector (`observation_set_start_index_and_size`), so the arc row indices are
    taken from there rather than rebuilt by hand; within a set the two pixel components
    alternate, horizontal first.

    ATTENTION
    ----------
    The estimation must have been run on `observation_manager.observation_collection` as it
    stands now - splitting or removing arcs after the estimation reshuffles the indices. The
    residual vector length is checked against the collection to catch that.

    Args:
        estimation_output: Output of the estimation; its `residual_history` is shaped
            (number of residuals, number of iterations).
        observation_manager: Manager wrapping the collection the estimation was run on.

    Returns:
        Per arc identifier, a tuple of the horizontal residuals, the vertical residuals - both
        shaped (number of observations, number of iterations) - and the observation times.
    """
    residuals_history = np.asarray(estimation_output.residual_history)
    collection = (
        observation_manager.observation_collection if not use_residual_reduced_observations
        else observation_manager.residual_reduced_collecion
    )

    observation_times = np.asarray(collection.concatenated_times)
    if residuals_history.shape[0] != observation_times.size:
        raise ValueError(
            f"The residual vector has {residuals_history.shape[0]} entries but the observation "
            f"collection has {observation_times.size}; the estimation was run on a different "
            "collection than the one held by the manager."
        )

    components_per_arc = {}
    for arc_id, indices in get_observation_indices_per_arc(
        observation_manager, use_residual_reduced_observations=use_residual_reduced_observations
    ).items():
        if indices.size == 0:
            continue
        horizontal_indices = indices[0::2]
        vertical_indices = indices[1::2]
        order = np.argsort(observation_times[horizontal_indices], kind="stable")
        components_per_arc[arc_id] = (
            residuals_history[horizontal_indices[order], :],
            residuals_history[vertical_indices[order], :],
            observation_times[horizontal_indices[order]],
        )
    return components_per_arc

def get_pixel_residuals_per_arc(
        estimation_output: estimation_analysis.EstimationOutput,
        observation_manager: OpticalObservationCollectionManager,
        *,
        use_residual_reduced_observations: bool = False,
    ) -> dict[str, np.ndarray]:
    """Return the pixel residual magnitudes per arc, per estimation iteration."""
    return {
        arc_id: np.hypot(horizontal_residuals, vertical_residuals)
        for arc_id, (horizontal_residuals, vertical_residuals, _) in
        get_pixel_residual_components_per_arc(
            estimation_output,
            observation_manager,
            use_residual_reduced_observations=use_residual_reduced_observations
        ).items()
    }

def get_arc_indices_from_parameter_set(
        parameter_set: EstimatableParameterSet,
        optical_observations_manager: OpticalObservationCollectionManager,
) -> dict[str, int]:
    """Get arc initial state indices from parameter set.

    Args:
        parameter_set: The parameter set containing the arc initial states.
        optical_observations_manager: The optical observations manager containing the arcs.

    Returns:
        A dictionary mapping arc identifiers to their initial state indices.
        The size is allways 6, as the initial state is always a 6D vector.
    """
    arc_initial_state_indices = {}
    for arc_id, arc in optical_observations_manager.arc_dict.items():
        target = arc.observed_body
        indices_groups = parameter_set.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type,
            (target, "")
        ))
        try:
            start_index, full_block_size = indices_groups[0]
            i = (optical_observations_manager.get_arc_probe_index(arc))
            if i*6 >= full_block_size:
                raise ValueError(
                    f"More arcs than initial state for {target}: "
                    f"expected {full_block_size//6}, already at {i}."
                )
            arc_initial_state_indices[arc_id] = start_index + i*6
        except (IndexError, KeyError):
            raise ValueError(
                f"No arc initial state found for target {target} in parameter set."
            )
    return arc_initial_state_indices

def get_observer_indices_from_parameter_set(
        parameter_set: EstimatableParameterSet,
        optical_observations_manager: OpticalObservationCollectionManager,
) -> dict[str, int]:
    """Get observer station indices from parameter set.

    Args:
        parameter_set: The parameter set containing the observer stations.
        optical_observations_manager: The optical observations manager containing the arcs.
    """
    observer_indices = {}
    for observer in optical_observations_manager.all_observers_with_cameras:
        indices_groups = parameter_set.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.initial_body_state_type,
            (observer[0], "")
        ))
        observer_indices[observer] = indices_groups[0][0]
    return observer_indices

def get_values_per_arc(
        parameter_data: np.ndarray,
        arc_initial_state_indices: dict[str, int],
) -> dict[str, np.ndarray]:
    """Slice the six initial-state entries of each arc out of a parameter-sized vector.

    Args:
        parameter_data: Any vector laid out like the parameter vector - the parameter values
            themselves, formal errors, true errors.
        arc_initial_state_indices: Per arc identifier, the index its initial state starts at.

    Returns:
        A dictionary mapping arc identifiers to their six entries of `parameter_data`.
    """
    return {
        arc_id: parameter_data[index:index + 6]
        for arc_id, index in arc_initial_state_indices.items()
    }

def transfer_parameter_values(
        source_values: np.ndarray,
        source_indices: ParameterIndices,
        target_values: np.ndarray,
        target_indices: ParameterIndices,
) -> np.ndarray:
    """Copy of `target_values` with every parameter also held by the source taken from it.

    Parameters are matched by what they are - arc, observer, body, harmonic coefficient - not
    by position, so the two vectors may come from sets with different arcs or radiation pressure
    coefficients. Parameters the source does not hold keep their target value.

    Args:
        source_values: Vector laid out as `source_indices`.
        source_indices: Indices of the set `source_values` belongs to.
        target_values: Vector laid out as `target_indices`, providing the values not transferred.
        target_indices: Indices of the set the returned vector belongs to.

    Returns:
        The target vector with the shared parameters overwritten.
    """
    values = np.array(target_values, dtype=float)
    for source_map, target_map, size in (
        (source_indices.arc_initial_state_indices, target_indices.arc_initial_state_indices, 6),
        (source_indices.observer_indices, target_indices.observer_indices, 6),
        (
            source_indices.gravitational_parameter_indices,
            target_indices.gravitational_parameter_indices,
            1,
        ),
        (source_indices.radiation_pressure_indices, target_indices.radiation_pressure_indices, 1),
    ):
        for key, target_index in target_map.items():
            if key in source_map:
                values[target_index:target_index + size] = (
                    source_values[source_map[key]:source_map[key] + size]
                )
    for body_name, target_block in target_indices.harmonic_blocks.items():
        if body_name not in source_indices.harmonic_blocks:
            continue
        source_index_per_coefficient = (
            source_indices.harmonic_blocks[body_name].index_per_coefficient
        )
        for coefficient, target_index in target_block.index_per_coefficient.items():
            if coefficient in source_index_per_coefficient:
                values[target_index] = source_values[source_index_per_coefficient[coefficient]]
    return values

def get_arc_initial_states_from_parameter_set(
        parameter_set: EstimatableParameterSet,
        optical_observations_manager: OpticalObservationCollectionManager,
) -> dict[str, np.ndarray]:
    """Get arc initial states from parameter set.

    Args:
        parameter_set: The parameter set containing the arc initial states.
        optical_observations_manager: The optical observations manager containing the arcs.

    Returns:
        A dictionary mapping arc identifiers to their initial states.
    """
    return get_values_per_arc(
        parameter_set.parameter_vector,
        get_arc_indices_from_parameter_set(parameter_set, optical_observations_manager),
    )

def get_formal_errors_per_arc(
        covariance_output: estimation_analysis.CovarianceAnalysisOutput,
        parameter_set: EstimatableParameterSet,
        optical_observations_manager: OpticalObservationCollectionManager,
) -> dict[str, np.ndarray]:
    """Get formal errors of arc initial states from covariance output.

    Args:
        covariance_output: The covariance output containing the formal errors.
        parameter_set: The parameter set containing the arc initial states.
        optical_observations_manager: The optical observations manager containing the arcs.

    Returns:
        A dictionary mapping arc identifiers to their formal errors.
    """
    return get_values_per_arc(
        covariance_output.formal_errors,
        get_arc_indices_from_parameter_set(parameter_set, optical_observations_manager),
    )


def get_harmonic_magnitudes_per_degree(
    values: np.ndarray,
    harmonic_block: HarmonicBlockIndices,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-degree zonal magnitude and tesseral/sectoral RMS of a flat parameter vector."""
    cosine_start = harmonic_block.cosine_start
    sine_start = harmonic_block.sine_start
    maximum_degree = harmonic_block.maximum_degree
    maximum_order = harmonic_block.maximum_order
    zonal = np.full(maximum_degree - 1, np.nan)
    tesseral_sectoral = np.full(maximum_degree - 1, np.nan)
    for degree in range(2, maximum_degree + 1):
        degree_index = degree - 2
        order_count = min(degree, maximum_order)
        cosine_offset = sum(min(k, maximum_order) + 1 for k in range(2, degree))
        zonal[degree_index] = np.abs(values[cosine_start + cosine_offset])

        if sine_start is not None:
            sine_offset = sum(min(k, maximum_order) for k in range(2, degree))
            cosine_slice = slice(
                cosine_start + cosine_offset + 1,
                cosine_start + cosine_offset + order_count + 1,
            )
            sine_slice = slice(sine_start + sine_offset, sine_start + sine_offset + order_count)
            tesseral_sectoral[degree_index] = np.sqrt(np.mean(
                values[cosine_slice] ** 2 + values[sine_slice] ** 2
            ) / 2)
    return zonal, tesseral_sectoral


@dataclass(slots=True)
class CaseResults:
    """Everything kept from a case, holding no tudat objects so the whole thing pickles.

    Parameter vectors are stored next to the `ParameterIndices` of the set they came from;
    the layout is not reproducible between runs, so the two must always travel together.
    Nothing here is tied to a particular case study: the harmonic accessors take the body
    whose coefficients are wanted and read the degree and order limits from that body's
    `HarmonicBlockIndices`.
    """
    n_observers: int
    n_targets: int
    n_arcs: int
    percentage_of_arc_observed: dict[str, float] = field(
        repr=False,
        default_factory=dict
    )
    true_arc_initial_states: dict[str, np.ndarray] = field(
        repr=False,
        default_factory=dict
    )
    iod_results_per_arc: dict[str, np.ndarray] = field(
        repr=False,
        default_factory=dict
    )
    conditioning_per_arc: dict[str, ArcConditioningInfo] = field(
        repr=False,
        default_factory=dict,
    )

    full_covariance: CovarianceRecord = None
    full_covariance_indices: ParameterIndices = None
    full_covariance_parameters: np.ndarray = None

    covariance: CovarianceRecord = None
    covariance_indices: ParameterIndices = None

    truth_parameters: np.ndarray = None

    estimation: EstimationRecord = None
    estimation_indices: ParameterIndices = None
    residuals_per_arc: dict[str, np.ndarray] = field(default_factory=dict)

    case_label: str = field(default="")

    @property
    def iod_error_per_arc(self) -> dict[str, np.ndarray]:
        """Return a dictionary mapping arc identifiers to the IOD error for each arc."""
        return {
            arc_id: results - self.true_arc_initial_states[arc_id]
            for arc_id, results in self.iod_results_per_arc.items()
        }

    @property
    def iod_error_per_arc_mag(self) -> dict[str, tuple[float, float]]:
        """Return a dictionary mapping arc identifiers to the IOD error magnitude for each arc."""
        return {
            arc_id: (
                np.linalg.norm(
                    results[:3] - self.true_arc_initial_states[arc_id][:3]
                ),
                np.linalg.norm(
                    results[3:] - self.true_arc_initial_states[arc_id][3:]
                )
            )
            for arc_id, results in self.iod_results_per_arc.items()
        }

    @property
    def estimated_states_per_arc(self) -> dict[str, np.ndarray]:
        """Return a dictionary mapping arc identifiers to the estimated states for each arc."""
        if self.estimation is None:
            raise ValueError("Estimation output is not available.")
        if self.estimation_indices is None:
            raise ValueError("Estimation parameter indices are not available.")
        if len(self.estimation.final_parameters) != self.estimation_indices.parameter_set_size:
            raise ValueError(
                "The estimated parameter vector does not match the estimation parameter indices."
            )
        return get_values_per_arc(
            self.estimation.final_parameters,
            self.estimation_indices.arc_initial_state_indices,
        )

    @property
    def true_errors_per_arc(self) -> dict[str, np.ndarray]:
        """Return a dictionary mapping arc identifiers to the true errors for each arc."""
        return {
            arc_id: self.estimated_states_per_arc[arc_id] - self.true_arc_initial_states[arc_id]
            for arc_id in self.estimated_states_per_arc
        }

    @property
    def formal_errors_per_arc(self) -> dict[str, np.ndarray]:
        """Return a dictionary mapping arc identifiers to the formal errors for each arc."""
        if self.covariance is None:
            raise ValueError("Covariance output is not available.")
        if self.covariance_indices is None:
            raise ValueError("Covariance parameter indices are not available.")

        return get_values_per_arc(
            self.covariance.formal_errors,
            self.covariance_indices.arc_initial_state_indices,
        )

    @property
    def true_to_formal_error_ratio_per_arc(self) -> dict[str, tuple[float, float]]:
        """Return a dictionary mapping arc identifiers to the true-to-formal error ratio per arc."""
        formal_errors = self.formal_errors_per_arc
        return {
            arc_id: (
                np.linalg.norm(self.true_errors_per_arc[arc_id][:3]) /
                np.linalg.norm(formal_errors[arc_id][:3]),
                np.linalg.norm(self.true_errors_per_arc[arc_id][3:]) /
                np.linalg.norm(formal_errors[arc_id][3:])
            )
            for arc_id in self.true_errors_per_arc
        }

    @property
    def truth_parameters_and_indices(self) -> tuple[np.ndarray, ParameterIndices]:
        """The truth parameter vector and the indices describing its layout.

        Without `truth_parameters` the only true values available are the ones the full
        covariance set was built from; with it, the layout is that of the last set created.
        """
        if self.truth_parameters is None:
            return self.full_covariance_parameters, self.full_covariance_indices
        elif self.estimation_indices is None:
            return self.truth_parameters, self.covariance_indices
        else:
            return self.truth_parameters, self.estimation_indices

    def true_values_of_harmonic_parameters(self, body_name: str) -> dict[tuple, float]:
        """True value of each harmonic coefficient of `body_name`."""
        truth_parameters, indices = self.truth_parameters_and_indices
        return get_data_per_harmonic_parameter_from_indices(
            indices.harmonic_blocks[body_name],
            truth_parameters,
        )

    def estimated_values_of_harmonic_parameters(self, body_name: str) -> dict[tuple, float]:
        """Estimated value of each harmonic coefficient of `body_name`."""
        if self.estimation_indices is None:
            raise ValueError("Estimation parameter indices are not available.")
        return get_data_per_harmonic_parameter_from_indices(
            self.estimation_indices.harmonic_blocks[body_name],
            self.estimation.final_parameters,
        )

    def true_error_of_harmonic_parameters(self, body_name: str) -> dict[tuple, float]:
        """Estimated minus true value of each harmonic coefficient of `body_name`."""
        if self.truth_parameters is None:
            raise ValueError("Truth parameters are not available.")
        if self.estimation_indices is None:
            raise ValueError("Estimation parameter indices are not available.")
        return get_data_per_harmonic_parameter_from_indices(
            self.estimation_indices.harmonic_blocks[body_name],
            self.estimation.final_parameters - self.truth_parameters,
        )

    def formal_error_of_harmonic_parameters(self, body_name: str) -> dict[tuple, float]:
        """Formal error of each harmonic coefficient of `body_name`."""
        if self.covariance is None:
            raise ValueError("Covariance output is not available.")
        if self.covariance_indices is None:
            raise ValueError("Covariance parameter indices are not available.")
        return get_data_per_harmonic_parameter_from_indices(
            self.covariance_indices.harmonic_blocks[body_name],
            self.covariance.formal_errors,
        )

    def true_harmonic_magnitudes_per_degree(
        self, body_name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zonal magnitude and tesseral/sectoral RMS per degree of the true coefficients."""
        truth_parameters, indices = self.truth_parameters_and_indices
        return get_harmonic_magnitudes_per_degree(
            truth_parameters,
            indices.harmonic_blocks[body_name],
        )

    def true_error_harmonic_magnitudes_per_degree(
        self, body_name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zonal magnitude and tesseral/sectoral RMS per degree of the true errors."""
        if self.truth_parameters is None:
            raise ValueError("Truth parameters are not available.")
        if self.estimation_indices is None:
            raise ValueError("Estimation parameter indices are not available.")
        return get_harmonic_magnitudes_per_degree(
            self.estimation.final_parameters - self.truth_parameters,
            self.estimation_indices.harmonic_blocks[body_name],
        )

    def formal_error_harmonic_magnitudes_per_degree(
        self, body_name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zonal magnitude and tesseral/sectoral RMS per degree of the formal errors."""
        if self.covariance is None:
            raise ValueError("Covariance output is not available.")
        if self.covariance_indices is None:
            raise ValueError("Covariance parameter indices are not available.")
        return get_harmonic_magnitudes_per_degree(
            self.covariance.formal_errors,
            self.covariance_indices.harmonic_blocks[body_name],
        )

    @property
    def estimated_pressure_coefficients_per_target(self) -> dict[str, float]:
        if self.estimation_indices is None:
            raise ValueError("Estimation parameter indices are not available.")
        return {
            target: self.estimation.final_parameters[index]
            for target, index in self.estimation_indices.radiation_pressure_indices.items()
        }

    @property
    def true_errors_pressure_coefficients_per_target(self) -> dict[str, float]:
        if self.truth_parameters is None:
            raise ValueError("Truth parameters are not available.")
        if self.estimation_indices is None:
            raise ValueError("Estimation parameter indices are not available.")
        return {
            target: self.estimation.final_parameters[index] - self.truth_parameters[index]
            for target, index in self.estimation_indices.radiation_pressure_indices.items()
        }

    @property
    def formal_errors_pressure_coefficients_per_target(self) -> dict[str, float]:
        if self.covariance is None:
            raise ValueError("Covariance output is not available.")
        if self.covariance_indices is None:
            raise ValueError("Covariance parameter indices are not available.")
        return {
            target: self.covariance.formal_errors[index]
            for target, index in self.covariance_indices.radiation_pressure_indices.items()
        }


def write_error_statistics_latex_table(
    errors_per_row: dict[str, dict[str, dict[str, float]]],
    file_path: Path,
    *,
    caption: str,
    label: str,
    row_header: str = "Stage",
) -> str:
    """Print and save a LaTeX table of position and velocity error statistics over the arcs.

    Args:
        errors_per_row: Per table row, the errors per arc as {"position": m, "velocity": m/s}.
        file_path: Text file the table is written to.
        caption: Table caption.
        label: Table label.
        row_header: Header of the row-name column.

    Returns:
        The LaTeX table.
    """
    rows = []
    for row_name, errors_per_arc in errors_per_row.items():
        cells = [row_name]
        for quantity, scale in (("position", 1.0), ("velocity", 1e3)):
            values = scale * np.array([errors[quantity] for errors in errors_per_arc.values()])
            if values.size == 0:
                cells += ["--"] * 4
                continue
            cells += [
                f"{statistic:.2f}"
                for statistic in (
                    values.mean(), np.median(values), np.percentile(values, 95), values.max()
                )
            ]
        rows.append(cells)
    column_widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]

    colour = "[rgb]{0,0.722,0.784}"
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\arrayrulecolor{black}",
        r"\begin{tabular}{|l|l|l|l|l|l|l|l|l|}",
        r"\hline",
        r"\rowcolor" + colour + r" {\cellcolor" + colour + r"}"
        + r" & \multicolumn{4}{|c|}{Position errors [m]}"
        + r" & \multicolumn{4}{|c|}{Velocity errors [mm/s]} \\",
        r"\hhline{|>{\arrayrulecolor" + colour + r"}->{\arrayrulecolor{black}}--------|}",
        r"\multirow{-2}{*}{{\cellcolor" + colour + "}" + row_header + "}"
        + r" & Mean & Median & p95 & Max & Mean & Median & p95 & Max \\",
        r"\hline",
    ]
    for cells in rows:
        lines.append(
            " & ".join(cell.ljust(width) for cell, width in zip(cells, column_widths)) + r" \\"
        )
        lines.append(r"\hline")
    lines += [
        r"\end{tabular}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\end{table}",
    ]
    table = "\n".join(lines)
    print("\n" + table)
    Path(file_path).write_text(table + "\n")
    return table
