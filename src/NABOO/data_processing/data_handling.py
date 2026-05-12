""" Data handling tools for NABOO

This module contains tools for creation or handling data involved in the NABOO tool.
"""
import numpy as np

from tudatpy.interface import spice
from tudatpy.dynamics.propagation import MultiArcSimulationResults, HybridArcSimulationResults
from tudatpy.astro.time_representation import Time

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
    simulation_results: MultiArcSimulationResults | HybridArcSimulationResults
    ) -> dict[str, np.ndarray]:
    """ Merge the state history of all arcs in a single dictionary
    
    This function will merge the state history of all arcs in a single dictionary,
    where the keys are the body names and the values are lists of states (one list
    per body). The states are ordered by time, so that the first state in each list
    corresponds to the initial state of the first arc, and the last state corresponds
    to the final state of the last arc.
    
    Parameters
    ----------
    simulation_results : MultiArcSimulationResults | HybridArcSimulationResults
        The results of a multi-arc or hybrid-arc simulation.
    
    Returns
    -------
    dict[str, list[float]]
        A dictionary containing the merged state history of all arcs.
    """
    multiple_state_histories = []
    merged_state_history = {}

    if isinstance(simulation_results, HybridArcSimulationResults):
        multiple_state_histories.append(simulation_results.single_arc_results.state_history)
        for arc_results in simulation_results.multi_arc_results.single_arc_results:
            multiple_state_histories.append(arc_results.state_history)
    else:
        for arc_results in simulation_results.single_arc_results:
            multiple_state_histories.append(arc_results.state_history)

    all_times = set()
    for state_history in multiple_state_histories:
        all_times.update(state_history.keys())

    state_vector = np.array([np.nan]*6*len(multiple_state_histories))
    for time in sorted(all_times):
        i = 0
        for state_history in multiple_state_histories:
            if time in state_history:
                state_vector[i:i+6] = state_history[time]
            i += 6
        merged_state_history[time] = state_vector.copy()

    return merged_state_history

def get_intial_final_epochs_per_arc(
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
