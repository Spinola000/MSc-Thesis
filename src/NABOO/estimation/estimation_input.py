"""Estimation Inputs module.

Contains functions to deal with estimation inputs.
"""
import numpy as np
from collections.abc import Callable

from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics.parameters_setup import EstimatableParameterTypes

RealScalar = float | int

def perturb_parameter_set(
        parameter_set: EstimatableParameterSet,
        perturbations_per_type:
            dict[EstimatableParameterTypes, Callable[[], list[RealScalar] | np.ndarray]],
        *,
        perturb_observers: bool = True,
        relative_perturbations: bool = False,
        observer_names: list[str] = [],
        ) -> None:
    """Perturb parameter set accoording to given perturbations functions per type.

    _extended_summary_

    Args:
        parameter_set: _description_
        perturbations_per_type: _description_
        perturb_observers: _description_. Defaults to True.
        relative_perturbations: _description_. Defaults to False.
        observer_names: _description_. Defaults to [].
    """
    perturbations_list = []
    for parameter_identifier in parameter_set.get_parameter_identifiers():
        parameter = parameter_set.parameters_for_parameter_type(parameter_identifier)[0]
        parameter_size = parameter.parameter_size

        for i in range(parameter_size):
            perturbation = perturbations_per_type.get(
                parameter_identifier[0],
                lambda: [0.0] * parameter_size)()[i]
            if relative_perturbations:
                perturbation *= parameter.get_parameter_value()[i]
            if not perturb_observers and parameter_identifier[1][0] in observer_names:
                perturbation = 0.0
            perturbations_list.append(perturbation)

    parameter_set.parameter_vector = parameter_set.parameter_vector + np.array(perturbations_list)

def get_inverse_apriori_covariance_matrix(
        parameter_set: EstimatableParameterSet,
        inverse_apriori_covariance_per_type:
            dict[EstimatableParameterTypes, Callable[[], list[RealScalar] | np.ndarray]],
        *,
        observer_high_confidence: bool = False,
        observer_names: list[str] = [],
        relative_covariances: bool = False,
        ) -> np.ndarray:
    """_summary_

    _extended_summary_

    Args:
        parameter_set: _description_
        inverse_apriori_covariance_per_type: _description_
        observer_high_confidence: _description_. Defaults to False.
        observer_names: _description_. Defaults to [].
        relative_covariances: _description_. Defaults to False.

    Returns:
        _description_
    """
    inverse_covariance_list = []
    for parameter_identifier in parameter_set.get_parameter_identifiers():
        parameter = parameter_set.parameters_for_parameter_type(parameter_identifier)[0]
        parameter_size = parameter.parameter_size

        for i in range(parameter_size):
            inverse_covariance = inverse_apriori_covariance_per_type.get(
                parameter_identifier[0], lambda: [0.0] * parameter_size)()[i]
            if relative_covariances:
                inverse_covariance /= parameter.get_parameter_value()[i] ** 2
            inverse_covariance_list.append(inverse_covariance)
        if observer_high_confidence and parameter_identifier[1][0] in observer_names:
            inverse_covariance_list[-6:] = [1e8]*3 + [1e16]*3
            
    return np.diag(inverse_covariance_list)