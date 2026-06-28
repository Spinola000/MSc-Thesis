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
        relative_perturbations: bool = False,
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
    for parameter_identifier in parameter_set.get_parameter_identifiers():
        parameters = parameter_set.parameters_for_parameter_type(parameter_identifier)
        for parameter in parameters:
            parameter_size = parameter.parameter_size
            parameter_value = parameter.get_parameter_value()
            perturbation = np.array(
                perturbations_per_type.get(
                    parameter_identifier[0],
                    lambda: [0.0] * parameter_size)()
                )
            if relative_perturbations:
                perturbation *= parameter_value
            if perturbation.size != parameter_size and parameter_size % perturbation.size == 0:
                perturbation = np.tile(perturbation, parameter_size // perturbation.size)
            parameter.set_parameter_value(parameter_value + perturbation)

def get_inverse_apriori_covariance_matrix(
        parameter_set: EstimatableParameterSet,
        inverse_apriori_covariance_per_type:
            dict[EstimatableParameterTypes, Callable[[], list[RealScalar] | np.ndarray]],
        ) -> np.ndarray:
    """_summary_

    _extended_summary_

    Args:
        parameter_set: _description_
        inverse_apriori_covariance_per_type: _description_
        observer_high_confidence: _description_. Defaults to False.
        observer_names: _description_. Defaults to [].

    Returns:
        _description_
    """
    parameter_vector = parameter_set.parameter_vector
    inverse_covariance_diag = np.zeros_like(parameter_vector)

    for parameter_identifier in parameter_set.get_parameter_identifiers():
        matching_blocks = parameter_set.indices_for_parameter_type(parameter_identifier)
        generator = inverse_apriori_covariance_per_type.get(parameter_identifier[0], None)

        for start_index, block_size in matching_blocks:
            if generator is None:
                block_inverse_covariance = np.zeros(block_size)
            else:
                generated = np.atleast_1d(np.array(generator()))
                if generated.size == 1 and block_size > 1:
                    block_inverse_covariance = np.full(block_size, generated.item())
                elif block_size % generated.size == 0:
                    block_inverse_covariance = np.tile(generated, block_size // generated.size)
                elif generated.size != block_size:
                    print(block_size, generated.size)
                    raise ValueError(
                        "Inverse a priori covariance block size mismatch for "
                        f"{parameter_identifier}: expected {block_size}, got {generated.size}."
                    )
                else:
                    block_inverse_covariance = generated

            inverse_covariance_diag[start_index:start_index + block_size] = block_inverse_covariance
    return np.diag(inverse_covariance_diag)

def get_kaula_rule_coefficients(
        maximum_degree: int,
        maximum_order: int,
        K_rms: RealScalar,
        alpha_rms: RealScalar,
        K_zonal: RealScalar,
        alpha_zonal: RealScalar,
        *,
        minimum_degree: int = 2,
        minimum_order: int = 0,
)-> np.ndarray:
    """_summary_

    _extended_summary_

    Args:
        minimum_degree: _description_
        minimum_order: _description_
        maximum_degree: _description_
        maximum_order: _description_
        K_rms: _description_
        alpha_rms: _description_
        K_zonal: _description_
        alpha_zonal: _description_
    """
    coefficients = []
    for degree in range(minimum_degree, maximum_degree + 1):
        for order in range(minimum_order, min(degree, maximum_order) + 1):
            if order == 0:
                coefficients.append(K_zonal / (degree ** alpha_zonal))
            else:
                coefficients.append(K_rms / (degree ** alpha_rms))
    return np.array(coefficients)