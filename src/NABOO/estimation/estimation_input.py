"""Estimation Inputs module.

Contains functions to deal with estimation inputs.
"""
from collections.abc import Callable

import numpy as np
from tudatpy.dynamics import parameters_setup
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics.parameters_setup import EstimatableParameterTypes

from NABOO.data_processing.data_handling import OpticalObservationCollectionManager

RealScalar = float | int

def set_arc_initial_states_to_IOD_values(
        parameter_set: EstimatableParameterSet,
        optical_observations_manager: OpticalObservationCollectionManager,
        IOD_results: dict[str, np.ndarray],
) -> None:
    """Set arc initial states to IOD values.

    Args:
        parameter_set: The parameter set containing the arc initial states.
        IOD_results: The IOD results containing the estimated initial states.
    """
    parameter_vector = parameter_set.parameter_vector
    for arc_id, arc in optical_observations_manager.arc_dict.items():
        target = arc.observed_body
        arc_initial_state_indices = parameter_set.indices_for_parameter_type((
            parameters_setup.EstimatableParameterTypes.arc_wise_initial_body_state_type,
            (target, "")
        ))
        try:
            start_index, full_block_size = arc_initial_state_indices[0]
            i = (optical_observations_manager.get_arc_probe_index(arc))
            if i*6 >= full_block_size:
                raise ValueError(
                    f"More arcs than initial state for {target}: "
                    f"expected {full_block_size//6}, already at {i}."
                )
            parameter_vector[start_index + i*6:start_index + i*6 + 6] = IOD_results[arc_id]
        except (IndexError, KeyError):
            raise ValueError(
                f"No arc initial state found for target {target} in parameter set."
            )
    parameter_set.parameter_vector = parameter_vector

def set_gravitational_parameter_to_value(
    parameter_set: EstimatableParameterSet,
    body_name: str,
    value: RealScalar,
) -> None:
    """Set gravitational parameter to a given value.

    Args:
        parameter_set: The parameter set containing the gravitational parameter.
        body_name: The name of the body for which the gravitational parameter is to be set.
        value: The value to which the gravitational parameter is to be set.
    """
    parameter_vector = parameter_set.parameter_vector
    gravitational_parameter_indices = parameter_set.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.gravitational_parameter_type,
        (body_name, "")
    ))
    if not gravitational_parameter_indices:
        raise ValueError(f"No gravitational parameter found for body {body_name} in parameter set.")
    grav_index, _ = gravitational_parameter_indices[0]

    parameter_vector[grav_index] = value
    parameter_set.parameter_vector = parameter_vector

def set_spherical_harmonic_coefficients_to_zero(
        parameter_set: EstimatableParameterSet,
        body_name: str,
) -> None:
    """Set spherical harmonic coefficients to zero for a given parameter type.

    Args:
        parameter_set: The parameter set containing the spherical harmonic coefficients.
        parameter_type: The type of the spherical harmonic coefficients to be set to zero.
    """
    parameter_vector = parameter_set.parameter_vector

    cosine_indices = parameter_set.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_cosine_coefficient_block_type,
        (body_name, "")
    ))
    if cosine_indices:
        for start_index, block_size in cosine_indices:
            parameter_vector[start_index:start_index + block_size] = 0.0

    sine_indices = parameter_set.indices_for_parameter_type((
        parameters_setup.EstimatableParameterTypes.spherical_harmonics_sine_coefficient_block_type,
        (body_name, "")
    ))
    if sine_indices:
        for start_index, block_size in sine_indices:
            parameter_vector[start_index:start_index + block_size] = 0.0

    parameter_set.parameter_vector = parameter_vector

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