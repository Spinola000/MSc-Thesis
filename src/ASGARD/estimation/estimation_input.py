"""Estimation Inputs module.

Contains functions to deal with estimation inputs.
"""
from collections.abc import Callable

import numpy as np
from tudatpy.dynamics import parameters_setup
from tudatpy.dynamics.parameters import EstimatableParameterSet
from tudatpy.dynamics.parameters_setup import EstimatableParameterTypes

from ASGARD.data_processing.data_handling import (
    HarmonicBlockIndices,
    OpticalObservationCollectionManager,
)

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
    """A priori RMS of every spherical-harmonic coefficient of a degree/order range.

    Kaula's rule bounds the RMS of the coefficients of degree n by a power law K/n^alpha
    (Kaula, 1966, Theory of Satellite Geodesy), with K = 1e-5 and alpha = 2 for Earth. The
    zonal and the tesseral/sectoral coefficients are given separate constants here because a
    top-shaped body has zonals large enough to dominate a single fit - see McMahon et al.
    (2016), Understanding Kaula's Rule for Small Bodies, LPSC #2129, which forward-models the
    rule for Bennu from its shape rather than transferring Earth's K by the usual
    (g_Earth/g_body)^2 scaling, which gives unusable bounds at this size.

    The constants belong to the reference radius the coefficients are expressed in and cannot
    be converted to another one: re-referencing scales degree n by (R/R')^n, which changes
    alpha rather than K (-2 for Bennu at the volume-equivalent radius against -3.2 at the
    circumscribing sphere, per the same reference).

    Args:
        maximum_degree: Highest degree to generate.
        maximum_order: Highest order to generate; each degree is capped at its own degree.
        K_rms: Kaula constant of the tesseral and sectoral coefficients.
        alpha_rms: Degree exponent of the tesseral and sectoral coefficients.
        K_zonal: Kaula constant of the zonal coefficients.
        alpha_zonal: Degree exponent of the zonal coefficients.
        minimum_degree: Lowest degree to generate.
        minimum_order: Lowest order to generate; 1 skips the zonal coefficients.

    Returns:
        The RMS values in the degree-major order the coefficient blocks use.
    """
    coefficients = []
    for degree in range(minimum_degree, maximum_degree + 1):
        for order in range(minimum_order, min(degree, maximum_order) + 1):
            if order == 0:
                coefficients.append(K_zonal / (degree ** alpha_zonal))
            else:
                coefficients.append(K_rms / (degree ** alpha_rms))
    return np.array(coefficients)


def fit_kaula_rule(
        normalized_cosine_coefficients: np.ndarray,
        normalized_sine_coefficients: np.ndarray,
        *,
        minimum_degree: int = 2,
        maximum_degree: int | None = None,
) -> tuple[float, float, float, float]:
    """Kaula constants of a known field, in the form used by get_kaula_rule_coefficients.

    Fits K/n^alpha by linear least squares on log(value) = log(K) - alpha log(n), separately to
    the magnitude of the zonal coefficient of each degree and to the RMS of its tesseral and
    sectoral coefficients (C and S, order >= 1), as the two sets of constants of
    get_kaula_rule_coefficients. The constants belong to the reference radius of the coefficients.

    Args:
        normalized_cosine_coefficients: Fully normalised C, (degree, order) lower triangle.
        normalized_sine_coefficients: Fully normalised S, same shape.
        minimum_degree: Lowest degree in the fit.
        maximum_degree: Highest degree in the fit, the highest of the arrays when None.

    Returns:
        K_rms, alpha_rms, K_zonal, alpha_zonal.
    """
    if maximum_degree is None:
        maximum_degree = normalized_cosine_coefficients.shape[0] - 1
    degrees = np.arange(minimum_degree, maximum_degree + 1)
    zonal = np.abs(normalized_cosine_coefficients[degrees, 0])
    rms = np.array([
        np.sqrt(np.mean(np.concatenate([
            normalized_cosine_coefficients[n, 1:n + 1], normalized_sine_coefficients[n, 1:n + 1]
        ])**2))
        for n in degrees
    ])
    design_matrix = np.column_stack([np.ones(len(degrees)), -np.log(degrees)])
    (log_K_rms, alpha_rms), *_ = np.linalg.lstsq(design_matrix, np.log(rms), rcond=None)
    (log_K_zonal, alpha_zonal), *_ = np.linalg.lstsq(design_matrix, np.log(zonal), rcond=None)
    return (
        float(np.exp(log_K_rms)), float(alpha_rms),
        float(np.exp(log_K_zonal)), float(alpha_zonal),
    )


def get_kaula_signal_values(
        harmonic_block: HarmonicBlockIndices,
        truth_parameters: np.ndarray,
        K_rms: RealScalar,
        alpha_rms: RealScalar,
        K_zonal: RealScalar,
        alpha_zonal: RealScalar,
) -> np.ndarray:
    """`truth_parameters` with the harmonic-coefficient slots replaced by Kaula RMS values.

    The signal vector of an SNR plot that measures a coefficient against the a priori
    uncertainty of its degree rather than against its true value.

    The constants must be the ones fit for the reference radius `harmonic_block` is expressed
    in. There is no factor that converts them between radii: re-referencing a field scales
    degree n by (R/R')^n, which changes the exponent of the power law rather than its
    constant - McMahon et al. (2016) measure -2 for Bennu at the volume-equivalent radius
    against -3.2 at the circumscribing sphere.

    Args:
        harmonic_block: Position and degree/order range of the coefficients to overwrite.
        truth_parameters: Parameter-sized vector; every slot outside the block is kept.
        K_rms: Kaula constant of the tesseral and sectoral coefficients.
        alpha_rms: Degree exponent of the tesseral and sectoral coefficients.
        K_zonal: Kaula constant of the zonal coefficients.
        alpha_zonal: Degree exponent of the zonal coefficients.
    """
    signal_values = truth_parameters.copy()
    cosine_start = harmonic_block.cosine_start
    cosine_end = cosine_start + harmonic_block.cosine_size
    signal_values[cosine_start:cosine_end] = get_kaula_rule_coefficients(
        maximum_degree=harmonic_block.maximum_degree,
        maximum_order=harmonic_block.maximum_order,
        minimum_degree=harmonic_block.minimum_degree,
        K_zonal=K_zonal,
        K_rms=K_rms,
        alpha_rms=alpha_rms,
        alpha_zonal=alpha_zonal,
    )
    if harmonic_block.sine_start is not None:
        sine_start = harmonic_block.sine_start
        sine_end = sine_start + harmonic_block.sine_size
        signal_values[sine_start:sine_end] = get_kaula_rule_coefficients(
            maximum_degree=harmonic_block.maximum_degree,
            maximum_order=harmonic_block.maximum_order,
            minimum_degree=harmonic_block.minimum_degree,
            minimum_order=1,
            K_zonal=0.0,
            K_rms=K_rms,
            alpha_rms=alpha_rms,
            alpha_zonal=alpha_zonal,
        )
    return signal_values
