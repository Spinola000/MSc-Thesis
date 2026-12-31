"""Module to contain functions and classes for post-processing estimation results

Functions:
    fit_arcs_to_field: Refit every optical arc alone, from starts spread along the line of
        sight, with the gravity field and the observer trajectories held fixed.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from tudatpy.dynamics import parameters_setup, propagation_setup
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.dynamics.propagation_setup.acceleration import AccelerationSettings
from tudatpy.dynamics.propagation_setup.integrator import IntegratorSettings
from tudatpy.estimation import estimation_analysis

from ASGARD.data_processing.data_handling import OpticalObservationCollectionManager


@dataclass(slots=True)
class ArcRangeScanResult:
    """Outcome of `fit_arcs_to_field`, keyed by arc identifier."""
    fitted_states: dict[str, np.ndarray] = field(default_factory=dict)
    ambiguous_arcs: list[str] = field(default_factory=list)
    chi_squared_per_residual: dict[str, float] = field(default_factory=dict)
    fitted_srp_coefficients: dict[str, float] = field(default_factory=dict)
    failed_arcs: list[str] = field(default_factory=list)


def fit_arcs_to_field(
        bodies: SystemOfBodies,
        central_body: str,
        gravity_fields: dict[str, tuple[np.ndarray, np.ndarray]],
        arc_initial_states: dict[str, np.ndarray],
        observation_manager: OpticalObservationCollectionManager,
        acceleration_settings: dict[str, list[AccelerationSettings]],
        integrator_settings: IntegratorSettings,
        *,
        gravitational_parameters: dict[str, float] | None = None,
        bodies_to_estimate_srp: Sequence[str] = (),
        srp_coefficient_guess: float = 1.0,
        srp_coefficient_sigma: float = 0.2,
        range_shifts: Sequence[float] = (-300, -150.0, -100.0, -50.0, -25, 0.0, 25, 50.0, 100.0, 150.0, 300),
        distinct_minimum_distance: float = 15.0,
        ambiguity_threshold: float = 4.0,
        maximum_iterations: int = 15,
        light_time_buffer: float = 1e-4,
        arc_end_margin: float = 400.0,
        arc_end_termination_depth: float = 0.1,
) -> ArcRangeScanResult:
    """Refit each arc on its own from several ranges along the line of sight and keep the best.

    With a single observer the range along the line of sight is set only by the dynamics, and an
    arc can have a second least-squares minimum tens of metres away along it. A joint estimation
    is local and never leaves the basin its start state is in, so each arc is refitted alone
    (its initial state, plus its target's radiation pressure coefficient when estimated) from
    `range_shifts` metres along the observer-to-target line of sight, with everything else
    fixed. The lowest chi-squared, sum(weight * residual**2) over the arc's pixel residuals, is
    kept. An arc is ambiguous when a second minimum further than `distinct_minimum_distance` from
    the best one fits worse by less than `ambiguity_threshold`.

    ATTENTION
    ----------
    The observer trajectories are read from the ephemerides in `bodies`, so they must be the
    ones of the solution the arcs are tested against. After an estimation, tudat leaves the
    trajectories of its last propagation there, not necessarily those of the best iteration;
    constructing an `Estimator` on the final parameter vector re-propagates them.
    `bodies` is modified: the gravity fields (and gravitational parameters) are overwritten with
    the given ones, and each target's ephemeris is left at its last refit.

    Args:
        bodies: System of bodies holding the observers, their cameras and the targets.
        central_body: Body the targets are propagated about.
        gravity_fields: Per body, the (cosine, sine) normalised coefficient matrices to hold
            fixed, at the full size of the body's gravity field model.
        arc_initial_states: Per arc identifier, the state to start from (joint-solution or IOD
            state) at the arc start time minus `light_time_buffer`. Arcs removed from
            `observation_manager` are allowed; their observations come from its original
            collection.
        observation_manager: Manager holding the arcs and their weighted observations; the
            pixel observation models are built from its camera links.
        acceleration_settings: Accelerations acting on a target, keyed by exerting body.
        integrator_settings: Integrator for a single target arc.
        gravitational_parameters: Per body, gravitational parameter to hold fixed. None keeps
            the values in `bodies`.
        bodies_to_estimate_srp: Targets whose radiation pressure coefficient is estimated with
            the arc state, starting at `srp_coefficient_guess` with a priori sigma
            `srp_coefficient_sigma`.
        range_shifts: Offsets [m] along the line of sight applied to the start position.
        distinct_minimum_distance: Distance [m] beyond which two minima count as different.
        ambiguity_threshold: Chi-squared margin below which a second minimum makes the arc
            ambiguous (9 is a 3-sigma preference for one parameter).
        maximum_iterations: Iterations per refit.
        light_time_buffer: Offset [s] between the arc's first observation and its initial time,
            as used when the arcs were propagated.

    Returns:
        Best-fit state per arc, the ambiguous arcs, chi-squared per residual of the best fit
        (about 1 at the noise level), the fitted radiation pressure coefficients, and the arcs
        for which no start could be fitted.
    """
    for body_name, (cosine_coefficients, sine_coefficients) in gravity_fields.items():
        gravity_field = bodies.get(body_name).gravity_field_model
        gravity_field.cosine_coefficients = cosine_coefficients
        gravity_field.sine_coefficients = sine_coefficients
    for body_name, gravitational_parameter in (gravitational_parameters or {}).items():
        bodies.get(body_name).gravity_field_model.gravitational_parameter = gravitational_parameter

    full_arcs = observation_manager.full_arc_dict
    current_arcs = observation_manager.arc_dict
    source_manager = (
        observation_manager
        if all(arc_id in current_arcs for arc_id in arc_initial_states)
        else observation_manager.original_manager
    )
    observation_settings = source_manager.pixel_observation_settings
    state_prior = [1e3**-2]*3 + [1.0**-2]*3

    result = ArcRangeScanResult()
    for arc_id, arc_initial_state in arc_initial_states.items():
        arc = full_arcs[arc_id]
        target = arc.observed_body
        initial_time = arc.arc_start_time - light_time_buffer
        arc_collection = source_manager.get_single_arc_observation_collection(arc)
        weights = np.asarray(arc_collection.concatenated_weights)
        observer_position = np.asarray(
            bodies.get(arc.observer_list[0][0]).state_in_base_frame_from_ephemeris(initial_time)
        )[:3]
        line_of_sight = np.asarray(arc_initial_state[:3]) - observer_position
        line_of_sight /= np.linalg.norm(line_of_sight)
        estimate_srp = target in bodies_to_estimate_srp
        # Past the last observation, as in create_optical_arcs_propagator
        termination_settings = propagation_setup.propagator.hybrid_termination(
            [
                propagation_setup.propagator.time_termination(arc.arc_end_time + arc_end_margin),
                propagation_setup.propagator.hybrid_termination(
                    [
                        propagation_setup.propagator.time_termination(arc.arc_end_time),
                        propagation_setup.propagator.dependent_variable_termination(
                            dependent_variable_settings=(
                                propagation_setup.dependent_variable.relative_distance(
                                    central_body, target
                                )
                            ),
                            limit_value=bodies.get(central_body).shape_model.average_radius
                            * (1.0 - arc_end_termination_depth),
                            use_as_lower_limit=True,
                        ),
                    ],
                    fulfill_single_condition=False,
                ),
            ],
            fulfill_single_condition=True,
        ) if arc_end_margin > 0.0 else propagation_setup.propagator.time_termination(
            arc.arc_end_time
        )

        minima = []
        for shift in range_shifts:
            start = np.array(arc_initial_state, dtype=float)
            start[:3] += shift * line_of_sight
            # One-arc multi-arc: the target's ephemeris in bodies is multi-arc, which a
            # single-arc propagation of the same body rejects.
            propagator_settings = propagation_setup.propagator.multi_arc([
                propagation_setup.propagator.translational(
                    central_bodies=[central_body],
                    acceleration_models=propagation_setup.create_acceleration_models(
                        bodies, {target: acceleration_settings}, [target], [central_body]
                    ),
                    bodies_to_integrate=[target],
                    initial_states=start,
                    initial_time=initial_time,
                    integrator_settings=integrator_settings,
                    termination_settings=termination_settings,
                    propagator=propagation_setup.propagator.cowell,
                )
            ])
            parameter_settings = parameters_setup.initial_states(propagator_settings, bodies)
            if estimate_srp:
                parameter_settings += [parameters_setup.radiation_pressure_coefficient(target)]
            parameter_set = parameters_setup.create_parameter_set(parameter_settings, bodies)
            if estimate_srp:
                parameter_vector = parameter_set.parameter_vector
                parameter_vector[6] = srp_coefficient_guess
                parameter_set.parameter_vector = parameter_vector

            estimation_input = estimation_analysis.EstimationInput(
                arc_collection,
                convergence_checker=estimation_analysis.estimation_convergence_checker(
                    maximum_iterations=maximum_iterations,
                ),
                inverse_apriori_covariance=np.diag(
                    state_prior + ([srp_coefficient_sigma**-2] if estimate_srp else [])
                ),
            )
            estimation_input.define_estimation_settings(
                reintegrate_variational_equations=True,
                print_output_to_terminal=False,
            )
            # A start that puts the target behind the camera or breaks the light-time solution
            # makes tudat throw; it is just not a minimum.
            try:
                output = estimation_analysis.Estimator(
                    bodies,
                    estimated_parameters=parameter_set,
                    observation_settings=observation_settings,
                    propagator_settings=propagator_settings,
                ).perform_estimation(estimation_input)
            except RuntimeError:
                continue
            residuals = np.asarray(output.residual_history)[:, output.best_iteration]
            final_parameters = np.asarray(output.final_parameters)
            minima.append((
                float(np.sum(weights * residuals**2)),
                final_parameters[:6],
                float(final_parameters[6]) if estimate_srp else None,
            ))

        if not minima:
            result.failed_arcs.append(arc_id)
            continue
        minima.sort(key=lambda minimum: minimum[0])
        best_chi_squared, best_state, best_srp_coefficient = minima[0]
        distinct_minima = [
            minimum for minimum in minima[1:]
            if np.linalg.norm(minimum[1][:3] - best_state[:3]) > distinct_minimum_distance
        ]
        if distinct_minima and distinct_minima[0][0] - best_chi_squared < ambiguity_threshold:
            result.ambiguous_arcs.append(arc_id)
        result.fitted_states[arc_id] = best_state
        result.chi_squared_per_residual[arc_id] = best_chi_squared / weights.size
        if best_srp_coefficient is not None:
            result.fitted_srp_coefficients[arc_id] = best_srp_coefficient
    return result
