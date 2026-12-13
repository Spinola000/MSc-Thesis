"""Initial Orbit Determination (IOD)

This module contains functions for performing initial orbit determination (IOD)
"""
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from scipy.optimize import least_squares  # type: ignore[import-untyped]
from scipy.sparse import lil_matrix  # type: ignore[import-untyped]
from tudatpy.astro.element_conversion import cartesian_to_keplerian, keplerian_to_cartesian
from tudatpy.astro.two_body_dynamics import LambertTargeterIzzo, propagate_kepler_orbit
from tudatpy.dynamics import (
    environment,
    environment_setup,
    parameters_setup,
    propagation_setup,
    simulator,
)
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.estimation import estimation_analysis, observable_models_setup, observations
from tudatpy.estimation.observations import ObservationCollection, observations_processing

from ASGARD.data_processing.data_handling import OpticalObservationCollectionManager
from ASGARD.estimation.estimation_input import (
    get_inverse_apriori_covariance_matrix,
    get_kaula_rule_coefficients,
)

# Epoch-comparison epsilon [s], far below the observation cadence. Groups observations that
# two observers take at the same instant, and deduplicates shared epochs.
EPOCH_TOLERANCE = 1e-6

# A line of sight bounds the range at the body's near side only when it passes at least this
# fraction of the surface radius inside the limb (1.2 m for Bennu). A grazing line can clip the
# disc through the observer ephemeris error while the probe is just behind the limb, but a wider
# margin (1% and up tested) frees grazing arcs whose probe is in front, and those then fit a
# wrong range at a lower RMS.
LIMB_MARGIN_FRACTION = 0.005


class ProbeBehindCamera(Exception):
    """A trial trajectory places the probe behind an observer's camera (z <= 0)."""

@dataclass
class ObserverIODResult:
    """Data class to hold the results of the gravitational parameter IOD process."""
    estimated_gravitational_parameter: float
    formal_error_gravitational_parameter: float
    initial_state_estimate: np.ndarray
    initial_state_formal_errors: np.ndarray
    observers_ephemeris: dict[str, environment.Ephemeris]

def estimate_gravitational_parameter_and_observer_states(
    simulated_observations: ObservationCollection,
    initial_states_guess: np.ndarray,
    initial_guess: float,
    *,
    noise_level_cartesian: float | None = None,
    frame_orientation: str = "J2000",
    integrator_type: propagation_setup.integrator.CoefficientSets = propagation_setup.integrator.rk_4,
    time_step: float = 100,
    central_body_ephemeris: environment.Ephemeris = None,
    central_body_name: str = "CentralBody",
    final_time: float | None = None,
) -> ObserverIODResult:
    """Estimate the gravitational parameter of a central body from observations.

    Args:
        simulated_observations: Observation collection with position measurements
        initial_states_guess: Initial state guess for the first observer (6 elements)
        initial_guess: Initial guess for the gravitational parameter
        noise_level_cartesian: Noise level in cartesian coordinates. If provided,
            weighting is applied to observations. If None, assumes weighting is already applied.
        frame_orientation: Reference frame orientation (default "J2000")
        integrator_type: Integrator type to use (default rk_4)
        time_step: Integration time step in seconds (default 100)
        central_body_ephemeris: Ephemeris of the central body. If None, a default ephemeris is used.
        final_time: Propagate the observers at least up to this epoch, so the returned
            ephemerides also cover observations of other types past the last position one.

    Returns:
        ObserverIODResult with the estimated gravitational parameter, its formal
        error, the observers' initial state estimates and formal errors, and their ephemerides.
    """
    cartesian_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.position_observable_type
    )
    observation_sets = list(simulated_observations.get_single_observation_sets(cartesian_parser))
    observation_sets = [
        obs_set for obs_set in observation_sets
        if obs_set.observable_type == observable_models_setup.model_settings.position_observable_type
    ]

    # Collect all observation times and create body names
    all_observation_times = []
    observer_names = []
    link_definitions = []

    for i, obs_set in enumerate(observation_sets):
        observer_name = obs_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.observed_body
        ).body_name
        observer_names.append(observer_name)
        link_definitions.append(obs_set.link_definition)

        obs_times = np.array([obs_time.to_float() for obs_time in obs_set.observation_times])
        all_observation_times.extend(obs_times)

    all_observation_times = np.array(all_observation_times)
    t_init = np.min(all_observation_times)
    t_final = np.max(all_observation_times)
    if final_time is not None:
        t_final = max(t_final, final_time)

    body_settings = environment_setup.get_default_body_settings(
        ["Sun"],
        central_body_name,
        frame_orientation,
    )

    body_settings.add_empty_settings(central_body_name)
    central_body_settings = body_settings.get(central_body_name)
    central_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.central(initial_guess)
    )
    central_body_settings.ephemeris_settings = environment_setup.ephemeris.constant(np.zeros(6), frame_orientation = frame_orientation)

    # Create a body for each observer
    for observer_name in observer_names:
        body_settings.add_empty_settings(observer_name)

    bodies = environment_setup.create_system_of_bodies(body_settings)

    acceleration_settings = {
        central_body_name: [propagation_setup.acceleration.point_mass_gravity()],
    }

    if central_body_ephemeris is not None:
        bodies.get(central_body_name).ephemeris = central_body_ephemeris
        acceleration_settings["Sun"] = [propagation_setup.acceleration.point_mass_gravity()]

    acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        {observer_name: acceleration_settings for observer_name in observer_names},
        bodies_to_propagate=observer_names,
        central_bodies=[central_body_name] * len(observer_names),
    )

    integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
        time_step, integrator_type
    )

    termination_settings = propagation_setup.propagator.time_termination(t_final)

    propagator_settings = propagation_setup.propagator.translational(
        central_bodies=[central_body_name] * len(observer_names),
        acceleration_models=acceleration_models,
        bodies_to_integrate=observer_names,
        initial_states=initial_states_guess,
        initial_time=t_init,
        integrator_settings=integrator_settings,
        termination_settings=termination_settings,
        propagator=propagation_setup.propagator.cowell,
    )

    parameter_settings = parameters_setup.initial_states(propagator_settings, bodies)
    parameter_settings += [parameters_setup.gravitational_parameter(central_body_name)]
    parameters_to_estimate = parameters_setup.create_parameter_set(
        parameter_settings, bodies
    )

    if noise_level_cartesian is not None:
        simulated_observations.set_constant_weight(1 / noise_level_cartesian**2)

    # Filter observations to only cartesian position type
    simulated_observations = observations.create_new_observation_collection(
        simulated_observations,
        observation_parser=cartesian_parser,
    )

    observation_settings = [
        observable_models_setup.model_settings.cartesian_position(link_ends=link_def)
        for link_def in link_definitions
    ]

    estimator = estimation_analysis.Estimator(
        bodies,
        parameters_to_estimate,
        observation_settings,
        propagator_settings,
    )

    minimum_residual_change = (
        noise_level_cartesian * 1e-2
        if noise_level_cartesian is not None
        else 1e-6
    )

    convergence_checker = estimation_analysis.estimation_convergence_checker(
        maximum_iterations=20,
        number_of_iterations_without_improvement=3,
        minimum_residual_change=minimum_residual_change,
    )

    estimation_input = estimation_analysis.EstimationInput(
        simulated_observations,
        convergence_checker=convergence_checker,
    )

    estimation_input.define_estimation_settings(
        reintegrate_variational_equations=True,
        save_state_history_per_iteration=False,
    )

    estimation_output = estimator.perform_estimation(estimation_input)

    grav_param_index = parameters_to_estimate.indices_for_parameter_type(
        (
            parameters_setup.EstimatableParameterTypes.gravitational_parameter_type,
            (central_body_name, ""),
        )
    )[0][0]

    estimated_grav_param = parameters_to_estimate.parameter_vector[grav_param_index]
    formal_error_grav = estimation_output.formal_errors[grav_param_index]
    initial_state_estimate = parameters_to_estimate.parameter_vector[:-1]
    initial_state_formal_errors = estimation_output.formal_errors[:-1]

    observers_ephemeris = {
        observer_name: bodies.get(observer_name).ephemeris
        for observer_name in observer_names
    }

    return ObserverIODResult(
        estimated_gravitational_parameter=estimated_grav_param,
        formal_error_gravitational_parameter=formal_error_grav,
        initial_state_estimate=initial_state_estimate,
        initial_state_formal_errors=initial_state_formal_errors,
        observers_ephemeris=observers_ephemeris,
    )

def IOD_laplace(
        simulated_observations: ObservationCollection,
        bodies: SystemOfBodies,
        gravitational_parameter: float,
        surface_radius: float,
) -> dict[str, np.ndarray]:
    """Perform Initial Orbit Determination (IOD) using Laplace's method.

    Args:
        simulated_observations: Collection of simulated observations for IOD

    Returns:
        Dictionary containing estimated cartesian states and their formal errors
    """
    pixel_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
    )
    initial_states_per_probe = {}
    for observation_set in simulated_observations.get_single_observation_sets(pixel_parser):
        observer_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).body_name
        camera_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).station_name
        camera = bodies.get(observer_name).system_models.get_camera(camera_name)
        rotation_model = bodies.get(observer_name).rotation_model
        ephemeris = bodies.get(observer_name).ephemeris
        probe_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        observations_values = np.array(observation_set.list_of_observations)

        t1 = observation_set.observation_times[0].to_float() - observation_set.observation_times[5].to_float()
        t3 = observation_set.observation_times[10].to_float() - observation_set.observation_times[5].to_float()

        pixel_lines = np.concatenate([
                (observations_values - camera.optical_center) @ np.linalg.inv(camera.focal_lengths),
                np.ones((observations_values.shape[0], 1))
        ], axis=1)
        pixel_lines = pixel_lines/np.linalg.norm(pixel_lines, axis=1).reshape(-1, 1)
        for i, pixel_line in enumerate(pixel_lines):
            body_fixed_to_inertial = rotation_model.body_fixed_to_inertial_rotation(
                observation_set.observation_times[i]
            )
            camera_to_body_fixed = camera.rotation_from_body_fixed_to_camera_frame.T
            
            pixel_lines[i] = body_fixed_to_inertial @ camera_to_body_fixed @ pixel_line
            if i == 2: # Only want 3 observations
                break
        line_of_sight = pixel_lines[5]
        line_of_sight_dot = -t3/(t1*(t1 - t3))*pixel_lines[0] + (- t3 - t1)/(t1*t3)*pixel_lines[5] - t1/(t3*(t3 - t1))*pixel_lines[10]
        line_of_sight_ddot = 2/(t1*(t1 - t3))*pixel_lines[0] + 2/(t1*t3)*pixel_lines[5] + 2/(t3*(t3 - t1))*pixel_lines[10]

        r_o = ephemeris.cartesian_position(observation_set.observation_times[5])
        r_o_dot = ephemeris.cartesian_velocity(observation_set.observation_times[5])
        
        r_o_ddot = -gravitational_parameter * r_o / np.linalg.norm(r_o)**3
        
        r = surface_radius
        for _ in range(10):
            A = np.concatenate([
                (line_of_sight_ddot + (gravitational_parameter / r**3) * line_of_sight).reshape(-1, 1),
                2 * line_of_sight_dot.reshape(-1, 1),
                line_of_sight.reshape(-1, 1)
            ], axis=1)
            
            # Vector b remains the same
            b = -(r_o_ddot + (gravitational_parameter * r_o / r**3)).reshape(-1, 1)
            
            # Solve the linear system
            ros = np.linalg.solve(A, b).flatten() # Flatten to make 1D indexing clean
            rho = ros[0]
            rho_dot = ros[1]
            r_vec = r_o + rho * line_of_sight
            r = np.linalg.norm(r_vec)
            v = r_o_dot + rho_dot * line_of_sight + rho * line_of_sight_dot
        initial_states_per_probe[probe_name] = np.concatenate([r_vec, v])
    return initial_states_per_probe

def is_in_eclipse(source_position: np.ndarray, target_position: np.ndarray, central_body_radius: float) -> bool:
    """Check if the line of sight from source to target intersects the central body.

    Args:
        source_position: Position of the source (observer)
        target_position: Position of the target (probe)
        central_body_radius: Radius of the central body

    Returns:
        True if the line of sight intersects the central body, False otherwise.
    """
    line_of_sight = target_position - source_position
    line_of_sight_norm = np.linalg.norm(line_of_sight)
    line_of_sight_unit = line_of_sight / line_of_sight_norm

    # Vector from source to the closest point on the line to the central body
    t = -np.dot(source_position, line_of_sight_unit)
    closest_point = source_position + t * line_of_sight_unit

    # Check if the closest point is within the central body's radius
    return (
        np.linalg.norm(closest_point) < central_body_radius and
        np.dot(source_position, target_position) < 0
    )

@dataclass(slots = True)
class IOD_Result:
    """Data class to hold the results of the IOD process.

    Every state is at the arc's first observation. `final_states_N_Good_per_arc` is the
    two-range (first and last observation) Gooding state, `patched_lambert_states_per_arc` the
    patched-Lambert state (ranges at every knot; only arcs where that fit ran and succeeded),
    and `initial_states_per_arc` the refined state, from whichever candidate
    `refinement_candidate_per_arc` names ("Gooding" or "patched Lambert").
    `refined_states_per_candidate_per_arc` keeps the refined state from every candidate whose
    refinement succeeded, kept or not.
    """
    initial_times_per_arc: dict[str, float] = field(default_factory=dict)
    initial_states_per_arc: dict[str, np.ndarray] = field(default_factory=dict)
    final_states_N_Good_per_arc: dict[str, np.ndarray] = field(default_factory=dict)
    patched_lambert_states_per_arc: dict[str, np.ndarray] = field(default_factory=dict)
    refinement_candidate_per_arc: dict[str, str] = field(default_factory=dict)
    refined_rms_per_candidate_per_arc: dict[str, dict[str, float]] = field(default_factory=dict)
    refined_states_per_candidate_per_arc: dict[str, dict[str, np.ndarray]] = field(
        default_factory=dict
    )
    residuals_std_per_arc: dict[str, float] = field(default_factory=dict)
    state_std_per_arc: dict[str, np.ndarray] = field(default_factory=dict)
    percentage_of_eclipse_per_arc: dict[str, float] = field(default_factory=dict)
    gooding_residuals_per_arc: dict[str, float] = field(default_factory=dict)


def pixels_to_inertial_lines_of_sight(
    pixel_values: np.ndarray,
    times: np.ndarray,
    camera,
    rotation_model,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pixel coordinates to inertial line-of-sight unit vectors.

    Args:
        pixel_values: (n, 2) pixel coordinates.
        times: (n,) observation epochs [s], one per measurement.
        camera: Observer camera model (optical centre, focal lengths, mounting).
        rotation_model: Rotation model of the body the camera's frame is fixed to.

    Returns:
        A tuple ``(lines_of_sight, inertial_to_camera)`` where ``lines_of_sight`` is an
        (n, 3) array of inertial unit vectors from observer to target, and
        ``inertial_to_camera`` is an (n, 3, 3) stack rotating the inertial frame into the
        camera frame at each epoch, ready to project a candidate position back to pixels.
    """
    camera_to_body_fixed = camera.rotation_from_body_fixed_to_camera_frame.T
    camera_lines = np.concatenate([
        (pixel_values - camera.optical_center) @ np.linalg.inv(camera.focal_lengths),
        np.ones((pixel_values.shape[0], 1)),
    ], axis=1)
    camera_lines /= np.linalg.norm(camera_lines, axis=1).reshape(-1, 1)

    lines_of_sight = np.empty_like(camera_lines)
    inertial_to_camera = np.empty((times.size, 3, 3))
    for i, camera_line in enumerate(camera_lines):
        body_fixed_to_inertial = rotation_model.body_fixed_to_inertial_rotation(times[i])
        body_fixed_to_camera = body_fixed_to_inertial @ camera_to_body_fixed
        lines_of_sight[i] = body_fixed_to_camera @ camera_line
        inertial_to_camera[i] = body_fixed_to_camera.T
    return lines_of_sight, inertial_to_camera


def triangulate_lines_of_sight(
    directions: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray | None, float]:
    """Least-squares point minimising the summed squared distance to N lines.

    Solves ``A x = b`` with ``A = sum(I - d_i d_i^T)`` and ``b = sum((I - d_i d_i^T) p_i)``
    for unit directions ``d_i`` through points ``p_i`` -- a plain linear least-squares fit,
    since each ``I - d_i d_i^T`` projects onto the plane perpendicular to a line.

    Args:
        directions: (N, 3) unit line-of-sight vectors.
        positions: (N, 3) a point on each line (the observer position).

    Returns:
        A tuple ``(point, min_eigenvalue)``. ``point`` is the (3,) least-squares
        intersection, or None when ``A`` is rank-deficient (near-parallel lines).
        ``min_eigenvalue`` is the smallest eigenvalue of ``A``; it is ``1 - cos(theta)``
        for two rays at parallax ``theta`` and governs the depth conditioning.
    """
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    normal_matrix = projectors.sum(axis=0)
    rhs = np.einsum("nij,nj->i", projectors, positions)
    min_eigenvalue = float(np.linalg.eigvalsh(normal_matrix)[0])
    if min_eigenvalue <= 1e-10:
        return None, min_eigenvalue
    return np.linalg.solve(normal_matrix, rhs), min_eigenvalue


def triangulation_depth_sigma(
    point: np.ndarray,
    positions: np.ndarray,
    sigma_angular: float,
    min_eigenvalue: float,
) -> float:
    """1-sigma position uncertainty [m] of a triangulated point on its weakest axis.

    The normal-equation covariance is ``sigma_perp^2 A^-1`` with ``sigma_perp = sigma_ang
    * range``, so the worst-constrained (depth) axis carries ``sigma_ang * range /
    sqrt(min_eigenvalue)``. For two rays this reduces to ``sigma_ang * range /
    sqrt(1 - cos(theta)) ~= sqrt(2) * sigma_ang * range / sin(theta)``.
    """
    max_range = float(np.max(np.linalg.norm(point - positions, axis=1)))
    return sigma_angular * max_range / np.sqrt(min_eigenvalue)


def patched_lambert_initial_state(
    observations: dict[str, np.ndarray],
    gravitational_parameter: float,
    surface_radius: float,
    segment_length: float,
    sigma_dv: float,
    pixel_noise: float | np.ndarray,
) -> np.ndarray | None:
    """Departure state at the first observation from a patched-Lambert range fit.

    Ranges are estimated at knots roughly every `segment_length` along the arc, with one
    Keplerian Lambert arc between consecutive knots, so the Kepler model only has to hold
    over one segment. The velocity jump at every interior knot enters the fit as a
    residual with 1-sigma `sigma_dv`; without it the segments decouple and the ranges drift.
    Every knot epoch that several observers share is triangulated, and the fit is redone with
    the triangulated range as a prior on that knot, weighted against the first fit's
    normalised pixel RMS, since model error rather than noise sets it.

    Args:
        observations: Time-sorted per-observation arrays: `times` (n,), `pixels` (n, 2),
            `lines` (n, 3) inertial unit lines of sight, `inertial_to_camera` (n, 3, 3),
            `positions` (n, 3) observer positions, `focal_lengths` (n, 2, 2) and
            `optical_centers` (n, 2).
        gravitational_parameter: Gravitational parameter of the central body.
        surface_radius: Radius of the central body, for the range seeds and bounds.
        segment_length: Target knot spacing [s]. A tail shorter than half of it is merged.
        sigma_dv: 1-sigma velocity discontinuity at a knot [m/s].
        pixel_noise: 1-sigma pixel noise [px], weighting the pixel residuals; one value, or
            one per observation (n,).

    Returns:
        The (6,) state at the first observation, or None if the fit fails.
    """
    times = observations["times"]
    n_obs = times.size
    knots = [0] + [
        int(np.searchsorted(times, t))
        for t in np.arange(times[0], times[-1], segment_length)[1:]
    ] + [n_obs - 1]
    knots = np.unique(knots)
    if knots.size > 2 and times[knots[-1]] - times[knots[-2]] < 0.5 * segment_length:
        knots = np.delete(knots, -2)
    n_segments = knots.size - 1
    segment_of = np.clip(np.searchsorted(knots, np.arange(n_obs), "right") - 1, 0, n_segments - 1)
    knot_positions = observations["positions"][knots]
    knot_lines = observations["lines"][knots]

    # Seed and bound each knot range like the two-range solve: near-side body intersection
    position_norms = np.linalg.norm(knot_positions, axis=1)
    cos_alpha = np.einsum("ij,ij->i", knot_lines, -knot_positions) / position_norms
    off_disc = surface_radius**2 - position_norms**2 * (1 - cos_alpha**2)
    rho_seed = position_norms * cos_alpha - np.sqrt(np.maximum(0, off_disc))
    upper = np.where(
        off_disc >= surface_radius**2 * (1 - (1 - LIMB_MARGIN_FRACTION) ** 2), rho_seed, 1e5
    )
    lower = np.ones(knots.size)
    rho_seed = np.clip(rho_seed, lower + 1e-3, upper - 1e-3)

    prior_knots, prior_ranges, prior_sigmas = [], [], []
    noise_per_observation = np.broadcast_to(pixel_noise, n_obs)
    for j, k in enumerate(knots):
        shared = np.flatnonzero(np.abs(times - times[k]) <= EPOCH_TOLERANCE)
        if shared.size < 2:
            continue
        point, min_eigenvalue = triangulate_lines_of_sight(
            observations["lines"][shared], observations["positions"][shared]
        )
        if point is None or np.linalg.norm(point) <= surface_radius:
            continue
        sigma_angular = np.max(noise_per_observation[shared] / np.min(
            np.diagonal(observations["focal_lengths"][shared], axis1=1, axis2=2), axis=1
        ))
        prior_knots.append(j)
        prior_ranges.append((point - knot_positions[j]) @ knot_lines[j])
        prior_sigmas.append(triangulation_depth_sigma(
            point, observations["positions"][shared], sigma_angular, min_eigenvalue
        ))
    prior_knots = np.array(prior_knots, dtype=int)
    prior_ranges = np.array(prior_ranges)
    prior_sigmas = np.array(prior_sigmas)
    prior_scale = 0.0  # zero keeps the priors out of the first fit

    def lambert_segments(rho):
        endpoints = knot_positions + rho[:, None] * knot_lines
        segments = []
        for j in range(n_segments):
            lambert = LambertTargeterIzzo(
                departure_position=endpoints[j],
                arrival_position=endpoints[j + 1],
                time_of_flight=times[knots[j + 1]] - times[knots[j]],
                gravitational_parameter=gravitational_parameter,
                is_retrograde=np.cross(endpoints[j], endpoints[j + 1])[2] < 0,
                tolerance=1e-12,
            )
            segments.append((
                endpoints[j],
                np.array(lambert.get_departure_velocity()),
                np.array(lambert.get_arrival_velocity()),
            ))
        return segments

    n_residuals = 2 * n_obs + 3 * (n_segments - 1) + prior_knots.size

    def residuals(rho):
        try:
            segments = lambert_segments(rho)
        except RuntimeError:
            return np.full(n_residuals, 1e3)
        pixel_residuals = np.full((n_obs, 2), 50.0)
        for j, (position, velocity, _) in enumerate(segments):
            kepler_elements = cartesian_to_keplerian(
                np.concatenate([position, velocity]), gravitational_parameter
            )
            for k in np.flatnonzero(segment_of == j):
                state = keplerian_to_cartesian(
                    propagate_kepler_orbit(
                        kepler_elements, times[k] - times[knots[j]], gravitational_parameter
                    ),
                    gravitational_parameter,
                )
                relative_position = observations["inertial_to_camera"][k] @ (
                    state[:3] - observations["positions"][k]
                )
                if relative_position[2] <= 0:
                    continue  # behind the camera: keep the flat penalty
                projection = relative_position[:2] / relative_position[2]
                pixel_residuals[k] = (
                    observations["focal_lengths"][k] @ projection
                    + observations["optical_centers"][k] - observations["pixels"][k]
                )
        kinks = [segments[j][2] - segments[j + 1][1] for j in range(n_segments - 1)]
        stacked = np.concatenate(
            [(pixel_residuals / np.reshape(pixel_noise, (-1, 1))).ravel()]
            + [np.ravel(kinks) / sigma_dv]
            + [prior_scale * (rho[prior_knots] - prior_ranges) / prior_sigmas]
        )
        return stacked if np.all(np.isfinite(stacked)) else np.full(n_residuals, 1e3)

    # Each observation sees its segment's two knots; each kink its three neighbouring knots
    sparsity = lil_matrix((n_residuals, knots.size), dtype=int)
    for k in range(n_obs):
        sparsity[2 * k: 2 * k + 2, segment_of[k]: segment_of[k] + 2] = 1
    for j in range(n_segments - 1):
        sparsity[2 * n_obs + 3 * j: 2 * n_obs + 3 * j + 3, j: j + 3] = 1
    for i, j in enumerate(prior_knots):
        sparsity[2 * n_obs + 3 * (n_segments - 1) + i, j] = 1

    fit = partial(
        least_squares, residuals, bounds=(lower, upper), method="trf", jac_sparsity=sparsity,
        x_scale=10.0, diff_step=2.5e-5, xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=300,
    )
    try:
        solution = fit(rho_seed)
        if prior_knots.size:
            prior_scale = max(1.0, np.sqrt(np.mean(solution.fun[:2 * n_obs] ** 2)))
            prior_seed = solution.x.copy()
            prior_seed[prior_knots] = np.clip(
                prior_ranges, lower[prior_knots] + 1e-3, upper[prior_knots] - 1e-3
            )
            solution = fit(prior_seed)
        position, velocity, _ = lambert_segments(solution.x)[0]
    except (RuntimeError, ValueError):
        return None
    return np.concatenate([position, velocity])


def gooding_pixel_residuals(
    endpoints: np.ndarray,
    is_retrograde: bool,
    initial_time: float,
    final_time: float,
    observations_per_observer: dict[str, dict[str, np.ndarray]],
    cameras: dict,
    gravitational_parameter: float,
    surface_radius: float,
    skipped_observations: set[tuple[str, int]],
    enable_occlusion_penalty: bool = False,
    occlusion_penalty_weight: float = 100.0,
    pixel_scale_per_observer: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Departure state at the initial anchor and the stacked pixel residuals of the Lambert
    arc between two anchor positions, the cost `IOD_N_Gooding` minimises over the ranges.

    Args:
        endpoints: (2, 3) anchor positions at `initial_time` and `final_time`.
        is_retrograde: Lambert branch.
        initial_time, final_time: Anchor epochs [s].
        observations_per_observer: Per observer, the in-window `times` (n,), `pixels` (n, 2),
            `positions` (n, 3) and `inertial_to_camera` (n, 3, 3).
        cameras: Per observer, an object with `focal_lengths` and `optical_center`.
        gravitational_parameter: Gravitational parameter of the central body.
        surface_radius: Radius of the central body, for the occlusion penalty.
        skipped_observations: (observer, index) pairs left out of the residuals: an anchor
            placed on its own line of sight reprojects onto it, so its residual is zero.
        enable_occlusion_penalty, occlusion_penalty_weight: See `IOD_N_Gooding`.
        pixel_scale_per_observer: Per observer, a factor on its pixel residuals (before the
            occlusion penalty), to weight noisier cameras down. None (default) leaves all at 1.

    Raises:
        ProbeBehindCamera: If the arc puts the probe behind a camera.
    """
    lambert = LambertTargeterIzzo(
        departure_position=endpoints[0],
        arrival_position=endpoints[1],
        time_of_flight=final_time - initial_time,
        gravitational_parameter=gravitational_parameter,
        is_retrograde=is_retrograde,
        tolerance=1e-12,
    )
    departure_kepler = cartesian_to_keplerian(
        np.concatenate([endpoints[0], lambert.get_departure_velocity()]),
        gravitational_parameter,
    )
    gooding_initial_state = keplerian_to_cartesian(
        propagate_kepler_orbit(departure_kepler, 0.0, gravitational_parameter),
        gravitational_parameter,
    )
    residuals = []
    for name, obs in observations_per_observer.items():
        camera = cameras[name]
        for k in range(obs["times"].size):
            if (name, k) in skipped_observations:
                continue
            state = keplerian_to_cartesian(
                propagate_kepler_orbit(
                    departure_kepler, obs["times"][k] - initial_time,
                    gravitational_parameter,
                ),
                gravitational_parameter,
            )
            observer_position = obs["positions"][k]
            relative_position = (
                obs["inertial_to_camera"][k] @ (state[:3] - observer_position)
            )
            if relative_position[2] <= 0:
                raise ProbeBehindCamera(
                    f"Probe behind camera for {name} observation {k}."
                )
            observation = (
                camera.focal_lengths @ (relative_position[:2] / relative_position[2])
                + camera.optical_center
            )
            occlusion_penalty = 0.0
            if enable_occlusion_penalty:
                pos = state[:3]
                obs_norm = np.linalg.norm(observer_position)
                pos_norm = np.linalg.norm(pos)
                cos_sep = np.dot(observer_position, pos) / (obs_norm * pos_norm)
                if cos_sep < 0 or pos_norm < surface_radius:
                    d = pos - observer_position
                    d_norm = np.sqrt(np.dot(d, d))
                    cos_alpha = np.dot(observer_position, d) / (obs_norm * d_norm)
                    cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
                    min_dist = obs_norm * np.sqrt(max(0.0, 1.0 - cos_alpha ** 2))
                    clearance = min_dist - surface_radius
                    if clearance < 0 and cos_sep < 0:  # probe in back hemisphere
                        occlusion_penalty = (
                            occlusion_penalty_weight * (clearance / surface_radius) ** 2
                        )
                    elif pos_norm < surface_radius:  # probe inside asteroid
                        sin_sep = (1 - cos_sep ** 2) ** 0.5
                        height = pos_norm * sin_sep
                        r_height = (surface_radius**2 - height**2) ** 0.5
                        occlusion_penalty += (clearance / surface_radius)**2 * (
                            r_height - cos_sep * pos_norm
                        ) / r_height
            pixel_residual = observation - obs["pixels"][k]
            if pixel_scale_per_observer is not None:
                pixel_residual = pixel_residual * pixel_scale_per_observer[name]
            # Lengthen along its own direction so the norm grows by exactly the penalty
            occlusion_penalty = max(0.0, occlusion_penalty)
            residual_norm = np.linalg.norm(pixel_residual)
            if occlusion_penalty > 0.0 and residual_norm > 0.0:
                pixel_residual = pixel_residual * (1.0 + occlusion_penalty / residual_norm)
            residuals.extend(pixel_residual)
    return gooding_initial_state, np.array(residuals)


def IOD_N_Gooding(
        observation_manager: OpticalObservationCollectionManager,
        bodies: SystemOfBodies,
        gravitational_parameter: float,
        surface_radius: float,
        initial_guess_J2: float = -0.02,
        initial_guess_zonals: dict[int, float] | None = None,
        enable_occlusion_penalty: bool = False,
        occlusion_penalty_weight: float = 100.0,
        *,
        maximum_gooding_duration: float = 3600.0,
        maximum_refinement_duration: float | None = None,
        initial_refinement_window: float | None = None,
        maximum_radius: float | None = None,
        estimate_spherical_harmonics: bool = True,
        maximum_degree_to_estimate: int = 2,
        maximum_order_to_estimate: int = 0,
        kaula_K_rms: float = 0.026,
        kaula_alpha_rms: float = 2.01,
        kaula_K_zonal: float = 0.084,
        kaula_alpha_zonal: float = 2.08,
        assume_surface_departure: bool = False,
        use_triangulated_endpoints: bool = False,
        pixel_noise: float | dict[str, float] = 0.1,
        maximum_depth_sigma: float = 1.0,
        surface_departure_over_triangulation: bool = False,
        seed_from_previous_arc: bool = True,
        patched_segment_length: float | None = None,
        patched_sigma_dv: float = 1e-4,
        surface_radial_sigma: float | None = None,
    ) -> IOD_Result:
    """Perform Initial Orbit Determination (IOD) per arc: Gooding fit, then a dynamic refinement.

    Each arc gets a two-range Gooding solution and, optionally, a patched-Lambert state. Every
    candidate is then refined with tudat against the arc's pixels, under the refinement dynamics
    (point mass, J2 guess and, optionally, an estimated spherical harmonic field with a Kaula a
    priori). The refinement with the lowest pixel RMS is kept.

    The growing refinement window exists because a start a few metres off can sit hundreds of
    pixels off by the end of a long low arc. There the first full-arc Gauss-Newton step overshoots
    into a wrong basin, while the early observations stay in the linear regime.

    `assume_surface_departure` is a physical root selection, not a numerical one: a probe that
    first appears projected on the disc must have just left the surface. It removes a degree of
    freedom that the angles alone constrain weakly. Only the first anchor is pinned, since the last
    one falls wherever the Gooding window ends. Restricting it to the first detection keeps later
    arcs (time-gap splits, or a second observer acquiring the probe mid-flight) from being pinned
    to a surface they never touched.

    With `use_triangulated_endpoints`, a triangulated endpoint weaker than `maximum_depth_sigma` is
    estimated as a range instead, with the triangulation kept as a prior on it. Gooding is refitted
    with that prior, weighted against the fit's own pixel RMS, from both its best ranges and the
    triangulated ones.

    `seed_from_previous_arc` exists because a later arc starts mid-flight, so the surface
    intersection is a poor seed for it, and its own angles fix the range only weakly. The surface
    seed is still solved and the lower pixel RMS kept (among solutions inside `maximum_radius`),
    since the prediction can be far off after a long gap.

    `surface_radial_sigma` keeps refined starts out of the body. The Gooding and patched-Lambert
    starts are clamped by the near-side range limit, but the refinement has no surface constraint,
    and the pixels cannot tell a surface launch from a deeper one along the same line of sight.
    Each candidate is refined free first. Only if that start ends inside `surface_radius` is it
    refined again, from the free result moved back along the arc's first line of sight to its
    near-side intersection with `surface_radius`, keeping the free velocity. If the line misses
    the body, or that refinement fails (a velocity fitted for a deep start can carry the moved
    start behind the camera), the original candidate is used instead. The held refinement adds a
    rank-one block r r^T / sigma^2 (r the restart's radial unit vector) to the a priori of the
    start position in every refinement window and in the final refinement. The held result
    replaces the free one; the free one stays only if both held refinements fail. tudat's a priori
    has no pull-back term, so the block damps radial steps rather than pulling towards a radius:
    the start stays near the surface. No launch altitude is assumed.

    Args:
        observation_manager: Manager wrapping the simulated observations. Its arcs
            (`arc_dict`) define which observation sets are solved together; each arc is
            solved independently, Gooding fit then refinement, in start-time order.
        bodies: System of bodies containing the observers (with cameras and rotation
            models) used to derive line-of-sight vectors.
        gravitational_parameter: Gravitational parameter of the central body [m^3/s^2].
        surface_radius: Radius of the central body's surface [m], used to seed the Gooding
            ranges, as the reference radius of the refinement's spherical harmonic field, and
            for the occlusion penalty and the radial hold.
        initial_guess_J2: Normalised J2 guess for the refinement (default -0.02). The only
            coefficient with a non-zero guess besides `initial_guess_zonals`; every other one
            starts at zero, constrained only by its Kaula a priori.
        initial_guess_zonals: Normalised cosine zonal guesses keyed by degree, applied after
            `initial_guess_J2` and overriding it at degree 2. Degrees outside
            [2, maximum_degree_to_estimate] are ignored. None (default) leaves only J2 pre-set.
        enable_occlusion_penalty: If True, adds a smooth residual penalty when the probe is in
            the back hemisphere and the observer-to-probe line of sight crosses the body, or when
            the probe is inside the body.
        occlusion_penalty_weight: Weight of the occlusion penalty term [px].
        maximum_gooding_duration: Upper bound [s] on the Gooding window, measured from the arc's
            first observation (default 3600). Keep it short enough for a Keplerian orbit to hold.
            An arc ending before the bound keeps its own end.
        maximum_refinement_duration: Upper bound [s] on the refinement arc, measured from its
            first observation. None (default) uses the whole arc.
        initial_refinement_window: If set, each candidate is first refined on this many seconds
            [s] of the arc, then on a window doubled each time from the previous state, before
            the full refinement arc. None (default) refines on the full arc directly.
        maximum_radius: Radius [m] of the sphere the probes can reach (e.g. from the launch speed
            cap, see `get_maximum_reachable_radius`). A two-range Gooding solution with an anchor
            outside it is rejected in favour of another seed's, unless no seed lands inside.
            None (default) accepts any.
        estimate_spherical_harmonics: Whether to estimate the central body's spherical harmonic
            coefficients in the refinement, up to `maximum_degree_to_estimate` and
            `maximum_order_to_estimate`. When False the field is still modelled (with
            `initial_guess_J2` and zeros) but held fixed.
        maximum_degree_to_estimate: Maximum spherical harmonic degree in the refinement dynamics
            and estimated parameters (default 2).
        maximum_order_to_estimate: Maximum spherical harmonic order in the refinement dynamics
            and estimated parameters (default 0, zonal only). Sine coefficients are estimated
            only when this is >= 1.
        kaula_K_rms: Kaula rule constant K for the RMS of all coefficients (default from
            Hockman et al., 2022 - Gravity Poppers).
        kaula_alpha_rms: Kaula rule exponent alpha for the RMS of all coefficients.
        kaula_K_zonal: Kaula rule constant K for the zonal coefficients.
        kaula_alpha_zonal: Kaula rule exponent alpha for the zonal coefficients.
        assume_surface_departure: Fix the first range to the near-side intersection with the
            body instead of estimating it, for arcs that are a probe's first detection and whose
            first line of sight crosses the body's disc.
        use_triangulated_endpoints: When two or more observers share the arc's first (or last)
            epoch, fix that endpoint to the point closest to their lines of sight instead of
            estimating a range. With both ends fixed the Gauss-Newton solve is skipped; with one,
            only the free end is optimised.
        pixel_noise: Measurement noise [px, 1-sigma], one value or one per observer name. Sizes
            the triangulation depth uncertainty and weights the patched-Lambert residuals. Per
            observer, it also weights the Gooding residuals relative to the least noisy camera,
            so the Gooding RMS stays in that camera's pixels.
        maximum_depth_sigma: Largest tolerated 1-sigma depth uncertainty [m] of a triangulated
            endpoint. Only used when `use_triangulated_endpoints` is True.
        surface_departure_over_triangulation: At a first-detection start seen by several
            observers, prefer the surface-intersection pin over triangulation. Default False,
            i.e. triangulation (a measurement) wins over the surface assumption.
        seed_from_previous_arc: For an arc whose probe was solved in an earlier arc, propagate
            that solution (with the earlier arc's refinement dynamics) to this arc's first and
            last observations and use the predicted ranges as Gooding's starting ranges.
        patched_segment_length: If set, also fit a patched-Lambert state (see
            `patched_lambert_initial_state`) with knots this far apart [s] over the Gooding
            window, and refine it alongside the Gooding state. None (default) refines the
            Gooding state only.
        patched_sigma_dv: 1-sigma velocity jump at a patched-Lambert knot [m/s].
        surface_radial_sigma: 1-sigma [m] of the radial hold used to refine a candidate again
            when its free refinement starts inside `surface_radius`. None (default) disables it.

    Returns:
        IOD_Result object containing the results of the IOD process.
    """
    initial_states_per_arc = {}
    state_std_per_arc = {}
    residuals_std_per_arc = {}
    initial_times_per_arc = {}

    final_states_N_Good_per_arc = {}
    patched_lambert_states_per_arc = {}
    refinement_candidate_per_arc = {}
    refined_rms_per_candidate_per_arc = {}
    refined_states_per_candidate_per_arc = {}
    percentage_of_eclipse_per_arc = {}
    gooding_residuals_per_arc = {}

    optical_collection = observation_manager.optical_collection

    # Book-keep all observer related information/models
    observer_models = {}
    for observation_set in optical_collection.get_single_observation_sets():
        receiver = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        )
        observer_name = receiver.body_name
        if observer_name in observer_models:
            continue
        observer_body = bodies.get(observer_name)
        observer_models[observer_name] = {
            "camera": observer_body.system_models.get_camera(receiver.station_name),
            "rotation_model": observer_body.rotation_model,
            "ephemeris": observer_body.ephemeris,
        }

    if isinstance(pixel_noise, dict):
        pixel_noise_per_observer = pixel_noise
        pixel_scale_per_observer = {
            name: min(pixel_noise.values()) / noise for name, noise in pixel_noise.items()
        }
    else:
        pixel_noise_per_observer = dict.fromkeys(observer_models, pixel_noise)
        pixel_scale_per_observer = None

    # Latest solution per probe, with the refinement environment it was estimated in
    previous_solution_per_probe = {}

    def predict_from_previous_solution(probe_name: str, epoch: float) -> np.ndarray | None:
        """State of the probe at `epoch`, propagated from its latest earlier solution."""
        solution = previous_solution_per_probe.get(probe_name)
        if solution is None or solution["epoch"] >= epoch:
            return None
        prediction_settings = propagation_setup.propagator.translational(
            central_bodies=[solution["central_body"]],
            acceleration_models=solution["acceleration_models"],
            bodies_to_integrate=[probe_name],
            initial_states=solution["state"],
            initial_time=solution["epoch"],
            integrator_settings=solution["integrator_settings"],
            termination_settings=propagation_setup.propagator.time_termination(
                epoch, terminate_exactly_on_final_condition=True
            ),
            propagator=propagation_setup.propagator.cowell,
        )
        try:
            history = simulator.create_dynamics_simulator(
                solution["bodies"], prediction_settings
            ).propagation_results.state_history
        except RuntimeError:
            return None
        return np.asarray(history[max(history)])

    for arc_label, arc in observation_manager.arc_dict.items():
        probe_name = arc.observed_body
        print(f"Performing IOD for probe arc {arc_label})")

        # Both windows are caps measured from the arc start; the arc may end sooner.
        gooding_cutoff = arc.arc_start_time + maximum_gooding_duration
        refinement_cutoff = (
            np.inf if maximum_refinement_duration is None
            else arc.arc_start_time + maximum_refinement_duration
        )

        # Collect this arc's in-window observations per observer (mirroring observer_models),
        # so every field of an observation stays together and camera params come from the model.
        observations_per_observer = {}
        all_arc_times = []
        for observation_set in arc.observation_sets:
            observer_name = observation_set.link_definition.link_end_id(
                observable_models_setup.links.LinkEndType.receiver
            ).body_name
            observer = observer_models[observer_name]
            set_times = np.array([
                obs_time.to_float() for obs_time in observation_set.observation_times
            ])
            all_arc_times.append(set_times)

            within_window = set_times <= gooding_cutoff
            if not within_window.any():
                continue
            set_times = set_times[within_window]
            set_pixels = np.array(observation_set.list_of_observations)[within_window]
            set_lines, set_inertial_to_camera = pixels_to_inertial_lines_of_sight(
                set_pixels, set_times, observer["camera"], observer["rotation_model"]
            )
            set_positions = np.array([
                observer["ephemeris"].cartesian_position(time) for time in set_times
            ])
            entry = observations_per_observer.setdefault(observer_name, {
                "times": [], "pixels": [], "lines": [], "inertial_to_camera": [], "positions": []
            })
            entry["times"].append(set_times)
            entry["pixels"].append(set_pixels)
            entry["lines"].append(set_lines)
            entry["inertial_to_camera"].append(set_inertial_to_camera)
            entry["positions"].append(set_positions)

        observations_per_observer = {
            name: {field: np.concatenate(chunks) for field, chunks in entry.items()}
            for name, entry in observations_per_observer.items()
        }
        if sum(e["times"].size for e in observations_per_observer.values()) < 3:
            raise RuntimeError(f"Not enough observations for probe {probe_name} in arc {arc_label}")

        # Refinement/eclipse window: all observers' epochs up to the cap, deduplicated.
        refinement_times = np.sort(np.concatenate(all_arc_times))
        refinement_times = refinement_times[refinement_times <= refinement_cutoff]
        keep = np.r_[True, np.diff(refinement_times) > EPOCH_TOLERANCE]
        refinement_times = refinement_times[keep]

        # Anchors: earliest and latest observations of the arc. A shared epoch resolves to
        # the lowest (time, observer) so the choice is deterministic across observers.
        def anchor(target_epoch):
            candidates = [
                (obs["times"][k], name, int(k))
                for name, obs in observations_per_observer.items()
                for k in np.flatnonzero(np.abs(obs["times"] - target_epoch) <= EPOCH_TOLERANCE)
            ]
            time_of_anchor, name, k = min(candidates)
            obs = observations_per_observer[name]
            return name, k, float(time_of_anchor), obs["positions"][k], obs["lines"][k]

        all_times = np.concatenate([o["times"] for o in observations_per_observer.values()])
        (initial_name, initial_k, initial_time,
         initial_position, initial_line) = anchor(all_times.min())
        final_name, final_k, final_time, final_position, final_line = anchor(all_times.max())
        if final_time <= initial_time:
            raise RuntimeError(f"Probe {probe_name} arc {arc_label} has non-positive duration")

        rhos = np.empty(2)
        limits_rho = [None, None]

        for k, (position, line) in enumerate(((initial_position, initial_line),
                                              (final_position, final_line))):
            position_norm = np.linalg.norm(position)
            alpha = np.arccos(np.dot(line, -position) / position_norm)
            off_disc = surface_radius**2 - position_norm**2 * np.sin(alpha)**2
            rhos[k] = position_norm * np.cos(alpha) - np.sqrt(max(0, off_disc))
            if (off_disc >= surface_radius**2 * (1 - (1 - LIMB_MARGIN_FRACTION) ** 2)
                    and rhos[k] > 0):
                limits_rho[k] = rhos[k]

        # Surface departure pins the initial range only for the probe's first detection;
        # later arcs start mid-flight and must not be tied to a surface they never touched.
        fix_initial_range = (
            assume_surface_departure and limits_rho[0] is not None
        )

        # Triangulate an anchor shared by several observers, fixing that endpoint to their
        # least-squares intersection instead of estimating a range.
        fixed_initial_position = None
        fixed_final_position = None
        range_priors = [None, None]
        if use_triangulated_endpoints:
            def triangulated_endpoint(target_epoch):
                lines, positions, names = [], [], []
                for name, obs in observations_per_observer.items():
                    hits = np.flatnonzero(np.abs(obs["times"] - target_epoch) <= EPOCH_TOLERANCE)
                    if hits.size:
                        lines.append(obs["lines"][hits])
                        positions.append(obs["positions"][hits])
                        names += [name] * hits.size
                if len(set(names)) < 2:
                    return None
                lines = np.concatenate(lines)
                positions = np.concatenate(positions)
                point, min_eigenvalue = triangulate_lines_of_sight(lines, positions)
                if point is None or np.linalg.norm(point) <= surface_radius:
                    return None
                # Worst angular precision among the cameras involved
                sigma_angular = max(
                    pixel_noise_per_observer[name]
                    / np.min(np.diag(observer_models[name]["camera"].focal_lengths))
                    for name in set(names)
                )
                depth_sigma = triangulation_depth_sigma(
                    point, positions, sigma_angular, min_eigenvalue
                )
                return {"point": point, "depth_sigma": depth_sigma}

            triangulations = [
                None if fix_initial_range and surface_departure_over_triangulation
                else triangulated_endpoint(initial_time),
                triangulated_endpoint(final_time),
            ]
            fixed_positions = [None, None]
            for k, (triangulation, position, line) in enumerate(zip(
                triangulations, (initial_position, final_position), (initial_line, final_line)
            )):
                if triangulation is None:
                    continue
                if triangulation["depth_sigma"] <= maximum_depth_sigma:
                    fixed_positions[k] = triangulation["point"]
                else:
                    range_priors[k] = {
                        "range": (triangulation["point"] - position) @ line,
                        "sigma": triangulation["depth_sigma"],
                    }
            fixed_initial_position, fixed_final_position = fixed_positions
            if fixed_initial_position is not None:
                fix_initial_range = False  # triangulation supersedes the surface pin

        # A free end estimates a range; a fixed end is a surface pin (on its line of sight,
        # residual structurally zero -> dropped) or a triangulated position (off it, kept).
        free_initial = fixed_initial_position is None and not fix_initial_range
        free_final = fixed_final_position is None
        skip_initial_anchor = fixed_initial_position is None
        skip_final_anchor = fixed_final_position is None

        def endpoints_from_ranges(ranges: np.ndarray) -> np.ndarray:
            """Anchor positions for a given (initial, final) range pair."""
            endpoints = np.array([
                initial_position + initial_line * ranges[0],
                final_position + final_line * ranges[1],
            ])
            if fixed_initial_position is not None:
                endpoints[0] = fixed_initial_position
            if fixed_final_position is not None:
                endpoints[1] = fixed_final_position
            return endpoints

        def clamp_to_limits(ranges: np.ndarray) -> np.ndarray:
            clamped = ranges.copy()
            for k in range(2):
                if limits_rho[k] is not None:
                    clamped[k] = min(clamped[k], limits_rho[k])
            return clamped

        lambert_departure_and_residuals = partial(
            gooding_pixel_residuals,
            initial_time=initial_time,
            final_time=final_time,
            observations_per_observer=observations_per_observer,
            cameras={name: model["camera"] for name, model in observer_models.items()},
            gravitational_parameter=gravitational_parameter,
            surface_radius=surface_radius,
            skipped_observations=(
                ({(initial_name, initial_k)} if skip_initial_anchor else set())
                | ({(final_name, final_k)} if skip_final_anchor else set())
            ),
            enable_occlusion_penalty=enable_occlusion_penalty,
            occlusion_penalty_weight=occlusion_penalty_weight,
            pixel_scale_per_observer=pixel_scale_per_observer,
        )

        def solve_from(initial_rhos, prior_scale=0.0):
            """Bounded least-squares fit of the free ranges; a fixed end stays put.

            Restartable from different range guesses. Returns None if the seed itself puts
            the probe behind a camera, so the caller can retry from another seed. A non-zero
            `prior_scale` [px] appends the range priors of the free ends, in units of it.
            """
            free_axes = [a for a, free in enumerate((free_initial, free_final)) if free]
            upper = np.array([np.inf if limit is None else limit for limit in limits_rho])
            ranges = np.clip(np.asarray(initial_rhos, dtype=float), 0.0, upper)

            def evaluate(free_ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                trial = ranges.copy()
                trial[free_axes] = free_ranges
                endpoints = endpoints_from_ranges(trial)
                is_retrograde = np.cross(endpoints[0], endpoints[-1])[2] < 0
                state, pixel_residuals = lambert_departure_and_residuals(endpoints, is_retrograde)
                prior_residuals = [
                    prior_scale * (trial[k] - range_priors[k]["range"]) / range_priors[k]["sigma"]
                    for k in free_axes if prior_scale and range_priors[k] is not None
                ]
                return state, np.concatenate([pixel_residuals, prior_residuals])

            try:
                n_residuals = evaluate(ranges[free_axes])[1].size
            except ProbeBehindCamera:
                return None  # seed infeasible; caller retries

            def residuals(free_ranges: np.ndarray) -> np.ndarray:
                try:
                    return evaluate(free_ranges)[1]
                except ProbeBehindCamera:
                    # Far above any feasible cost, so the trust region rejects the step
                    return np.full(n_residuals, 1e6)

            def jacobian(free_ranges: np.ndarray) -> np.ndarray:
                """Central differences, one-sided where a perturbed end goes behind a camera."""
                delta = 0.1
                columns = []
                for direction in np.eye(free_ranges.size):
                    perturbed = {}
                    for sign in (1.0, -1.0):
                        try:
                            perturbed[sign] = evaluate(free_ranges + sign * delta * direction)[1]
                        except ProbeBehindCamera:
                            perturbed[sign] = None
                    if perturbed[1.0] is not None and perturbed[-1.0] is not None:
                        columns.append((perturbed[1.0] - perturbed[-1.0]) / (2 * delta))
                    elif perturbed[1.0] is not None:
                        columns.append((perturbed[1.0] - residuals(free_ranges)) / delta)
                    elif perturbed[-1.0] is not None:
                        columns.append((residuals(free_ranges) - perturbed[-1.0]) / delta)
                    else:
                        columns.append(np.zeros(n_residuals))
                return np.stack(columns, axis=1)

            solution = least_squares(
                residuals, ranges[free_axes], jac=jacobian, method="trf", max_nfev=100,
                bounds=(np.zeros(len(free_axes)), upper[free_axes]),
            )
            ranges[free_axes] = solution.x
            state, final_residuals = evaluate(solution.x)
            return state, np.sqrt(np.mean(final_residuals**2)), ranges

        if not free_initial and not free_final:
            # Both endpoints triangulated: no ranges to fit, so one Lambert solve per branch.
            # The retrograde heuristic cannot self-correct here, so try both and keep the best.
            best_solution = None
            for is_retrograde in (False, True):
                try:
                    state, residuals = lambert_departure_and_residuals(
                        endpoints_from_ranges(rhos), is_retrograde
                    )
                except ProbeBehindCamera:
                    continue
                residuals_avg = np.sqrt(np.mean(residuals**2))
                if best_solution is None or residuals_avg < best_solution[1]:
                    best_solution = (state, residuals_avg)
            if best_solution is None:
                raise RuntimeError(
                    f"Failed to converge Gooding for probe {probe_name} arc {arc_label}."
                    " All arcs put the probe behind a camera at one end or the other."
                )
            gooding_initial_state, best_residuals_avg = best_solution
        else:
            predicted_initial = predicted_final = None
            if seed_from_previous_arc:
                predicted_initial = predict_from_previous_solution(probe_name, initial_time)
                predicted_final = predict_from_previous_solution(probe_name, final_time)
            solutions = []
            if predicted_initial is not None and predicted_final is not None:
                seeded_ranges = clamp_to_limits(np.array([
                    (predicted_initial[:3] - initial_position) @ initial_line,
                    (predicted_final[:3] - final_position) @ final_line,
                ]))
                print(
                    f"Gooding seeded from the previous solution of probe {probe_name}: "
                    f"ranges {seeded_ranges}"
                )
                solutions.append(solve_from(seeded_ranges))
            solutions.append(solve_from(rhos))
            for seed_scale in (0.5, 2.0):
                if any(solution is not None for solution in solutions):
                    break
                solutions.append(solve_from(rhos * seed_scale))
            solutions = [solution for solution in solutions if solution is not None]
            if not solutions:
                raise RuntimeError(f"Failed to converge Gooding for probe {probe_name} arc {arc_label}")
            if maximum_radius is not None:
                reachable = [
                    solution for solution in solutions
                    if np.all(np.linalg.norm(endpoints_from_ranges(solution[2]), axis=1)
                              <= maximum_radius)
                ]
                if reachable:
                    solutions = reachable
                else:
                    print(
                        f"No Gooding solution for probe {probe_name} arc {arc_label} lies "
                        f"within the reachable radius {maximum_radius:.0f} m; keeping the best"
                    )
            gooding_initial_state, best_residuals_avg, rhos = min(
                solutions, key=lambda solution: solution[1]
            )
            free_priors = {
                k: prior
                for k, (prior, free) in enumerate(zip(range_priors, (free_initial, free_final)))
                if prior is not None and free
            }
            if free_priors:
                # Kepler's model error, not the pixel noise, sets the residual scale
                prior_scale = max(best_residuals_avg, min(pixel_noise_per_observer.values()))
                prior_seed = rhos.copy()
                for k, prior in free_priors.items():
                    prior_seed[k] = prior["range"]
                prior_solutions = [
                    solution for solution in (
                        solve_from(rhos, prior_scale), solve_from(prior_seed, prior_scale)
                    ) if solution is not None
                ]
                if prior_solutions:
                    gooding_initial_state, best_residuals_avg, rhos = min(
                        prior_solutions, key=lambda solution: solution[1]
                    )
                    print(
                        f"Gooding refitted with triangulated range priors {free_priors}: "
                        f"ranges {rhos}"
                    )

        candidate_states = {"Gooding": gooding_initial_state}
        if patched_segment_length is not None:
            merged = {
                field: np.concatenate([obs[field] for obs in observations_per_observer.values()])
                for field in ("times", "pixels", "lines", "inertial_to_camera", "positions")
            }
            for field, attribute in (("focal_lengths", "focal_lengths"),
                                     ("optical_centers", "optical_center")):
                merged[field] = np.concatenate([
                    np.repeat(
                        np.asarray(getattr(observer_models[name]["camera"], attribute))[None],
                        obs["times"].size, axis=0,
                    )
                    for name, obs in observations_per_observer.items()
                ])
            merged_pixel_noise = np.concatenate([
                np.full(obs["times"].size, pixel_noise_per_observer[name])
                for name, obs in observations_per_observer.items()
            ])
            order = np.argsort(merged["times"], kind="stable")
            patched_state = patched_lambert_initial_state(
                {field: values[order] for field, values in merged.items()},
                gravitational_parameter,
                surface_radius,
                patched_segment_length,
                patched_sigma_dv,
                merged_pixel_noise[order],
            )
            if patched_state is not None:
                candidate_states["patched Lambert"] = patched_state
                patched_lambert_states_per_arc[arc_label] = patched_state

        # Sampled over the refinement arc; replaced below by the refined trajectory's fraction
        # when the refinement succeeds
        percentage_of_eclipse = 0
        gooding_kepler_elements = cartesian_to_keplerian(
            gooding_initial_state, gravitational_parameter
        )
        for time in refinement_times:
            state = keplerian_to_cartesian(
                propagate_kepler_orbit(
                    gooding_kepler_elements,
                    time - initial_time,
                    gravitational_parameter,
                ),
                gravitational_parameter,
            )
            # Base frame, not the Sun's own ephemeris frame: the latter is SSB-centred
            sun_position = bodies.get("Sun").state_in_base_frame_from_ephemeris(time)[:3]
            if is_in_eclipse(sun_position, state[:3], surface_radius):
                percentage_of_eclipse += 1/len(refinement_times)

        # Grow this arc's Gooding results in place; the refinement below appends to
        # the same per-probe entries, keeping each probe's arrays ordered by arc.
        i_time = initial_time
        f_time = refinement_times[-1]
        final_states_N_Good_per_arc[arc_label] = gooding_initial_state
        percentage_of_eclipse_per_arc[arc_label] = percentage_of_eclipse
        gooding_residuals_per_arc[arc_label] = best_residuals_avg
        print(
            f"Final residuals initial gooding for probe {probe_name}: "
            f"{best_residuals_avg:.4f} px\n"
        )

        print(f"Performing final refinement for probe {probe_name}")

        # Phase - 2: Final refinement considering J2 term
        probe_observations = observation_manager.get_single_arc_observation_collection(
            arc
        )

        eps = 1.0e-9
        time_filter = observations_processing.observation_filter(
            observations_processing.ObservationFilterType.time_bounds_filtering,
            float(i_time - eps),
            float(f_time + eps),
            filter_out = True,
            use_opposite_condition = True,
        )
        probe_observations.filter_observations(
            time_filter
        )
        # Filtering empties sets in place rather than dropping them.
        probe_observations.remove_empty_observation_sets()

        central_body_name = bodies.get(next(iter(observer_models.keys()))).ephemeris.frame_origin
        body_settings = environment_setup.get_default_body_settings(
            ["Sun"],
            central_body_name,
            "J2000",
        )
        body_settings.add_empty_settings(central_body_name)
        central_body_settings = body_settings.get(central_body_name)
        n_coefficients = maximum_degree_to_estimate + 1
        normalized_cosine_coefficients = np.zeros((n_coefficients, n_coefficients))
        normalized_cosine_coefficients[0, 0] = 1.0
        if maximum_degree_to_estimate >= 2:
            normalized_cosine_coefficients[2, 0] = initial_guess_J2  # only pre-set harmonic
        for zonal_degree, zonal_value in (initial_guess_zonals or {}).items():
            if 2 <= zonal_degree <= maximum_degree_to_estimate:
                normalized_cosine_coefficients[zonal_degree, 0] = zonal_value
        normalized_sine_coefficients = np.zeros((n_coefficients, n_coefficients))
        central_body_settings.gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
            gravitational_parameter,
            reference_radius=surface_radius,
            normalized_cosine_coefficients=normalized_cosine_coefficients,
            normalized_sine_coefficients=normalized_sine_coefficients,
            associated_reference_frame=central_body_name
        )
        central_body_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
            frame_orientation="J2000",
        )
        central_body_settings.shape_settings = environment_setup.shape.spherical(surface_radius)

        body_settings.add_empty_settings(probe_name)
        bodies_estimation = environment_setup.create_system_of_bodies(body_settings)
        for observer_name in observer_models:
            bodies_estimation.add_body(
                body_to_add = bodies.get(observer_name),
                body_name = observer_name,
                process_body = True,
            )
        bodies_estimation.get(central_body_name).rotation_model = bodies.get(
            central_body_name
        ).rotation_model

        acceleration_settings = {
            central_body_name: [
                propagation_setup.acceleration.spherical_harmonic_gravity(
                    maximum_degree=maximum_degree_to_estimate,
                    maximum_order=maximum_order_to_estimate
                )
            ],
            "Sun": [propagation_setup.acceleration.point_mass_gravity()],
        }

        acceleration_models = propagation_setup.create_acceleration_models(
            bodies_estimation,
            {probe_name: acceleration_settings},
            bodies_to_propagate=[probe_name],
            central_bodies=[central_body_name],
        )

        integrator_settings = propagation_setup.integrator.runge_kutta_variable_step(
            initial_time_step=1,
            coefficient_set=propagation_setup.integrator.rkdp_87,
            step_size_control_settings=(
                propagation_setup.integrator.step_size_control_elementwise_scalar_tolerance(
                    1e-10,
                    1e-10,
                )
            ),
            step_size_validation_settings=propagation_setup.integrator.step_size_validation(
                minimum_step=1,
                maximum_step=200,
                minimum_step_size_handling=propagation_setup.integrator.set_to_minimum_step_silently,
            ),
        )

        propagator_settings = propagation_setup.propagator.translational(
            central_bodies=[central_body_name],
            acceleration_models=acceleration_models,
            bodies_to_integrate=[probe_name],
            initial_states= gooding_initial_state,
            initial_time=i_time - 1e-4, # Light-time: observations are at reception time
            integrator_settings=integrator_settings,
            termination_settings=propagation_setup.propagator.time_termination(f_time),
            propagator=propagation_setup.propagator.cowell,
        )
        propagator_settings.processing_settings.set_integrated_result = True

        estimate_cosine_block = estimate_spherical_harmonics and maximum_degree_to_estimate >= 2
        estimate_sine_block = estimate_cosine_block and maximum_order_to_estimate >= 1

        parameter_settings = parameters_setup.initial_states(propagator_settings, bodies_estimation)
        if estimate_cosine_block:
            parameter_settings += [parameters_setup.spherical_harmonics_c_coefficients(
                central_body_name,
                minimum_degree=2,
                minimum_order=0,
                maximum_degree=maximum_degree_to_estimate,
                maximum_order=maximum_order_to_estimate,
            )]
        if estimate_sine_block:
            parameter_settings += [parameters_setup.spherical_harmonics_s_coefficients(
                central_body_name,
                minimum_degree=2,
                minimum_order=1,
                maximum_degree=maximum_degree_to_estimate,
                maximum_order=maximum_order_to_estimate,
            )]
        parameters_to_estimate = parameters_setup.create_parameter_set(
            parameter_settings, bodies_estimation
        )

        observation_settings = [
            observable_models_setup.model_settings.pixel_coordinates(
                link_ends=observable_models_setup.links.link_definition({
                    observable_models_setup.links.LinkEndType.transmitter: 
                    observable_models_setup.links.body_origin_link_end_id(probe_name),
                    observable_models_setup.links.LinkEndType.receiver:
                    observable_models_setup.links.body_reference_point_link_end_id(
                        observer_name, observer_models[observer_name]["camera"].id
                    ),
                })
            ) for observer_name in observer_models
        ]

        estimator = estimation_analysis.Estimator(
            bodies_estimation,
            parameters_to_estimate,
            observation_settings,
            propagator_settings,
        )

        convergence_checker = estimation_analysis.estimation_convergence_checker(
            maximum_iterations=40,
        )

        # Same fixed a priori for every arc (J2 guess, other coefficients zero, Kaula sigmas)
    
        apriori_cosine_sigmas = 1e-0 * get_kaula_rule_coefficients(
            maximum_degree=maximum_degree_to_estimate,
            maximum_order=maximum_order_to_estimate,
            K_rms=kaula_K_rms,
            alpha_rms=kaula_alpha_rms,
            K_zonal=kaula_K_zonal,
            alpha_zonal=kaula_alpha_zonal,
            minimum_degree=2,
            minimum_order=0,
        ) if estimate_cosine_block else np.zeros(0)
    
        if estimate_sine_block:
            apriori_sine_sigmas = 1e-0 * get_kaula_rule_coefficients(
                maximum_degree=maximum_degree_to_estimate,
                maximum_order=maximum_order_to_estimate,
                K_rms=kaula_K_rms,
                alpha_rms=kaula_alpha_rms,
                K_zonal=kaula_K_zonal,
                alpha_zonal=kaula_alpha_zonal,
                minimum_degree=2,
                minimum_order=1,
            )
        else:
            apriori_sine_sigmas = np.zeros(0)

        inverse_apriori_covariance_per_type = {
            parameters_setup.EstimatableParameterTypes.initial_body_state_type:
                lambda: np.array([250.0]*3 + [0.2]*3)**-2,  # m and m/s
            parameters_setup.EstimatableParameterTypes
                .spherical_harmonics_cosine_coefficient_block_type:
                lambda: apriori_cosine_sigmas**-2.0,
            parameters_setup.EstimatableParameterTypes
                .spherical_harmonics_sine_coefficient_block_type:
                lambda: apriori_sine_sigmas**-2.0,
        }
        inverse_apriori_covariance = get_inverse_apriori_covariance_matrix(
            parameters_to_estimate,
            inverse_apriori_covariance_per_type,
        )

        estimation_input = estimation_analysis.EstimationInput(
            probe_observations,
            convergence_checker=convergence_checker,
            inverse_apriori_covariance=inverse_apriori_covariance
        )
        estimation_input.define_estimation_settings(
            reintegrate_variational_equations=True,
            save_state_history_per_iteration=False,
        )

        # Refine every candidate from the same a priori values; keep the lowest pixel RMS
        initial_parameters = parameters_to_estimate.parameter_vector
        estimation_output = None
        best_rms = np.inf
        for candidate_name, initial_candidate_state in candidate_states.items():
            # A non-finite state propagates to NaN and tudat segfaults instead of raising
            if not np.all(np.isfinite(initial_candidate_state)):
                print(f"Skipping non-finite {candidate_name} state for probe {probe_name}")
                continue
            # Refine free first. If that start ends inside the body, refine again with the radial
            # hold: from the free result moved back along the first line of sight to the surface,
            # or, if the line misses the body or that refinement fails, from the candidate itself.
            # The held result replaces the free one; the free one stays if both held ones fail.
            free_output = None
            held_output = None
            for restart in ("free", "surface", "candidate"):
                candidate_state = initial_candidate_state
                radial_hold = np.zeros((6, 6))
                if restart != "free":
                    if (surface_radial_sigma is None or free_output is None
                            or held_output is not None
                            or np.linalg.norm(free_output.final_parameters[:3]) >= surface_radius):
                        break
                    if restart == "surface":
                        line_dot = initial_position @ initial_line
                        discriminant = (
                            line_dot**2 - initial_position @ initial_position + surface_radius**2
                        )
                        if discriminant <= 0:
                            continue
                        surface_point = initial_position + initial_line * (
                            -line_dot - np.sqrt(discriminant)
                        )
                        candidate_state = np.concatenate(
                            [surface_point, np.asarray(free_output.final_parameters[3:6])]
                        )
                    radial_direction = candidate_state[:3] / np.linalg.norm(candidate_state[:3])
                    radial_hold[:3, :3] = (
                        np.outer(radial_direction, radial_direction) / surface_radial_sigma**2
                    )
                    print(f"Free refinement from the {candidate_name} state ends inside the body; "
                          f"refining again with a {surface_radial_sigma} m radial hold from the "
                          f"{restart}")
                window_end = (
                    np.inf if initial_refinement_window is None
                    else i_time + initial_refinement_window
                )
                while window_end < f_time:
                    window_propagator_settings = propagation_setup.propagator.translational(
                        central_bodies=[central_body_name],
                        acceleration_models=acceleration_models,
                        bodies_to_integrate=[probe_name],
                        initial_states=candidate_state,
                        initial_time=i_time - 1e-4,
                        integrator_settings=integrator_settings,
                        termination_settings=propagation_setup.propagator.time_termination(
                            window_end
                        ),
                        propagator=propagation_setup.propagator.cowell,
                    )
                    window_propagator_settings.processing_settings.set_integrated_result = True
                    window_parameters = parameters_setup.create_parameter_set(
                        parameters_setup.initial_states(
                            window_propagator_settings, bodies_estimation
                        )
                        + parameter_settings[1:],
                        bodies_estimation,
                    )
                    window_parameters.parameter_vector = np.concatenate(
                        [candidate_state, initial_parameters[6:]]
                    )
                    window_observations = observation_manager.get_single_arc_observation_collection(
                        arc
                    )
                    window_observations.filter_observations(
                        observations_processing.observation_filter(
                            observations_processing.ObservationFilterType.time_bounds_filtering,
                            float(i_time - eps),
                            float(window_end + eps),
                            filter_out=True,
                            use_opposite_condition=True,
                        )
                    )
                    window_observations.remove_empty_observation_sets()
                    window_apriori = get_inverse_apriori_covariance_matrix(
                        window_parameters, inverse_apriori_covariance_per_type
                    )
                    window_apriori[:6, :6] += radial_hold
                    window_input = estimation_analysis.EstimationInput(
                        window_observations,
                        convergence_checker=estimation_analysis.estimation_convergence_checker(
                            maximum_iterations=10,
                        ),
                        inverse_apriori_covariance=window_apriori,
                    )
                    window_input.define_estimation_settings(
                        reintegrate_variational_equations=True,
                        save_state_history_per_iteration=False,
                    )
                    try:
                        window_state = estimation_analysis.Estimator(
                            bodies_estimation,
                            window_parameters,
                            observation_settings,
                            window_propagator_settings,
                        ).perform_estimation(window_input).final_parameters[:6]
                    except RuntimeError as e:
                        print(
                            f"Refinement window of {window_end - i_time:.0f} s from the "
                            f"{candidate_name} state failed for probe {probe_name}: {e}"
                        )
                        break
                    if not np.all(np.isfinite(window_state)):
                        print(
                            f"Refinement window of {window_end - i_time:.0f} s from the "
                            f"{candidate_name} state gave a non-finite state for probe {probe_name}"
                        )
                        break
                    candidate_state = window_state
                    window_end = i_time + 2 * (window_end - i_time)
                parameters_to_estimate.parameter_vector = np.concatenate(
                    [candidate_state, initial_parameters[6:]]
                )
                candidate_input = estimation_input
                if radial_hold.any():
                    candidate_apriori = inverse_apriori_covariance.copy()
                    candidate_apriori[:6, :6] += radial_hold
                    candidate_input = estimation_analysis.EstimationInput(
                        probe_observations,
                        convergence_checker=convergence_checker,
                        inverse_apriori_covariance=candidate_apriori,
                    )
                    candidate_input.define_estimation_settings(
                        reintegrate_variational_equations=True,
                        save_state_history_per_iteration=False,
                    )
                try:
                    attempt_output = estimator.perform_estimation(candidate_input)
                except RuntimeError as e:
                    print(
                        f"Refined estimation from the {candidate_name} state ({restart} start) "
                        f"failed for probe {probe_name} at time {i_time}: {e}"
                    )
                    continue
                if restart == "free":
                    free_output = attempt_output
                else:
                    held_output = attempt_output
            candidate_output = held_output if held_output is not None else free_output
            if candidate_output is None:
                continue
            candidate_rms = np.sqrt(np.mean(np.asarray(candidate_output.final_residuals) ** 2))
            print(f"Refinement from the {candidate_name} state: {candidate_rms:.4f} px RMS")
            refined_rms_per_candidate_per_arc.setdefault(arc_label, {})[candidate_name] = (
                candidate_rms
            )
            refined_states_per_candidate_per_arc.setdefault(arc_label, {})[candidate_name] = (
                np.asarray(candidate_output.final_parameters[:6])
            )
            if candidate_rms < best_rms:
                estimation_output, best_rms = candidate_output, candidate_rms
                refinement_candidate_per_arc[arc_label] = candidate_name
        if estimation_output is not None:
            parameters_to_estimate.parameter_vector = estimation_output.final_parameters
        else:
            print(f"Refined estimation failed for probe {probe_name} at time {i_time}")
            initial_states_per_arc[arc_label] = gooding_initial_state
            initial_times_per_arc[arc_label] = i_time
            residuals_std_per_arc[arc_label] = np.nan
            state_std_per_arc[arc_label] = np.full(6, np.nan)
            print(f"!!!Using results from Gooding directly!!!")
            previous_solution_per_probe[probe_name] = {
                "epoch": i_time - 1e-4,
                "state": gooding_initial_state,
                "central_body": central_body_name,
                "bodies": bodies_estimation,
                "acceleration_models": acceleration_models,
                "integrator_settings": integrator_settings,
            }
            continue

        # Debug check: flag states where the line of sight from an observer to the
        # probe passes through the central body (i.e. the probe would be occluded).
        probe_position = estimation_output.final_parameters[:3]
        for observer_name in observer_models:
            observer_position = bodies.get(observer_name).ephemeris.cartesian_position(i_time)
            line_of_sight = probe_position - observer_position
            distance_to_probe = np.linalg.norm(line_of_sight)
            line_of_sight_unit = line_of_sight / distance_to_probe
            t_closest = -np.dot(observer_position, line_of_sight_unit)
            closest_distance_sq = np.dot(observer_position, observer_position) - t_closest**2
            if (0 < t_closest < distance_to_probe and closest_distance_sq < surface_radius**2 or
                np.linalg.norm(probe_position) < surface_radius): # Also case where it is inside the central body.
                print(
                    f"UNVIABLE STATE: probe {probe_name} initial state at t={i_time} is "
                    f"behind the central body as seen from observer {observer_name}!"
                )

        print(f"Final residuals std for probe {probe_name}: {np.std(estimation_output.final_residuals)}")
        print(f"Formal error for probe {probe_name}: {estimation_output.formal_errors[:6]}")

        # Re-evaluate the eclipse fraction on the refined trajectory, the one the caller gets
        # back in the IOD_Result; the value above comes from the Keplerian Gooding solution.
        propagator_settings.initial_states = estimation_output.final_parameters[:6]
        refined_state_history = simulator.create_dynamics_simulator(
            bodies_estimation, propagator_settings
        ).propagation_results.state_history
        eclipse_flags = [
            is_in_eclipse(
                bodies_estimation.get("Sun").state_in_base_frame_from_ephemeris(time)[:3],
                state[:3],
                surface_radius,
            )
            for time, state in refined_state_history.items()
        ]
        if eclipse_flags:
            percentage_of_eclipse_per_arc[arc_label] = float(np.mean(eclipse_flags))

        if estimate_cosine_block:
            cosine_start, cosine_size = parameters_to_estimate.indices_for_parameter_type((
                parameters_setup.EstimatableParameterTypes
                    .spherical_harmonics_cosine_coefficient_block_type,
                (central_body_name, ""),
            ))[0]
            print(
                f"Cosine coefficient estimates for probe {probe_name}: "
                f"{estimation_output.final_parameters[cosine_start:cosine_start + cosine_size]}"
            )
        if estimate_sine_block:
            sine_start, sine_size = parameters_to_estimate.indices_for_parameter_type((
                parameters_setup.EstimatableParameterTypes
                    .spherical_harmonics_sine_coefficient_block_type,
                (central_body_name, ""),
            ))[0]
            print(
                f"Sine coefficient estimates for probe {probe_name}: "
                f"{estimation_output.final_parameters[sine_start:sine_start + sine_size]}\n"
            )

        initial_states_per_arc[arc_label] = estimation_output.final_parameters[:6]
        initial_times_per_arc[arc_label] = i_time
        residuals_std_per_arc[arc_label] = np.std(estimation_output.final_residuals)
        state_std_per_arc[arc_label] = estimation_output.formal_errors[:6]
        previous_solution_per_probe[probe_name] = {
            "epoch": i_time - 1e-4,
            "state": estimation_output.final_parameters[:6],
            "central_body": central_body_name,
            "bodies": bodies_estimation,
            "acceleration_models": acceleration_models,
            "integrator_settings": integrator_settings,
        }
        print("\n")

    return IOD_Result(
        initial_states_per_arc=initial_states_per_arc,
        initial_times_per_arc=initial_times_per_arc,
        residuals_std_per_arc=residuals_std_per_arc,
        state_std_per_arc=state_std_per_arc,
        final_states_N_Good_per_arc=final_states_N_Good_per_arc,
        patched_lambert_states_per_arc=patched_lambert_states_per_arc,
        refinement_candidate_per_arc=refinement_candidate_per_arc,
        refined_rms_per_candidate_per_arc=refined_rms_per_candidate_per_arc,
        refined_states_per_candidate_per_arc=refined_states_per_candidate_per_arc,
        percentage_of_eclipse_per_arc=percentage_of_eclipse_per_arc,
        gooding_residuals_per_arc=gooding_residuals_per_arc
    )