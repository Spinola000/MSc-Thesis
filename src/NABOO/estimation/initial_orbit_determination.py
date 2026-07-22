"""Initial Orbit Determination (IOD)

This module contains functions for performing initial orbit determination (IOD)
"""
import numpy as np
from dataclasses import dataclass, field

from tudatpy.dynamics import (
    environment_setup,
    propagation_setup,
    parameters_setup,
    environment,
    simulator,
)
from tudatpy.dynamics.environment import SystemOfBodies
from tudatpy.estimation import observable_models_setup
from tudatpy.estimation.observations import observations_processing
from tudatpy.estimation import observations
from tudatpy.estimation import estimation_analysis
from tudatpy.estimation.observations import ObservationCollection, create_new_observation_collection

from tudatpy.astro.two_body_dynamics import LambertTargeterIzzo, propagate_kepler_orbit
from tudatpy.astro.element_conversion import cartesian_to_keplerian, keplerian_to_cartesian
from NABOO.simulation.simulation_inputs import create_single_acceleration_propagator_settings
from NABOO.estimation.estimation_input import (
    get_inverse_apriori_covariance_matrix,
    get_kaula_rule_coefficients,
)

# Float-comparison epsilon [s] for deciding whether an arc is a probe's first detection.
# Deliberately far below the observation cadence: observers that acquire the same probe at
# the same epoch both count as first detection, but one acquiring a cadence step later is
# already seeing the probe off the surface and must not be pinned to it.
FIRST_DETECTION_TOLERANCE = 1e-6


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
    central_body_name: str = "CentralBody"
) -> tuple[float, float, np.ndarray, np.ndarray]:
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

    Returns:
        Tuple of (estimated_gravitational_parameter, formal_error)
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

    return estimated_grav_param, formal_error_grav, initial_state_estimate, initial_state_formal_errors, observers_ephemeris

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
    """Data class to hold the results of the IOD process."""
    initial_times_per_probe: dict[str, list[float]] = field(default_factory=dict)
    initial_states_per_probe: dict[str, np.ndarray] = field(default_factory=dict)
    final_states_N_Good_per_probe: dict[str, np.ndarray] = field(default_factory=dict)
    residuals_std_per_probe: dict[str, float] = field(default_factory=dict)
    state_std_per_probe: dict[str, np.ndarray] = field(default_factory=dict)
    percentage_of_eclipse_per_probe: dict[str, list[float]] = field(default_factory=dict)
    # Per arc, whether an anchor line of sight passes outside the central body's disc, i.e.
    # the probe was seen against empty sky rather than projected on the body. Normal for
    # most of a hop; recorded as a geometric covariate, not as a defect indicator. Only in
    # the on-disc case is there a near/far ambiguity through the body for limits_rho to
    # resolve, so off-disc arcs are simply unconstrained in range, not mis-constrained.
    anchor_off_body_disc_per_probe: dict[str, list[bool]] = field(default_factory=dict)
    gooding_residuals_per_probe: dict[str, list[float]] = field(default_factory=dict)

def IOD_N_Gooding(
        simulated_observations: ObservationCollection,
        bodies: SystemOfBodies,
        gravitational_parameter: float,
        surface_radius: float,
        number_of_observations_to_use: int = 5,
        initial_guess_J2: float = -0.02,
        enable_occlusion_penalty: bool = False,
        occlusion_penalty_weight: float = 100.0,
        *,
        number_of_observations_refinement: int | None = None,
        reference_area_srp: float | None = None,
        estimate_spherical_harmonics: bool = True,
        maximum_degree_to_estimate: int = 2,
        maximum_order_to_estimate: int = 0,
        kaula_K_rms: float = 0.026,
        kaula_alpha_rms: float = 2.01,
        kaula_K_zonal: float = 0.084,
        kaula_alpha_zonal: float = 2.08,
        assume_surface_departure: bool = False,
    ) -> IOD_Result:
    """Perform Initial Orbit Determination (IOD) using N-Gooding's method.

    Args:
        simulated_observations: Collection of simulated observations for IOD
        bodies: System of bodies containing the observers (with cameras and rotation
            models) used to derive line-of-sight vectors
        gravitational_parameter: Gravitational parameter of the central body
        surface_radius: Radius of the central body's surface, used both to seed the
            initial Gooding range guesses and as the reference radius for the
            spherical harmonic gravity field in the refinement phase
        number_of_observations_to_use: Number of observations (per arc) used in the
            initial Gooding/Lambert fit (default 5). That phase assumes a Keplerian
            orbit, so it is limited by the *arc length* these observations span rather
            than by their count -- keep the span short enough for perturbations to stay
            negligible.
        number_of_observations_refinement: Number of observations (per arc) spanned by
            the refinement arc. None (default) uses every observation in the arc, which
            is usually what you want since the refinement propagates the real dynamics
            (spherical harmonics, SRP, third bodies) and so tolerates a far longer arc
            than the Gooding phase.
        initial_guess_J2: Initial guess for the central body's J2 coefficient used in
            the final refinement estimation (default -0.02). J2 is the *only*
            coefficient given a non-zero initial guess; every other spherical
            harmonic coefficient starts at zero and is constrained solely by its
            Kaula-rule a priori covariance.
        enable_occlusion_penalty: If True, adds a smooth residual penalty when the
            probe is in the back hemisphere and the observer→probe LOS intersects
            the asteroid sphere
        occlusion_penalty_weight: Weight of the occlusion penalty term (in px)
        reference_area_srp: Probe cross-sectional area for the cannonball SRP model.
            If None, SRP is neither modelled nor estimated.
        estimate_spherical_harmonics: Whether to estimate the central body's
            spherical harmonic coefficients in the refinement phase, up to
            `maximum_degree_to_estimate`/`maximum_order_to_estimate`. When False the
            field is still *modelled* (using `initial_guess_J2` and zeros) but held
            fixed.
        maximum_degree_to_estimate: Maximum spherical harmonic degree included in the
            refinement dynamics and estimated parameter set (default 2)
        maximum_order_to_estimate: Maximum spherical harmonic order included in the
            refinement dynamics and estimated parameter set (default 0, i.e. zonal
            only). Sine coefficients are only estimated when this is >= 1.
        kaula_K_rms, kaula_alpha_rms, kaula_K_zonal, kaula_alpha_zonal: Kaula's rule
            constants used to build the a priori covariance of the spherical harmonic
            coefficients. Defaults are from Hockman et al., 2022 - Gravity Poppers.
        assume_surface_departure: Fix the first range to the near-side intersection with the
            body instead of estimating it, for arcs that are a probe's first detection and
            whose first line of sight crosses the body's disc. A probe that first appears
            while projected on the disc must have just left the surface, so this is a
            physical root selection rather than a numerical one, and it removes a degree of
            freedom that the angles alone constrain weakly. Only the first anchor is treated
            this way: the last one falls wherever `number_of_observations_to_use` ends, which
            may be well above the surface. Restricting to the first detection is what keeps
            later arcs - time-gap splits, or a second observer acquiring the probe mid-flight
            - from being pinned to a surface they never touched.

    Returns:
        IOD_Result object containing the results of the IOD process.
    """
    pixel_parser = observations_processing.observation_parser(
        observable_models_setup.model_settings.pixel_coordinates_type
    )
    initial_states_per_probe = {}
    state_std_per_probe = {}
    initial_times_per_probe = {}
    residuals_std_per_probe = {}
    final_states_N_Good_per_probe = {}
    percentage_of_eclipse_per_probe = {}
    i_f_times_N_Good_per_probe = {}
    anchor_off_body_disc_per_probe = {}
    gooding_residuals_per_probe = {}
    filtered_probe_observation_collections = []

    # Earliest observation of each probe across all observers, so that a surface departure
    # is only assumed for the arc that actually is the probe's first detection. Later arcs
    # begin mid-flight, whether because of a time-gap split or because a second observer
    # acquired the probe after the first.
    earliest_arc_start_per_probe = {}
    for observation_set in simulated_observations.get_single_observation_sets(pixel_parser):
        if len(observation_set.observation_times) == 0:
            continue
        set_probe_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        set_start_time = observation_set.observation_times[0].to_float()
        if set_start_time < earliest_arc_start_per_probe.get(set_probe_name, np.inf):
            earliest_arc_start_per_probe[set_probe_name] = set_start_time

    list_of_observers = []
    observer_camera_names = {}
    for observation_set in simulated_observations.get_single_observation_sets(pixel_parser):
        observer_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).body_name
        if observer_name not in list_of_observers:
            list_of_observers.append(observer_name)
        camera_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.receiver
        ).station_name
        observer_camera_names[observer_name] = camera_name
        camera = bodies.get(observer_name).system_models.get_camera(camera_name)
        rotation_model = bodies.get(observer_name).rotation_model
        ephemeris = bodies.get(observer_name).ephemeris
        probe_name = observation_set.link_definition.link_end_id(
            observable_models_setup.links.LinkEndType.transmitter
        ).body_name
        print(f"Performing IOD for probe: {probe_name} using N-Gooding's method")

        observations_values = np.array(
            observation_set.list_of_observations
        )[:number_of_observations_to_use]
        times = np.array([
            obs_time.to_float()
            for obs_time in observation_set.observation_times[:number_of_observations_to_use]
        ])
        refinement_times = np.array([
            obs_time.to_float()
            for obs_time in observation_set.observation_times[:number_of_observations_refinement]
        ])
        optical_center = camera.optical_center
        focal_lengths = camera.focal_lengths
        pixel_lines = np.concatenate([
                (observations_values - optical_center) @ np.linalg.inv(focal_lengths),
                np.ones((observations_values.shape[0], 1))
        ], axis=1)
        pixel_lines = pixel_lines/np.linalg.norm(pixel_lines, axis=1).reshape(-1, 1)
        body_fixed_to_inertial = []
        for i, pixel_line in enumerate(pixel_lines):
            body_fixed_to_inertial += [rotation_model.body_fixed_to_inertial_rotation(
                times[i]
            )]
            camera_to_body_fixed = camera.rotation_from_body_fixed_to_camera_frame.T
            pixel_lines[i] = body_fixed_to_inertial[i] @ camera_to_body_fixed @ pixel_line

        observer_positions = np.array([ephemeris.cartesian_position(time) for time in times])
        obs_pos_norm = np.linalg.norm(observer_positions, axis=1)
        rhos = np.empty(2)
        limits_rho = [None, None]
        for i in range(2):
            j = i * (len(times) - 1) # Use first and last observation
            alpha = np.arccos(np.dot(pixel_lines[j], -observer_positions[j]) / obs_pos_norm[j])
            rhos[i] = obs_pos_norm[j] * np.cos(alpha) - np.sqrt(max(
                0, surface_radius**2 - obs_pos_norm[j]**2 * np.sin(alpha)**2
            ))

            if surface_radius**2 - obs_pos_norm[j]**2 * np.sin(alpha)**2 >= 0.05*surface_radius**2:
                limits_rho[i] = rhos[i]

        # A probe that appears while projected on the body's disc must have just left the
        # surface, so its first range is the near-side intersection rather than a free
        # parameter. Only the first anchor qualifies: the last one falls wherever
        # number_of_observations_to_use happens to end, which may be well above the surface.
        # Restricted to the probe's first detection, since a later arc starts mid-flight and
        # would be pinned to a surface it never touched.
        is_first_detection = (
            times[0] <= earliest_arc_start_per_probe[probe_name] + FIRST_DETECTION_TOLERANCE
        )
        fix_initial_range = (
            assume_surface_departure and limits_rho[0] is not None and is_first_detection
        )

        final_initial_pos = observer_positions[[0, -1]] + pixel_lines[[0, -1]] * rhos.reshape(-1, 1)

        def get_lambert_states_and_residuals(
            initial_and_final_positions: np.ndarray,
            is_retrograde: bool
        ) -> tuple[np.ndarray, np.ndarray]:
            lambert = LambertTargeterIzzo(
                departure_position = initial_and_final_positions[0],
                arrival_position = initial_and_final_positions[-1],
                time_of_flight = times[-1] - times[0],
                gravitational_parameter = gravitational_parameter,
                is_retrograde=is_retrograde,
                tolerance=1e-12
            )
            states = np.empty((times.size, 6))
            residuals = np.empty(times.size*2)
            for i in range(times.size):
                tof = times[i] - times[0]
                states[i] = keplerian_to_cartesian(
                    propagate_kepler_orbit(
                        cartesian_to_keplerian(
                            np.concatenate([
                                initial_and_final_positions[0],
                                lambert.get_departure_velocity()
                            ]),
                            gravitational_parameter
                        ),
                        tof,
                        gravitational_parameter
                    ),
                    gravitational_parameter,
                )
                relative_position = camera_to_body_fixed.T @ body_fixed_to_inertial[i].T @ (states[i, :3] - observer_positions[i])
                if relative_position[2] <= 0:
                    raise ValueError(f"Relative position z-component is non-positive for observation {i}.")
                observation = focal_lengths @ (relative_position[:2]/relative_position[2]) + optical_center
                occlusion_penalty = 0.0
                if enable_occlusion_penalty:
                    obs = observer_positions[i]
                    pos = states[i, :3]
                    obs_norm = np.linalg.norm(obs)
                    pos_norm = np.linalg.norm(pos)
                    cos_sep = np.dot(obs, pos) / (obs_norm * pos_norm)
                    if cos_sep < 0 or pos_norm < surface_radius:
                        d = pos - obs
                        d_norm = np.sqrt(np.dot(d, d))
                        cos_alpha = np.dot(obs, d) / (obs_norm * d_norm)
                        cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
                        min_dist = obs_norm * np.sqrt(max(0.0, 1.0 - cos_alpha ** 2))
                        clearance = min_dist - surface_radius
                        if clearance < 0 and cos_sep < 0:  # probe in back hemisphere
                            occlusion_penalty = (
                                occlusion_penalty_weight
                                * (clearance / surface_radius) ** 2
                            )
                        elif pos_norm < surface_radius:  # probe inside asteroid
                            sin_sep = (1 - cos_sep ** 2) ** 0.5
                            height = pos_norm * sin_sep
                            r_height = (surface_radius**2 - height**2) ** 0.5
                            occlusion_penalty += (clearance / surface_radius)**2 * (
                                r_height - cos_sep * pos_norm
                            )/r_height  # probe inside asteroid
                pixel_residual = observation - observations_values[i]
                # Lengthen along its own direction so the norm grows by exactly the penalty
                occlusion_penalty = max(0.0, occlusion_penalty)
                residual_norm = np.linalg.norm(pixel_residual)
                if occlusion_penalty > 0.0 and residual_norm > 0.0:
                    pixel_residual = pixel_residual * (
                        1.0 + occlusion_penalty / residual_norm
                    )
                residuals[i*2:(i+1)*2] = pixel_residual
            return states, residuals

        def solve_from(initial_rhos, maximum_iterations: int = 100):
            """Damped Gauss-Newton on the (initial, final) range pair.

            Split out of the enclosing scope so the same solver can be restarted from
            different range guesses. The body is unchanged from the single-start version.
            """
            rhos = np.asarray(initial_rhos, dtype=float).copy()
            best_residuals_avg = np.inf
            final_states = np.empty((times.size, 6))
            best_residuals = np.inf
            damping_factor = 1.0

            new_rhos = rhos.copy()
            for i in range(maximum_iterations):
                final_initial_pos = observer_positions[[0, -1]] + pixel_lines[[0, -1]] * new_rhos.reshape(-1, 1)
                is_retrograde = np.cross(final_initial_pos[0], final_initial_pos[-1])[2] < 0
                states, new_residuals = get_lambert_states_and_residuals(final_initial_pos, is_retrograde)
                new_residuals = new_residuals[2:-2]
                if i == 0:
                    residuals = new_residuals.copy()

                if i > 0 and np.linalg.norm(new_residuals) > np.linalg.norm(residuals):
                    damping_factor *= 0.5
                elif np.linalg.norm(new_residuals) <= np.linalg.norm(residuals):
                    damping_factor = min(damping_factor * 1.5, 1.0)
                    residuals = new_residuals.copy()
                    rhos = new_rhos.copy()


                    final_initial_pos = observer_positions[[0, -1]] + pixel_lines[[0, -1]] * rhos.reshape(-1, 1)
                    if np.linalg.norm(residuals) < best_residuals:
                        best_residuals = np.linalg.norm(residuals)
                        best_residuals_avg = np.sqrt(np.mean(residuals**2))
                        final_states = states

                    delta = 0.1

                    def range_partial(direction: np.ndarray) -> np.ndarray:
                        """Central difference of the residuals along one range component."""
                        perturbed_residuals = []
                        for sign in (1.0, -1.0):
                            perturbed = rhos + sign * delta * direction
                            positions = (
                                observer_positions[[0, -1]]
                                + pixel_lines[[0, -1]] * perturbed.reshape(-1, 1)
                            )
                            retrograde = np.cross(positions[0], positions[-1])[2] < 0
                            _, difference_residuals = get_lambert_states_and_residuals(
                                positions, retrograde
                            )
                            perturbed_residuals.append(difference_residuals[2:-2])
                        return (perturbed_residuals[0] - perturbed_residuals[1]) / (2 * delta)

                    d_residuals_d_rhon = range_partial(np.array([0.0, 1.0]))
                    if fix_initial_range:
                        # Surface departure pins the first range, leaving a 1D step and
                        # sparing the two Lambert solves the first partial would cost.
                        drhos = np.array([0.0, np.linalg.lstsq(
                            d_residuals_d_rhon.reshape(-1, 1),
                            -residuals,
                            rcond=None
                        )[0][0]])
                    else:
                        d_residuals_d_rho0 = range_partial(np.array([1.0, 0.0]))
                        drhos = np.linalg.lstsq(
                            np.stack([d_residuals_d_rho0, d_residuals_d_rhon], axis=1),
                            -residuals,
                            rcond=None
                        )[0]
                new_rhos = rhos + np.clip(drhos * damping_factor, -10, 10)
                if limits_rho[0] is not None:
                    new_rhos[0] = min(new_rhos[0], limits_rho[0])
                if limits_rho[1] is not None:
                    new_rhos[1] = min(new_rhos[1], limits_rho[1])
            return final_states, best_residuals_avg, rhos

        final_states, best_residuals_avg, rhos = solve_from(rhos)

        # Sampled over the refinement arc, which is what the SRP decision applies to
        percentage_of_eclipse = 0
        gooding_kepler_elements = cartesian_to_keplerian(final_states[0], gravitational_parameter)
        for time in refinement_times:
            state = keplerian_to_cartesian(
                propagate_kepler_orbit(
                    gooding_kepler_elements, time - times[0], gravitational_parameter
                ),
                gravitational_parameter,
            )
            sun_position = bodies.get("Sun").ephemeris.cartesian_position(time)
            if is_in_eclipse(sun_position, state[:3], surface_radius):
                percentage_of_eclipse += 1/len(refinement_times)

        # Unbounded whenever either anchor line of sight missed the body, so the guess fell
        # back to the tangent point and the iteration was never clamped by limits_rho.
        anchor_off_body_disc = any(limit is None for limit in limits_rho)

        if probe_name not in final_states_N_Good_per_probe:
            final_states_N_Good_per_probe[probe_name] = final_states[0]
            i_f_times_N_Good_per_probe[probe_name] = [(times[0], refinement_times[-1])]
            percentage_of_eclipse_per_probe[probe_name] = [percentage_of_eclipse]
            anchor_off_body_disc_per_probe[probe_name] = [anchor_off_body_disc]
            gooding_residuals_per_probe[probe_name] = [best_residuals_avg]
        else:
            final_states_N_Good_per_probe[probe_name] = np.append(
                final_states_N_Good_per_probe[probe_name], final_states[0]
            )
            i_f_times_N_Good_per_probe[probe_name].append((times[0], refinement_times[-1]))
            percentage_of_eclipse_per_probe[probe_name].append(percentage_of_eclipse)
            anchor_off_body_disc_per_probe[probe_name].append(anchor_off_body_disc)
            gooding_residuals_per_probe[probe_name].append(best_residuals_avg)
        print(f"\nFinal residuals initial gooding for probe {probe_name}: {best_residuals_avg:.4f} px")
    
    for probe, arc_times in i_f_times_N_Good_per_probe.items():
        # Sort as bundles: arcs from different observers can share a start time
        states_flat = final_states_N_Good_per_probe[probe]
        eclipse_flat = percentage_of_eclipse_per_probe[probe]
        off_disc_flat = anchor_off_body_disc_per_probe[probe]
        gooding_residuals_flat = gooding_residuals_per_probe[probe]
        arc_records = sorted(
            (
                (
                    arc_times[k],
                    states_flat[k * 6:(k + 1) * 6],
                    eclipse_flat[k],
                    off_disc_flat[k],
                    gooding_residuals_flat[k],
                )
                for k in range(len(arc_times))
            ),
            key=lambda record: record[0],
        )
        new_times = []
        new_states = []
        eclipse_percentages = []
        off_disc_flags = []
        gooding_residuals = []
        for i, (
            times_pair, state_block, eclipse_pct, off_disc, gooding_residual
        ) in enumerate(arc_records):
            if i == 0 or times_pair[0] > new_times[-1][1]:
                new_times.append(times_pair)
                new_states.append(state_block)
                eclipse_percentages.append(eclipse_pct)
                off_disc_flags.append(off_disc)
                gooding_residuals.append(gooding_residual)
            else:
                new_times[-1] = (
                    new_times[-1][0],
                    max(new_times[-1][1], times_pair[1]),
                )
                eclipse_percentages[-1] = (
                    eclipse_percentages[-1] + eclipse_pct
                ) / 2 # Not 100% accurate, but good enough for the purpose of this. Ideally should depend on arc lengths.  # noqa: E501
                # Merged arcs keep the worst case of their members.
                off_disc_flags[-1] = off_disc_flags[-1] or off_disc
                gooding_residuals[-1] = max(gooding_residuals[-1], gooding_residual)
        i_f_times_N_Good_per_probe[probe] = new_times
        final_states_N_Good_per_probe[probe] = np.array(new_states).flatten()
        percentage_of_eclipse_per_probe[probe] = eclipse_percentages
        anchor_off_body_disc_per_probe[probe] = off_disc_flags
        gooding_residuals_per_probe[probe] = gooding_residuals

    # Every arc gets the same fixed a priori: J2 from the initial guess, all other
    # coefficients zero, sigmas from Kaula's rule. Arcs are deliberately kept
    # independent -- carrying each arc's posterior forward collapsed the prior, since
    # the formal errors ignore the unmodelled degrees and are far too optimistic.
    estimate_cosine_block = estimate_spherical_harmonics and maximum_degree_to_estimate >= 2
    estimate_sine_block = estimate_cosine_block and maximum_order_to_estimate >= 1

    apriori_cosine_sigmas = 1e-1 * get_kaula_rule_coefficients(
        maximum_degree=maximum_degree_to_estimate,
        maximum_order=maximum_order_to_estimate,
        K_rms=kaula_K_rms,
        alpha_rms=kaula_alpha_rms,
        K_zonal=kaula_K_zonal,
        alpha_zonal=kaula_alpha_zonal,
        minimum_degree=2,
        minimum_order=0,
    ) if maximum_degree_to_estimate >= 2 else np.zeros(0)
    apriori_cosine_coefficients = np.zeros_like(apriori_cosine_sigmas)
    if apriori_cosine_coefficients.size > 0:
        apriori_cosine_coefficients[0] = initial_guess_J2 # First entry is degree 2, order 0

    if maximum_degree_to_estimate >= 2 and maximum_order_to_estimate >= 1:
        apriori_sine_sigmas = 1e-1 * get_kaula_rule_coefficients(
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
    apriori_sine_coefficients = np.zeros_like(apriori_sine_sigmas)

    def scatter_harmonic_block(flat_coefficients: np.ndarray, minimum_order: int) -> np.ndarray:
        """Scatter a flat tudatpy SH coefficient block into a square (N+1, N+1) array.

        Degree-major / order-minor, as in `get_data_per_harmonic_parameter`.
        """
        block = np.zeros((maximum_degree_to_estimate + 1, maximum_degree_to_estimate + 1))
        index = 0
        for degree in range(2, maximum_degree_to_estimate + 1):
            for order in range(minimum_order, min(degree, maximum_order_to_estimate) + 1):
                block[degree, order] = flat_coefficients[index]
                index += 1
        return block

    for probe, initial_states in final_states_N_Good_per_probe.items():
        print(f"\nPerforming final refinement for probe {probe} using N-Gooding's method")
        probe_name = probe
        for i, (i_time, f_time) in enumerate(i_f_times_N_Good_per_probe[probe]):
            eclipse_percentage = percentage_of_eclipse_per_probe[probe][i]
            MAXIMUM_ECLIPSE_PERCENTAGE = 0.8
            consider_srp = len(bodies.get(probe_name).radiation_pressure_target_models) > 0 and \
                reference_area_srp is not None and eclipse_percentage < MAXIMUM_ECLIPSE_PERCENTAGE

            # Phase - 2: Final refinement considering J2 term
            link_parser = observations_processing.observation_parser(
                link_ends_str = probe_name
            )

            probe_observations = create_new_observation_collection(
                simulated_observations,
                observation_parser=link_parser,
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
            filtered_probe_observation_collections.append(probe_observations)

            central_body_name = bodies.get(list_of_observers[0]).ephemeris.frame_origin
            body_settings = environment_setup.get_default_body_settings(
                ["Sun", "Earth"],
                central_body_name,
                "J2000",
            )
            body_settings.add_empty_settings(central_body_name)
            central_body_settings = body_settings.get(central_body_name)
            normalized_cosine_coefficients = scatter_harmonic_block(
                apriori_cosine_coefficients, minimum_order=0
            )
            normalized_cosine_coefficients[0, 0] = 1.0
            normalized_sine_coefficients = scatter_harmonic_block(
                apriori_sine_coefficients, minimum_order=1
            )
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
            if consider_srp:
                mass = bodies.get(probe_name).mass
                body_settings.get(probe_name).rigid_body_settings = (
                    environment_setup.rigid_body.constant_rigid_body_properties(
                        mass=mass,
                    )
                )
                body_settings.get(probe_name).radiation_pressure_target_settings = (
                    environment_setup.radiation_pressure.cannonball_radiation_target(
                        reference_area=reference_area_srp,
                        radiation_pressure_coefficient=1.0,
                        per_source_occulting_bodies={
                            "Sun": [central_body_name]
                        }
                    )
                )
            bodies_estimation = environment_setup.create_system_of_bodies(body_settings)
            for observer_name in list_of_observers:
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
                "Sun": [propagation_setup.acceleration.point_mass_gravity()] if not consider_srp else [
                    propagation_setup.acceleration.point_mass_gravity(),
                    propagation_setup.acceleration.radiation_pressure(),
                ],
            }

            acceleration_models = propagation_setup.create_acceleration_models(
                bodies_estimation,
                {probe_name: acceleration_settings},
                bodies_to_propagate=[probe_name],
                central_bodies=[central_body_name],
            )

            arc_observation_times = np.unique(np.concatenate([
                np.array([t.to_float() for t in obs_set.observation_times])
                for obs_set in probe_observations.get_single_observation_sets(pixel_parser)
            ]))
            arc_time_diffs = np.diff(arc_observation_times)
            time_step_refinement = (
                float(np.min(arc_time_diffs)) if arc_time_diffs.size > 0
                else float(f_time - i_time)
            )
            integrator_settings = propagation_setup.integrator.runge_kutta_fixed_step(
                time_step_refinement, propagation_setup.integrator.rkf_56
            )

            propagator_settings = propagation_setup.propagator.translational(
                central_bodies=[central_body_name],
                acceleration_models=acceleration_models,
                bodies_to_integrate=[probe_name],
                initial_states= initial_states[i*6:(i + 1)*6],
                initial_time=i_time - 0.1, # Light-time: observations are at reception time
                integrator_settings=integrator_settings,
                termination_settings=propagation_setup.propagator.time_termination(f_time),
                propagator=propagation_setup.propagator.cowell,
            )
            propagator_settings.processing_settings.set_integrated_result = True

            parameter_settings = parameters_setup.initial_states(propagator_settings, bodies_estimation)
            if consider_srp:
                parameter_settings += [parameters_setup.radiation_pressure_coefficient(probe_name)]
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
                            observer_name, observer_camera_names[observer_name]
                        ),
                    })
                ) for observer_name in list_of_observers
            ]

            estimator = estimation_analysis.Estimator(
                bodies_estimation,
                parameters_to_estimate,
                observation_settings,
                propagator_settings,
            )

            convergence_checker = estimation_analysis.estimation_convergence_checker(
                maximum_iterations=20,
            )

            inverse_apriori_covariance_per_type = {
                #parameters_setup.EstimatableParameterTypes.initial_body_state_type:
                #    lambda: np.array([250.0]*3 + [0.2]*3)**-2,  # m and m/s
                parameters_setup.EstimatableParameterTypes.radiation_pressure_coefficient_type:
                    lambda: [0.2**-2],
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

            try:
                estimation_output = estimator.perform_estimation(estimation_input)
            except RuntimeError as e:
                print(f"Refined estimation failed for probe {probe_name} at time {i_time}: {e}")
                if probe_name in initial_states_per_probe:
                    initial_states_per_probe[probe_name] = np.append(initial_states_per_probe[probe_name], initial_states[i*6:(i + 1)*6])
                    initial_times_per_probe[probe_name] += [i_time]
                    residuals_std_per_probe[probe_name] += [np.nan]
                    state_std_per_probe[probe_name] = np.append(state_std_per_probe[probe_name], np.full(6, np.nan))
                else:
                    initial_states_per_probe[probe_name] = initial_states[i*6:(i + 1)*6]
                    initial_times_per_probe[probe_name] = [i_time]
                    residuals_std_per_probe[probe_name] = [np.nan]
                    state_std_per_probe[probe_name] = np.full(6, np.nan)
                continue

            # Debug check: flag states where the line of sight from an observer to the
            # probe passes through the central body (i.e. the probe would be occluded).
            probe_position = estimation_output.final_parameters[:3]
            for observer_name in list_of_observers:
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

            # Re-evaluate the eclipse fraction on the refined trajectory: the value used
            # for the SRP decision above comes from the Keplerian Gooding solution, and it
            # is what the caller gets back in the IOD_Result.
            propagator_settings.initial_states = estimation_output.final_parameters[:6]
            refined_state_history = simulator.create_dynamics_simulator(
                bodies_estimation, propagator_settings
            ).propagation_results.state_history
            eclipse_flags = [
                is_in_eclipse(
                    bodies_estimation.get("Sun").ephemeris.cartesian_position(time),
                    state[:3],
                    surface_radius,
                )
                for time, state in refined_state_history.items()
            ]
            if eclipse_flags:
                percentage_of_eclipse_per_probe[probe][i] = float(np.mean(eclipse_flags))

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
                    f"{estimation_output.final_parameters[sine_start:sine_start + sine_size]}"
                )
            if probe_name in initial_states_per_probe:
                initial_states_per_probe[probe_name] = np.append(initial_states_per_probe[probe_name], estimation_output.final_parameters[:6])
                initial_times_per_probe[probe_name] += [i_time]
                residuals_std_per_probe[probe_name] += [np.std(estimation_output.final_residuals)]
                state_std_per_probe[probe_name] = np.append(state_std_per_probe[probe_name], estimation_output.formal_errors[:6])
            else:
                initial_states_per_probe[probe_name] = estimation_output.final_parameters[:6]
                initial_times_per_probe[probe_name] = [i_time]
                residuals_std_per_probe[probe_name] = [np.std(estimation_output.final_residuals)]
                state_std_per_probe[probe_name] = estimation_output.formal_errors[:6]

    return IOD_Result(
        initial_times_per_probe=initial_times_per_probe,
        initial_states_per_probe=initial_states_per_probe,
        final_states_N_Good_per_probe=final_states_N_Good_per_probe,
        residuals_std_per_probe=residuals_std_per_probe,
        state_std_per_probe=state_std_per_probe,
        percentage_of_eclipse_per_probe=percentage_of_eclipse_per_probe,
        anchor_off_body_disc_per_probe=anchor_off_body_disc_per_probe,
        gooding_residuals_per_probe=gooding_residuals_per_probe,
    )