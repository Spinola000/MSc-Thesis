"""Dynamic environment analysis with one single-arc propagator per body."""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tudatpy.astro.element_conversion import keplerian_to_cartesian_elementwise
from tudatpy.astro.time_representation import DateTime
from tudatpy.dynamics import environment_setup, propagation_setup
from tudatpy.dynamics.simulator import DynamicsSimulator, create_dynamics_simulator
from tudatpy.interface import spice

from ASGARD import DATA_DIR, OUTPUT_DIR
from ASGARD.data_processing.data_handling import load_all_spice_kernels
from ASGARD.data_processing.plotting import trajectory_3d, trajectory_3d_no_identification
from ASGARD.simulation.scenario_bodies import DefaultScenarioBodies, add_scenario_body_settings
from ASGARD.simulation.simulation_inputs import get_rnd_surface_initial_states

arg_parser = argparse.ArgumentParser()
arg_parser.add_argument("-o", "--output_dir")
# Bennu uses its real gravity field (bennu_SH.txt) and IAU_Bennu rotation; Apophis and Ryugu the
# Kaula draw and rotation of scenario_bodies, with Bennu's lengths and speeds scaled to them
arg_parser.add_argument(
    "-b", "--body", choices=[body.value.name for body in DefaultScenarioBodies], default="Bennu"
)
parsed_args, _unknown_args = arg_parser.parse_known_args(sys.argv[1:])
argument_dict = {key: value for key, value in vars(parsed_args).items() if value is not None}

# ============================================================================
# EASILY MODIFIABLE PARAMETERS
# ============================================================================

IGNORE_EARTH_GRAVITY_PLOTS = False

scenario_body = DefaultScenarioBodies[argument_dict["body"].upper()].value
small_body_name = scenario_body.name
# Apophis: gravity field of the radar shape model at the enclosing-sphere radius R_B, which replaces
# the reference radius (launch sphere, shape, scaling), as in the Apophis case studies
APOPHIS_SPHERICAL_HARMONIC_FILE = DATA_DIR / "Apophis_SH_v233s7_deg20.txt"
if small_body_name == "Apophis":
    scenario_body = dataclasses.replace(
        scenario_body,
        reference_radius=float(np.loadtxt(APOPHIS_SPHERICAL_HARMONIC_FILE, max_rows=1)[1]),
    )
global_frame_origin = small_body_name
global_frame_orientation = "J2000"
gravitational_parameter = (
    4.89044967462 if small_body_name == "Bennu" else scenario_body.gravitational_parameter
)

number_of_random_probes = 100
time_separation_between_probes = 150.1111111  # s
time_until_first_launch = 10.0  # s
time_after_last_launch = 2.0 * 3600.0  # s
probe_random_seed = 2003
probe_mass = 0.1
probe_reference_area = np.pi * (0.1**2)  # m^2

gravity_field_degree = 10
gravity_field_order = 10
integrator_time_step = 10.0  # s

t_init = DateTime(2026, 4, 14, 12, 0, 0).to_epoch()
t_final = (
    t_init
    + time_until_first_launch
    + (number_of_random_probes - 1) * time_separation_between_probes
    + time_after_last_launch
)

spherical_harmonics_to_measure = [
    (0, 0), # Point mass term
    (2, 0), # C20 term
    #(2, 1), # C21 and S21 term
    (2, 2), # C22 and S22 term
    (3, 0), # C30 term
    (3, 1), # C31 and S31 term
    (3, 2), # C32 and S32 term
    (3, 3), # C33 and S33 term
]

if "output_dir" in argument_dict:
    CASE_STUDY_OUTPUT = Path(argument_dict["output_dir"])
else:
    CASE_STUDY_OUTPUT = OUTPUT_DIR / "Numerical_Analysis" / (
        "dynamic_environment_analysis_" + str(probe_random_seed)
        + ("" if small_body_name == "Bennu" else "_" + small_body_name)
    )
CASE_STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

load_all_spice_kernels()

surface_radius = (spice.get_average_radius("Bennu") + 30.0) * scenario_body.length_scale

observer_name = "Observer"
observer_initial_state = keplerian_to_cartesian_elementwise(
    semi_major_axis=4000.0 * scenario_body.length_scale,
    eccentricity=0.1,
    inclination=np.deg2rad(62.0),
    argument_of_periapsis=np.deg2rad(97.15),
    longitude_of_ascending_node=np.deg2rad(164.0),
    true_anomaly=np.deg2rad(111.0),
    gravitational_parameter=gravitational_parameter,
)

probe_names = [
    f"Probe-{i + 1:0{len(str(number_of_random_probes))}d}"
    for i in range(number_of_random_probes)
]
probe_initial_times = {
    probe: t_init + time_until_first_launch + i * time_separation_between_probes
    for i, probe in enumerate(probe_names)
}
probe_initial_states = {
    probe: state
    for probe, state in zip(
        probe_names,
        get_rnd_surface_initial_states(
            number_of_initial_states=number_of_random_probes,
            surface_radius=surface_radius,
            latitude_range=(-90.0, 90.0),
            longitude_range=(-180.0, 180.0),
            speed_mean=0.06 * scenario_body.speed_scale,
            speed_std=0.04 * scenario_body.speed_scale,
            speed_min=0.02 * scenario_body.speed_scale,
            flight_path_angle_range=(30.0, 90.0),
            seed=probe_random_seed,
        ),
    )
}

acceleration_settings = {
    small_body_name: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            gravity_field_degree,
            gravity_field_order,
        )
    ],
    "Sun": [propagation_setup.acceleration.point_mass_gravity()],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Mars": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
}

acceleration_settings_srp = {
    small_body_name: [
        propagation_setup.acceleration.spherical_harmonic_gravity(
            gravity_field_degree,
            gravity_field_order,
        )
    ],
    "Sun": [
        propagation_setup.acceleration.point_mass_gravity(),
        propagation_setup.acceleration.radiation_pressure(),
    ],
    "Earth": [propagation_setup.acceleration.point_mass_gravity()],
    "Mars": [propagation_setup.acceleration.point_mass_gravity()],
    "Jupiter": [propagation_setup.acceleration.point_mass_gravity()],
}

body_settings = environment_setup.get_default_body_settings(
    ["Sun", "Earth", "Mars", "Jupiter"],
    global_frame_origin,
    global_frame_orientation,
)

if small_body_name == "Bennu":
    body_settings.add_empty_settings(small_body_name)
    small_body_settings = body_settings.get(small_body_name)
    small_body_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
        frame_orientation=global_frame_orientation
    )
    small_body_settings.rotation_model_settings = environment_setup.rotation_model.simple_from_spice(
        global_frame_orientation,
        small_body_name,
        "IAU_Bennu",
        t_init,
    )
    small_body_settings.shape_settings = environment_setup.shape.spherical(surface_radius)
    small_body_settings.gravity_field_settings = (
        environment_setup.gravity_field.from_file_spherical_harmonic(
            str(DATA_DIR / "bennu_SH.txt"),
            gravity_field_degree,
            gravity_field_order,
            small_body_name,
        )
    )
else:
    add_scenario_body_settings(
        body_settings,
        scenario_body,
        t_init,
        gravity_field_degree,
        gravity_field_order,
        2003,
        global_frame_orientation=global_frame_orientation,
    )
    if small_body_name == "Apophis":
        body_settings.get(small_body_name).gravity_field_settings = (
            environment_setup.gravity_field.from_file_spherical_harmonic(
                str(APOPHIS_SPHERICAL_HARMONIC_FILE), gravity_field_degree,
                gravity_field_order, small_body_name,
            )
        )
    body_settings.get(small_body_name).shape_settings = environment_setup.shape.spherical(
        surface_radius
    )

def create_probe_termination_settings(probe_name: str):
    return propagation_setup.propagator.hybrid_termination(
        [
            propagation_setup.propagator.time_termination(t_final),
            propagation_setup.propagator.dependent_variable_termination(
                propagation_setup.dependent_variable.relative_distance(
                    probe_name,
                    small_body_name,
                ),
                surface_radius,
                use_as_lower_limit=True,
            ),
        ],
        fulfill_single_condition=True,
    )


def create_single_arc_simulator(
    body_name: str,
    body_settings: environment_setup.BodyListSettings,
    initial_state: np.ndarray,
    initial_time: float,
    termination_settings: propagation_setup.propagator.PropagationTerminationSettings,
    *,
    include_radiation_pressure: bool = False
) -> DynamicsSimulator:
    bodies = environment_setup.create_system_of_bodies(body_settings)

    acceleration_models = propagation_setup.create_acceleration_models(
        bodies,
        {
            body_name: acceleration_settings if not include_radiation_pressure
            else acceleration_settings_srp
        },
        bodies_to_propagate=[body_name],
        central_bodies=[small_body_name],
    )

    dependent_variables_to_save = [
        propagation_setup.dependent_variable.spherical_harmonic_terms_acceleration(
            body_name,
            small_body_name,
            spherical_harmonics_to_measure,
        ),
        propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.point_mass_gravity_type,
            body_name,
            "Sun",
        ),
        propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.point_mass_gravity_type,
            body_name,
            "Earth",
        ),
        propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.point_mass_gravity_type,
            body_name,
            "Mars",
        ),
        propagation_setup.dependent_variable.single_acceleration(
            propagation_setup.acceleration.point_mass_gravity_type,
            body_name,
            "Jupiter",
        ),
    ]
    if include_radiation_pressure:
        dependent_variables_to_save.append(
            propagation_setup.dependent_variable.single_acceleration(
                propagation_setup.acceleration.cannonball_radiation_pressure_type,
                body_name,
                "Sun",
            )
        )

    integrator = propagation_setup.integrator.runge_kutta_fixed_step_size(
        initial_time_step=integrator_time_step,
        coefficient_set=propagation_setup.integrator.rkf_45,
        order_to_use=propagation_setup.integrator.OrderToIntegrate.higher,
    )


    propagator_settings = propagation_setup.propagator.translational(
        central_bodies=[small_body_name],
        acceleration_models=acceleration_models,
        bodies_to_integrate=[body_name],
        initial_states=initial_state,
        initial_time=initial_time,
        integrator_settings=integrator,
        termination_settings=termination_settings,
        propagator=propagation_setup.propagator.cowell,
        output_variables=dependent_variables_to_save,
    )
    propagator_settings.processing_settings.set_integrated_result = True

    return create_dynamics_simulator(bodies, propagator_settings)


def plot_acceleration_magnitudes(
    acceleration_history: dict[str, np.ndarray],
    body_name: str,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the norm of each extracted acceleration contribution against time."""

    times = acceleration_history["Times"]
    elapsed_time = times - times[0]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=150)

    for acceleration_name, acceleration_values in acceleration_history.items():
        if acceleration_name == "Times":
            continue
        if acceleration_name == "Earth" and IGNORE_EARTH_GRAVITY_PLOTS:
            continue
        magnitudes = np.linalg.norm(acceleration_values, axis=1)
        ax.plot(elapsed_time, magnitudes, label=acceleration_name)

    ax.set_xlabel("Elapsed time [s]")
    ax.set_ylabel("Acceleration magnitude [m/s^2]")
    ax.set_yscale("log")
    ax.set_title(f"Acceleration Magnitudes - {body_name}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return fig, ax


def plot_probe_acceleration_spread(
    acceleration_history_per_body: dict[str, dict[str, np.ndarray]],
    probe_names_to_plot: list[str],
) -> tuple[plt.Figure, plt.Axes]:
    """Plot min-max shaded spread of each acceleration magnitude across probes."""

    if not probe_names_to_plot:
        raise ValueError("No probe names were provided for spread plotting.")

    reference_probe = probe_names_to_plot[0]
    acceleration_names = [
        name for name in acceleration_history_per_body[reference_probe]
            if name != "Times" and (
                name != "Earth" or not IGNORE_EARTH_GRAVITY_PLOTS
            )
    ]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=150)

    for acceleration_name in acceleration_names:
        all_probe_times = []
        for probe_name in probe_names_to_plot:
            all_probe_times.append(acceleration_history_per_body[probe_name]["Times"])
        common_times = np.unique(np.concatenate(all_probe_times))

        magnitudes_matrix = np.full((len(probe_names_to_plot), common_times.size), np.nan)

        for i, probe_name in enumerate(probe_names_to_plot):
            probe_history = acceleration_history_per_body[probe_name]
            probe_times = probe_history["Times"]
            probe_magnitudes = np.linalg.norm(probe_history[acceleration_name], axis=1)
            magnitudes_matrix[i] = np.interp(
                common_times,
                probe_times,
                probe_magnitudes,
                left=np.nan,
                right=np.nan,
            )

        # Treat zero magnitude as unavailable data for spread statistics.
        magnitudes_matrix[magnitudes_matrix == 0.0] = np.nan

        valid_time_mask = np.any(~np.isnan(magnitudes_matrix), axis=0)
        valid_times = common_times[valid_time_mask]
        valid_magnitudes = magnitudes_matrix[:, valid_time_mask]

        lower_envelope = np.nanmin(valid_magnitudes, axis=0)
        upper_envelope = np.nanmax(valid_magnitudes, axis=0)
        median_trend = np.nanmedian(valid_magnitudes, axis=0)

        elapsed_time = valid_times - valid_times[0]

        line = ax.plot(elapsed_time, median_trend, linewidth=1.5, label=acceleration_name)[0]
        ax.fill_between(
            elapsed_time,
            lower_envelope,
            upper_envelope,
            color=line.get_color(),
            alpha=0.25,
        )

    ax.set_xlabel("Elapsed time [s]")
    ax.set_ylabel("Acceleration magnitude [m/s^2]")
    ax.set_yscale("log")
    ax.set_title("Probe Acceleration Magnitudes with Spread")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return fig, ax

def get_accelerations_dict(
    simulator: DynamicsSimulator,
    spherical_harmonics_used: list[tuple[int, int]],
) -> dict[str, np.ndarray]:
    """Extract acceleration history from a single-arc simulator."""
    acceleration_history = {}
    acceleration_history["Times"] = np.array(list(simulator.state_history.keys()))
    accelerations = np.array(list(simulator.dependent_variable_history.values()))
    for i, (degree, order) in enumerate(spherical_harmonics_used):
        if degree == 0 and order == 0:
            acceleration_history["Point-mass gravity"] = accelerations[:, i * 3 : (i + 1) * 3]
        else:
            acceleration_history[f"C{degree:01d}{order:01d}"] = (
                accelerations[:, i * 3 : (i + 1) * 3]
            )
    i += 1
    acceleration_history["Sun"] = accelerations[:, i * 3 : (i + 1) * 3]
    i += 1
    acceleration_history["Earth"] = accelerations[:, i * 3 : (i + 1) * 3]
    i += 1
    acceleration_history["Mars"] = accelerations[:, i * 3 : (i + 1) * 3]
    i += 1
    acceleration_history["Jupiter"] = accelerations[:, i * 3 : (i + 1) * 3]
    i += 1
    if accelerations.shape[1] > i * 3:
        acceleration_history["Radiation pressure"] = accelerations[:, i * 3 : (i + 1) * 3]

    return acceleration_history

# ============================================================================
# PROPAGATION
# ============================================================================

body_settings.add_empty_settings(observer_name)
observer_simulator = create_single_arc_simulator(
    observer_name,
    body_settings,
    observer_initial_state,
    t_init,
    propagation_setup.propagator.time_termination(t_final),
)

for probe in probe_names:
    body_settings.add_empty_settings(probe)
    probe_settings = body_settings.get(probe)
    probe_settings.radiation_pressure_target_settings = (
        environment_setup.radiation_pressure.cannonball_radiation_target(
            reference_area=probe_reference_area,
            radiation_pressure_coefficient=1.2,
            per_source_occulting_bodies={"Sun": [small_body_name]},
        )
    )
    probe_settings.rigid_body_settings = (
        environment_setup.rigid_body.constant_rigid_body_properties(mass=probe_mass)
    )

probe_simulators = {
    probe: create_single_arc_simulator(
        probe,
        body_settings,
        probe_initial_states[probe],
        probe_initial_times[probe],
        create_probe_termination_settings(probe),
        include_radiation_pressure=True
    )
    for probe in probe_names
}

simulators_per_body = {observer_name: observer_simulator, **probe_simulators}
state_history_per_body = {
    body_name: simulator.state_history
    for body_name, simulator in simulators_per_body.items()
}

full_body_list = [observer_name, *probe_names]

fig, ax = trajectory_3d(
    state_history_per_body,
    central_body_name=small_body_name,
    mark_size=25,
)
u = np.linspace(0.0, 2.0 * np.pi, 60)
v = np.linspace(0.0, np.pi, 30)
x = surface_radius * np.outer(np.cos(u), np.sin(v))
y = surface_radius * np.outer(np.sin(u), np.sin(v))
z = surface_radius * np.outer(np.ones_like(u), np.cos(v))
ax.plot_wireframe(x, y, z, color="gray", alpha=0.3, linewidth=0.5)
fig.savefig(CASE_STUDY_OUTPUT / "trajectory_3d.svg", dpi=300)

fig, ax = trajectory_3d_no_identification(
    state_history_per_body,
    bodies_to_identify=[observer_name],
    central_body_name=small_body_name,
    mark_size=25,
)
fig.savefig(CASE_STUDY_OUTPUT / "trajectory_3d_no_identification.svg", dpi=300)

plt.show()

# Extract acceleration histories from each body simulator.
acceleration_history_per_body = {
    body_name: get_accelerations_dict(simulator, spherical_harmonics_to_measure)
    for body_name, simulator in simulators_per_body.items()
}

acceleration_history_per_probe = {
    probe_name: get_accelerations_dict(simulator, spherical_harmonics_to_measure)
    for probe_name, simulator in probe_simulators.items()
}

summary_lines = [
    f"{small_body_name}: observer a {4000.0 * scenario_body.length_scale:.0f} m, {number_of_random_probes} "
    f"probes launched at {0.06 * scenario_body.speed_scale:.4f} +- {0.04 * scenario_body.speed_scale:.4f} m/s "
    f"from {surface_radius:.1f} m",
    "body | acceleration | median magnitude m/s^2 | max magnitude m/s^2 | median ratio to point mass",
]
for label, histories in (
    ("observer", [acceleration_history_per_body[observer_name]]),
    ("probes", list(acceleration_history_per_probe.values())),
):
    for acceleration_name in histories[0]:
        if acceleration_name == "Times":
            continue
        magnitudes = np.concatenate([
            np.linalg.norm(history[acceleration_name], axis=1) for history in histories
        ])
        ratios = magnitudes / np.concatenate([
            np.linalg.norm(history["Point-mass gravity"], axis=1) for history in histories
        ])
        nonzero = magnitudes > 0 # radiation pressure is zero in eclipse
        summary_lines.append(
            f"{label} | {acceleration_name} | {np.median(magnitudes[nonzero]):.3e} | "
            f"{magnitudes.max():.3e} | {np.median(ratios[nonzero]):.3e}"
        )
(CASE_STUDY_OUTPUT / "summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))

observer_acceleration_fig, observer_acceleration_ax = plot_acceleration_magnitudes(
    acceleration_history_per_body[observer_name],
    observer_name,
)
observer_acceleration_fig.savefig(
    CASE_STUDY_OUTPUT / "observer_acceleration_magnitudes.svg", dpi=300
)

first_probe_name = probe_names[0]
probe_acceleration_fig, probe_acceleration_ax = plot_acceleration_magnitudes(
    acceleration_history_per_probe[first_probe_name],
    first_probe_name,
)
probe_acceleration_fig.savefig(
    CASE_STUDY_OUTPUT / f"{first_probe_name}_acceleration_magnitudes.svg", dpi=300
)

probe_spread_fig, probe_spread_ax = plot_probe_acceleration_spread(
    acceleration_history_per_probe,
    list(acceleration_history_per_probe.keys()),
)
probe_spread_fig.savefig(CASE_STUDY_OUTPUT / "probe_acceleration_spread.svg", dpi=300)

plt.show()
