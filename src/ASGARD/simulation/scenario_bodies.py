"""Small bodies of scenarios A (Bennu), B (Apophis) and C (Ryugu) for the Simulation Design scripts.

The values are the ones of the case study scripts (Bennu_02_rerun.py, Apophis_01.py, Ryugu_01.py),
where their sources are given. Lengths that the Simulation Design scripts set for Bennu are scaled
to the other bodies with the reference radius, and speeds with the escape velocity, so that the
three bodies are tested on the same trajectories in units of R and T = sqrt(R^3/mu).
"""
from dataclasses import dataclass
from enum import Enum

import numpy as np
from tudatpy.astro import frame_conversion
from tudatpy.dynamics import environment_setup
from tudatpy.interface import spice

from ASGARD.simulation.simulation_inputs import get_rnd_kaula_coeff_matrices


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioBody:
    name: str
    gravitational_parameter: float # m^3/s^2
    reference_radius: float # m
    naif_id: int | None = None # checked against SPICE, None for Bennu (IAU_Bennu frame)
    pole_ecliptic_longitude: float | None = None # deg, ECLIPJ2000
    pole_ecliptic_latitude: float | None = None # deg, ECLIPJ2000
    rotation_period: float | None = None # s, None to rotate with the IAU_<name> SPICE frame

    @property
    def escape_velocity(self) -> float:
        return np.sqrt(2 * self.gravitational_parameter / self.reference_radius)

    @property
    def length_scale(self) -> float:
        """Reference radius relative to Bennu's, to scale Bennu lengths to this body."""
        return self.reference_radius / DefaultScenarioBodies.BENNU.value.reference_radius

    @property
    def speed_scale(self) -> float:
        """Escape velocity relative to Bennu's, to scale Bennu speeds to this body."""
        return self.escape_velocity / DefaultScenarioBodies.BENNU.value.escape_velocity


class DefaultScenarioBodies(Enum):
    BENNU = ScenarioBody(name="Bennu", gravitational_parameter=4.8904496746, reference_radius=246)
    APOPHIS = ScenarioBody(
        name="Apophis",
        gravitational_parameter=3.0,
        reference_radius=170,
        naif_id=20099942,
        pole_ecliptic_longitude=250.0,
        pole_ecliptic_latitude=-75.0,
        rotation_period=30.56 * 3600,
    )
    RYUGU = ScenarioBody(
        name="Ryugu",
        gravitational_parameter=30.0,
        reference_radius=448,
        naif_id=20162173,
        pole_ecliptic_longitude=179.3,
        pole_ecliptic_latitude=-87.44,
        rotation_period=7.63262 * 3600,
    )


def add_scenario_body_settings(
        body_settings: environment_setup.BodyListSettings,
        body: ScenarioBody,
        initial_time: float,
        gravity_field_degree: int,
        gravity_field_order: int,
        gravity_field_seed: int,
        *,
        global_frame_orientation: str = "J2000",
) -> None:
    """Add the small body with its SPICE ephemeris, rotation and Kaula gravity field.

    A body without a rotation period takes the simple rotation of its IAU_<name> SPICE frame
    (Bennu). The others rotate uniformly about their pole, converted from ecliptic to J2000 with
    SPICE, with the prime meridian at 0 deg at `initial_time`, as in Apophis_01.py/Ryugu_01.py.
    The gravity field is the Kaula draw of the Bennu scripts for every body (same normalised
    coefficients for the same seed).
     
    SPICE kernels must be loaded before calling this.
    This function assumes that, when a reference frame needs to be loaded from spice, it is the 
    IAU (International Astronomical Union) frame of the corresponding body.
    """
    if body.naif_id is not None and spice.convert_body_name_to_naif_id(body.name) != body.naif_id:
        raise ValueError(
            f"SPICE does not map {body.name} to {body.naif_id}, see apophis_ryugu_names.tf."
        )

    body_settings.add_empty_settings(body.name)
    small_body_settings = body_settings.get(body.name)
    small_body_settings.ephemeris_settings = environment_setup.ephemeris.direct_spice(
        frame_orientation=global_frame_orientation
    )
    if body.rotation_period is None:
        small_body_settings.rotation_model_settings = (
            environment_setup.rotation_model.simple_from_spice(
                global_frame_orientation, body.name, f"IAU_{body.name}", initial_time
            )
        )
    else:
        longitude = np.deg2rad(body.pole_ecliptic_longitude)
        latitude = np.deg2rad(body.pole_ecliptic_latitude)
        pole_direction = spice.compute_rotation_matrix_between_frames(
            "ECLIPJ2000", global_frame_orientation, initial_time
        ) @ np.array([
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ])
        small_body_settings.rotation_model_settings = environment_setup.rotation_model.simple(
            base_frame=global_frame_orientation,
            target_frame=body.name,
            initial_orientation=frame_conversion.inertial_to_body_fixed_rotation_matrix(
                np.arcsin(pole_direction[2]),
                np.arctan2(pole_direction[1], pole_direction[0]),
                0.0,
            ),
            initial_time=initial_time,
            rotation_rate=2 * np.pi / body.rotation_period,
        )

    normalized_cosine_coefficients, normalized_sine_coefficients = get_rnd_kaula_coeff_matrices(
        max_degree=gravity_field_degree,
        max_order=gravity_field_order,
        K_zonal=0.084,
        std_K_zonal=0.021,
        K_rms=0.026,
        std_K_rms=0.005,
        alpha_rms=2.01,
        std_alpha_rms=0.12,
        alpha_zonal=2.08,
        std_alpha_zonal=0.13,
        min_degree=2,
        seed=gravity_field_seed,
    )
    small_body_settings.gravity_field_settings = environment_setup.gravity_field.spherical_harmonic(
        gravitational_parameter=body.gravitational_parameter,
        reference_radius=body.reference_radius,
        normalized_cosine_coefficients=normalized_cosine_coefficients,
        normalized_sine_coefficients=normalized_sine_coefficients,
        associated_reference_frame=body.name,
    )
    small_body_settings.shape_settings = environment_setup.shape.spherical(body.reference_radius)
