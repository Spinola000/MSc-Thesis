"""Small bodies of scenarios A (Bennu), B (Apophis) and C (Ryugu).

Lengths set for Bennu are scaled to the other bodies with the reference radius, and speeds with
the escape velocity, so that the three bodies are tested on the same trajectories in units of R
and T = sqrt(R^3/mu).
"""
from dataclasses import dataclass
from enum import Enum

import numpy as np
from tudatpy.astro import frame_conversion
from tudatpy.dynamics import environment_setup
from tudatpy.interface import spice

from ASGARD.simulation.simulation_inputs import get_rnd_kaula_coeff_matrices

# Hockman et al. (2022), Table 2
KAULA_ZONAL = 0.084
STD_KAULA_ZONAL = 0.021
KAULA_ALPHA_ZONAL = 2.08
STD_KAULA_ALPHA_ZONAL = 0.13
KAULA_RMS = 0.026
STD_KAULA_RMS = 0.005
KAULA_ALPHA_RMS = 2.01
STD_KAULA_ALPHA_RMS = 0.12


@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioBody:
    name: str
    gravitational_parameter: float # m^3/s^2
    reference_radius: float # m
    naif_id: int | None = None # checked against SPICE, None for Bennu (IAU_Bennu frame)
    pole_ecliptic_longitude: float | None = None # deg, ECLIPJ2000
    pole_ecliptic_latitude: float | None = None # deg, ECLIPJ2000
    rotation_period: float | None = None # s, None to rotate with the IAU_<name> SPICE frame

    def get_pole(self, epoch: float, frame_orientation: str = "J2000") -> np.ndarray:
        """Unit vector of the positive spin axis.

        Bodies without a rotation period take the pole of their IAU_<name> SPICE frame, the
        others convert their ecliptic pole with SPICE. SPICE kernels must be loaded.

        Args:
            epoch: Epoch at which the pole is expressed [s].
            frame_orientation: Inertial frame the vector is expressed in.

        Returns:
            The pole direction in `frame_orientation`.
        """
        if self.rotation_period is None:
            return spice.compute_rotation_matrix_between_frames(
                f"IAU_{self.name}", frame_orientation, epoch
            )[:, 2]
        longitude = np.deg2rad(self.pole_ecliptic_longitude)
        latitude = np.deg2rad(self.pole_ecliptic_latitude)
        return spice.compute_rotation_matrix_between_frames(
            "ECLIPJ2000", frame_orientation, epoch
        ) @ np.array([
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ])

    def get_rotation_period(self) -> float:
        """Sidereal rotation period [s], from the PM rate of the SPICE PCK when not set.

        SPICE kernels must be loaded for a body without `rotation_period`.
        """
        if self.rotation_period is not None:
            return self.rotation_period
        return 360 / spice.get_body_properties(self.name, "PM", 3)[1] * 86400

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
        gravitational_parameter=3.0, # Pedros-Faura & Mitchell (2024), Table 1
        reference_radius=170, # Brozovic et al. (2018)
        naif_id=20099942,
        pole_ecliptic_longitude=250.0, # Pravec et al. (2014)
        pole_ecliptic_latitude=-75.0,
        rotation_period=30.56 * 3600,
    )
    RYUGU = ScenarioBody(
        name="Ryugu",
        gravitational_parameter=30.0, # Watanabe et al. (2019)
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
        kaula_K_zonal: float = KAULA_ZONAL,
        kaula_std_K_zonal: float = STD_KAULA_ZONAL,
        kaula_alpha_zonal: float = KAULA_ALPHA_ZONAL,
        kaula_std_alpha_zonal: float = STD_KAULA_ALPHA_ZONAL,
        kaula_K_rms: float = KAULA_RMS,
        kaula_std_K_rms: float = STD_KAULA_RMS,
        kaula_alpha_rms: float = KAULA_ALPHA_RMS,
        kaula_std_alpha_rms: float = STD_KAULA_ALPHA_RMS,
) -> None:
    """Add the small body with its SPICE ephemeris, rotation and Kaula gravity field.

    A body without a rotation period takes the simple rotation of its IAU_<name> SPICE frame
    (Bennu). The others rotate uniformly about the pole of `ScenarioBody.get_pole`, with the prime
    meridian at 0 deg at `initial_time`.

    The Kaula defaults are Bennu's, from Hockman et al. (2022), Gravity Poppers, Table 2,
    forward-modelled from the shape by McMahon et al. (2016), Understanding Kaula's Rule for Small
    Bodies, LPSC #2129. They are fit at Bennu's volume-equivalent radius and applied unscaled at
    each body's volume-equivalent radius, so every body has a normalised field as rough as Bennu's.

    SPICE kernels must be loaded before calling this.

    Args:
        body_settings: Settings the small body is added to.
        body: Small body to add.
        initial_time: Epoch of the rotation model's initial orientation [s].
        gravity_field_degree: Maximum degree of the spherical-harmonic field.
        gravity_field_order: Maximum order of the spherical-harmonic field.
        gravity_field_seed: Seed of the Kaula draw; the same seed gives the same normalised field.
        global_frame_orientation: Base frame of the ephemeris and rotation model.
        kaula_K_zonal: Kaula K of the absolute zonal coefficients.
        kaula_std_K_zonal: Standard deviation of `kaula_K_zonal` in the draw.
        kaula_alpha_zonal: Kaula exponent of the zonal coefficients.
        kaula_std_alpha_zonal: Standard deviation of `kaula_alpha_zonal` in the draw.
        kaula_K_rms: Kaula K of the RMS of the non-zonal coefficients.
        kaula_std_K_rms: Standard deviation of `kaula_K_rms` in the draw.
        kaula_alpha_rms: Kaula exponent of the non-zonal coefficients.
        kaula_std_alpha_rms: Standard deviation of `kaula_alpha_rms` in the draw.

    Raises:
        ValueError: SPICE maps `body.name` to an ID other than `body.naif_id`.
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
        pole = body.get_pole(initial_time, global_frame_orientation)
        small_body_settings.rotation_model_settings = environment_setup.rotation_model.simple(
            base_frame=global_frame_orientation,
            target_frame=body.name,
            initial_orientation=frame_conversion.inertial_to_body_fixed_rotation_matrix(
                np.arcsin(pole[2]),
                np.arctan2(pole[1], pole[0]),
                0.0,
            ),
            initial_time=initial_time,
            rotation_rate=2 * np.pi / body.rotation_period,
        )

    normalized_cosine_coefficients, normalized_sine_coefficients = get_rnd_kaula_coeff_matrices(
        max_degree=gravity_field_degree,
        max_order=gravity_field_order,
        K_zonal=kaula_K_zonal,
        std_K_zonal=kaula_std_K_zonal,
        K_rms=kaula_K_rms,
        std_K_rms=kaula_std_K_rms,
        alpha_rms=kaula_alpha_rms,
        std_alpha_rms=kaula_std_alpha_rms,
        alpha_zonal=kaula_alpha_zonal,
        std_alpha_zonal=kaula_std_alpha_zonal,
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
