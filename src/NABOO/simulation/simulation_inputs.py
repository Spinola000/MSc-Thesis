""" Module with tools related to simulation setup of optical targets

This module contains tools related to setting up the simulation of optical
targets.

Currently available functions:

"""
import numpy as np
import numpy.random as rnd

from tudatpy.astro import element_conversion


def gen_rnd_surface_initial_states(
    number_of_initial_states: int,
    surface_radius: float,
    *,
    latitude_range: tuple[float, float] = (-30, 30),
    longitude_range: tuple[float, float] = (-30, 30),
    speed_mean: float = 0.1,
    speed_std: float = 0.02,
    flight_path_angle_range: tuple[float, float] = (10, 30),
    heading_angle_range: tuple[float, float] = (0, 360),
    seed: int|None = None
):
    rand_gen = rnd.default_rng(seed)
    initial_states = []
    for _ in range(number_of_initial_states):
        initial_state = element_conversion.spherical_to_cartesian_elementwise(
            radial_distance=surface_radius,
            latitude=np.deg2rad(rand_gen.uniform(*latitude_range)),
            longitude=np.deg2rad(rand_gen.uniform(*longitude_range)),
            speed=rand_gen.normal(speed_mean, speed_std),
            flight_path_angle=np.arccos(rand_gen.uniform(
                np.cos(np.deg2rad(flight_path_angle_range[1])),
                np.cos(np.deg2rad(flight_path_angle_range[0]))
                )),
            heading_angle=np.deg2rad(rand_gen.uniform(*heading_angle_range))
        )
        initial_states.append(initial_state)

    return initial_states