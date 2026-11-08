"""Observation Simulators Package

Package containing observation simulators for different scenarios.

Currently implemented simulators include:
- Simple Camera Pixels Simulator: Computes pixel coordinates of targets as observed by one or more
observers.
"""

from .simple_camera_pixels_simulator import SingleBodyCameraPixelsSimulator

__all__ = (
    "SingleBodyCameraPixelsSimulator",
)