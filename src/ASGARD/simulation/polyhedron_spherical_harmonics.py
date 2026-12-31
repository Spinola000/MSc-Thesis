"""Spherical-harmonic coefficients of a constant-density polyhedron, after Werner (1997).

Werner, R. A. (1997). Spherical harmonic coefficients for the potential of a constant-density
polyhedron. Computers & Geosciences 23(10), 1071-1077. Equation numbers below refer to it.

The integrand of each coefficient (Eq. 3) is a homogeneous polynomial of degree n in the Cartesian
coordinates x', y', z'. The polyhedron is split into one tetrahedron per facet, with its fourth
vertex at the origin, and each tetrahedron is mapped onto the standard one with
x' = x1 X + x2 Y + x3 Z (and the same for y', z'), where (x1, y1, z1), (x2, ...), (x3, ...) are the
facet vertices (Eq. 10). In X, Y, Z the integrand is a "trinomial", sum over i + j + k = n of
t_ijk X^i Y^j Z^k, stored here as an array t[i, j] of shape (n + 1, n + 1) with k = n - i - j
implied. The recurrences (Eqs. 4-9) build the trinomials of degree n from those of degree n - 1
and n - 2, and the integral over the standard tetrahedron of X^i Y^j Z^k is i! j! k! / (n + 3)!
(Eq. 12). The determinant of the mapping is signed, so tetrahedra outside the body subtract.
(Claude, 2026-12-20)
"""
from dataclasses import dataclass
from math import factorial, sqrt
from pathlib import Path

import numpy as np
from tudatpy.astro import polyhedron_utilities


@dataclass(frozen=True, slots=True)
class Polyhedron:
    """Closed triangular mesh of a body.

    Attributes:
        vertices: (N, 3) vertex coordinates [m].
        facets: (F, 3) 0-based vertex indices of each facet, counter-clockwise seen from outside.
    """

    vertices: np.ndarray
    facets: np.ndarray

    @classmethod
    def from_obj(cls, path: str | Path, length_unit: float = 1e3) -> "Polyhedron":
        """Read the 'v' and 'f' records of a Wavefront OBJ file (1-based facet indices).

        Args:
            path: OBJ file.
            length_unit: Metres per length unit of the file (1e3 for km).
        """
        vertices, facets = [], []
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f":
                facets.append([int(index.split("/")[0]) for index in fields[1:4]])
        return cls(
            vertices=np.array(vertices) * length_unit,
            facets=np.array(facets, dtype=np.int32) - 1,
        )

    def check_closed_and_oriented(self) -> None:
        """Raise ValueError unless every edge is shared by two facets that run it opposite ways.

        This is what makes the signed tetrahedron volumes add up to the volume of the body.
        """
        edges = [
            (int(facet[i]), int(facet[(i + 1) % 3])) for facet in self.facets for i in range(3)
        ]
        edge_set = set(edges)
        if len(edge_set) != len(edges):
            raise ValueError("A directed edge belongs to more than one facet.")
        unpaired = [edge for edge in edge_set if (edge[1], edge[0]) not in edge_set]
        if unpaired:
            raise ValueError(f"{len(unpaired)} edges have no opposite edge: the mesh is open.")

    @property
    def volume(self) -> float:
        return polyhedron_utilities.volume(self.vertices, self.facets)

    @property
    def centroid(self) -> np.ndarray:
        return polyhedron_utilities.centroid(self.vertices, self.facets)

    @property
    def brillouin_radius(self) -> float:
        """Radius of the smallest sphere about the origin that encloses the body [m]."""
        return float(np.max(np.linalg.norm(self.vertices, axis=1)))

    def centered(self) -> "Polyhedron":
        """Same mesh translated so that its constant-density centroid is the origin."""
        return Polyhedron(
            vertices=polyhedron_utilities.modify_centroid(
                self.vertices, self.facets, np.zeros(3)
            ),
            facets=self.facets,
        )

    def rotated(self, rotation_matrix: np.ndarray) -> "Polyhedron":
        """Same mesh with every vertex rotated, v -> rotation_matrix @ v."""
        return Polyhedron(vertices=self.vertices @ rotation_matrix.T, facets=self.facets)

    def inertia_tensor(self, density: float) -> np.ndarray:
        """Inertia tensor about the origin's axes, through the centroid [kg m^2]."""
        return polyhedron_utilities.inertia_tensor_from_density(
            self.vertices, self.facets, density
        )


def multiply_trinomial_by_linear(trinomial: np.ndarray, linear: np.ndarray) -> np.ndarray:
    """Multiply trinomials of degree n by linear ones, l1 X + l2 Y + l3 Z, per facet.

    Args:
        trinomial: (F, n + 1, n + 1) coefficients t[i, j] of X^i Y^j Z^(n - i - j).
        linear: (F, 3) coefficients (l1, l2, l3).

    Returns:
        (F, n + 2, n + 2) coefficients of the product, of degree n + 1.
    """
    n = trinomial.shape[1] - 1
    product = np.zeros((trinomial.shape[0], n + 2, n + 2))
    product[:, 1:, :-1] += linear[:, 0, None, None] * trinomial  # X raises i
    product[:, :-1, 1:] += linear[:, 1, None, None] * trinomial  # Y raises j
    product[:, :-1, :-1] += linear[:, 2, None, None] * trinomial  # Z raises the implied k
    return product


def spherical_harmonics_from_polyhedron(
        polyhedron: Polyhedron,
        max_degree: int,
        reference_radius: float,
        normalized: bool = True,
        facet_chunk_size: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact spherical-harmonic coefficients of a constant-density polyhedron (Werner, 1997).

    The coefficients are about the origin and axes of the polyhedron's coordinates. Centre the
    polyhedron first (`Polyhedron.centered`) for C_1m = S_11 = 0. The density cancels out.

    Args:
        polyhedron: Closed, consistently oriented mesh (`Polyhedron.check_closed_and_oriented`).
        max_degree: Highest degree computed.
        reference_radius: Reference radius a of the expansion [m].
        normalized: True for fully normalised coefficients (Eqs. 7-9), with the normalisation
            factor sqrt((2 - delta_0m)(2n + 1)(n - m)!/(n + m)!) of Heiskanen & Moritz (1967) and
            tudat, without Condon-Shortley phase. False for unnormalised ones (Eqs. 4-6).
        facet_chunk_size: Facets processed at once (memory use grows with it).

    Returns:
        (max_degree + 1, max_degree + 1) lower-triangular arrays of the cosine and sine
        coefficients, indexed [n, m]; the sine coefficients of order 0 are zero.
    """
    cosine = np.zeros((max_degree + 1, max_degree + 1))
    sine = np.zeros((max_degree + 1, max_degree + 1))

    # Integral over the standard tetrahedron of X^i Y^j Z^k: i! j! k! / (n + 3)! (Eq. 12)
    integration_factors = []
    for n in range(max_degree + 1):
        factors = np.zeros((n + 1, n + 1))
        for i in range(n + 1):
            for j in range(n + 1 - i):
                factors[i, j] = (
                    factorial(i) * factorial(j) * factorial(n - i - j) / factorial(n + 3)
                )
        integration_factors.append(factors)

    for start in range(0, len(polyhedron.facets), facet_chunk_size):
        # (F, vertex, coordinate)
        corners = polyhedron.vertices[polyhedron.facets[start:start + facet_chunk_size]]
        corners = corners / reference_radius

        x_linear, y_linear, z_linear = corners[:, :, 0], corners[:, :, 1], corners[:, :, 2]

        jacobian_determinant = np.linalg.det(corners.transpose(0, 2, 1))

        cosine_rows: list[list[np.ndarray]] = []
        sine_rows: list[list[np.ndarray]] = []

        for n in range(max_degree + 1):
            cosine_row: list[np.ndarray] = [np.empty(0)] * (n + 1)
            sine_row: list[np.ndarray] = [np.empty(0)] * (n + 1)
            if n == 0:
                # (4a), (7a)
                cosine_row[0] = np.ones((len(corners), 1, 1))
                sine_row[0] = np.zeros((len(corners), 1, 1))
            else:
                previous_cosine, previous_sine = cosine_rows[-1], sine_rows[-1]
                # Sectorial m = n: (4b, 4c), (7b, 7c)
                if n == 1:
                    factor = 1 / sqrt(3) if normalized else 1.0
                    cosine_row[1] = factor * multiply_trinomial_by_linear(
                        previous_cosine[0], x_linear
                    )
                    sine_row[1] = factor * multiply_trinomial_by_linear(
                        previous_cosine[0], y_linear
                    )
                else:
                    factor = (
                        (2 * n - 1) / sqrt(2 * n * (2 * n + 1)) if normalized else 1 / (2 * n)
                    )
                    cosine_row[n] = factor * (
                        multiply_trinomial_by_linear(previous_cosine[n - 1], x_linear)
                        - multiply_trinomial_by_linear(previous_sine[n - 1], y_linear)
                    )
                    sine_row[n] = factor * (
                        multiply_trinomial_by_linear(previous_cosine[n - 1], y_linear)
                        + multiply_trinomial_by_linear(previous_sine[n - 1], x_linear)
                    )
                # Subdiagonal m = n - 1: (6), (9)
                factor = (2 * n - 1) / sqrt(2 * n + 1) if normalized else 1.0
                cosine_row[n - 1] = factor * multiply_trinomial_by_linear(
                    previous_cosine[n - 1], z_linear
                )
                sine_row[n - 1] = factor * multiply_trinomial_by_linear(
                    previous_sine[n - 1], z_linear
                )
                # Vertical m <= n - 2: (5), (8)
                for m in range(n - 1):
                    if normalized:
                        z_factor = (2 * n - 1) * sqrt(
                            (2 * n - 1) / ((2 * n + 1) * (n + m) * (n - m))
                        )
                        r_factor = sqrt(
                            (2 * n - 3) * (n + m - 1) * (n - m - 1)
                            / ((2 * n + 1) * (n + m) * (n - m))
                        )
                    else:
                        z_factor = (2 * n - 1) / (n + m)
                        r_factor = (n - m - 1) / (n + m)
                    for row, previous, second_previous in (
                        (cosine_row, previous_cosine, cosine_rows[-2]),
                        (sine_row, previous_sine, sine_rows[-2]),
                    ):
                        # r'^2 T = x'(x'T) + y'(y'T) + z'(z'T)
                        r_squared_term = sum(
                            multiply_trinomial_by_linear(
                                multiply_trinomial_by_linear(second_previous[m], linear), linear
                            )
                            for linear in (x_linear, y_linear, z_linear)
                        )
                        row[m] = (
                            z_factor * multiply_trinomial_by_linear(previous[m], z_linear)
                            - r_factor * r_squared_term
                        )

            for m in range(n + 1):
                cosine[n, m] += np.einsum(
                    "fij,ij,f->", cosine_row[m], integration_factors[n], jacobian_determinant
                )
                if m > 0:
                    sine[n, m] += np.einsum(
                        "fij,ij,f->", sine_row[m], integration_factors[n], jacobian_determinant
                    )
            cosine_rows = [*cosine_rows[-1:], cosine_row]
            sine_rows = [*sine_rows[-1:], sine_row]

    # Constant density: sigma / M = 1 / V, with V in units of a^3 like the determinants
    scaled_volume = polyhedron.volume / reference_radius**3
    return cosine / scaled_volume, sine / scaled_volume
