# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""NV ground-state spin Hamiltonian and the conventions for the field direction.

For each of the four NV orientations (SI Eq. S2)

    H = D Sz^2 + E (Sx^2 - Sy^2) + g muB |B| (dx Sx + dy Sy + dz Sz),

with the spin-1 matrices in the basis (m_S = +1, 0, -1) and z along the NV
axis. The unit vector d gives the field direction relative to the NV axis:
d = R n, where n is the NV axis and R the rotation that turns the field
direction into z (Rodrigues' formula, SI Eq. S3). Then dz = cos(alpha), with
alpha the angle between the field and the NV axis, and the transverse part of
d has length sin(alpha). Its direction relative to the x and y axes of the E
term follows from this construction and is not fitted.

For each orientation, the two ODMR transitions start from the eigenstate with
the largest m_S = 0 weight, which below 35 mT is the lowest eigenstate. The
spectrum does not change when the field is reversed, so only |B| enters.

Field directions are unit vectors in the cubic crystal frame (SI Fig. S4),
given by the polar angle theta from [001] and the azimuth phi from [100]
towards [010]. The set of NV axes, taken without their sign, is invariant
under the 48 operations of the cubic point group: permutations and sign
changes of the coordinates. Directions related by these operations have the
same angles to the NV axes, and their spectra differ only through the E
term. The representative used for quoting a direction has
0 <= Bx <= By <= Bz, i.e. theta <= 54.7 deg and 45 deg <= phi <= 90 deg
(canonical_operation).

Units: frequencies, D and E in MHz; fields in mT; angles in radians unless a
name ends in _deg.
"""

from __future__ import annotations

import numpy as np

from . import FloatArray

G_FACTOR = 2.0026
BOHR_MAGNETON_MHZ_PER_MT = 13.996245  # mu_B / h
GAMMA_MHZ_PER_MT = G_FACTOR * BOHR_MAGNETON_MHZ_PER_MT

NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)

# Spin-1 matrices in the basis (m_S = +1, 0, -1).
SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex) / np.sqrt(2)
SY = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)
SX2_MINUS_SY2 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex)
Z_AXIS = np.array([0.0, 0.0, 1.0])


def field_direction(theta: float, phi: float) -> FloatArray:
    """Return the unit vector with polar angle theta and azimuth phi (rad).

    Parameters
    ----------
    theta
        Angle from [001] (rad).
    phi
        Angle from [100] towards [010] (rad).

    Returns
    -------
    FloatArray
        Unit vector in the cubic crystal frame, shape (3,).
    """
    return np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )


def angles_to_nv_axes(direction: FloatArray) -> FloatArray:
    """Return the acute angles between a direction and the four NV axes.

    Unlike theta and phi, these angles do not depend on how the cubic axes
    are labeled.

    Parameters
    ----------
    direction
        Field direction in the cubic crystal frame; need not be normalized.

    Returns
    -------
    FloatArray
        Angles (deg), ascending, shape (4,).
    """
    cosines = NV_AXES @ (direction / np.linalg.norm(direction))
    return np.sort(np.degrees(np.arccos(np.clip(np.abs(cosines), 0, 1))))


def rotation_matrix(v1: FloatArray, v2: FloatArray) -> FloatArray:
    """Return the rotation matrix that turns the direction v1 into v2.

    Rodrigues' formula with the axis u = v1 x v2 / |v1 x v2| and the cosine c
    and sine s of the rotation angle:

        R = c I + s [u]_x + (1 - c) u u^T,

    where [u]_x is the cross-product matrix of u.

    Parameters
    ----------
    v1, v2
        Directions; need not be normalized.

    Returns
    -------
    FloatArray
        Orthogonal matrix with determinant +1, shape (3, 3).
    """
    v1 = np.asarray(v1, dtype=float) / np.linalg.norm(v1)
    v2 = np.asarray(v2, dtype=float) / np.linalg.norm(v2)
    axis = np.cross(v1, v2)
    c, s = float(v1 @ v2), float(np.linalg.norm(axis))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # Antiparallel: a rotation by pi about any axis perpendicular to v1.
        helper = np.eye(3)[np.argmin(np.abs(v1))]
        u = np.cross(v1, helper)
        u /= np.linalg.norm(u)
        return 2 * np.outer(u, u) - np.eye(3)
    u = axis / s
    cross_matrix = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return c * np.eye(3) + s * cross_matrix + (1 - c) * np.outer(u, u)


def zeeman_directions(direction: FloatArray) -> FloatArray:
    """Return the unit vectors d of the Zeeman term of the four NV orientations.

    Parameters
    ----------
    direction
        Field direction in the cubic crystal frame.

    Returns
    -------
    FloatArray
        The NV axes rotated by the rotation that turns the field direction
        into z, shape (4, 3).
    """
    return NV_AXES @ rotation_matrix(direction, Z_AXIS).T


def transition_frequencies(
    field_mt: float | FloatArray, direction: FloatArray, D: float, E: float
) -> FloatArray:
    """Return the eight ODMR transition frequencies of the four NV orientations.

    Parameters
    ----------
    field_mt
        Field magnitude (mT), a scalar or an array of shape (n,). The sign
        is ignored, because reversing the field leaves the spectrum unchanged.
    direction
        Field direction in the cubic crystal frame, a unit vector.
    D, E
        Zero-field splitting parameters (MHz).

    Returns
    -------
    FloatArray
        Frequencies (MHz), ascending; shape (8,) for a scalar field and
        (n, 8) otherwise.
    """
    b = np.abs(np.atleast_1d(np.asarray(field_mt, dtype=float)))  # (n,)
    d = zeeman_directions(direction)  # (4, 3)
    zeeman_unit = (
        d[:, 0, None, None] * SX + d[:, 1, None, None] * SY + d[:, 2, None, None] * SZ
    )  # (4, 3, 3)
    H = (
        D * SZ @ SZ
        + E * SX2_MINUS_SY2
        + GAMMA_MHZ_PER_MT * b[:, None, None, None] * zeeman_unit[None]
    )  # (n, 4, 3, 3)
    energies, states = np.linalg.eigh(H)  # (n, 4, 3) and (n, 4, 3, 3)

    # Reference level: the eigenstate with the largest m_S = 0 component.
    reference = np.argmax(np.abs(states[..., 1, :]) ** 2, axis=-1)  # (n, 4)
    e_reference = np.take_along_axis(energies, reference[..., None], axis=-1)
    others = np.arange(3)[None, None, :] != reference[..., None]
    transitions = (energies - e_reference)[others].reshape(len(b), 8)
    transitions = np.sort(transitions, axis=-1)
    return transitions[0] if np.ndim(field_mt) == 0 else transitions


def polar_angles(direction: FloatArray) -> tuple[float, float]:
    """Return the polar angle theta and the azimuth phi (rad) of a direction.

    Parameters
    ----------
    direction
        Direction in the cubic crystal frame; need not be normalized.

    Returns
    -------
    tuple of float
        theta from [001] in [0, pi] and phi from [100] towards [010] in
        (-pi, pi].
    """
    x, y, z = direction / np.linalg.norm(direction)
    return float(np.arccos(np.clip(z, -1, 1))), float(np.arctan2(y, x))


def canonical_operation(direction: FloatArray) -> FloatArray:
    """Return the cubic symmetry operation that maps a direction to 0 <= x <= y <= z.

    Parameters
    ----------
    direction
        Direction in the cubic crystal frame.

    Returns
    -------
    FloatArray
        Signed permutation matrix M, shape (3, 3); M @ direction has
        non-negative components in ascending order.
    """
    order = np.argsort(np.abs(direction), kind="stable")
    operation = np.zeros((3, 3))
    operation[np.arange(3), order] = np.where(direction[order] < 0, -1.0, 1.0)
    return operation
