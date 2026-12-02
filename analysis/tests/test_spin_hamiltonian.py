# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Checks of the spin Hamiltonian, the rotation and the symmetry conventions."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from nvodmr.spin_hamiltonian import (
    GAMMA_MHZ_PER_MT,
    NV_AXES,
    SX,
    SX2_MINUS_SY2,
    SY,
    SZ,
    Z_AXIS,
    angles_to_nv_axes,
    canonical_operation,
    field_direction,
    polar_angles,
    rotation_matrix,
    transition_frequencies,
    zeeman_directions,
)

D, E = 2872.0, 3.2  # MHz
RNG = np.random.default_rng(20260315)
DIRECTIONS = [v / np.linalg.norm(v) for v in RNG.normal(size=(50, 3))]
SIGNED_PERMUTATIONS = [
    np.diag(signs)[list(order)]
    for order in itertools.permutations(range(3))
    for signs in itertools.product((1, -1), repeat=3)
]


def test_spin_one_algebra() -> None:
    """The matrices obey [Sx, Sy] = i Sz and S^2 = s(s + 1) = 2."""
    assert np.allclose(SX @ SY - SY @ SX, 1j * SZ)
    assert np.allclose(SX @ SX + SY @ SY + SZ @ SZ, 2 * np.eye(3))
    assert np.allclose(SX2_MINUS_SY2, SX @ SX - SY @ SY)


def test_gyromagnetic_ratio() -> None:
    """The gyromagnetic ratio is g mu_B / h with g = 2.0026 (CODATA mu_B / h)."""
    assert pytest.approx(2.0026 * 13.9962449361, rel=1e-7) == GAMMA_MHZ_PER_MT


@pytest.mark.parametrize("direction", DIRECTIONS[:5])
def test_zero_field_lines(direction: np.ndarray) -> None:
    """At zero field every orientation has its two lines at D - E and D + E."""
    expected = [D - E] * 4 + [D + E] * 4
    assert np.allclose(transition_frequencies(0.0, direction, D, E), expected)


def test_field_along_an_nv_axis() -> None:
    """With B along an NV axis and E = 0, that orientation has lines at D +- gamma B."""
    field_mt = 10.0
    lines = transition_frequencies(field_mt, NV_AXES[0], D, 0.0)
    gamma_b = GAMMA_MHZ_PER_MT * field_mt
    assert lines[0] == pytest.approx(D - gamma_b, abs=1e-9)
    assert lines[-1] == pytest.approx(D + gamma_b, abs=1e-9)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_rotation_matrix(direction: np.ndarray) -> None:
    """R is a proper rotation that turns the field direction into z."""
    R = rotation_matrix(direction, Z_AXIS)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(R @ direction, Z_AXIS)


@pytest.mark.parametrize("direction", [Z_AXIS, -Z_AXIS])
def test_rotation_matrix_parallel_and_antiparallel(direction: np.ndarray) -> None:
    """The special cases of Rodrigues' formula are proper rotations too."""
    R = rotation_matrix(direction, Z_AXIS)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(R @ direction, Z_AXIS)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_zeeman_direction_has_cos_alpha_along_z(direction: np.ndarray) -> None:
    """d_z is the cosine of the angle between the field and the NV axis."""
    d = zeeman_directions(direction)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.allclose(d[:, 2], NV_AXES @ direction)


@pytest.mark.parametrize("field_mt", [0.5, 5.0, 20.0, 35.0])
@pytest.mark.parametrize("direction", DIRECTIONS[:10])
def test_reference_level_is_lowest(field_mt: float, direction: np.ndarray) -> None:
    """Below 35 mT the transitions start from the lowest eigenstate."""
    d = zeeman_directions(direction)
    expected = []
    for dx, dy, dz in d:
        H = (
            D * SZ @ SZ
            + E * SX2_MINUS_SY2
            + GAMMA_MHZ_PER_MT * field_mt * (dx * SX + dy * SY + dz * SZ)
        )
        levels = np.linalg.eigvalsh(H)
        expected.extend(levels[1:] - levels[0])
    lines = transition_frequencies(field_mt, direction, D, E)
    assert np.allclose(lines, np.sort(expected))


@pytest.mark.parametrize(
    ("theta", "phi"), [(0.71, 0.98), (0.3, 2.5), (1.2, 4.0), (2.0, 0.4)]
)
def test_mirror_symmetries(theta: float, phi: float) -> None:
    """The mirror planes (100) and (010) leave the calculated spectrum unchanged."""
    fields = np.linspace(1, 33, 12)
    reference = transition_frequencies(fields, field_direction(theta, phi), D, E)
    for image in (-phi, np.pi - phi, np.pi + phi):
        lines = transition_frequencies(fields, field_direction(theta, image), D, E)
        assert np.allclose(lines, reference, rtol=0, atol=1e-8)


def test_field_sign_is_ignored() -> None:
    """Positive and negative fields of the same magnitude give the same lines."""
    direction = field_direction(0.71, 0.98)
    fields = np.linspace(1, 33, 12)
    assert np.array_equal(
        transition_frequencies(-fields, direction, D, E),
        transition_frequencies(fields, direction, D, E),
    )


def test_axis_permutation_changes_the_spectrum_only_through_e() -> None:
    """Swapping x and y gives the same spectrum for E = 0 but not for E > 0."""
    fields = np.linspace(1, 33, 12)
    direction = field_direction(0.71, 0.98)
    swapped = direction[[1, 0, 2]]
    for E_value, equal in ((0.0, True), (E, False)):
        a = transition_frequencies(fields, direction, D, E_value)
        b = transition_frequencies(fields, swapped, D, E_value)
        assert np.allclose(a, b, rtol=0, atol=1e-8) == equal


@pytest.mark.parametrize("direction", DIRECTIONS[:10])
def test_angles_to_nv_axes_are_invariant_under_the_cubic_group(
    direction: np.ndarray,
) -> None:
    """All 48 signed permutations of the coordinates keep the angles to the NV axes."""
    reference = angles_to_nv_axes(direction)
    for operation in SIGNED_PERMUTATIONS:
        assert np.allclose(angles_to_nv_axes(operation @ direction), reference)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_canonical_operation(direction: np.ndarray) -> None:
    """The operation maps a direction to 0 <= x <= y <= z without changing angles."""
    operation = canonical_operation(direction)
    image = operation @ direction
    assert np.allclose(operation @ operation.T, np.eye(3))
    assert np.all(image >= 0)
    assert np.all(np.diff(image) >= 0)
    assert np.allclose(angles_to_nv_axes(image), angles_to_nv_axes(direction))
    theta, phi = polar_angles(image)
    assert theta <= np.radians(54.74)
    assert np.radians(45) <= phi <= np.radians(90)


def test_polar_angles_invert_field_direction() -> None:
    """polar_angles is the inverse of field_direction."""
    theta, phi = polar_angles(field_direction(0.71, 0.98))
    assert (theta, phi) == pytest.approx((0.71, 0.98))
