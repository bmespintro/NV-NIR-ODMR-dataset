# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""The orientation fit of script 06 on synthetic resonance frequencies."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from nvodmr.spin_hamiltonian import (
    angles_to_nv_axes,
    canonical_operation,
    field_direction,
    polar_angles,
    transition_frequencies,
)

orientation = importlib.import_module("06_orientation_fit")

THETA, PHI = np.radians(40.55), np.radians(55.92)
D, E = 2872.17, 3.22  # MHz


@pytest.mark.parametrize("phi", [PHI, np.pi / 2 - PHI])
def test_fit_recovers_the_direction(phi: float) -> None:
    """Noise-free frequencies give back the direction, D and the field magnitudes.

    The second case is the mirror image across the (1-10) plane, which the
    quoted direction maps back onto the first.
    """
    rng = np.random.default_rng(4)
    fields = np.linspace(-33, -6, 25)
    magnitudes = np.abs(fields) * 0.985 + 0.5
    direction = field_direction(THETA, phi)
    freqs = transition_frequencies(magnitudes, direction, D, E)
    errors = np.full_like(freqs, 0.1)
    hall = fields + rng.normal(0, 0.2, fields.size)

    model = orientation.OrientationModel(E)
    result = orientation.fit_orientation(model, freqs, errors, hall, (2870.0, E))
    fitted = field_direction(*result.x[:2])
    assert result.x[2] == pytest.approx(D, abs=1e-6)
    assert result.x[3:] == pytest.approx(magnitudes, abs=1e-6)
    assert angles_to_nv_axes(fitted) == pytest.approx(
        angles_to_nv_axes(direction), abs=1e-6
    )
    quoted = np.degrees(polar_angles(canonical_operation(fitted) @ fitted))
    assert quoted == pytest.approx(np.degrees([THETA, PHI]), abs=1e-5)
