# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Checks of the complex Lorentzian and of the multi-line fit."""

from __future__ import annotations

import numpy as np
import pytest

from nvodmr.lineshapes import (
    complex_lorentzian,
    estimate_noise,
    fit_complex_lorentzians,
)

F0, A, W = 2.87, 1e-3, 0.010  # GHz, signal per GHz, GHz
FREQ = np.linspace(2.80, 2.94, 1401)  # 0.1 MHz steps


def test_absorptive_line_height_and_width() -> None:
    """For P = pi the value at f0 is A f0 and the FWHM is W."""
    assert complex_lorentzian(np.array([F0]), F0, A, W, np.pi)[0] == pytest.approx(
        A * F0
    )
    f = np.linspace(F0 - 5 * W, F0 + 5 * W, 200001)
    line = complex_lorentzian(f, F0, A, W, np.pi)
    above_half = f[line >= line.max() / 2]
    assert above_half[-1] - above_half[0] == pytest.approx(W, rel=1e-3)


def test_dispersive_admixture_breaks_the_symmetry() -> None:
    """A phase away from pi makes the line asymmetric about f0."""
    left = complex_lorentzian(np.array([F0 - W]), F0, A, W, np.pi + 0.5)[0]
    right = complex_lorentzian(np.array([F0 + W]), F0, A, W, np.pi + 0.5)[0]
    assert left != pytest.approx(right, rel=1e-2)


def test_noise_estimate_ignores_the_lines() -> None:
    """With eight strong lines on the 1 MHz grid of the maps, it measures the noise.

    The standard deviation of the spectrum is dominated by the lines; the
    estimate stays within 30 % of the white-noise level.
    """
    rng = np.random.default_rng(1)
    f = np.linspace(2.0, 4.0, 2000)
    y = rng.normal(0, 1e-5, f.size)
    for f0 in np.linspace(2.3, 3.6, 8):
        y = y + complex_lorentzian(f, f0, A, W, np.pi)
    assert np.std(y) > 10 * 1e-5
    assert estimate_noise(y) == pytest.approx(1e-5, rel=0.3)


def test_fit_recovers_two_separated_lines() -> None:
    """Two lines 40 MHz apart are recovered within their standard errors."""
    rng = np.random.default_rng(2)
    truth = ((2.85, 1.0e-3, 0.010), (2.89, 0.6e-3, 0.012))
    y = sum(complex_lorentzian(FREQ, f0, a, w, np.pi) for f0, a, w in truth)
    y = y + 1e-4 + rng.normal(0, 2e-5, FREQ.size)
    fit = fit_complex_lorentzians(FREQ, y, (2.848, 2.893))
    assert not fit.phase_free.any()
    for k, (f0, _, w) in enumerate(truth):
        assert abs(fit.f0[k] - f0) < 4 * fit.f0_err[k]
        assert abs(fit.width[k] - w) < 4 * fit.width_err[k]


def test_close_lines_get_free_phases() -> None:
    """Lines that start closer than 15 MHz are fitted with free phases."""
    rng = np.random.default_rng(3)
    y = complex_lorentzian(FREQ, 2.867, A, W, np.pi + 0.5)
    y = y + complex_lorentzian(FREQ, 2.873, A, W, np.pi - 0.5)
    y = y + rng.normal(0, 1e-5, FREQ.size)
    fit = fit_complex_lorentzians(FREQ, y, (2.865, 2.875))
    assert fit.phase_free.all()
    assert fit.f0 == pytest.approx([2.867, 2.873], abs=2e-4)
    covariance_symmetric = np.allclose(fit.f0_cov, fit.f0_cov.T)
    assert covariance_symmetric
    assert np.allclose(np.sqrt(np.diag(fit.f0_cov)), fit.f0_err)


def test_max_shift_bounds_the_resonance() -> None:
    """With max_shift a resonance stays within that distance of its start."""
    y = complex_lorentzian(FREQ, F0, A, W, np.pi)
    fit = fit_complex_lorentzians(FREQ, y, (F0 + 0.020,), max_shift_ghz=0.005)
    assert abs(fit.f0[0] - (F0 + 0.020)) <= 0.005 + 1e-12


def test_min_width_bounds_the_width() -> None:
    """With min_width the fitted width does not fall below the bound."""
    y = complex_lorentzian(FREQ, F0, A, 0.001, np.pi)
    fit = fit_complex_lorentzians(FREQ, y, (F0,), min_width_ghz=0.002)
    assert fit.width[0] >= 0.002 - 1e-12
