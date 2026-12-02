# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Complex-Lorentzian lineshape (SI Eq. S1) and fits of several lines.

    L(f) = Im{A W exp(-iP) f^2 / (f0^2 - f^2 + i f W)}

is the response of a driven, damped oscillator with resonance frequency f0,
full width at half maximum W, amplitude A and phase P. For P = pi the line is
absorptive and L(f0) = A f0; other phases admix the dispersive part.

In a fit, the phase of a line is a free parameter only if another line starts
closer than 15 MHz. Opposite dispersive admixtures of such a pair reproduce
the dip between the two zero-field resonances (SI Section S4), which a sum of
absorptive lines cannot. Well-separated lines keep P = pi.

The constant offset is not bounded. Over a narrow frequency window the tails
of the lines do not reach the baseline, and an offset bounded to the range of
the data would bias the fit.

Uncertainties are the standard errors from the covariance matrix scaled by
the reduced chi-square. A fit that does not converge or has no covariance
matrix raises RuntimeError.

Frequencies are in GHz in this module, as in the data files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from lmfit import Minimizer, Parameters
from numpy.typing import NDArray

from . import FloatArray

TWIN_THRESHOLD_GHZ = 0.015
INITIAL_WIDTH_GHZ = 0.005


def complex_lorentzian(
    f: FloatArray, f0: float, A: float, W: float, P: float
) -> FloatArray:
    """Evaluate the complex Lorentzian of SI Eq. S1.

    Parameters
    ----------
    f
        Frequencies.
    f0
        Resonance frequency, in the unit of f.
    A
        Amplitude; for P = pi the value at f0 is A f0.
    W
        Full width at half maximum, in the unit of f.
    P
        Phase (rad); pi gives an absorptive line.

    Returns
    -------
    FloatArray
        Im{A W exp(-iP) f^2 / (f0^2 - f^2 + i f W)}.
    """
    return np.imag(A * W * np.exp(-1j * P) * f**2 / (f0**2 - f**2 + 1j * f * W))


def estimate_noise(y: FloatArray) -> float:
    """Estimate the white-noise level of a spectrum.

    The median absolute deviation of the point-to-point differences ignores
    the resonances, which change slowly from point to point.

    Parameters
    ----------
    y
        Signal sampled at equidistant frequencies.

    Returns
    -------
    float
        Standard deviation of the noise, in the unit of y.
    """
    d = np.diff(np.asarray(y, dtype=float))
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


@dataclass(frozen=True)
class PeakFit:
    """Result of a fit of several complex Lorentzians, sorted by f0.

    Attributes
    ----------
    f0, f0_err
        Resonance frequencies and their standard errors (GHz).
    f0_cov
        Covariance matrix of the resonance frequencies (GHz^2).
    width, width_err
        Widths W (FWHM) and their standard errors (GHz).
    amplitude
        Amplitudes A (signal unit per GHz).
    phase
        Phases P (rad).
    phase_free
        True where the phase was a fit parameter.
    offset
        Constant offset (signal unit).
    noise
        Noise level used to weight the residuals (signal unit).
    redchi
        Reduced chi-square with these weights.
    """

    f0: FloatArray
    f0_err: FloatArray
    f0_cov: FloatArray
    width: FloatArray
    width_err: FloatArray
    amplitude: FloatArray
    phase: FloatArray
    phase_free: NDArray[np.bool_]
    offset: float
    noise: float
    redchi: float

    def evaluate(self, f_ghz: FloatArray) -> FloatArray:
        """Return the fitted model at the frequencies f_ghz (GHz)."""
        out = np.full_like(np.asarray(f_ghz, dtype=float), self.offset)
        for f0, A, W, P in zip(
            self.f0, self.amplitude, self.width, self.phase, strict=True
        ):
            out += complex_lorentzian(f_ghz, f0, A, W, P)
        return out

    def to_dict(self) -> dict[str, object]:
        """Return the fit parameters for a result file, frequencies in MHz."""
        return {
            "f0_mhz": self.f0 * 1e3,
            "f0_err_mhz": self.f0_err * 1e3,
            "width_mhz": self.width * 1e3,
            "width_err_mhz": self.width_err * 1e3,
            "amplitude": self.amplitude,
            "phase_rad": self.phase,
            "phase_free": self.phase_free,
            "offset": self.offset,
            "noise": self.noise,
            "redchi": self.redchi,
        }


def _start_parameters(
    f: FloatArray,
    y: FloatArray,
    start: FloatArray,
    max_shift: float | None,
    min_width: float,
) -> Parameters:
    """Return the fit parameters with their starting values and bounds."""
    params = Parameters()
    for i, guess in enumerate(start):
        others = np.delete(start, i)
        twin = others.size > 0 and np.min(np.abs(others - guess)) < TWIN_THRESHOLD_GHZ
        f_min, f_max = f.min(), f.max()
        if max_shift is not None:
            f_min, f_max = max(f_min, guess - max_shift), min(f_max, guess + max_shift)
        params.add(f"f0_{i}", value=guess, min=f_min, max=f_max)
        # The amplitude starts at the signal next to the starting frequency;
        # the floor keeps the start inside the bound A >= 0 for weak lines.
        amplitude = max(y[np.argmin(np.abs(f - guess))], 1e-3 * np.ptp(y))
        params.add(f"A_{i}", value=amplitude, min=0)
        params.add(f"W_{i}", value=max(INITIAL_WIDTH_GHZ, min_width), min=min_width)
        params.add(f"P_{i}", value=np.pi, vary=bool(twin))
    params.add("offset", value=0.0)
    return params


def _model(params: Parameters, f: FloatArray, n_lines: int) -> FloatArray:
    """Return the sum of the lines and the offset."""
    v = params.valuesdict()
    out = np.full_like(f, v["offset"])
    for i in range(n_lines):
        out += complex_lorentzian(
            f, v[f"f0_{i}"], v[f"A_{i}"], v[f"W_{i}"], v[f"P_{i}"]
        )
    return out


def fit_complex_lorentzians(
    f_ghz: FloatArray,
    y: FloatArray,
    start_ghz: Sequence[float] | FloatArray,
    max_shift_ghz: float | None = None,
    min_width_ghz: float = 0.0,
) -> PeakFit:
    """Fit a sum of complex Lorentzians plus a constant to a spectrum.

    Parameters
    ----------
    f_ghz
        Microwave frequencies (GHz).
    y
        Signal; the lines must point upward.
    start_ghz
        Starting resonance frequencies (GHz), one per line.
    max_shift_ghz
        If given, each resonance stays within this distance (GHz) of its
        starting frequency. In a noisy spectrum this keeps a weak line from
        moving to a noise spike.
    min_width_ghz
        Lower bound of the widths (GHz). A bound of a few frequency steps
        keeps a line from collapsing onto a single noisy point.

    Returns
    -------
    PeakFit
        Fitted parameters and standard errors, sorted by resonance frequency.

    Raises
    ------
    RuntimeError
        If the fit does not converge or yields no covariance matrix.
    """
    f = np.asarray(f_ghz, dtype=float)
    y = np.asarray(y, dtype=float)
    start = np.asarray(start_ghz, dtype=float)
    n = len(start)
    # The weights only scale the reduced chi-square: the covariance matrix is
    # rescaled by it, so the standard errors do not depend on the noise level.
    noise = estimate_noise(y)
    params = _start_parameters(f, y, start, max_shift_ghz, min_width_ghz)

    def residual(p: Parameters) -> FloatArray:
        return (_model(p, f, n) - y) / noise

    result = Minimizer(residual, params).minimize(method="least_squares")
    if not result.success or result.covar is None:
        msg = f"fit of {n} lines starting at {np.round(start, 4)} GHz failed"
        raise RuntimeError(msg)
    p = result.params

    def values(name: str) -> FloatArray:
        return np.array([p[f"{name}_{i}"].value for i in range(n)])

    def errors(name: str) -> FloatArray:
        return np.array([p[f"{name}_{i}"].stderr for i in range(n)], dtype=float)

    index = [result.var_names.index(f"f0_{i}") for i in range(n)]
    f0_cov = result.covar[np.ix_(index, index)]
    order = np.argsort(values("f0"))
    return PeakFit(
        f0=values("f0")[order],
        f0_err=errors("f0")[order],
        f0_cov=f0_cov[np.ix_(order, order)],
        width=values("W")[order],
        width_err=errors("W")[order],
        amplitude=values("A")[order],
        phase=values("P")[order],
        phase_free=np.array([p[f"P_{i}"].vary for i in range(n)])[order],
        offset=float(p["offset"].value),
        noise=noise,
        redchi=float(result.redchi),
    )
