#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Field direction from the 680 nm field map (SI Section S6, Table S3).

The transition frequencies of the spin Hamiltonian (SI Eqs. S2 and S3) are
fitted simultaneously to the resonance frequencies of all spectra in
``peak_table_680nm.json`` (script 05), weighted by their standard errors.
For each spectrum, the eight sorted calculated frequencies are compared with
the eight sorted measured ones. The free parameters are the field direction
and D, common to all spectra, and the field magnitude |B_i| of each
spectrum.

E is fixed at half the separation of the zero-field doublet in the 1042 nm
band (Table S2, script 04). The field-dependent spectra constrain E only
weakly: with E free, the fit drives it close to zero (Table S3).

D is fitted rather than taken from Table S2. The field maps were recorded
with a continuous frequency sweep, and their zero-field spectra are centered
about 2 MHz above the zero-field doublet of Table S2, which was recorded at
fixed microwave frequencies.

The fit has several local minima. It starts from 16 field directions, then
once more from the six permutations of the cubic axes applied to the best
direction, and keeps the best result. Directions related by a symmetry
operation of the cubic crystal have the same angles to the NV axes, and for
E = 3.2 MHz their spectra differ very little, so which of them fits best
depends on details such as the field range. The result is therefore quoted
for the equivalent direction with 0 <= Bx <= By <= Bz, i.e. theta <= 54.7 deg
and 45 deg <= phi <= 90 deg (nvodmr.spin_hamiltonian). The angles between
the field and the NV axes do not depend on this choice.

Options
--model free-E
    Fit E as well (Table S3, systematic check).
--field-range MIN MAX
    Use only the spectra with a Hall field in this range (mT). Table S3
    lists fits of the spectra above and below 20 mT.

Statistical uncertainties come from the covariance matrix scaled by the
reduced chi-square and are propagated to the angles by central differences.

Output: ``orientation_fit[_free-E][_MIN_MAXmT].json``. Scripts 07 and 09
use the fitted direction (``field_direction``), D and E of the default run.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.sparse import lil_matrix

from nvodmr import FloatArray
from nvodmr.cli import make_parser
from nvodmr.results import load_results, save_results, with_uncertainty
from nvodmr.spin_hamiltonian import (
    angles_to_nv_axes,
    canonical_operation,
    field_direction,
    polar_angles,
    transition_frequencies,
)

ZERO_FIELD_BAND = "1042"
START_THETA_DEG = (20, 35, 50, 65)
START_PHI_DEG = (0, 45, 90, 135)
MAX_FIELD_MT = 50.0
MAX_E_MHZ = 50.0


class OrientationModel:
    """Calculated resonance frequencies of all spectra.

    The parameter vector is (theta, phi, D, [E,] |B_1|, ..., |B_n|) in rad,
    rad, MHz, MHz and mT.

    Parameters
    ----------
    E_fixed
        Value of E (MHz), or None to fit E.
    """

    def __init__(self, E_fixed: float | None) -> None:
        self.E_fixed = E_fixed
        self.n_global = 3 if E_fixed is not None else 4

    def frequencies(self, params: FloatArray) -> FloatArray:
        """Return the sorted transition frequencies (MHz), shape (n_spectra, 8)."""
        theta, phi, D = params[:3]
        E = self.E_fixed if self.E_fixed is not None else params[3]
        direction = field_direction(theta, phi)
        return transition_frequencies(params[self.n_global :], direction, D, E)

    def bounds(self, n_spectra: int) -> tuple[FloatArray, FloatArray]:
        """Return the lower and upper bounds of all parameters."""
        free_e = self.E_fixed is None
        lower = [0, 0, -np.inf] + ([0] if free_e else [])
        upper = [np.pi, 2 * np.pi, np.inf] + ([MAX_E_MHZ] if free_e else [])
        return (
            np.r_[lower, np.zeros(n_spectra)],
            np.r_[upper, np.full(n_spectra, MAX_FIELD_MT)],
        )


def jacobian_sparsity(n_spectra: int, n_global: int) -> lil_matrix:
    """Return the Jacobian pattern of the fit.

    The global parameters affect every residual, the magnitude |B_i| only
    the eight residuals of spectrum i. Passing this block structure to the
    optimizer makes the fit fast.
    """
    pattern = lil_matrix((8 * n_spectra, n_global + n_spectra), dtype=int)
    pattern[:, :n_global] = 1
    for i in range(n_spectra):
        pattern[8 * i : 8 * i + 8, n_global + i] = 1
    return pattern


def fit_orientation(
    model: OrientationModel,
    freqs: FloatArray,
    errors: FloatArray,
    hall_mt: FloatArray,
    zero_field: tuple[float, float],
) -> OptimizeResult:
    """Fit the global parameters and all |B_i| from several starting points.

    The fit starts from 16 field directions, with D and E at the zero-field
    values and |B_i| = |B_Hall|. Directions related by a permutation of the
    cubic axes have nearly the same spectra, so their minima are close in
    cost but far apart in parameter space, and their order depends on D.
    The fit is therefore started once more from the six permutations of the
    best direction, with the other parameters of the best fit.

    Parameters
    ----------
    model
        Fixed-E or free-E model.
    freqs, errors
        Resonance frequencies and standard errors (MHz), shape (n, 8).
    hall_mt
        Hall field of each spectrum (mT).
    zero_field
        Center and half separation of the zero-field doublet (MHz), the
        starting values of D and E.

    Returns
    -------
    OptimizeResult
        The converged least-squares result with the lowest cost.

    Raises
    ------
    RuntimeError
        If no fit converges.
    """
    n, k = len(freqs), model.n_global

    def residuals(params: FloatArray) -> FloatArray:
        return ((model.frequencies(params) - freqs) / errors).ravel()

    def fit_from(start: FloatArray) -> OptimizeResult:
        return least_squares(
            residuals,
            start,
            bounds=model.bounds(n),
            jac_sparsity=jacobian_sparsity(n, k),
            x_scale="jac",
        )

    def best_of(results: list[OptimizeResult]) -> OptimizeResult:
        converged = [r for r in results if r.success]
        if not converged:
            msg = "the orientation fit did not converge from any starting point"
            raise RuntimeError(msg)
        return min(converged, key=lambda r: r.cost)

    zero_field_start = [zero_field[0]]
    if model.E_fixed is None:
        zero_field_start.append(zero_field[1])
    grid = [
        fit_from(
            np.r_[np.radians(theta), np.radians(phi), zero_field_start, np.abs(hall_mt)]
        )
        for theta in START_THETA_DEG
        for phi in START_PHI_DEG
    ]
    best = best_of(grid)
    direction = field_direction(*best.x[:2])
    permuted = []
    for order in itertools.permutations(range(3)):
        theta, phi = polar_angles(direction[list(order)])
        permuted.append(fit_from(np.r_[theta, phi % (2 * np.pi), best.x[2:]]))
    return best_of([best, *permuted])


def propagate(
    function: Callable[[FloatArray], FloatArray],
    x: FloatArray,
    cov: FloatArray,
    step: float = 1e-6,
) -> FloatArray:
    """Return the standard errors of function(x) for the covariance of x.

    The Jacobian is evaluated by central differences with the given step.
    """
    jacobian = np.array(
        [
            (function(x + step * unit) - function(x - step * unit)) / (2 * step)
            for unit in np.eye(len(x))
        ]
    ).T
    return np.sqrt(np.diag(jacobian @ cov @ jacobian.T))


def load_peak_table(results_dir: Path) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return frequencies, errors (MHz) and Hall fields (mT) from script 05."""
    table = load_results(results_dir, "peak_table_680nm")["spectra"]
    return (
        np.array([s["f0_mhz"] for s in table]),
        np.array([s["f0_err_mhz"] for s in table]),
        np.array([s["field_hall_mt"] for s in table]),
    )


def load_zero_field_doublet(results_dir: Path) -> tuple[float, float, float]:
    """Return center, half separation and its error (MHz) of the 1042 nm doublet."""
    bands = load_results(results_dir, "zero_field_lineshape")["bands"]
    band = bands[ZERO_FIELD_BAND]
    return (
        band["center_mhz"],
        band["separation_mhz"] / 2,
        band["separation_err_mhz"] / 2,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Fit the field direction and write the result file."""
    parser = make_parser(__doc__)
    parser.add_argument(
        "--model",
        choices=("fixed-E", "free-E"),
        default="fixed-E",
        help="E fixed at the zero-field value (the result, default) or fitted",
    )
    parser.add_argument(
        "--field-range",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        help="use only the spectra with a Hall field in this range (mT)",
    )
    args = parser.parse_args(argv)
    freqs, errors, hall = load_peak_table(args.results)
    center, half_separation, half_separation_err = load_zero_field_doublet(args.results)
    free_e = args.model == "free-E"
    model = OrientationModel(None if free_e else half_separation)
    name = "orientation_fit" + ("_free-E" if free_e else "")
    selection = "all spectra"
    if args.field_range:
        lo, hi = args.field_range
        inside = (hall >= lo) & (hall <= hi)
        freqs, errors, hall = freqs[inside], errors[inside], hall[inside]
        selection = f"Hall field {lo:g} to {hi:g} mT"
        name += f"_{lo:g}_{hi:g}mT"

    result = fit_orientation(model, freqs, errors, hall, (center, half_separation))
    k = model.n_global
    theta, phi, D = result.x[:3]
    E = result.x[3] if free_e else half_separation
    redchi = 2 * result.cost / (result.fun.size - result.x.size)
    jac = result.jac.toarray()
    cov = np.linalg.pinv(jac.T @ jac)[:k, :k] * redchi
    errors_global = np.sqrt(np.diag(cov))
    E_err = errors_global[3] if free_e else half_separation_err

    direction = field_direction(theta, phi)
    operation = canonical_operation(direction)

    def canonical_angles(theta_phi: FloatArray) -> FloatArray:
        return np.degrees(polar_angles(operation @ field_direction(*theta_phi)))

    def nv_angles(theta_phi: FloatArray) -> FloatArray:
        return angles_to_nv_axes(field_direction(*theta_phi))

    theta_phi = np.array([theta, phi])
    canonical = canonical_angles(theta_phi)
    canonical_err = propagate(canonical_angles, theta_phi, cov[:2, :2])
    angles = nv_angles(theta_phi)
    angles_err = propagate(nv_angles, theta_phi, cov[:2, :2])

    residual_mhz = model.frequencies(result.x) - freqs
    slope, intercept = np.polyfit(np.abs(hall), result.x[k:], 1)
    summary = {
        "model": args.model,
        "selection": selection,
        "n_spectra": len(freqs),
        "n_frequencies": residual_mhz.size,
        "rms_residual_mhz": np.sqrt(np.mean(residual_mhz**2)),
        "median_frequency_error_mhz": np.median(errors),
        "reduced_chi2": redchi,
        "field_direction": direction,
        "theta_deg": canonical[0],
        "phi_deg": canonical[1],
        "theta_phi_err_deg": canonical_err,
        "angles_to_nv_axes_deg": angles,
        "angles_err_deg": angles_err,
        "D_mhz": D,
        "D_err_mhz": errors_global[2],
        "E_mhz": E,
        "E_err_mhz": E_err,
        "E_fitted": free_e,
        "field_vs_hall": {"slope": slope, "intercept_mt": intercept},
    }

    print(f"model {args.model}, {selection}")
    print(
        f"{len(freqs)} spectra, {residual_mhz.size} resonance frequencies; rms "
        f"residual {summary['rms_residual_mhz']:.2f} MHz, reduced chi-square "
        f"{redchi:.0f}"
    )
    source = "fitted" if free_e else "zero-field doublet at 1042 nm, Table S2"
    print(
        f"D = {with_uncertainty(D, errors_global[2])} MHz (fitted), "
        f"E = {with_uncertainty(E, E_err)} MHz ({source})"
    )
    print(
        f"theta = {with_uncertainty(canonical[0], canonical_err[0])} deg, "
        f"phi = {with_uncertainty(canonical[1], canonical_err[1])} deg"
    )
    pairs = zip(angles, angles_err, strict=True)
    print(
        "angles between B and the NV axes: "
        + ", ".join(f"{with_uncertainty(a, e)} deg" for a, e in pairs)
    )
    print(f"|B| = {slope:.4f} |B_Hall| + {intercept:.3f} mT")
    print("saved", save_results(args.results, name, summary))


if __name__ == "__main__":
    main()
