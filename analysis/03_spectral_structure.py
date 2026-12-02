#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Spectral structure of the ODMR-detected NIR emission (SI Section S5).

Data: ``1000 nm filter (InGaAs)/Wavelength sweep``, the mean of the 20 ODMR
spectra (950-2100 nm, 2.874 GHz, 90 mW, zero field).

sign
    Whether the spectrum, smoothed over 11 points (5.5 nm), stays positive,
    the sign of the ZPL, from 1030 to 1900 nm; and where the negative signal
    of the triplet tail transmitted at the filter edge ends.
second order
    The image of the ZPL at 2 x 1042 = 2084 nm relative to the first-order
    ZPL. The 1000 nm filter blocks the light that could appear in second
    order below 2000 nm.
maxima
    Local maxima of the spectrum between 1035 and 1900 nm and their energy
    below the ZPL.
multi-phonon fraction
    The fraction of the uncorrected ODMR-detected emission between 1030 and
    1950 nm that lies more than 169 meV (1215 nm, the local mode of
    Kehayias et al.) or 206 meV (1260 nm) below the ZPL. It is compared with
    the Poisson weight 1 - exp(-S)(1 + S) of processes with two or more
    phonons for the Huang-Rhys factor S = 0.9 of Kehayias et al., Phys. Rev.
    B 88, 165202 (2013).

Output: ``spectral_structure.json``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import find_peaks

from nvodmr import FloatArray
from nvodmr.cli import make_parser
from nvodmr.dataset import WAVELENGTH_SWEEPS, band_mean, load_sweep_series
from nvodmr.results import save_results

HC_EV_NM = 1239.84193
ZPL_NM = 1042
SMOOTHING_POINTS = 11
SIGN_RANGE_NM = (1030, 1900)
MAXIMA_RANGE_NM = (1035, 1900)
# Smallest prominence (V) of a maximum. The ZPL and the three vibronic maxima
# stand out by 0.4 mV or more; the next feature, 0.03 mV, is ten times the
# noise of the mean spectrum (3 uV). Any threshold in between gives the same
# four maxima.
MIN_PROMINENCE = 1e-4
HUANG_RHYS_S = 0.9
INTEGRATION_RANGE_NM = (1030, 1950)
MULTIPHONON_BOUNDARIES_NM = (1215, 1260)


def energy_below_zpl_mev(wavelength_nm: float | FloatArray) -> FloatArray:
    """Return the photon energy below the ZPL (meV) at wavelengths in nm."""
    return 1e3 * (HC_EV_NM / ZPL_NM - HC_EV_NM / np.asarray(wavelength_nm))


def main(argv: Sequence[str] | None = None) -> None:
    """Analyze the mean ODMR spectrum and write ``spectral_structure.json``."""
    args = make_parser(__doc__).parse_args(argv)
    series = load_sweep_series(args.dataset / WAVELENGTH_SWEEPS)
    wl, spectrum = series.wavelength_nm, series.x.mean(axis=0)

    # The edge effects of the moving average reach 5 points (2.5 nm) into
    # the spectrum, far outside the range tested here.
    kernel = np.ones(SMOOTHING_POINTS) / SMOOTHING_POINTS
    smoothed = np.convolve(spectrum, kernel, mode="same")
    in_range = (wl > SIGN_RANGE_NM[0]) & (wl < SIGN_RANGE_NM[1])
    positive = bool(np.all(smoothed[in_range] > 0))
    last_negative_below_zpl = float(wl[(wl < ZPL_NM) & (spectrum < 0)].max())

    second_order_ratio = band_mean(wl, spectrum, 2 * ZPL_NM, 2) / band_mean(
        wl, spectrum, ZPL_NM, 2
    )

    first_order = (wl > MAXIMA_RANGE_NM[0]) & (wl < MAXIMA_RANGE_NM[1])
    peaks, _ = find_peaks(spectrum[first_order], prominence=MIN_PROMINENCE)
    maxima_nm = wl[first_order][peaks]

    def area(lo: float, hi: float) -> float:
        inside = (wl >= lo) & (wl <= hi)
        return float(np.trapezoid(spectrum[inside], wl[inside]))

    total = area(*INTEGRATION_RANGE_NM)
    fractions = {
        str(boundary): {
            "energy_below_zpl_mev": energy_below_zpl_mev(boundary),
            "fraction": area(boundary, INTEGRATION_RANGE_NM[1]) / total,
        }
        for boundary in MULTIPHONON_BOUNDARIES_NM
    }
    poisson = 1 - np.exp(-HUANG_RHYS_S) * (1 + HUANG_RHYS_S)

    lo, hi = SIGN_RANGE_NM
    print(f"smoothed ODMR spectrum positive from {lo} to {hi} nm: {positive}")
    print(f"last negative point below the ZPL: {last_negative_below_zpl:.1f} nm")
    print(f"second-order ZPL at 2084 nm relative to the ZPL: {second_order_ratio:.2%}")
    for w in maxima_nm:
        print(f"maximum at {w:.1f} nm, {energy_below_zpl_mev(w):.0f} meV below the ZPL")
    for w in (1310, 1550, 1800):
        print(f"{w} nm is {energy_below_zpl_mev(w):.0f} meV below the ZPL")
    for boundary, f in fractions.items():
        print(
            f"fraction beyond {boundary} nm ({f['energy_below_zpl_mev']:.0f} meV): "
            f"{f['fraction']:.2f}"
        )
    print(f"Poisson weight of two or more phonons, S = {HUANG_RHYS_S}: {poisson:.2f}")

    results = {
        "positive_between_nm": SIGN_RANGE_NM,
        "is_positive": positive,
        "last_negative_below_zpl_nm": last_negative_below_zpl,
        "second_order_zpl_ratio": second_order_ratio,
        "maxima": [
            {"wavelength_nm": w, "energy_below_zpl_mev": energy_below_zpl_mev(w)}
            for w in maxima_nm
        ],
        "multiphonon_fraction": fractions,
        "poisson_weight_n_ge_2": poisson,
        "huang_rhys_s": HUANG_RHYS_S,
    }
    print("saved", save_results(args.results, "spectral_structure", results))


if __name__ == "__main__":
    main()
