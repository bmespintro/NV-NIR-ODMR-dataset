#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Resonance frequencies of the 680 nm field map (SI Section S6, first step).

Data: ``532 nm filter (PMT)/B sweep 3/680nm_map.csv``. Every spectrum
recorded between -33.25 and -5.65 mT (211 spectra) is fitted with eight
complex Lorentzians plus a constant (SI Eq. S1).

The spectra are fitted in order of decreasing field magnitude. At the
highest field the eight lines are well separated, and the fit starts at the
eight most prominent peaks. Every following fit starts at the frequencies of
the previous spectrum. The field changes by 0.13 mT between neighboring
spectra, which moves a line by at most about 4 MHz, so each line is followed
through the map without a spin-Hamiltonian model.

In this field range no two lines come closer than 15 MHz, so all phases stay
at pi. Each resonance may move at most 25 MHz from its start and the widths
stay above 2 MHz, as in the effective-field fits of the noisier 1310 nm
spectra; for the 680 nm spectra neither bound is reached.

Output: ``peak_table_680nm.json`` with, for every spectrum, the row of the
map, the Hall field and the eight resonance frequencies, standard errors and
widths (MHz). Script 06 reads it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import find_peaks

from nvodmr import FloatArray
from nvodmr.cli import make_parser
from nvodmr.dataset import FIELD_MAP_680NM, load_field_map
from nvodmr.lineshapes import estimate_noise, fit_complex_lorentzians
from nvodmr.results import save_results

FIELD_RANGE_MT = (-33.25, -5.65)
N_LINES = 8
MAX_SHIFT_GHZ = 0.025
MIN_WIDTH_GHZ = 0.002


def most_prominent_peaks(f_ghz: FloatArray, y: FloatArray) -> FloatArray:
    """Return the frequencies (GHz, ascending) of the eight most prominent peaks.

    Raises
    ------
    RuntimeError
        If fewer than eight peaks stand out by five times the noise.
    """
    peaks, props = find_peaks(y - np.median(y), prominence=5 * estimate_noise(y))
    if len(peaks) < N_LINES:
        msg = f"only {len(peaks)} peaks found, {N_LINES} needed"
        raise RuntimeError(msg)
    strongest = peaks[np.argsort(props["prominences"])[-N_LINES:]]
    return np.sort(f_ghz[strongest])


def main(argv: Sequence[str] | None = None) -> None:
    """Fit the 211 spectra and write ``peak_table_680nm.json``."""
    args = make_parser(__doc__).parse_args(argv)
    field_map = load_field_map(args.dataset / FIELD_MAP_680NM)
    lo, hi = FIELD_RANGE_MT
    rows = np.flatnonzero((field_map.field_mt >= lo) & (field_map.field_mt <= hi))
    rows = rows[np.argsort(-np.abs(field_map.field_mt[rows]))]  # highest |B| first

    spectra = []
    start = most_prominent_peaks(field_map.freq_ghz, field_map.signal[rows[0]])
    for row in rows:
        fit = fit_complex_lorentzians(
            field_map.freq_ghz,
            field_map.signal[row],
            start,
            max_shift_ghz=MAX_SHIFT_GHZ,
            min_width_ghz=MIN_WIDTH_GHZ,
        )
        spectra.append(
            {"row": int(row), "field_hall_mt": field_map.field_mt[row], **fit.to_dict()}
        )
        start = fit.f0
    spectra.sort(key=lambda s: s["row"])

    redchi = np.array([s["redchi"] for s in spectra])
    errors = np.concatenate([s["f0_err_mhz"] for s in spectra])
    print(
        f"680 nm map: {len(spectra)} spectra from {lo} to {hi} mT, "
        f"{errors.size} resonance frequencies, median standard error "
        f"{np.median(errors):.2f} MHz, median reduced chi-square "
        f"{np.median(redchi):.1f}"
    )
    results = {"map": "680nm", "field_range_mt": FIELD_RANGE_MT, "spectra": spectra}
    print("saved", save_results(args.results, "peak_table_680nm", results))


if __name__ == "__main__":
    main()
