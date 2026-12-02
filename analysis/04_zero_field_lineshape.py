#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Zero-field ODMR lineshape in narrow detection bands (SI Section S4, Table S2).

Data: ``1000 nm filter (InGaAs)/Wavelength-frequency map``, one ODMR spectrum
(950-2100 nm) at each of 75 microwave frequencies from 2790 to 2938 MHz in
2 MHz steps, recorded in shuffled order at zero field with 90 mW excitation.

For each detection band, the band-averaged signal as a function of the
microwave frequency is fitted with two complex Lorentzians plus a constant
(SI Eq. S1). The two zero-field resonances lie closer than 15 MHz, so both
phases are free, and their opposite dispersive admixtures reproduce the dip
between the resonances. The band at 1000 nm, the far tail of the triplet
emission transmitted at the filter edge, has the opposite sign and is fitted
after inversion.

For each band the script reports the two resonance frequencies, widths and
phases; the center of the doublet relative to the 1042 nm band; the doublet
separation; and the correlation coefficient of the raw band signal with the
1042 nm signal, which does not depend on a lineshape model. Center and
separation include the covariance of the two resonance frequencies.

Half the doublet separation in the 1042 nm band is the E of the orientation
fit (script 06).

Output: ``zero_field_lineshape.json``, with normalized data and fit curves
for Fig. S3.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from nvodmr.cli import make_parser
from nvodmr.dataset import (
    WAVELENGTH_FREQUENCY_MAP,
    band_mean,
    load_wavelength_frequency_map,
)
from nvodmr.lineshapes import PeakFit, fit_complex_lorentzians
from nvodmr.results import save_results, with_uncertainty

# (label, center (nm), half width (nm), sign); the 1042 nm band is the
# reference. The widths grow with wavelength as the signal falls (Table S1).
BANDS = (
    ("1042", 1042, 2, +1),
    ("1310", 1310, 5, +1),
    ("1550", 1550, 10, +1),
    ("1700", 1700, 25, +1),
    ("1000 (triplet tail)", 1000, 2, -1),
)
START_GHZ = (2.865, 2.875)


def center_and_separation(fit: PeakFit) -> tuple[float, float, float, float]:
    """Return center and separation of a doublet with their standard errors.

    Parameters
    ----------
    fit
        Fit with two lines.

    Returns
    -------
    tuple of float
        Center, its error, separation, its error (MHz). The errors include
        the covariance of the two resonance frequencies.
    """
    mean = np.array([0.5, 0.5])
    difference = np.array([-1.0, 1.0])
    return (
        1e3 * mean @ fit.f0,
        1e3 * np.sqrt(mean @ fit.f0_cov @ mean),
        1e3 * difference @ fit.f0,
        1e3 * np.sqrt(difference @ fit.f0_cov @ difference),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Fit the zero-field doublet in each band and write the result file."""
    args = make_parser(__doc__).parse_args(argv)
    freq, wl, x = load_wavelength_frequency_map(args.dataset / WAVELENGTH_FREQUENCY_MAP)
    dense = np.linspace(freq.min(), freq.max(), 600)
    raw = {label: band_mean(wl, x, center, hw) for label, center, hw, _ in BANDS}

    bands = {}
    for label, center_nm, half_width, sign in BANDS:
        y = sign * raw[label]
        fit = fit_complex_lorentzians(freq, y, START_GHZ)
        center, center_err, separation, separation_err = center_and_separation(fit)
        curve = fit.evaluate(dense)
        scale = (curve - fit.offset).max()  # normalization for Fig. S3
        bands[label] = {
            "center_nm": center_nm,
            "half_width_nm": half_width,
            "sign": sign,
            "fit": fit.to_dict(),
            "center_mhz": center,
            "center_err_mhz": center_err,
            "separation_mhz": separation,
            "separation_err_mhz": separation_err,
            "correlation_with_1042": np.corrcoef(raw["1042"], raw[label])[0, 1],
            "plot": {
                "freq_mhz": 1e3 * freq,
                "data_norm": (y - fit.offset) / scale,
                "fit_freq_mhz": 1e3 * dense,
                "fit_norm": (curve - fit.offset) / scale,
            },
        }

    # Center relative to the 1042 nm band; the two fits are independent, so
    # their errors add in quadrature.
    reference = bands["1042"]
    for label, b in bands.items():
        b["center_rel_1042_mhz"] = b["center_mhz"] - reference["center_mhz"]
        b["center_rel_1042_err_mhz"] = (
            0.0
            if label == "1042"
            else float(np.hypot(b["center_err_mhz"], reference["center_err_mhz"]))
        )

    print("band (nm), center - center(1042), separation, W1, W2 (MHz), correlation")
    for label, b in bands.items():
        f = b["fit"]
        center = (
            "0"
            if label == "1042"
            else with_uncertainty(
                b["center_rel_1042_mhz"], b["center_rel_1042_err_mhz"]
            )
        )
        widths = ", ".join(
            with_uncertainty(w, e)
            for w, e in zip(f["width_mhz"], f["width_err_mhz"], strict=True)
        )
        print(
            f"{label}: {center}, "
            f"{with_uncertainty(b['separation_mhz'], b['separation_err_mhz'])}, "
            f"{widths}, {b['correlation_with_1042']:+.4f}"
        )

    results = {"start_ghz": START_GHZ, "bands": bands}
    print("saved", save_results(args.results, "zero_field_lineshape", results))


if __name__ == "__main__":
    main()
