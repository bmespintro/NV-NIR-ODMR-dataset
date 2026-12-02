#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""ODMR contrast with the 600 nm long-pass filter (SI Section S2).

Data: ``600 nm filter (InGaAs)/Photoluminescence``, recorded with the InGaAs
detector at zero field, 3 mW excitation and the microwaves at 2.875 GHz.

mw_off.dat
    PL spectrum with the microwaves off. The excitation is chopped and the
    lock-in detects at the chopper frequency.
mw_on.dat
    The same with the microwaves on.
odmr.dat
    ODMR spectrum: amplitude-modulated microwaves, lock-in at the modulation
    frequency.

The contrast dI/I is estimated in two independent ways:

lock-in
    ODMR signal divided by the chopped PL signal. Both modulations are on/off
    square waves, so the conversion factor of the lock-in cancels.
on/off
    (I_on - I_off) / I_off from the two PL spectra.

Each lock-in output is projected on the phase of its own strongest signal,
the second-order image of the visible fluorescence at 1300-1450 nm. The sign
of the ODMR signal is chosen such that the visible fluorescence decreases
under microwaves. For the ZPL alone, a straight background fitted to
1022-1030 nm and 1056-1064 nm is subtracted and the rest is integrated over
1037-1047 nm.

Output: ``contrast.json``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from nvodmr import FloatArray
from nvodmr.cli import make_parser
from nvodmr.dataset import (
    PHOTOLUMINESCENCE_600NM,
    WavelengthSweep,
    band_mean,
    read_wavelength_sweep,
)
from nvodmr.results import save_results

# Second-order image of the visible fluorescence (650-725 nm).
VISIBLE_SECOND_ORDER_NM = (1300, 1450)
BANDS_NM = {  # name: (center, half width)
    "1042 nm (ZPL + background)": (1042, 1),
    "1370 nm = second-order image of 685 nm (visible)": (1370, 10),
    "950 nm (triplet phonon-sideband tail)": (950, 5),
}
ZPL_BACKGROUND_NM = ((1022, 1030), (1056, 1064))
ZPL_WINDOW_NM = (1037, 1047)


def project(x: FloatArray, y: FloatArray, phase: float) -> FloatArray:
    """Return the lock-in signal along the phase ``phase`` (rad)."""
    return x * np.cos(phase) + y * np.sin(phase)


def lockin_phase(sweep: WavelengthSweep, region_nm: tuple[float, float]) -> float:
    """Return the median lock-in phase (rad) in a wavelength region.

    In the region used here the phases stay within 0.5 deg of their median,
    and the median lies at least 4 deg from the branch cut of arctan2 at
    180 deg, so the median is not affected by phase wrapping.

    Parameters
    ----------
    sweep
        Wavelength sweep.
    region_nm
        Wavelength limits (nm), exclusive.

    Returns
    -------
    float
        Phase (rad).
    """
    wl = sweep.wavelength_nm
    in_region = (wl > region_nm[0]) & (wl < region_nm[1])
    return float(np.median(np.arctan2(sweep.y[in_region], sweep.x[in_region])))


def zpl_area(wavelength_nm: FloatArray, signal: FloatArray) -> float:
    """Return the ZPL area above a straight background (signal unit times nm).

    Parameters
    ----------
    wavelength_nm
        Wavelength axis (nm).
    signal
        Spectrum.

    Returns
    -------
    float
        Integral over 1037-1047 nm after subtracting a line fitted to
        1022-1030 nm and 1056-1064 nm.
    """
    background = np.zeros_like(wavelength_nm, dtype=bool)
    for lo, hi in ZPL_BACKGROUND_NM:
        background |= (wavelength_nm >= lo) & (wavelength_nm <= hi)
    line = np.polyfit(wavelength_nm[background], signal[background], 1)
    window = (wavelength_nm >= ZPL_WINDOW_NM[0]) & (wavelength_nm <= ZPL_WINDOW_NM[1])
    wl = wavelength_nm[window]
    return float(np.trapezoid(signal[window] - np.polyval(line, wl), wl))


def main(argv: Sequence[str] | None = None) -> None:
    """Compute the contrasts and write ``contrast.json``."""
    args = make_parser(__doc__).parse_args(argv)
    folder = args.dataset / PHOTOLUMINESCENCE_600NM
    off = read_wavelength_sweep(folder / "mw_off.dat")
    on = read_wavelength_sweep(folder / "mw_on.dat")
    odmr = read_wavelength_sweep(folder / "odmr.dat")
    wl = off.wavelength_nm
    if not (
        np.array_equal(on.wavelength_nm, wl) and np.array_equal(odmr.wavelength_nm, wl)
    ):
        msg = f"{folder}: the three spectra have different wavelength axes"
        raise ValueError(msg)

    pl_phase = lockin_phase(off, VISIBLE_SECOND_ORDER_NM)
    pl_off = project(off.x, off.y, pl_phase)
    pl_on = project(on.x, on.y, pl_phase)
    # Projected on its own phase, the ODMR signal is positive at the visible
    # image; the minus sign makes it I_on - I_off, which is negative there.
    delta = -project(odmr.x, odmr.y, lockin_phase(odmr, VISIBLE_SECOND_ORDER_NM))

    bands = {}
    print("Contrast dI/I (600 nm long-pass filter, 3 mW, 2.875 GHz, zero field)")
    for name, (center, half_width) in BANDS_NM.items():
        intensity = band_mean(wl, pl_off, center, half_width)
        lockin = band_mean(wl, delta, center, half_width) / intensity
        on_off = band_mean(wl, pl_on - pl_off, center, half_width) / intensity
        bands[name] = {"lockin": lockin, "on_off": on_off}
        print(f"  {name}: lock-in {lockin:+.1%}, on/off {on_off:+.1%}")

    area = zpl_area(wl, pl_off)
    zpl = {
        "lockin": zpl_area(wl, delta) / area,
        "on_off": zpl_area(wl, pl_on - pl_off) / area,
    }
    print(
        f"  1042 nm ZPL without background: lock-in {zpl['lockin']:+.1%}, "
        f"on/off {zpl['on_off']:+.1%}"
    )
    results = {"bands": bands, "zpl_background_subtracted": zpl}
    print("saved", save_results(args.results, "contrast", results))


if __name__ == "__main__":
    main()
