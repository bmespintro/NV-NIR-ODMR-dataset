#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""ODMR signal, signal-to-noise ratio and repeatability (SI Section S3, Table S1).

Data
``1000 nm filter (InGaAs)/Wavelength sweep``
    20 consecutive ODMR spectra (950-2100 nm), recorded in about 2 h at zero
    field with 90 mW excitation and the microwaves at 2.874 GHz (Table S1).
``1000 nm filter (InGaAs)/Averaged telecom band ODMR``
    80 ODMR spectra (1200-1750 nm), recorded two days earlier with the
    microwaves at 2.870 GHz (repeatability).

All quantities use the in-phase lock-in output X averaged over +-1 nm, which
is five points at the 0.5 nm step:

signal
    Mean over the sweeps.
sweep-to-sweep SD
    Standard deviation between the sweeps (ddof = 1), relative to the signal.
SNR, single sweep
    Signal divided by the sweep-to-sweep SD.
SNR, mean
    Signal divided by the standard error of the mean, SD / sqrt(n).
noise floor
    Standard deviation between the sweeps at each point of the signal-free
    range 1850-1950 nm, averaged over that range.

At 1042 nm the sweep-to-sweep SD measures a drift, not detector noise: the
ZPL signal grows monotonically by 10 % over the 20 sweeps (Table S1, note a).

The two data sets give the same 1550/1310 nm signal ratio. The ratio does not
depend on the microwave frequency, because the zero-field lineshape is the
same at both wavelengths (Section S4). The absolute signals are not directly
comparable: 2.870 GHz lies between the two zero-field resonances, where the
signal is lower than at 2.874 GHz.

The values are not corrected for the spectral response of the grating and
the detector.

Output: ``signal_strength.json``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from nvodmr.cli import make_parser
from nvodmr.dataset import (
    TELECOM_SWEEPS,
    WAVELENGTH_SWEEPS,
    SweepSeries,
    band_mean,
    load_sweep_series,
)
from nvodmr.results import save_results

HC_EV_NM = 1239.84193
ZPL_NM = 1042
TABLE_WAVELENGTHS_NM = (1042, 1310, 1550, 1800)
HALF_WIDTH_NM = 1.0
NOISE_FLOOR_NM = (1850, 1950)


def energy_below_zpl_mev(wavelength_nm: float) -> float:
    """Return the photon energy below the ZPL (meV) at a wavelength (nm)."""
    return 1e3 * (HC_EV_NM / ZPL_NM - HC_EV_NM / wavelength_nm)


def microwave_frequency(series: SweepSeries, folder: str) -> float:
    """Return the common microwave frequency (GHz) of a series of sweeps.

    Raises
    ------
    ValueError
        If the sweeps were recorded at different frequencies.
    """
    if np.ptp(series.microwave_ghz) > 0:
        msg = f"{folder}: the sweeps have different microwave frequencies"
        raise ValueError(msg)
    return float(series.microwave_ghz[0])


def main(argv: Sequence[str] | None = None) -> None:
    """Compute Table S1 and the repeatability and write ``signal_strength.json``."""
    args = make_parser(__doc__).parse_args(argv)
    later = load_sweep_series(args.dataset / WAVELENGTH_SWEEPS)
    earlier = load_sweep_series(args.dataset / TELECOM_SWEEPS)
    wl, sweeps = later.wavelength_nm, later.x
    n = len(sweeps)
    zpl_signal = band_mean(wl, sweeps.mean(axis=0), ZPL_NM, HALF_WIDTH_NM)

    floor = (wl > NOISE_FLOOR_NM[0]) & (wl < NOISE_FLOOR_NM[1])
    noise_floor = sweeps[:, floor].std(axis=0, ddof=1).mean()

    rows = []
    for wavelength in TABLE_WAVELENGTHS_NM:
        per_sweep = band_mean(wl, sweeps, wavelength, HALF_WIDTH_NM)
        mean, sd = per_sweep.mean(), per_sweep.std(ddof=1)
        rows.append(
            {
                "wavelength_nm": wavelength,
                "energy_below_zpl_mev": energy_below_zpl_mev(wavelength),
                "signal_mv": 1e3 * mean,
                "relative_to_zpl": mean / zpl_signal,
                "sweep_to_sweep_relative_sd": sd / abs(mean),
                "snr_single_sweep": abs(mean) / sd,
                "snr_mean": abs(mean) / (sd / np.sqrt(n)),
            }
        )

    zpl_per_sweep = band_mean(wl, sweeps, ZPL_NM, HALF_WIDTH_NM)
    drift = {
        "first_mv": 1e3 * zpl_per_sweep[0],
        "last_mv": 1e3 * zpl_per_sweep[-1],
        "relative_change": zpl_per_sweep[-1] / zpl_per_sweep[0] - 1,
    }

    repeatability = {}
    for wavelength in (1310, 1550):
        signal_earlier = band_mean(
            earlier.wavelength_nm, earlier.x.mean(axis=0), wavelength, HALF_WIDTH_NM
        )
        signal_later = band_mean(wl, sweeps.mean(axis=0), wavelength, HALF_WIDTH_NM)
        repeatability[str(wavelength)] = {
            "earlier_mv": 1e3 * signal_earlier,
            "later_mv": 1e3 * signal_later,
            "later_over_earlier": signal_later / signal_earlier,
        }
    ratio = {
        key: repeatability["1550"][f"{key}_mv"] / repeatability["1310"][f"{key}_mv"]
        for key in ("earlier", "later")
    }
    microwave_ghz = {
        "earlier": microwave_frequency(earlier, TELECOM_SWEEPS.name),
        "later": microwave_frequency(later, WAVELENGTH_SWEEPS.name),
    }

    print(f"{n} sweeps; noise floor {1e6 * noise_floor:.0f} uV per point and sweep")
    print("lambda (nm)  E below ZPL (meV)  signal (mV)  rel. to ZPL  SD  SNR 1  SNR n")
    for r in rows:
        print(
            f"{r['wavelength_nm']:11d}  {r['energy_below_zpl_mev']:17.0f}  "
            f"{r['signal_mv']:+11.3f}  {r['relative_to_zpl']:11.2e}  "
            f"{r['sweep_to_sweep_relative_sd']:.1%}  {r['snr_single_sweep']:.0f}  "
            f"{r['snr_mean']:.0f}"
        )
    print(
        f"ZPL drift over the series: {drift['first_mv']:.1f} to "
        f"{drift['last_mv']:.1f} mV ({drift['relative_change']:+.0%})"
    )
    for wavelength, r in repeatability.items():
        print(
            f"{wavelength} nm: {r['earlier_mv']:.3f} mV earlier "
            f"({microwave_ghz['earlier']} GHz, n = {len(earlier.x)}), "
            f"{r['later_mv']:.3f} mV later ({microwave_ghz['later']} GHz, n = {n}), "
            f"later/earlier = {r['later_over_earlier']:.3f}"
        )
    print(
        f"1550/1310 nm signal ratio: {ratio['earlier']:.3f} earlier, "
        f"{ratio['later']:.3f} later"
    )

    results = {
        "n_sweeps": n,
        "noise_floor_uv": 1e6 * noise_floor,
        "table": rows,
        "zpl_drift": drift,
        "microwave_frequency_ghz": microwave_ghz,
        "repeatability": repeatability,
        "ratio_1550_1310": ratio,
    }
    print("saved", save_results(args.results, "signal_strength", results))


if __name__ == "__main__":
    main()
