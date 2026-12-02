#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Hall-probe calibration of the field maps and Fig. S5 (SI Section S6).

The 680 nm map (PMT) and the 1310 nm map (InGaAs) are drawn as measured
(top row of Fig. S5) and with the transition frequencies of the four NV
orientations, calculated with the field direction, D and E of the orientation
fit (bottom row).

The maps are plotted against the Hall-probe reading, but the calculated
curves need the field at the sample. For each map, the effective field of
every spectrum with 6 mT <= |B_Hall| <= 33 mT is determined from its own
resonance frequencies (nvodmr.effective_field), and a straight line

    B_eff = s B_Hall + b0

is fitted to these signed fields. The curves are drawn at
|B_eff| = |s B_Hall + b0|.

Each map is normalized to the 99.8th percentile of its signal and shown on a
logarithmic color scale, so that weak and strong lines are both visible.

Output: ``hall_calibration.json`` (effective fields of all spectra and the
two straight lines) and ``fig_si_field_maps.pdf``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from nvodmr.cli import make_parser
from nvodmr.dataset import FIELD_MAP_680NM, FIELD_MAP_1310NM, FieldMap, load_field_map
from nvodmr.effective_field import FieldModel
from nvodmr.results import load_results, save_results

MAPS = (
    ("680nm", FIELD_MAP_680NM, r"$\lambda_\mathrm{em}=680$ nm (PMT)"),
    ("1310nm", FIELD_MAP_1310NM, r"$\lambda_\mathrm{em}=1310$ nm (InGaAs)"),
)
CALIBRATION_RANGE_MT = (6.0, 33.0)
FIELD_RANGE_MT = (-30.0, 30.0)
FREQ_RANGE_GHZ = (2.0, 4.0)
NORM_PERCENTILE = 99.8
LOG_FLOOR = 1e-2
CURVE_COLOR = "#009AFA"  # first color of the default Plots.jl palette
# STIX matches the Times font of the SI; see 08_figures.py for the resolution
# and hinting.
STYLE = {
    "font.size": 9,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 200,
    "text.hinting": "no_hinting",
}


def hall_calibration(field_map: FieldMap, model: FieldModel) -> dict[str, Any]:
    """Return the effective fields of a map and the straight line through them.

    Parameters
    ----------
    field_map
        Field map.
    model
        Calculated transition frequencies.

    Returns
    -------
    dict
        Slope s, offset b0 (mT), number of spectra, rms and largest deviation
        from the line (mT), largest rms residual of a field fit (MHz), and the
        Hall field, effective field and residual of every spectrum.
    """
    lo, hi = CALIBRATION_RANGE_MT
    magnitude = np.abs(field_map.field_mt)
    rows = np.flatnonzero((magnitude >= lo) & (magnitude <= hi))
    fits = [model.fit_spectrum(field_map, row) for row in rows]
    hall = np.array([f["hall_mt"] for f in fits])
    b_eff = np.array([f["b_eff_mt"] for f in fits])
    slope, offset = np.polyfit(hall, b_eff, 1)
    deviation = b_eff - (slope * hall + offset)
    return {
        "slope": slope,
        "offset_mt": offset,
        "n_spectra": len(rows),
        "rms_deviation_mt": np.sqrt(np.mean(deviation**2)),
        "max_abs_deviation_mt": np.abs(deviation).max(),
        "max_rms_residual_of_field_fits_mhz": max(
            f["b_eff_rms_residual_mhz"] for f in fits
        ),
        "spectra": {
            "hall_mt": hall,
            "b_eff_mt": b_eff,
            "rms_residual_mhz": [f["b_eff_rms_residual_mhz"] for f in fits],
        },
    }


def draw_maps(
    maps: dict[str, FieldMap],
    calibrations: dict[str, dict[str, Any]],
    model: FieldModel,
    path: Path,
) -> None:
    """Draw Fig. S5: the measured maps and the maps with the calculated lines."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(7.0, 5.4),
            sharex=True,
            sharey=True,
            gridspec_kw={"hspace": 0.08, "wspace": 0.16},
        )
        norm = LogNorm(vmin=LOG_FLOOR, vmax=1)
        hall_grid = np.linspace(*FIELD_RANGE_MT, 1201)
        for col, (key, _, title) in enumerate(MAPS):
            m, c = maps[key], calibrations[key]
            z = np.clip(
                m.signal / np.percentile(m.signal, NORM_PERCENTILE), LOG_FLOOR, 1
            )
            b_eff = np.abs(c["slope"] * hall_grid + c["offset_mt"])
            lines_ghz = 1e-3 * model.lines_mhz(b_eff)
            for row in range(2):
                ax = axes[row, col]
                image = ax.pcolormesh(
                    m.freq_ghz,
                    m.field_mt,
                    z,
                    cmap="inferno",
                    norm=norm,
                    shading="nearest",
                    rasterized=True,
                )
                if row == 1:
                    for k in range(lines_ghz.shape[1]):
                        ax.plot(
                            lines_ghz[:, k],
                            hall_grid,
                            color=CURVE_COLOR,
                            lw=0.9,
                            dashes=(4, 2.5),
                        )
                ax.set_xlim(*FREQ_RANGE_GHZ)
                ax.set_ylim(*FIELD_RANGE_MT)
                ax.tick_params(direction="out")
                ax.text(
                    0.03,
                    0.95,
                    f"({'abcd'[2 * row + col]})",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    color="white",
                )
            axes[0, col].set_title(title, fontsize=9)
            axes[1, col].set_xlabel("Microwave frequency (GHz)")
        for row in range(2):
            axes[row, 0].set_ylabel("Magnetic field, Hall probe (mT)")
        colorbar = fig.colorbar(image, ax=axes, fraction=0.035, pad=0.02)
        colorbar.set_label("Normalized ODMR signal")
        fig.savefig(path, dpi=300)
        plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """Calibrate the Hall readings of both maps and draw Fig. S5."""
    args = make_parser(__doc__).parse_args(argv)
    plt.switch_backend("Agg")  # the same renderer on every platform, no display
    model = FieldModel(load_results(args.results, "orientation_fit"))
    maps = {key: load_field_map(args.dataset / path) for key, path, _ in MAPS}
    calibrations = {key: hall_calibration(m, model) for key, m in maps.items()}
    for key, c in calibrations.items():
        print(
            f"{key}: B_eff = {c['slope']:.4f} B_Hall {c['offset_mt']:+.3f} mT from "
            f"{c['n_spectra']} spectra; deviations rms "
            f"{1e3 * c['rms_deviation_mt']:.0f} uT, largest "
            f"{1e3 * c['max_abs_deviation_mt']:.0f} uT"
        )
    print("saved", save_results(args.results, "hall_calibration", calibrations))
    path = Path(args.results) / "fig_si_field_maps.pdf"
    draw_maps(maps, calibrations, model, path)
    print("saved", path)


if __name__ == "__main__":
    main()
