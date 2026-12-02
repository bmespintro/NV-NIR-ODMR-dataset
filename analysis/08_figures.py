#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Figures S3 and S6 of the SI.

fig_si_zero_field_lineshape.pdf (Fig. S3)
    Zero-field ODMR lineshape in narrow detection bands with the
    complex-Lorentzian fits, from ``zero_field_lineshape.json`` (script 04).
fig_si_matched_field.pdf (Fig. S6)
    Difference between the resonance frequencies of the 1310 nm and 680 nm
    maps at matched effective field, from ``matched_field_comparison.json``
    (script 07).

The script reads only these result files; the dataset is not needed. The
figures are written to the results folder.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from nvodmr.cli import make_parser
from nvodmr.results import load_results

# Categorical colors, distinguishable with color-vision deficiencies, and a
# marker per band, so that the bands do not depend on color alone.
SERIES = (
    ("1042", "o", r"1042 nm ($\pm$2 nm)", "#2a78d6"),
    ("1310", "s", r"1310 nm ($\pm$5 nm)", "#eb6834"),
    ("1550", "^", r"1550 nm ($\pm$10 nm)", "#1baf7a"),
    ("1000 (triplet tail)", "D", r"1000 nm ($\pm$2 nm, inverted)", "#eda100"),
)
MUTED = "#8a8a85"
# STIX matches the Times font of the SI. The text extents that tight_layout
# uses depend on the resolution and the font hinting, so both are fixed here
# instead of being taken from the local matplotlibrc.
STYLE = {
    "font.size": 8,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.dpi": 200,
    "text.hinting": "no_hinting",
}
FIGURE_SIZE_IN = (4.2, 2.8)


def draw_lineshapes(ax: Axes, bands: dict[str, Any]) -> None:
    """Draw the normalized zero-field lineshapes and their fits (Fig. S3)."""
    for key, marker, label, color in SERIES:
        p = bands[key]["plot"]
        ax.plot(
            p["freq_mhz"],
            p["data_norm"],
            marker,
            ms=3,
            mfc="none",
            mec=color,
            mew=0.8,
            label=label,
        )
        ax.plot(p["fit_freq_mhz"], p["fit_norm"], "-", color=color, lw=0.8)
    ax.set_xlim(2820, 2920)
    ax.set_xlabel("Microwave frequency (MHz)")
    ax.set_ylabel("Normalized ODMR signal")
    ax.legend(frameon=False, fontsize=7, loc="upper left", handletextpad=0.3)


def draw_matched_field(ax: Axes, matched: dict[str, Any]) -> None:
    """Draw the frequency differences at matched effective field (Fig. S6)."""
    b_eff = np.concatenate(
        [
            [c["b_eff_mt"]["1310nm"]] * len(c["difference_mhz"])
            for c in matched["comparisons"]
        ]
    )
    diff = np.concatenate([c["difference_mhz"] for c in matched["comparisons"]])
    half_width = matched["summary"]["mean_width_mhz"]["680nm"] / 2
    ax.axhspan(-half_width, half_width, color="#eeeeec", lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.plot(b_eff, diff, "o", ms=3.2, mfc="none", mec=SERIES[0][3], mew=0.8)
    ax.set_ylim(-7, 7)
    ax.set_xlabel(r"Effective magnetic field $B_\mathrm{eff}$ (mT)")
    ax.set_ylabel(r"$f_\mathrm{1310\,nm}-f_\mathrm{680\,nm}$ (MHz)")
    ax.text(
        0.03,
        0.06,
        r"shaded: $\pm$ half of mean linewidth",
        transform=ax.transAxes,
        fontsize=6.5,
        color=MUTED,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Draw Figs. S3 and S6 from the result files."""
    args = make_parser(__doc__).parse_args(argv)
    plt.switch_backend("Agg")  # the same renderer on every platform, no display
    bands = load_results(args.results, "zero_field_lineshape")["bands"]
    matched = load_results(args.results, "matched_field_comparison")
    for name, draw, data in (
        ("fig_si_zero_field_lineshape", draw_lineshapes, bands),
        ("fig_si_matched_field", draw_matched_field, matched),
    ):
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN)
            draw(ax, data)
            ax.tick_params(direction="in", top=True, right=True)
            fig.tight_layout()
            path = Path(args.results) / f"{name}.pdf"
            fig.savefig(path, dpi=200)
            plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
