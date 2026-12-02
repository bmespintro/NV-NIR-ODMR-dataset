#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Resonances of the 680 nm and 1310 nm maps at matched field (SI Section S7).

The two field maps were recorded in separate runs, so equal Hall readings do
not guarantee equal fields at the sample. The spectra are therefore compared
at the same effective field |B_eff|, which is determined for each spectrum
from its own resonance frequencies with the field direction, D and E of the
orientation fit (nvodmr.effective_field):

1. At each of eight nominal fields, the 1310 nm spectrum with the closest
   Hall reading is taken and its |B_eff| is estimated (step (i)).
2. The three 680 nm spectra of the same field sign whose estimated |B_eff|
   lies closest to that of the 1310 nm spectrum are candidates.
3. All four spectra are fitted (steps (ii) and (iii)). Of the candidates, the
   one whose refined |B_eff| is closest to that of the 1310 nm spectrum is
   the partner.
4. The sorted resonance frequencies and widths of each pair are compared.

The orientation fit uses spectra at negative fields only. The same direction
serves positive fields, because reversing the field does not change the
spectrum.

The script also reports the effective fields of the two spectra recorded at
the nominal field of Fig. 3a of the main text (24.2 mT).

Output: ``matched_field_comparison.json``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from nvodmr.cli import make_parser
from nvodmr.dataset import FIELD_MAP_680NM, FIELD_MAP_1310NM, load_field_map
from nvodmr.effective_field import SCAN_HALF_WIDTH_MT, FieldModel
from nvodmr.results import load_results, save_results, with_uncertainty

NOMINAL_FIELDS_MT = (-30, -24.2, -15, -8, 8, 15, 24.2, 30)
FIG3A_FIELD_MT = 24.2
N_CANDIDATES = 3


def main(argv: Sequence[str] | None = None) -> None:
    """Compare the two maps at matched field and write the result file."""
    args = make_parser(__doc__).parse_args(argv)
    nir = load_field_map(args.dataset / FIELD_MAP_1310NM)
    vis = load_field_map(args.dataset / FIELD_MAP_680NM)
    model = FieldModel(load_results(args.results, "orientation_fit"))

    comparisons = []
    for nominal in NOMINAL_FIELDS_MT:
        row_nir = nir.closest_row(nominal)
        estimate_nir = model.estimate_field(nir, row_nir)
        fit_nir = model.fit_spectrum(nir, row_nir, estimate_nir)

        # Candidates: same field sign and a Hall reading within reach of the
        # field scan of step (i).
        rows = np.flatnonzero(
            (np.sign(vis.field_mt) == np.sign(nominal))
            & (np.abs(np.abs(vis.field_mt) - estimate_nir) < SCAN_HALF_WIDTH_MT)
        )
        estimates = np.array([model.estimate_field(vis, r) for r in rows])
        closest = np.argsort(np.abs(estimates - estimate_nir))[:N_CANDIDATES]
        fits = [model.fit_spectrum(vis, rows[i], estimates[i]) for i in closest]
        fit_vis = min(
            fits, key=lambda c: abs(abs(c["b_eff_mt"]) - abs(fit_nir["b_eff_mt"]))
        )

        comparisons.append(
            {
                "nominal_field_mt": nominal,
                "rows": {"1310nm": fit_nir["row"], "680nm": fit_vis["row"]},
                "hall_mt": {"1310nm": fit_nir["hall_mt"], "680nm": fit_vis["hall_mt"]},
                "b_eff_mt": {
                    "1310nm": fit_nir["b_eff_mt"],
                    "680nm": fit_vis["b_eff_mt"],
                },
                "b_eff_rms_residual_mhz": {
                    "1310nm": fit_nir["b_eff_rms_residual_mhz"],
                    "680nm": fit_vis["b_eff_rms_residual_mhz"],
                },
                "f0_mhz": {"1310nm": fit_nir["f0_mhz"], "680nm": fit_vis["f0_mhz"]},
                "width_mhz": {
                    "1310nm": fit_nir["width_mhz"],
                    "680nm": fit_vis["width_mhz"],
                },
                "difference_mhz": fit_nir["f0_mhz"] - fit_vis["f0_mhz"],
            }
        )

    diff = np.concatenate([c["difference_mhz"] for c in comparisons])
    widths = {
        channel: np.concatenate([c["width_mhz"][channel] for c in comparisons])
        for channel in ("680nm", "1310nm")
    }
    # Paired: the same resonances in both channels.
    width_diff = widths["1310nm"] - widths["680nm"]
    field_mismatch = np.array(
        [
            abs(c["b_eff_mt"]["1310nm"]) - abs(c["b_eff_mt"]["680nm"])
            for c in comparisons
        ]
    )
    at_fig3a = next(c for c in comparisons if c["nominal_field_mt"] == FIG3A_FIELD_MT)

    row = vis.closest_row(FIG3A_FIELD_MT)
    vis_nominal = model.fit_spectrum(vis, row)
    same_nominal = {
        "1310nm": {
            "hall_mt": at_fig3a["hall_mt"]["1310nm"],
            "b_eff_mt": at_fig3a["b_eff_mt"]["1310nm"],
        },
        "680nm": {
            "hall_mt": vis_nominal["hall_mt"],
            "b_eff_mt": vis_nominal["b_eff_mt"],
        },
    }

    summary = {
        "n_resonances": diff.size,
        "n_fields": len(comparisons),
        "mean_difference_mhz": diff.mean(),
        "rms_difference_mhz": np.sqrt(np.mean(diff**2)),
        "max_abs_difference_mhz": np.abs(diff).max(),
        "max_abs_field_mismatch_mt": np.abs(field_mismatch).max(),
        "max_b_eff_rms_residual_mhz": max(
            max(c["b_eff_rms_residual_mhz"].values()) for c in comparisons
        ),
        "mean_width_mhz": {channel: w.mean() for channel, w in widths.items()},
        "width_difference_1310_minus_680_mhz": {
            "mean": width_diff.mean(),
            "standard_error": width_diff.std(ddof=1) / np.sqrt(width_diff.size),
        },
        "width_at_fig3a_field": {
            channel: {
                "b_eff_mt": at_fig3a["b_eff_mt"][channel],
                "mean_mhz": np.mean(at_fig3a["width_mhz"][channel]),
                "sd_mhz": np.std(at_fig3a["width_mhz"][channel], ddof=1),
            }
            for channel in ("680nm", "1310nm")
        },
        "same_nominal_field_as_fig3a": same_nominal,
    }

    for c in comparisons:
        b = c["b_eff_mt"]
        print(
            f"nominal {c['nominal_field_mt']:+.1f} mT: B_eff {b['1310nm']:+.3f} mT "
            f"(1310 nm), {b['680nm']:+.3f} mT (680 nm); differences "
            f"{np.round(c['difference_mhz'], 1).tolist()} MHz"
        )
    print(
        f"{summary['n_resonances']} resonances at {summary['n_fields']} fields: "
        f"mean difference {summary['mean_difference_mhz']:+.2f} MHz, rms "
        f"{summary['rms_difference_mhz']:.2f} MHz, largest "
        f"{summary['max_abs_difference_mhz']:.2f} MHz; largest |B_eff| mismatch "
        f"{1e3 * summary['max_abs_field_mismatch_mt']:.0f} uT"
    )
    w = summary["mean_width_mhz"]
    wd = summary["width_difference_1310_minus_680_mhz"]
    print(
        f"mean FWHM {w['680nm']:.1f} MHz (680 nm), {w['1310nm']:.1f} MHz (1310 nm); "
        f"paired difference 1310 - 680 nm "
        f"{with_uncertainty(wd['mean'], wd['standard_error'])} MHz"
    )
    for channel, v in summary["width_at_fig3a_field"].items():
        print(
            f"FWHM at B_eff = {v['b_eff_mt']:.2f} mT ({channel}): mean "
            f"{v['mean_mhz']:.1f} MHz, SD {v['sd_mhz']:.1f} MHz over the eight lines"
        )
    print(
        f"nominal field {FIG3A_FIELD_MT} mT: B_eff = "
        f"{same_nominal['680nm']['b_eff_mt']:.2f} mT (680 nm run) and "
        f"{same_nominal['1310nm']['b_eff_mt']:.2f} mT (1310 nm run)"
    )
    results = {"summary": summary, "comparisons": comparisons}
    print("saved", save_results(args.results, "matched_field_comparison", results))


if __name__ == "__main__":
    main()
