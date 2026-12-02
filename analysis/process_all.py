#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Run the complete analysis behind SI Sections S2-S7 (about 80 s).

Step                            SI item
01_contrast                     Section S2, ODMR contrast
02_signal_strength              Section S3, Table S1
03_spectral_structure           Section S5
04_zero_field_lineshape         Section S4, Table S2
05_lorentzian_peak_table        Section S6, first step of the procedure
06_orientation_fit              Section S6, Table S3 (the result and three checks)
07_matched_field_comparison     Section S7
08_figures                      Figs. S3 and S6
09_field_maps                   Section S6, Hall calibration; Fig. S5

Each step writes its numbers to ``<results>/<name>.json``; steps 06 to 09 read
the results of earlier steps. Each script also runs on its own, once the
results it needs exist.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence

from nvodmr.cli import make_parser

STEPS = (
    ("01_contrast", ()),
    ("02_signal_strength", ()),
    ("03_spectral_structure", ()),
    ("04_zero_field_lineshape", ()),
    ("05_lorentzian_peak_table", ()),
    ("06_orientation_fit", ()),
    ("06_orientation_fit", ("--model", "free-E")),
    ("06_orientation_fit", ("--field-range", "-34", "-20")),
    ("06_orientation_fit", ("--field-range", "-20", "-5")),
    ("07_matched_field_comparison", ()),
    ("08_figures", ()),
    ("09_field_maps", ()),
)


def main(argv: Sequence[str] | None = None) -> None:
    """Run every step with the same dataset and results folder."""
    args = make_parser(__doc__).parse_args(argv)
    for module_name, options in STEPS:
        print(f"\n{module_name} {' '.join(options)}".rstrip(), flush=True)
        step = importlib.import_module(module_name)
        step.main([str(args.dataset), "--results", str(args.results), *options])


if __name__ == "__main__":
    main()
