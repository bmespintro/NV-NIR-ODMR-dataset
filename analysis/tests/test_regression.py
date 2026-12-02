# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""The complete analysis reproduces the reference results (about 80 s).

reference/ holds the JSON files of the run behind the SI. Every number of a
new run must agree with them to a relative 1e-6, far below the precision
quoted in the SI; strings, flags and the structure must agree exactly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import process_all
from nvodmr.cli import ANALYSIS_DIR, DATASET_DIR

REFERENCE_DIR = ANALYSIS_DIR / "reference"
FIGURES = ("fig_si_zero_field_lineshape", "fig_si_matched_field", "fig_si_field_maps")


def differences(reference: object, new: object, path: str = "") -> list[str]:
    """Return the places where two decoded JSON documents disagree."""
    if isinstance(reference, dict) and isinstance(new, dict):
        if reference.keys() != new.keys():
            return [f"{path}: keys {sorted(reference)} != {sorted(new)}"]
        return [
            d
            for key in reference
            for d in differences(reference[key], new[key], f"{path}/{key}")
        ]
    if isinstance(reference, list) and isinstance(new, list):
        if len(reference) != len(new):
            return [f"{path}: length {len(reference)} != {len(new)}"]
        return [
            d
            for i, (a, b) in enumerate(zip(reference, new, strict=True))
            for d in differences(a, b, f"{path}[{i}]")
        ]
    numbers = (int, float)
    if (
        isinstance(reference, numbers)
        and isinstance(new, numbers)
        and not isinstance(reference, bool)
        and not isinstance(new, bool)
    ):
        close = math.isclose(reference, new, rel_tol=1e-6, abs_tol=1e-12)
        return [] if close else [f"{path}: {reference!r} != {new!r}"]
    return [] if reference == new else [f"{path}: {reference!r} != {new!r}"]


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the complete analysis once into a temporary folder."""
    folder = tmp_path_factory.mktemp("results")
    process_all.main([str(DATASET_DIR), "--results", str(folder)])
    return folder


@pytest.mark.slow
@pytest.mark.parametrize(
    "name", sorted(path.stem for path in REFERENCE_DIR.glob("*.json"))
)
def test_results_match_reference(results_dir: Path, name: str) -> None:
    """Every number in the result file agrees with the reference."""
    reference = json.loads((REFERENCE_DIR / f"{name}.json").read_text())
    new = json.loads((results_dir / f"{name}.json").read_text())
    assert differences(reference, new) == []


@pytest.mark.slow
@pytest.mark.parametrize("name", FIGURES)
def test_figures_are_written(results_dir: Path, name: str) -> None:
    """The three figures of the SI are written as PDF files."""
    assert (results_dir / f"{name}.pdf").stat().st_size > 10_000
