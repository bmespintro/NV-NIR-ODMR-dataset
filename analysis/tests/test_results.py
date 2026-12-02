# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Checks of the result files and of the parenthesis notation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nvodmr.results import load_results, save_results, with_uncertainty


@pytest.mark.parametrize(
    ("value", "error", "text"),
    [
        (0.7523, 0.138, "0.75(14)"),
        (-0.746, 0.139, "-0.75(14)"),
        (6.4417, 0.902, "6.4(9)"),
        (2872.167, 0.0121, "2872.167(12)"),
        (16.279, 0.1, "16.28(10)"),
        (16.279, 0.2, "16.3(2)"),
        (3.221, 0.451, "3.2(5)"),
        (2872.17, 37, "2870(40)"),
    ],
)
def test_parenthesis_notation(value: float, error: float, text: str) -> None:
    """Two digits of the error if it starts with 1, one digit otherwise."""
    assert with_uncertainty(value, error) == text


@pytest.mark.parametrize("error", [0.0, -1.0, np.nan, np.inf])
def test_parenthesis_notation_needs_a_positive_error(error: float) -> None:
    """A missing or invalid error is an error, not a silent "(0)"."""
    with pytest.raises(ValueError, match="positive and finite"):
        with_uncertainty(1.0, error)


def test_round_trip(tmp_path: Path) -> None:
    """Numpy arrays and scalars come back as lists and numbers."""
    data = {"a": np.arange(3.0), "b": {"c": np.float64(1.5), "d": [np.int64(2)]}}
    save_results(tmp_path, "test", data)
    assert load_results(tmp_path, "test") == {
        "a": [0.0, 1.0, 2.0],
        "b": {"c": 1.5, "d": [2]},
    }


def test_nan_is_refused(tmp_path: Path) -> None:
    """NaN is not valid JSON and is not written."""
    with pytest.raises(ValueError, match="not JSON compliant"):
        save_results(tmp_path, "test", {"a": np.array([1.0, np.nan])})


def test_missing_file_names_the_script(tmp_path: Path) -> None:
    """The error message says which script writes the missing file."""
    with pytest.raises(FileNotFoundError, match=r"06_orientation_fit\.py"):
        load_results(tmp_path, "orientation_fit")
