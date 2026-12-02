# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""JSON result files and printed uncertainties.

Each script writes its numbers to ``<results>/<name>.json``. Later scripts
read them from there, and every number quoted in the SI can be looked up in
these plain-text files. NaN and infinity are not valid JSON; writing them
raises an error instead of producing a file that other JSON readers reject.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Script that writes each result file, for the error message of load_results.
PRODUCED_BY = {
    "contrast": "01_contrast.py",
    "signal_strength": "02_signal_strength.py",
    "spectral_structure": "03_spectral_structure.py",
    "zero_field_lineshape": "04_zero_field_lineshape.py",
    "peak_table_680nm": "05_lorentzian_peak_table.py",
    "orientation_fit": "06_orientation_fit.py",
    "matched_field_comparison": "07_matched_field_comparison.py",
    "hall_calibration": "09_field_maps.py",
}


def _to_builtin(value: object) -> object:
    """Convert numpy arrays and scalars, also inside containers, to JSON types."""
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_builtin(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_results(results_dir: Path, name: str, data: dict[str, Any]) -> Path:
    """Write ``<results_dir>/<name>.json`` and return its path.

    Parameters
    ----------
    results_dir
        Folder of the result files; created if missing.
    name
        File name without the extension.
    data
        Numbers, strings, booleans, numpy arrays and scalars, in nested
        dictionaries and lists.

    Returns
    -------
    Path
        Path of the written file.

    Raises
    ------
    ValueError
        If the data contain NaN or infinity.
    """
    path = Path(results_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_to_builtin(data), indent=1, allow_nan=False)
    path.write_text(text + "\n")
    return path


def load_results(results_dir: Path, name: str) -> dict[str, Any]:
    """Read a result file written by an earlier script.

    Parameters
    ----------
    results_dir
        Folder of the result files.
    name
        File name without the extension.

    Returns
    -------
    dict
        The decoded JSON object.

    Raises
    ------
    FileNotFoundError
        If the file does not exist; the message names the script to run.
    """
    path = Path(results_dir) / f"{name}.json"
    if not path.exists():
        script = PRODUCED_BY.get(name, "the script that writes it")
        msg = f"{path} not found: run {script} first, with the same --results"
        raise FileNotFoundError(msg)
    return json.loads(path.read_text())


def with_uncertainty(value: float, error: float) -> str:
    """Format a value and its standard error in parenthesis notation.

    The error keeps two significant digits if its first digit is 1 and one
    digit otherwise, and the value is rounded to the same decimal place.

    Parameters
    ----------
    value
        Best estimate.
    error
        Standard error; positive and finite.

    Returns
    -------
    str
        For example ``"0.75(14)"`` for 0.7523 and 0.138, or ``"6.4(9)"`` for
        6.44 and 0.90.

    Raises
    ------
    ValueError
        If the error is not positive and finite.
    """
    if not (math.isfinite(error) and error > 0):
        msg = f"the error must be positive and finite, not {error}"
        raise ValueError(msg)
    exponent = math.floor(math.log10(error))
    mantissa = round(error / 10**exponent, 1)
    if mantissa >= 10:  # 9.96 rounds up into the next decade
        exponent, mantissa = exponent + 1, 1.0
    decimals = (1 if mantissa < 2 else 0) - exponent
    if decimals > 0:
        return f"{value:.{decimals}f}({round(error * 10**decimals)})"
    return f"{round(value, decimals):.0f}({round(error, decimals):.0f})"
