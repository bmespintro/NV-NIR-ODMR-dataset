# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Checks of the file readers on the files of this repository."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from nvodmr.cli import DATASET_DIR
from nvodmr.dataset import (
    FIELD_MAP_680NM,
    FIELD_MAP_1310NM,
    PHOTOLUMINESCENCE_600NM,
    TELECOM_SWEEPS,
    WAVELENGTH_FREQUENCY_MAP,
    WAVELENGTH_SWEEPS,
    band_mean,
    load_field_map,
    load_sweep_series,
    load_wavelength_frequency_map,
    microwave_frequency_ghz,
    numbered_dat_files,
    read_dat,
    read_wavelength_sweep,
)


def test_wavelength_sweep_file() -> None:
    """An ihr_sweep file has five header lines and 2301 rows of five columns."""
    header, data = read_dat(DATASET_DIR / WAVELENGTH_SWEEPS / "000.dat")
    assert len(header) == 5
    assert data.shape == (2301, 5)
    assert data[0, 0] == 950
    assert data[-1, 0] == 2100
    # Columns 3-5 are X, Y and R. The three are read one after another, so
    # R matches sqrt(X^2 + Y^2) only on average, at points with signal.
    strong = data[:, 4] > 1e-3
    deviation = np.hypot(data[strong, 2], data[strong, 3]) / data[strong, 4] - 1
    assert np.median(np.abs(deviation)) < 0.01


def test_photoluminescence_files() -> None:
    """The three spectra of the contrast measurement share one wavelength axis."""
    folder = DATASET_DIR / PHOTOLUMINESCENCE_600NM
    sweeps = [read_wavelength_sweep(folder / f"{n}.dat") for n in ("mw_off", "mw_on")]
    sweeps.append(read_wavelength_sweep(folder / "odmr.dat"))
    for sweep in sweeps:
        assert np.array_equal(sweep.wavelength_nm, sweeps[0].wavelength_nm)
        assert microwave_frequency_ghz(sweep.header) == 2.875


def test_microwave_frequencies_of_the_series() -> None:
    """Table S1 used 2.874 GHz (setcw), the earlier set 2.870 GHz (sethpsweeper)."""
    later = load_sweep_series(DATASET_DIR / WAVELENGTH_SWEEPS)
    earlier = load_sweep_series(DATASET_DIR / TELECOM_SWEEPS)
    assert later.x.shape == (20, 2301)
    assert earlier.x.shape == (80, 1101)
    assert np.all(later.microwave_ghz == 2.874)
    assert np.all(earlier.microwave_ghz == 2.87)


def test_wavelength_frequency_map_agrees_with_scan_job() -> None:
    """The frequency in header line 4 of each file is the one set by scan.job."""
    folder = DATASET_DIR / WAVELENGTH_FREQUENCY_MAP
    job = (folder / "scan.job").read_text(encoding="latin-1")
    # Each block of the job sets a frequency and then saves the next file.
    block = re.compile(r"setcw\s+\S+\s+([\d.]+).*?save\s+\S*?(\d{3})\.dat", re.DOTALL)
    pairs = block.findall(job)
    from_job = {int(number): float(freq) for freq, number in pairs}
    files = numbered_dat_files(folder)
    assert len(from_job) == len(files) == 75
    for path in files:
        header, _ = read_dat(path)
        assert microwave_frequency_ghz(header) == from_job[int(path.stem)]
    freq, _, x = load_wavelength_frequency_map(folder)
    assert np.all(np.diff(freq) > 0)
    assert x.shape[0] == 75


@pytest.mark.parametrize(
    ("path", "n_field", "step_mt"),
    [(FIELD_MAP_680NM, 512, 0.131), (FIELD_MAP_1310NM, 128, 0.527)],
)
def test_field_maps(path: Path, n_field: int, step_mt: float) -> None:
    """Both exports are 2-4 GHz sweeps in 1 MHz steps at increasing field."""
    field_map = load_field_map(DATASET_DIR / path)
    assert field_map.signal.shape == (n_field, 2000)
    assert field_map.freq_ghz[0] == 2.0
    assert field_map.freq_ghz[-1] == 4.0
    assert np.diff(field_map.field_mt) == pytest.approx(step_mt, abs=1e-3)


def test_microwave_frequency_needs_a_known_command() -> None:
    """A header line 4 overwritten by a temperature reader raises an error."""
    header = ["", "", "", '"T = 295.1 K                    ;"', ""]
    with pytest.raises(ValueError, match="no microwave frequency"):
        microwave_frequency_ghz(header)


def test_band_mean_includes_both_edges() -> None:
    """At 0.5 nm steps, a band of +-1 nm averages five points."""
    wavelength = np.arange(1040.0, 1044.01, 0.5)
    values = np.zeros_like(wavelength)
    values[(wavelength >= 1041) & (wavelength <= 1043)] = 1.0
    values[[1, -2]] = 100.0  # just outside the band
    assert band_mean(wavelength, values, 1042, 1) == 1.0


@pytest.mark.parametrize(
    "rows",
    [
        "1,2,3\n4,5,6\n",  # one row missing
        "1,2,3\n4,5,6\n7,8,9,\n",  # trailing comma
        "1,2,3\n4,5\n7,8,9\n",  # short row
    ],
)
def test_malformed_dat_file(tmp_path: Path, rows: str) -> None:
    """A file whose data do not match the declared size raises an error."""
    path = tmp_path / "bad.dat"
    path.write_text('"a"\n"b"\n"c"\n"d"\n"e"\n3,3\n' + rows)
    with pytest.raises(ValueError, match="rows of 3 values"):
        read_dat(path)
