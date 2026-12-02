# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Readers for the data files of the NV-NIR-ODMR dataset.

The acquisition program writes ``*.dat`` files that start with five quoted
header lines:

1. file name and time stamp;
2. free-text comment;
3. scan command, for example ``ihr_sweep 950 2100 0.5 1 2``;
4. instrument set-up in 30-character slots for the microwaves, the
   spectrometer and the magnet, for example ``setcw 20 2.874 1 1`` (power in
   dBm, frequency in GHz);
5. lock-in set-up, ``setlockin <reference (Hz)> <amplitude (V)> <phase (deg)>
   <time constant (s)> <sensitivity (V)>``.

A line ``<number of columns>,<number of rows>`` and the comma-separated data
rows follow. Temperature readers can overwrite header line 4, so the
microwave frequency is parsed from it and fails loudly if it is missing.

The wavelength sweeps (``ihr_sweep``) have the columns wavelength (nm),
auxiliary input 3 (V) and the lock-in outputs X, Y and R (V). The analysis
uses the in-phase output X.

The field-dependent maps enter through their CSV exports, ``*_map.csv``,
with the columns microwave frequency (GHz), field from the calibrated Hall
probe (mT) and ODMR signal (V), in blocks of constant field.

The comment line of the files in ``1000 nm filter (InGaAs)`` reads "800 nm
LPF". The data show the edge of the 1000 nm filter: no signal below about
990 nm and the inverted far tail of the triplet emission near 1000 nm. The
folder name is correct.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import FloatArray

PHOTOLUMINESCENCE_600NM = Path("600 nm filter (InGaAs)", "Photoluminescence")
WAVELENGTH_SWEEPS = Path("1000 nm filter (InGaAs)", "Wavelength sweep")
TELECOM_SWEEPS = Path("1000 nm filter (InGaAs)", "Averaged telecom band ODMR")
WAVELENGTH_FREQUENCY_MAP = Path("1000 nm filter (InGaAs)", "Wavelength-frequency map")
FIELD_MAP_680NM = Path("532 nm filter (PMT)", "B sweep 3", "680nm_map.csv")
FIELD_MAP_1310NM = Path("1000 nm filter (InGaAs)", "B sweep 1310 nm", "1310nm_map.csv")

_SIZE_LINE = re.compile(r"\s*\d+,\d+\s*")
# setcw <power> <frequency> ..., or sethpsweeper <power> 0 <frequency> ...,
# where mode 0 is continuous wave (mode 1 would be a frequency sweep).
_MICROWAVE_SETUP = re.compile(
    r"setcw\s+\S+\s+([\d.]+)|sethpsweeper\s+\S+\s+0\s+([\d.]+)"
)


def read_dat(path: Path) -> tuple[list[str], FloatArray]:
    """Read the header lines and the data rows of a ``*.dat`` file.

    Parameters
    ----------
    path
        File written by the acquisition program.

    Returns
    -------
    header
        The lines before the size line, with their quotes.
    data
        Array of shape (rows, columns).

    Raises
    ------
    ValueError
        If the size line is missing or the data do not have the declared
        numbers of rows and columns.
    """
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    index = next(
        (i for i, line in enumerate(lines) if _SIZE_LINE.fullmatch(line)), None
    )
    if index is None:
        msg = f"{path}: no '<columns>,<rows>' line"
        raise ValueError(msg)
    n_columns, n_rows = (int(number) for number in lines[index].split(","))
    rows = [line.split(",") for line in lines[index + 1 :] if line.strip()]
    if len(rows) != n_rows or any(len(row) != n_columns for row in rows):
        msg = f"{path}: the data are not {n_rows} rows of {n_columns} values"
        raise ValueError(msg)
    return lines[:index], np.array([[float(value) for value in row] for row in rows])


@dataclass(frozen=True)
class WavelengthSweep:
    """One spectrum recorded by stepping the spectrometer wavelength.

    Attributes
    ----------
    wavelength_nm
        Wavelength (nm).
    x, y
        In-phase and quadrature lock-in outputs (V).
    header
        The header lines of the file.
    """

    wavelength_nm: FloatArray
    x: FloatArray
    y: FloatArray
    header: list[str]


def read_wavelength_sweep(path: Path) -> WavelengthSweep:
    """Read a wavelength sweep (``ihr_sweep``).

    Parameters
    ----------
    path
        ``*.dat`` file.

    Returns
    -------
    WavelengthSweep
        Wavelength axis, lock-in outputs and header.

    Raises
    ------
    ValueError
        If the file is not a wavelength sweep with five columns.
    """
    header, data = read_dat(path)
    if not header[2].strip('"').startswith("ihr_sweep") or data.shape[1] != 5:
        msg = f"{path}: not a five-column ihr_sweep file"
        raise ValueError(msg)
    return WavelengthSweep(
        wavelength_nm=data[:, 0], x=data[:, 2], y=data[:, 3], header=header
    )


def microwave_frequency_ghz(header: list[str]) -> float:
    """Return the continuous-wave microwave frequency set in header line 4.

    Parameters
    ----------
    header
        Header lines of a ``*.dat`` file.

    Returns
    -------
    float
        Frequency (GHz) from ``setcw <power> <frequency> ...`` or
        ``sethpsweeper <power> 0 <frequency> ...``.

    Raises
    ------
    ValueError
        If header line 4 contains neither command, for example because a
        temperature reader overwrote it.
    """
    match = _MICROWAVE_SETUP.search(header[3])
    if match is None:
        msg = f"no microwave frequency in header line 4: {header[3]}"
        raise ValueError(msg)
    return float(match[1] or match[2])


def numbered_dat_files(folder: Path) -> list[Path]:
    """Return the files 000.dat, 001.dat, ... of a folder in acquisition order.

    Parameters
    ----------
    folder
        Folder of a series.

    Returns
    -------
    list of Path
        Sorted file paths.

    Raises
    ------
    FileNotFoundError
        If the folder has no numbered files.
    """
    files = sorted(Path(folder).glob("[0-9][0-9][0-9].dat"))
    if not files:
        msg = f"no numbered .dat files in {folder}"
        raise FileNotFoundError(msg)
    return files


@dataclass(frozen=True)
class SweepSeries:
    """Wavelength sweeps of one folder on a common wavelength axis.

    Attributes
    ----------
    wavelength_nm
        Wavelength axis (nm), shape (n_points,).
    x
        In-phase lock-in output (V), shape (n_sweeps, n_points).
    microwave_ghz
        Microwave frequency of each sweep (GHz), shape (n_sweeps,).
    """

    wavelength_nm: FloatArray
    x: FloatArray
    microwave_ghz: FloatArray


def load_sweep_series(folder: Path) -> SweepSeries:
    """Read the numbered wavelength sweeps of a folder.

    Parameters
    ----------
    folder
        Folder with the files 000.dat, 001.dat, ...

    Returns
    -------
    SweepSeries
        The sweeps in acquisition order.

    Raises
    ------
    ValueError
        If the sweeps do not share one wavelength axis.
    """
    sweeps = [read_wavelength_sweep(path) for path in numbered_dat_files(folder)]
    wavelength = sweeps[0].wavelength_nm
    if not all(np.array_equal(s.wavelength_nm, wavelength) for s in sweeps):
        msg = f"{folder}: the sweeps have different wavelength axes"
        raise ValueError(msg)
    return SweepSeries(
        wavelength_nm=wavelength,
        x=np.array([s.x for s in sweeps]),
        microwave_ghz=np.array([microwave_frequency_ghz(s.header) for s in sweeps]),
    )


def load_wavelength_frequency_map(
    folder: Path,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Read a wavelength-frequency map, sorted by microwave frequency.

    The map consists of one wavelength sweep per microwave frequency. The
    frequencies were stepped in shuffled order, so that a slow drift of the
    signal does not appear as a frequency dependence.

    Parameters
    ----------
    folder
        Folder of the map.

    Returns
    -------
    freq_ghz
        Microwave frequencies (GHz), ascending.
    wavelength_nm
        Wavelength axis (nm).
    x
        In-phase lock-in output (V), shape (n_frequencies, n_points).
    """
    series = load_sweep_series(folder)
    order = np.argsort(series.microwave_ghz)
    return series.microwave_ghz[order], series.wavelength_nm, series.x[order]


def band_mean(
    wavelength_nm: FloatArray,
    values: FloatArray,
    center_nm: float,
    half_width_nm: float,
) -> FloatArray:
    """Average over a detection band, including both edges.

    Parameters
    ----------
    wavelength_nm
        Wavelength axis (nm).
    values
        Data with the wavelength along the last axis.
    center_nm, half_width_nm
        The band runs from center - half width to center + half width (nm).
        At the 0.5 nm step of the sweeps, a half width of 1 nm covers five
        points.

    Returns
    -------
    FloatArray
        ``values`` averaged over the band; the last axis is removed.
    """
    in_band = (wavelength_nm >= center_nm - half_width_nm) & (
        wavelength_nm <= center_nm + half_width_nm
    )
    return values[..., in_band].mean(axis=-1)


@dataclass(frozen=True)
class FieldMap:
    """Field-dependent ODMR map: one microwave-frequency sweep per field.

    Attributes
    ----------
    freq_ghz
        Microwave frequency axis (GHz), shape (n_freq,).
    field_mt
        Hall-probe field of each sweep (mT), ascending, shape (n_field,).
    signal
        ODMR signal (V), shape (n_field, n_freq).
    """

    freq_ghz: FloatArray
    field_mt: FloatArray
    signal: FloatArray

    def closest_row(self, field_mt: float) -> int:
        """Return the index of the sweep whose Hall field is closest to field_mt.

        Parameters
        ----------
        field_mt
            Field (mT), with sign.

        Returns
        -------
        int
            Row index into ``field_mt`` and ``signal``.
        """
        return int(np.argmin(np.abs(self.field_mt - field_mt)))


def load_field_map(path: Path) -> FieldMap:
    """Read a field-map export (``*_map.csv``).

    Parameters
    ----------
    path
        CSV file with the columns frequency (GHz), field (mT), signal (V).

    Returns
    -------
    FieldMap
        The map with one row per field.

    Raises
    ------
    ValueError
        If the rows do not form blocks of constant field on a common
        frequency axis, or if the field does not increase from block to
        block.
    """
    data = np.loadtxt(path, delimiter=",", comments="#")
    n_freq = len(np.unique(data[:, 0]))
    if len(data) % n_freq:
        msg = f"{path}: {len(data)} rows do not form blocks of {n_freq} frequencies"
        raise ValueError(msg)
    freq = data[:, 0].reshape(-1, n_freq)
    field = data[:, 1].reshape(-1, n_freq)
    if not (
        np.all(freq == freq[0])
        and np.all(field == field[:, :1])
        and np.all(np.diff(field[:, 0]) > 0)
    ):
        msg = f"{path}: not a sequence of sweeps at constant, increasing field"
        raise ValueError(msg)
    return FieldMap(
        freq_ghz=freq[0], field_mt=field[:, 0], signal=data[:, 2].reshape(-1, n_freq)
    )
