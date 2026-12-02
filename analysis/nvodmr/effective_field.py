# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Effective magnetic field of a single field-map spectrum (SI Section S7).

The two field maps were recorded in separate runs, so the Hall-probe reading
is not exactly the field at the sample. The effective field |B_eff| of a
spectrum is determined from its own resonance frequencies, with the field
direction, D and E of the orientation fit (script 06) fixed:

(i) estimate: |B| is scanned in 5 uT steps within 2 mT of the Hall reading;
    the field at which the summed signal at the eight calculated transition
    frequencies is largest is the estimate;
(ii) the spectrum is fitted with eight complex Lorentzians plus a constant,
     starting from the calculated frequencies at the estimate. Each
     resonance stays within 25 MHz of its start and the widths stay above
     2 MHz, which keeps the weak lines of the noisier 1310 nm spectra from
     fitting noise spikes;
(iii) |B_eff| is refined by a least-squares fit of the calculated to the
      eight fitted frequencies, weighted by their standard errors.

Reversing the field does not change the spectrum, so the same direction
serves positive and negative fields.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares

from . import FloatArray
from .dataset import FieldMap
from .lineshapes import fit_complex_lorentzians
from .spin_hamiltonian import transition_frequencies

SCAN_HALF_WIDTH_MT = 2.0
SCAN_STEP_MT = 0.005
MAX_SHIFT_GHZ = 0.025
MIN_WIDTH_GHZ = 0.002


class FieldModel:
    """Transition frequencies for the field direction, D and E of script 06.

    Parameters
    ----------
    orientation
        Contents of ``orientation_fit.json``.
    """

    def __init__(self, orientation: dict[str, Any]) -> None:
        # The fitted direction, not the quoted symmetry-equivalent one: the
        # two differ through the E term.
        self.direction = np.array(orientation["field_direction"])
        self.D = orientation["D_mhz"]
        self.E = orientation["E_mhz"]

    def lines_mhz(self, field_mt: float | FloatArray) -> FloatArray:
        """Return the calculated transition frequencies (MHz) at |B| = field_mt."""
        return transition_frequencies(field_mt, self.direction, self.D, self.E)

    def estimate_field(self, field_map: FieldMap, row: int) -> float:
        """Estimate |B| (mT) of a spectrum by step (i).

        Parameters
        ----------
        field_map
            The map.
        row
            Index of the spectrum.

        Returns
        -------
        float
            Field magnitude (mT) at which the summed signal at the eight
            calculated frequencies is largest.
        """
        hall = abs(field_map.field_mt[row])
        b = np.arange(
            max(hall - SCAN_HALF_WIDTH_MT, 0.01),
            hall + SCAN_HALF_WIDTH_MT,
            SCAN_STEP_MT,
        )
        y = field_map.signal[row] - np.median(field_map.signal[row])
        score = np.interp(1e-3 * self.lines_mhz(b), field_map.freq_ghz, y).sum(axis=1)
        return float(b[np.argmax(score)])

    def fit_spectrum(
        self, field_map: FieldMap, row: int, field_start: float | None = None
    ) -> dict[str, Any]:
        """Fit a spectrum and refine its |B_eff| by steps (ii) and (iii).

        Parameters
        ----------
        field_map
            The map.
        row
            Index of the spectrum.
        field_start
            Estimate of |B| (mT); step (i) is run if None.

        Returns
        -------
        dict
            Row, Hall field (mT), signed effective field (mT), rms residual of
            the field fit (MHz), and the fitted resonance frequencies and
            widths (MHz).
        """
        if field_start is None:
            field_start = self.estimate_field(field_map, row)
        fit = fit_complex_lorentzians(
            field_map.freq_ghz,
            field_map.signal[row],
            1e-3 * self.lines_mhz(field_start),
            max_shift_ghz=MAX_SHIFT_GHZ,
            min_width_ghz=MIN_WIDTH_GHZ,
        )
        f0, err = 1e3 * fit.f0, 1e3 * fit.f0_err
        refined = least_squares(
            lambda x: (self.lines_mhz(x[0]) - f0) / err, [field_start]
        )
        if not refined.success:
            msg = f"field fit of row {row} failed: {refined.message}"
            raise RuntimeError(msg)
        b_eff = float(refined.x[0])
        residual = self.lines_mhz(b_eff) - f0
        return {
            "row": int(row),
            "hall_mt": float(field_map.field_mt[row]),
            "b_eff_mt": float(np.sign(field_map.field_mt[row]) * b_eff),
            "b_eff_rms_residual_mhz": float(np.sqrt(np.mean(residual**2))),
            "f0_mhz": f0,
            "width_mhz": 1e3 * fit.width,
        }
