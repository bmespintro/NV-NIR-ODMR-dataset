# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Code shared by the analysis scripts.

dataset
    Readers for the data files and the paths of the folders the scripts use.
lineshapes
    Complex-Lorentzian lineshape (SI Eq. S1) and fits of several lines.
spin_hamiltonian
    NV ground-state spin Hamiltonian (SI Eqs. S2 and S3), NV axes and the
    conventions for the field direction.
effective_field
    Effective magnetic field of a single field-map spectrum (SI Section S7).
results
    JSON result files and the parenthesis notation of printed uncertainties.
cli
    Command-line arguments shared by the scripts.
"""

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
