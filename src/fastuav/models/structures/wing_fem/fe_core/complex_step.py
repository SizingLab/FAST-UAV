"""
Complex-step safe replacements for the NumPy functions that drop the imaginary part
(``abs``, ``norm``, ``max``). With real arguments they return the usual values, so the FEM
cores stay plain NumPy and their partials can be taken by complex step.
"""

from __future__ import annotations

import numpy as np


def cs_abs(x):
    """|x| decided on the real part, so the imaginary part keeps the right sign."""
    x = np.asarray(x)
    return np.where(np.real(x) < 0.0, -x, x)


def cs_norm(v):
    """Euclidean norm of a vector without conjugation."""
    v = np.asarray(v)
    return np.sqrt(np.sum(v * v))


def cs_max(values):
    """Largest entry, chosen on the real parts."""
    values = np.asarray(values)
    return values.flat[np.argmax(np.real(values))]
