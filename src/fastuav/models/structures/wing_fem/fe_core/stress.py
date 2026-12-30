"""
Aggregation of the utilisations, shared by the FEM wing models (pure NumPy).
"""

from __future__ import annotations

import numpy as np

from .complex_step import cs_max


def ks_aggregate(values: np.ndarray, rho: float = 100.0) -> float:
    """
    Kreisselmeier-Steinhauser smooth upper bound on ``max(values)``.

        KS = v_max + (1/rho) * ln( sum_i exp( rho (v_i - v_max) ) )

    ``v_max`` is subtracted inside the exp for numerical stability. As
    ``rho -> inf`` the result converges to ``max(values)`` from above.
    """
    values = np.asarray(values)
    v_max = cs_max(values)
    return v_max + (1.0 / rho) * np.log(np.sum(np.exp(rho * (values - v_max))))
