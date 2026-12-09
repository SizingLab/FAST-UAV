"""
Array helpers.
"""

import numpy as np


def string_to_array(arr):
    """
    Convert a numpy array that was stored as a string back to a numpy array.

    "[-20.0, -19.5, -19.0, ..., 19.0, 19.5, 20.0]" --> [-20.0, -19.5, -19.0, ..., 19.0, 19.5, 20.0]
    """
    return np.array(arr.strip("[]").split(","), dtype=float)


def scalarize(value) -> float:
    """
    Return the float held by a one-element array or sequence.

    numpy>=2 raises on ``float(np.array([x]))``. Unlike fast-oad-core's ``scalarize``, this one
    casts to float, because the cached VLM results come back from CSV files as strings.
    """
    return float(np.asarray(value).item())
