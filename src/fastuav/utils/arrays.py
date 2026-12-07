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
