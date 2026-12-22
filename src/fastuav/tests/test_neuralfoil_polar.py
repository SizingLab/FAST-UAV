"""
Airfoil polars computed with NeuralFoil.
"""

import numpy as np
import openmdao.api as om
import pytest

from fastuav.models.aerodynamics.constants import POLAR_POINT_COUNT
from fastuav.models.aerodynamics.external.neuralfoil.neuralfoil_polar import NeuralfoilPolar


def _polar(mach, **options):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("polar", NeuralfoilPolar(**options), promotes=["*"])
    problem.setup()
    problem.set_val("mach", mach)
    problem.set_val("reynolds", 4.0e5)
    problem.run_model()
    return problem


def test_polar_longer_than_the_output_is_resized():
    """The default range, 0 to 90 degrees by 0.5, has more points than the output vectors."""
    problem = _polar(0.05, airfoil_file="naca23012.af")

    alpha = problem.get_val("alpha", units="deg")
    assert len(alpha) == POLAR_POINT_COUNT
    assert (alpha[0], alpha[-1]) == pytest.approx((0.0, 90.0))


def test_published_lift_has_the_mach_correction():
    options = {"airfoil_file": "naca23012.af", "alpha_end": 20.0}
    slow = _polar(0.0, **options).get_val("CL")
    fast = _polar(0.3, **options).get_val("CL")

    assert np.max(np.abs(fast - slow)) > 0.01
