"""
Airfoil polars computed with NeuralFoil.
"""

import numpy as np
import openmdao.api as om
import pytest

from fastuav.models.aerodynamics.constants import POLAR_POINT_COUNT
from fastuav.models.aerodynamics.external.neuralfoil.neuralfoil_polar import NeuralfoilPolar


def _polar(mach, transition=1.0, reynolds=4.0e5, **options):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("polar", NeuralfoilPolar(**options), promotes=["*"])
    problem.setup()
    problem.set_val("mach", mach)
    problem.set_val("reynolds", reynolds)
    problem.set_val("transition", transition)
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


def test_drag_follows_a_finite_difference_step_of_the_reynolds_number():
    """A rounded Reynolds number would cancel the partials of the drag."""
    options = {"airfoil_file": "naca23012.af", "alpha_end": 10.0}
    drag = [_polar(0.05, reynolds=4.0e5 + step, **options).get_val("CD")[0] for step in (0.0, 0.4)]

    assert drag[1] < drag[0]


def test_early_transition_raises_the_drag():
    options = {"airfoil_file": "naca23012.af", "alpha_end": 10.0}
    free = _polar(0.05, **options).get_val("CD")
    tripped = _polar(0.05, transition=0.05, **options).get_val("CD")

    # The first 20 points go from 0 to 9.5 degrees, the rest of the vector is empty.
    assert np.all(tripped[:20] > free[:20])


def test_cambered_lower_surface_stays_whole(tmp_path):
    """The lower surface of this airfoil has positive y near the trailing edge."""
    airfoil = tmp_path / "cambered.af"
    upper = [(0.0, 0.0), (0.3, 0.09), (0.9, 0.03), (1.0, 0.0)]
    lower = [(0.0, 0.0), (0.3, -0.04), (0.9, 0.005), (1.0, 0.0)]
    airfoil.write_text("\n\n".join("\n".join(f"{x} {y}" for x, y in s) for s in (upper, lower)))

    converted = NeuralfoilPolar()._create_temp_airfoil_file(airfoil)

    points = np.loadtxt(converted, skiprows=1)
    assert points == pytest.approx(np.array(upper[::-1] + lower))
