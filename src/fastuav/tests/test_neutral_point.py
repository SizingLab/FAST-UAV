"""
Neutral point of the VLM group.
"""

import openmdao.api as om
import pytest
from openmdao.utils.assert_utils import assert_check_partials

from fastuav.models.stability.static_longitudinal.neutral_point import NeutralPointVLM


def test_neutral_point_vlm():
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("neutral_point", NeutralPointVLM(), promotes=["*"])
    problem.setup(force_alloc_complex=True)

    # Tail slope of 4.3 per radian on its own surface, 10 % of the wing surface, with a downwash
    # gradient of 0.4: the slope referred to the wing surface is 4.3 * 0.1 * (1 - 0.4).
    problem.set_val("data:aerodynamics:wing:cruise:CL_alpha", 5.0, units="rad**-1")
    problem.set_val("data:aerodynamics:tail:horizontal:cruise:CL_alpha", 0.258, units="rad**-1")
    problem.set_val("data:geometry:tail:horizontal:arm", 1.5, units="m")
    problem.set_val("data:geometry:wing:MAC:C4:x", 1.0, units="m")
    problem.run_model()

    assert problem.get_val("data:stability:neutral_point", units="m") == pytest.approx(
        1.0 + 1.5 * 0.258 / (5.0 + 0.258)
    )
    assert_check_partials(
        problem.check_partials(out_stream=None, method="cs"), atol=1e-10, rtol=1e-10
    )
