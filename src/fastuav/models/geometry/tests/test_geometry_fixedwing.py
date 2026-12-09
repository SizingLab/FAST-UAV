"""
The fixed wing geometry is a chain of single-output components: their partials are checked
against complex step, group by group.
"""

import numpy as np
import openmdao.api as om
import pytest
from openmdao.utils.assert_utils import assert_check_partials

from fastuav.models.geometry.components.airframe import (
    FuselageGeometry,
    HorizontalTailGeometry,
    VerticalTailGeometry,
    WingGeometry,
)

# Values of the inputs each group does not compute itself
INPUTS = {
    "data:geometry:wing:loading": 150.0,
    "optimization:variables:weight:mtow:guess": 12.0,
    "optimization:variables:geometry:wing:AR": 8.6,
    "optimization:variables:geometry:wing:lambda": 0.58,
    "optimization:variables:geometry:wing:MAC:LE:x:k": 0.4,
    "data:geometry:wing:sweep:LE": 0.05,
    "data:geometry:wing:tc": 0.12,
    "data:geometry:wing:surface": 0.78,
    "data:geometry:wing:span": 2.6,
    "data:geometry:wing:MAC:length": 0.31,
    "data:geometry:wing:MAC:C4:x": 1.1,
    "data:geometry:wing:root:TE:x": 1.4,
    "data:geometry:tail:horizontal:arm": 1.9,
    "data:geometry:tail:horizontal:root:TE:x": 3.1,
}


@pytest.mark.parametrize(
    "group", [WingGeometry, HorizontalTailGeometry, VerticalTailGeometry, FuselageGeometry]
)
def test_partials_match_complex_step(group):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("geometry", group(), promotes=["*"])
    problem.setup(force_alloc_complex=True)
    problem.final_setup()
    for absolute_name, meta in problem.model.list_inputs(out_stream=None, prom_name=True):
        name = meta["prom_name"]
        if name in INPUTS and problem.model.get_source(absolute_name).startswith("_auto_ivc"):
            problem.set_val(name, INPUTS[name])
    problem.run_model()

    outputs = problem.model.list_outputs(out_stream=None, val=True)
    assert all(np.isfinite(meta["val"]).all() for _, meta in outputs)
    assert_check_partials(
        problem.check_partials(out_stream=None, method="cs"), atol=1e-10, rtol=1e-10
    )
