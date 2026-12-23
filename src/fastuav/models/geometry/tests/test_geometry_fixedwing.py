"""
Each part of the fixed wing geometry is a chain of single-output components. Their outputs are
compared with the values the former single components gave for the same inputs, and their
partials with complex step.
"""

import openmdao.api as om
import pytest
from openmdao.utils.assert_utils import assert_check_partials

from fastuav.models.geometry.components.fuselage import FuselageGeometry
from fastuav.models.geometry.components.horizontal_tail import HorizontalTailGeometry
from fastuav.models.geometry.components.vertical_tail import VerticalTailGeometry
from fastuav.models.geometry.components.wing import WingGeometry

WING_INPUTS = {
    "data:geometry:wing:loading": (150.0, "N/m**2"),
    "optimization:variables:weight:mtow:guess": (12.0, "kg"),
    "optimization:variables:geometry:wing:AR": (8.6, None),
    "optimization:variables:geometry:wing:lambda": (0.58, None),
    "optimization:variables:geometry:wing:MAC:LE:x:k": (0.4, None),
    "data:geometry:wing:sweep:LE": (0.05, "rad"),
    "data:geometry:wing:tc": (0.12, None),
}
WING_OUTPUTS = {
    "data:geometry:wing:surface": (0.784532, "m**2"),
    "data:geometry:wing:span": (2.597494023, "m"),
    "data:geometry:wing:root:chord": (0.3823217579, "m"),
    "data:geometry:wing:tip:chord": (0.2217466196, "m"),
    "data:geometry:wing:MAC:length": (0.3091482771, "m"),
    "data:geometry:wing:root:thickness": (0.04587861095, "m"),
    "data:geometry:wing:tip:thickness": (0.02660959435, "m"),
    "data:geometry:wing:MAC:y": (0.5918340812, "m"),
    "data:geometry:wing:MAC:LE:x": (1.038997609, "m"),
    "data:geometry:wing:MAC:C4:x": (1.116284679, "m"),
    "data:geometry:wing:root:LE:x": (1.009381221, "m"),
    "data:geometry:wing:root:TE:x": (1.391702979, "m"),
    "data:geometry:wing:sweep:TE": (-0.07346434763, "rad"),
}

HORIZONTAL_TAIL_INPUTS = {
    "optimization:variables:geometry:tail:horizontal:AR": (4.0, None),
    "optimization:variables:geometry:tail:horizontal:arm:k": (0.75, None),
    "data:geometry:tail:horizontal:coefficient": (0.5, None),
    "data:geometry:tail:horizontal:lambda": (0.9, None),
    "data:geometry:wing:surface": (0.78, "m**2"),
    "data:geometry:wing:span": (2.6, "m"),
    "data:geometry:wing:MAC:length": (0.31, "m"),
    "data:geometry:wing:MAC:C4:x": (1.1, "m"),
    "data:geometry:wing:tc": (0.12, None),
}
HORIZONTAL_TAIL_OUTPUTS = {
    "data:geometry:tail:horizontal:surface": (0.062, "m**2"),
    "data:geometry:tail:horizontal:arm": (1.95, "m"),
    "data:geometry:tail:horizontal:span": (0.4979959839, "m"),
    "data:geometry:tail:horizontal:root:chord": (0.1310515747, "m"),
    "data:geometry:tail:horizontal:tip:chord": (0.1179464172, "m"),
    "data:geometry:tail:horizontal:MAC:length": (0.1246139535, "m"),
    "data:geometry:tail:horizontal:root:thickness": (0.01572618897, "m"),
    "data:geometry:tail:horizontal:tip:thickness": (0.01415357007, "m"),
    "data:geometry:tail:horizontal:MAC:y": (0.1223148031, "m"),
    "data:geometry:tail:horizontal:MAC:LE:x": (3.018846512, "m"),
    "data:geometry:tail:horizontal:MAC:C4:x": (3.05, "m"),
    "data:geometry:tail:horizontal:root:LE:x": (3.018846512, "m"),
    "data:geometry:tail:horizontal:root:TE:x": (3.149898086, "m"),
}

VERTICAL_TAIL_INPUTS = {
    "optimization:variables:geometry:tail:vertical:AR": (1.5, None),
    "data:geometry:tail:vertical:coefficient": (0.04, None),
    "data:geometry:tail:vertical:lambda": (0.9, None),
    "data:geometry:tail:horizontal:arm": (1.95, "m"),
    "data:geometry:wing:surface": (0.78, "m**2"),
    "data:geometry:wing:span": (2.6, "m"),
    "data:geometry:wing:MAC:C4:x": (1.1, "m"),
    "data:geometry:wing:tc": (0.12, None),
}
VERTICAL_TAIL_OUTPUTS = {
    "data:geometry:tail:vertical:surface": (0.0416, "m**2"),
    "data:geometry:tail:vertical:arm": (1.95, "m"),
    "data:geometry:tail:vertical:span": (0.2497999199, "m"),
    "data:geometry:tail:vertical:root:chord": (0.1752981894, "m"),
    "data:geometry:tail:vertical:tip:chord": (0.1577683705, "m"),
    "data:geometry:tail:vertical:MAC:length": (0.1666870503, "m"),
    "data:geometry:tail:vertical:root:thickness": (0.02103578273, "m"),
    "data:geometry:tail:vertical:tip:thickness": (0.01893220446, "m"),
    "data:geometry:tail:vertical:MAC:z": (0.0613543663, "m"),
    "data:geometry:tail:vertical:MAC:LE:x": (3.008328237, "m"),
    "data:geometry:tail:vertical:MAC:C4:x": (3.05, "m"),
    "data:geometry:tail:vertical:root:LE:x": (3.008328237, "m"),
    "data:geometry:tail:vertical:root:TE:x": (3.183626427, "m"),
}

FUSELAGE_INPUTS = {
    "data:geometry:fuselage:fineness": (5.0, None),
    "data:geometry:fuselage:diameter:k": (0.2, None),
    "data:geometry:wing:root:TE:x": (1.4, "m"),
    "data:geometry:tail:horizontal:root:TE:x": (3.1, "m"),
}
FUSELAGE_OUTPUTS = {
    "data:geometry:fuselage:length": (3.1, "m"),
    "data:geometry:fuselage:length:nose": (0.31, "m"),
    "data:geometry:fuselage:length:mid": (1.09, "m"),
    "data:geometry:fuselage:length:rear": (1.7, "m"),
    "data:geometry:fuselage:diameter:mid": (0.62, "m"),
    "data:geometry:fuselage:diameter:tip": (0.124, "m"),
    "data:geometry:fuselage:surface": (4.7257219, "m**2"),
    "data:geometry:fuselage:surface:nose": (0.603814108, "m**2"),
    "data:geometry:fuselage:surface:mid": (2.123088315, "m**2"),
    "data:geometry:fuselage:surface:rear": (1.998819476, "m**2"),
    "data:geometry:fuselage:volume:nose": (0.0623941245, "m**3"),
    "data:geometry:fuselage:volume:mid": (0.3290786889, "m**3"),
    "data:geometry:fuselage:volume:rear": (0.2121400233, "m**3"),
}


def check_geometry(group, inputs, expected_outputs):
    problem = om.Problem(reports=False)
    problem.model.add_subsystem("geometry", group, promotes=["*"])
    problem.setup(force_alloc_complex=True)
    for name, (value, units) in inputs.items():
        problem.set_val(name, value, units=units)
    problem.run_model()

    for name, (value, units) in expected_outputs.items():
        assert problem.get_val(name, units=units) == pytest.approx(value, rel=1e-9)

    assert_check_partials(
        problem.check_partials(out_stream=None, method="cs"), atol=1e-10, rtol=1e-10
    )


def test_wing_geometry():
    check_geometry(WingGeometry(), WING_INPUTS, WING_OUTPUTS)


def test_horizontal_tail_geometry():
    check_geometry(HorizontalTailGeometry(), HORIZONTAL_TAIL_INPUTS, HORIZONTAL_TAIL_OUTPUTS)


def test_vertical_tail_geometry():
    check_geometry(VerticalTailGeometry(), VERTICAL_TAIL_INPUTS, VERTICAL_TAIL_OUTPUTS)


def test_fuselage_geometry():
    check_geometry(FuselageGeometry(), FUSELAGE_INPUTS, FUSELAGE_OUTPUTS)
