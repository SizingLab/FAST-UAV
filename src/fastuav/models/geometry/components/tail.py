"""
Tail sizing and location, one component per output.
The planform of each tail comes from the components of ``planform.py``.
"""

import numpy as np
import openmdao.api as om

WING_QUARTER_CHORD = "data:geometry:wing:MAC:C4:x"


class HorizontalTailArm(om.ExplicitComponent):
    """Distance between the quarter chords of the wing and horizontal tail MACs."""

    def setup(self):
        self.add_input(
            "optimization:variables:geometry:tail:horizontal:arm:k", val=0.75, units=None
        )
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:arm", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs["data:geometry:tail:horizontal:arm"] = (
            inputs["optimization:variables:geometry:tail:horizontal:arm:k"]
            * inputs["data:geometry:wing:span"]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        partials[
            "data:geometry:tail:horizontal:arm",
            "optimization:variables:geometry:tail:horizontal:arm:k",
        ] = inputs["data:geometry:wing:span"]
        partials["data:geometry:tail:horizontal:arm", "data:geometry:wing:span"] = inputs[
            "optimization:variables:geometry:tail:horizontal:arm:k"
        ]


class HorizontalTailSurface(om.ExplicitComponent):
    """Horizontal tail surface, from its volume coefficient."""

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:coefficient", val=0.5, units=None)
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs["data:geometry:tail:horizontal:surface"] = (
            inputs["data:geometry:tail:horizontal:coefficient"]
            * inputs["data:geometry:wing:surface"]
            * inputs["data:geometry:wing:MAC:length"]
            / inputs["data:geometry:tail:horizontal:arm"]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        coefficient = inputs["data:geometry:tail:horizontal:coefficient"]
        wing_surface = inputs["data:geometry:wing:surface"]
        wing_mac = inputs["data:geometry:wing:MAC:length"]
        arm = inputs["data:geometry:tail:horizontal:arm"]
        surface = "data:geometry:tail:horizontal:surface"

        partials[surface, "data:geometry:tail:horizontal:coefficient"] = (
            wing_surface * wing_mac / arm
        )
        partials[surface, "data:geometry:wing:surface"] = coefficient * wing_mac / arm
        partials[surface, "data:geometry:wing:MAC:length"] = coefficient * wing_surface / arm
        partials[surface, "data:geometry:tail:horizontal:arm"] = (
            -coefficient * wing_surface * wing_mac / arm**2
        )


class VerticalTailArm(om.ExplicitComponent):
    """Arm of the vertical tail, taken equal to that of the horizontal tail."""

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:arm", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs["data:geometry:tail:vertical:arm"] = inputs["data:geometry:tail:horizontal:arm"]


class VerticalTailSurface(om.ExplicitComponent):
    """Vertical tail surface, from its volume coefficient."""

    def setup(self):
        self.add_input("data:geometry:tail:vertical:coefficient", val=0.04, units=None)
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs["data:geometry:tail:vertical:surface"] = (
            inputs["data:geometry:tail:vertical:coefficient"]
            * inputs["data:geometry:wing:surface"]
            * inputs["data:geometry:wing:span"]
            / inputs["data:geometry:tail:vertical:arm"]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        coefficient = inputs["data:geometry:tail:vertical:coefficient"]
        wing_surface = inputs["data:geometry:wing:surface"]
        wing_span = inputs["data:geometry:wing:span"]
        arm = inputs["data:geometry:tail:vertical:arm"]
        surface = "data:geometry:tail:vertical:surface"

        partials[surface, "data:geometry:tail:vertical:coefficient"] = (
            wing_surface * wing_span / arm
        )
        partials[surface, "data:geometry:wing:surface"] = coefficient * wing_span / arm
        partials[surface, "data:geometry:wing:span"] = coefficient * wing_surface / arm
        partials[surface, "data:geometry:tail:vertical:arm"] = (
            -coefficient * wing_surface * wing_span / arm**2
        )


class TailLocationComponent(om.ExplicitComponent):
    """Base of the tail location components, all linear with constant partials."""

    def initialize(self):
        self.options.declare("tail", default="horizontal", values=["horizontal", "vertical"])

    def variable(self, name):
        """Full name of a variable of the tail, e.g. ``variable("MAC:C4:x")``."""
        return "data:geometry:tail:%s:%s" % (self.options["tail"], name)


class TailMacQuarterChord(TailLocationComponent):
    """Distance from the nose tip to the quarter chord of the tail MAC."""

    def setup(self):
        self.add_input(WING_QUARTER_CHORD, val=np.nan, units="m")
        self.add_input(self.variable("arm"), val=np.nan, units="m")
        self.add_output(self.variable("MAC:C4:x"), units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs[self.variable("MAC:C4:x")] = (
            inputs[WING_QUARTER_CHORD] + inputs[self.variable("arm")]
        )


class TailMacLeadingEdge(TailLocationComponent):
    """Distance from the nose tip to the leading edge of the tail MAC."""

    def setup(self):
        self.add_input(self.variable("MAC:C4:x"), val=np.nan, units="m")
        self.add_input(self.variable("MAC:length"), val=np.nan, units="m")
        self.add_output(self.variable("MAC:LE:x"), units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(self.variable("MAC:LE:x"), self.variable("MAC:C4:x"), val=1.0)
        self.declare_partials(self.variable("MAC:LE:x"), self.variable("MAC:length"), val=-0.25)

    def compute(self, inputs, outputs):
        outputs[self.variable("MAC:LE:x")] = (
            inputs[self.variable("MAC:C4:x")] - 0.25 * inputs[self.variable("MAC:length")]
        )


class TailRootLeadingEdge(TailLocationComponent):
    """Distance from the nose tip to the leading edge of the tail root (no sweep yet)."""

    def setup(self):
        self.add_input(self.variable("MAC:LE:x"), val=np.nan, units="m")
        self.add_output(self.variable("root:LE:x"), units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs[self.variable("root:LE:x")] = inputs[self.variable("MAC:LE:x")]


class TailRootTrailingEdge(TailLocationComponent):
    """Distance from the nose tip to the trailing edge of the tail root."""

    def setup(self):
        self.add_input(self.variable("root:LE:x"), val=np.nan, units="m")
        self.add_input(self.variable("root:chord"), val=np.nan, units="m")
        self.add_output(self.variable("root:TE:x"), units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs[self.variable("root:TE:x")] = (
            inputs[self.variable("root:LE:x")] + inputs[self.variable("root:chord")]
        )
