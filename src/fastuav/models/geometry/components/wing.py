"""
Wing sizing and location, one component per output.
"""

import numpy as np
import openmdao.api as om
from scipy.constants import g


class WingSurface(om.ExplicitComponent):
    """Wing surface, from the wing loading and the take-off weight."""

    def setup(self):
        self.add_input("data:geometry:wing:loading", val=np.nan, units="N/m**2")
        self.add_input("optimization:variables:weight:mtow:guess", val=np.nan, units="kg")
        self.add_output("data:geometry:wing:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        wing_loading = inputs["data:geometry:wing:loading"]
        mtow_guess = inputs["optimization:variables:weight:mtow:guess"]

        outputs["data:geometry:wing:surface"] = mtow_guess * g / wing_loading

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        wing_loading = inputs["data:geometry:wing:loading"]
        mtow_guess = inputs["optimization:variables:weight:mtow:guess"]

        partials["data:geometry:wing:surface", "data:geometry:wing:loading"] = (
            -mtow_guess * g / wing_loading**2
        )
        partials["data:geometry:wing:surface", "optimization:variables:weight:mtow:guess"] = (
            g / wing_loading
        )


class WingMacLeadingEdge(om.ExplicitComponent):
    """Distance from the nose tip to the leading edge of the mean aerodynamic chord."""

    def setup(self):
        self.add_input("optimization:variables:geometry:wing:MAC:LE:x:k", val=0.40, units=None)
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_output("data:geometry:wing:MAC:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs["data:geometry:wing:MAC:LE:x"] = (
            inputs["optimization:variables:geometry:wing:MAC:LE:x:k"]
            * inputs["data:geometry:wing:span"]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        partials[
            "data:geometry:wing:MAC:LE:x", "optimization:variables:geometry:wing:MAC:LE:x:k"
        ] = inputs["data:geometry:wing:span"]
        partials["data:geometry:wing:MAC:LE:x", "data:geometry:wing:span"] = inputs[
            "optimization:variables:geometry:wing:MAC:LE:x:k"
        ]


class WingMacQuarterChord(om.ExplicitComponent):
    """Distance from the nose tip to the quarter chord of the mean aerodynamic chord."""

    def setup(self):
        self.add_input("data:geometry:wing:MAC:LE:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_output("data:geometry:wing:MAC:C4:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("data:geometry:wing:MAC:C4:x", "data:geometry:wing:MAC:LE:x", val=1.0)
        self.declare_partials(
            "data:geometry:wing:MAC:C4:x", "data:geometry:wing:MAC:length", val=0.25
        )

    def compute(self, inputs, outputs):
        outputs["data:geometry:wing:MAC:C4:x"] = (
            inputs["data:geometry:wing:MAC:LE:x"] + 0.25 * inputs["data:geometry:wing:MAC:length"]
        )


class WingRootLeadingEdge(om.ExplicitComponent):
    """Distance from the nose tip to the leading edge of the root."""

    def setup(self):
        self.add_input("data:geometry:wing:MAC:LE:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:MAC:y", val=np.nan, units="m")
        self.add_input("data:geometry:wing:sweep:LE", val=np.nan, units="rad")
        self.add_output("data:geometry:wing:root:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:wing:root:LE:x", "data:geometry:wing:MAC:LE:x", val=1.0
        )
        self.declare_partials(
            "data:geometry:wing:root:LE:x",
            ["data:geometry:wing:MAC:y", "data:geometry:wing:sweep:LE"],
            method="exact",
        )

    def compute(self, inputs, outputs):
        # The leading edge of the MAC sits behind that of the root by y_MAC * tan(sweep)
        outputs["data:geometry:wing:root:LE:x"] = inputs["data:geometry:wing:MAC:LE:x"] - inputs[
            "data:geometry:wing:MAC:y"
        ] * np.tan(inputs["data:geometry:wing:sweep:LE"])

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        mac_y = inputs["data:geometry:wing:MAC:y"]
        sweep = inputs["data:geometry:wing:sweep:LE"]

        partials["data:geometry:wing:root:LE:x", "data:geometry:wing:MAC:y"] = -np.tan(sweep)
        partials["data:geometry:wing:root:LE:x", "data:geometry:wing:sweep:LE"] = (
            -mac_y / np.cos(sweep) ** 2
        )


class WingRootTrailingEdge(om.ExplicitComponent):
    """Distance from the nose tip to the trailing edge of the root."""

    def setup(self):
        self.add_input("data:geometry:wing:root:LE:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:wing:root:TE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs["data:geometry:wing:root:TE:x"] = (
            inputs["data:geometry:wing:root:LE:x"] + inputs["data:geometry:wing:root:chord"]
        )


class WingTrailingEdgeSweep(om.ExplicitComponent):
    """Sweep angle of the trailing edge."""

    def setup(self):
        self.add_input("data:geometry:wing:sweep:LE", val=np.nan, units="rad")
        self.add_input("optimization:variables:geometry:wing:AR", val=np.nan, units=None)
        self.add_input("optimization:variables:geometry:wing:lambda", val=np.nan, units=None)
        self.add_output("data:geometry:wing:sweep:TE", units="rad")

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        sweep = inputs["data:geometry:wing:sweep:LE"]
        aspect_ratio = inputs["optimization:variables:geometry:wing:AR"]
        taper_ratio = inputs["optimization:variables:geometry:wing:lambda"]

        outputs["data:geometry:wing:sweep:TE"] = np.arctan(
            np.tan(sweep) - 4 / aspect_ratio * (1 - taper_ratio) / (1 + taper_ratio)
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        sweep = inputs["data:geometry:wing:sweep:LE"]
        aspect_ratio = inputs["optimization:variables:geometry:wing:AR"]
        taper_ratio = inputs["optimization:variables:geometry:wing:lambda"]

        tangent = np.tan(sweep) - 4 / aspect_ratio * (1 - taper_ratio) / (1 + taper_ratio)
        d_arctan = 1 / (1 + tangent**2)

        partials["data:geometry:wing:sweep:TE", "data:geometry:wing:sweep:LE"] = (
            d_arctan / np.cos(sweep) ** 2
        )
        partials["data:geometry:wing:sweep:TE", "optimization:variables:geometry:wing:AR"] = (
            d_arctan * 4 / aspect_ratio**2 * (1 - taper_ratio) / (1 + taper_ratio)
        )
        partials["data:geometry:wing:sweep:TE", "optimization:variables:geometry:wing:lambda"] = (
            d_arctan * 8 / aspect_ratio / (1 + taper_ratio) ** 2
        )
