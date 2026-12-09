"""
Trapezoidal planform of a lifting surface, one component per output.
The same components serve the wing and both tails.
"""

import numpy as np
import openmdao.api as om

# Variable names and default values that differ from one lifting surface to the other
PLANFORMS = {
    "wing": {
        "prefix": "data:geometry:wing",
        "AR": "optimization:variables:geometry:wing:AR",
        "lambda": "optimization:variables:geometry:wing:lambda",
        "MAC:position": "data:geometry:wing:MAC:y",
        "defaults": {},
    },
    "horizontal_tail": {
        "prefix": "data:geometry:tail:horizontal",
        "AR": "optimization:variables:geometry:tail:horizontal:AR",
        "lambda": "data:geometry:tail:horizontal:lambda",
        "MAC:position": "data:geometry:tail:horizontal:MAC:y",
        "defaults": {"AR": 4.0, "lambda": 0.9},
    },
    "vertical_tail": {
        "prefix": "data:geometry:tail:vertical",
        "AR": "optimization:variables:geometry:tail:vertical:AR",
        "lambda": "data:geometry:tail:vertical:lambda",
        "MAC:position": "data:geometry:tail:vertical:MAC:z",
        "defaults": {"AR": 1.5, "lambda": 0.9},
    },
}
THICKNESS_RATIO = "data:geometry:wing:tc"  # the tails are given the profile of the wing


class PlanformComponent(om.ExplicitComponent):
    """Base of the planform components: knows the names of the surface it works on."""

    def initialize(self):
        self.options.declare("surface", default="wing", values=list(PLANFORMS))

    def variable(self, name):
        """Full name of a variable of the surface, e.g. ``variable("root:chord")``."""
        planform = PLANFORMS[self.options["surface"]]
        return planform.get(name, "%s:%s" % (planform["prefix"], name))

    def default(self, name):
        """Default value of an input of the surface, NaN when it has to be provided."""
        return PLANFORMS[self.options["surface"]]["defaults"].get(name, np.nan)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")


class Span(PlanformComponent):
    """Span, from the surface and the aspect ratio."""

    def setup(self):
        self.add_input(self.variable("AR"), val=self.default("AR"), units=None)
        self.add_input(self.variable("surface"), val=np.nan, units="m**2")
        self.add_output(self.variable("span"), units="m", lower=0.0)

    def compute(self, inputs, outputs):
        outputs[self.variable("span")] = np.sqrt(
            inputs[self.variable("AR")] * inputs[self.variable("surface")]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        aspect_ratio = inputs[self.variable("AR")]
        surface = inputs[self.variable("surface")]
        span = np.sqrt(aspect_ratio * surface)

        partials[self.variable("span"), self.variable("AR")] = surface / (2 * span)
        partials[self.variable("span"), self.variable("surface")] = aspect_ratio / (2 * span)


class RootChord(PlanformComponent):
    """Chord at the root."""

    def setup(self):
        self.add_input(self.variable("surface"), val=np.nan, units="m**2")
        self.add_input(self.variable("span"), val=np.nan, units="m")
        self.add_input(self.variable("lambda"), val=self.default("lambda"), units=None)
        self.add_output(self.variable("root:chord"), units="m", lower=0.0)

    def compute(self, inputs, outputs):
        surface = inputs[self.variable("surface")]
        span = inputs[self.variable("span")]
        taper_ratio = inputs[self.variable("lambda")]

        outputs[self.variable("root:chord")] = 2 * surface / span / (1 + taper_ratio)

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        surface = inputs[self.variable("surface")]
        span = inputs[self.variable("span")]
        taper_ratio = inputs[self.variable("lambda")]
        root_chord = 2 * surface / span / (1 + taper_ratio)

        partials[self.variable("root:chord"), self.variable("surface")] = (
            2 / span / (1 + taper_ratio)
        )
        partials[self.variable("root:chord"), self.variable("span")] = -root_chord / span
        partials[self.variable("root:chord"), self.variable("lambda")] = -root_chord / (
            1 + taper_ratio
        )


class TipChord(PlanformComponent):
    """Chord at the tip."""

    def setup(self):
        self.add_input(self.variable("root:chord"), val=np.nan, units="m")
        self.add_input(self.variable("lambda"), val=self.default("lambda"), units=None)
        self.add_output(self.variable("tip:chord"), units="m", lower=0.0)

    def compute(self, inputs, outputs):
        outputs[self.variable("tip:chord")] = (
            inputs[self.variable("lambda")] * inputs[self.variable("root:chord")]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        partials[self.variable("tip:chord"), self.variable("root:chord")] = inputs[
            self.variable("lambda")
        ]
        partials[self.variable("tip:chord"), self.variable("lambda")] = inputs[
            self.variable("root:chord")
        ]


class MeanAerodynamicChord(PlanformComponent):
    """Mean aerodynamic chord, equal to the mean geometric chord of the trapezoid."""

    def setup(self):
        self.add_input(self.variable("root:chord"), val=np.nan, units="m")
        self.add_input(self.variable("lambda"), val=self.default("lambda"), units=None)
        self.add_output(self.variable("MAC:length"), units="m", lower=0.0)

    def compute(self, inputs, outputs):
        root_chord = inputs[self.variable("root:chord")]
        taper_ratio = inputs[self.variable("lambda")]

        outputs[self.variable("MAC:length")] = (
            (2 / 3) * root_chord * (1 + taper_ratio + taper_ratio**2) / (1 + taper_ratio)
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        root_chord = inputs[self.variable("root:chord")]
        taper_ratio = inputs[self.variable("lambda")]

        partials[self.variable("MAC:length"), self.variable("root:chord")] = (
            (2 / 3) * (1 + taper_ratio + taper_ratio**2) / (1 + taper_ratio)
        )
        partials[self.variable("MAC:length"), self.variable("lambda")] = (
            (2 / 3) * root_chord * (2 * taper_ratio + taper_ratio**2) / (1 + taper_ratio) ** 2
        )


class SectionThickness(PlanformComponent):
    """Thickness of the root or of the tip section."""

    def initialize(self):
        super().initialize()
        self.options.declare("section", default="root", values=["root", "tip"])

    def setup(self):
        section = self.options["section"]
        self.add_input(self.variable("%s:chord" % section), val=np.nan, units="m")
        self.add_input(THICKNESS_RATIO, val=0.15, units=None)
        self.add_output(self.variable("%s:thickness" % section), units="m", lower=0.0)

    def compute(self, inputs, outputs):
        section = self.options["section"]
        outputs[self.variable("%s:thickness" % section)] = (
            inputs[self.variable("%s:chord" % section)] * inputs[THICKNESS_RATIO]
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        section = self.options["section"]
        thickness = self.variable("%s:thickness" % section)
        chord = self.variable("%s:chord" % section)

        partials[thickness, chord] = inputs[THICKNESS_RATIO]
        partials[thickness, THICKNESS_RATIO] = inputs[chord]


class MacSpanwisePosition(PlanformComponent):
    """Distance from the root to the mean aerodynamic chord, along the span."""

    def setup(self):
        self.add_input(self.variable("span"), val=np.nan, units="m")
        self.add_input(self.variable("lambda"), val=self.default("lambda"), units=None)
        self.add_output(self.variable("MAC:position"), units="m", lower=0.0)

    def compute(self, inputs, outputs):
        span = inputs[self.variable("span")]
        taper_ratio = inputs[self.variable("lambda")]

        outputs[self.variable("MAC:position")] = (
            (span / 6) * (1 + 2 * taper_ratio) / (1 + taper_ratio)
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        span = inputs[self.variable("span")]
        taper_ratio = inputs[self.variable("lambda")]

        partials[self.variable("MAC:position"), self.variable("span")] = (
            (1 / 6) * (1 + 2 * taper_ratio) / (1 + taper_ratio)
        )
        partials[self.variable("MAC:position"), self.variable("lambda")] = (span / 6) / (
            1 + taper_ratio
        ) ** 2
