"""
Fuselage sizing, one component per output.
The fuselage is a half sphere (nose), a cylinder (mid) and a truncated cone (rear).
"""

import numpy as np
import openmdao.api as om

LENGTH = "data:geometry:fuselage:length"
NOSE_LENGTH = "data:geometry:fuselage:length:nose"
MID_LENGTH = "data:geometry:fuselage:length:mid"
REAR_LENGTH = "data:geometry:fuselage:length:rear"
MID_DIAMETER = "data:geometry:fuselage:diameter:mid"
TIP_DIAMETER = "data:geometry:fuselage:diameter:tip"
SURFACE = "data:geometry:fuselage:surface"
NOSE_SURFACE = "data:geometry:fuselage:surface:nose"
MID_SURFACE = "data:geometry:fuselage:surface:mid"
REAR_SURFACE = "data:geometry:fuselage:surface:rear"
NOSE_VOLUME = "data:geometry:fuselage:volume:nose"
MID_VOLUME = "data:geometry:fuselage:volume:mid"
REAR_VOLUME = "data:geometry:fuselage:volume:rear"
WING_TRAILING_EDGE = "data:geometry:wing:root:TE:x"
TAIL_TRAILING_EDGE = "data:geometry:tail:horizontal:root:TE:x"


class FuselageLength(om.ExplicitComponent):
    """Fuselage length: the fuselage ends at the trailing edge of the horizontal tail."""

    def setup(self):
        self.add_input(TAIL_TRAILING_EDGE, val=np.nan, units="m")
        self.add_output(LENGTH, units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs[LENGTH] = inputs[TAIL_TRAILING_EDGE]


class FuselageMidDiameter(om.ExplicitComponent):
    """Largest fuselage diameter, from the fineness ratio."""

    def setup(self):
        self.add_input(LENGTH, val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:fineness", val=5.0, units=None)
        self.add_output(MID_DIAMETER, units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs[MID_DIAMETER] = inputs[LENGTH] / inputs["data:geometry:fuselage:fineness"]

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        length = inputs[LENGTH]
        fineness = inputs["data:geometry:fuselage:fineness"]

        partials[MID_DIAMETER, LENGTH] = 1 / fineness
        partials[MID_DIAMETER, "data:geometry:fuselage:fineness"] = -length / fineness**2


class FuselageTipDiameter(om.ExplicitComponent):
    """Smallest fuselage diameter, at the tip of the tail cone."""

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:k", val=0.2, units=None)
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_output(TIP_DIAMETER, units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs[TIP_DIAMETER] = inputs["data:geometry:fuselage:diameter:k"] * inputs[MID_DIAMETER]

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        partials[TIP_DIAMETER, "data:geometry:fuselage:diameter:k"] = inputs[MID_DIAMETER]
        partials[TIP_DIAMETER, MID_DIAMETER] = inputs["data:geometry:fuselage:diameter:k"]


class FuselageNoseLength(om.ExplicitComponent):
    """Length of the half-spherical nose."""

    def setup(self):
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_output(NOSE_LENGTH, units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=0.5)

    def compute(self, inputs, outputs):
        outputs[NOSE_LENGTH] = inputs[MID_DIAMETER] / 2


class FuselageRearLength(om.ExplicitComponent):
    """Length of the rear part, from the wing trailing edge to that of the horizontal tail."""

    def setup(self):
        self.add_input(TAIL_TRAILING_EDGE, val=np.nan, units="m")
        self.add_input(WING_TRAILING_EDGE, val=np.nan, units="m")
        self.add_output(REAR_LENGTH, units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(REAR_LENGTH, TAIL_TRAILING_EDGE, val=1.0)
        self.declare_partials(REAR_LENGTH, WING_TRAILING_EDGE, val=-1.0)

    def compute(self, inputs, outputs):
        outputs[REAR_LENGTH] = inputs[TAIL_TRAILING_EDGE] - inputs[WING_TRAILING_EDGE]


class FuselageMidLength(om.ExplicitComponent):
    """Length of the cylindrical part."""

    def setup(self):
        self.add_input(LENGTH, val=np.nan, units="m")
        self.add_input(REAR_LENGTH, val=np.nan, units="m")
        self.add_input(NOSE_LENGTH, val=np.nan, units="m")
        self.add_output(MID_LENGTH, units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(MID_LENGTH, LENGTH, val=1.0)
        self.declare_partials(MID_LENGTH, [REAR_LENGTH, NOSE_LENGTH], val=-1.0)

    def compute(self, inputs, outputs):
        outputs[MID_LENGTH] = inputs[LENGTH] - inputs[REAR_LENGTH] - inputs[NOSE_LENGTH]


class FuselageRearSurface(om.ExplicitComponent):
    """Wetted surface of the rear part (cone and its end disk)."""

    def setup(self):
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_input(TIP_DIAMETER, val=np.nan, units="m")
        self.add_input(REAR_LENGTH, val=np.nan, units="m")
        self.add_output(REAR_SURFACE, units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        mid_diameter = inputs[MID_DIAMETER]
        tip_diameter = inputs[TIP_DIAMETER]
        rear_length = inputs[REAR_LENGTH]

        outputs[REAR_SURFACE] = (
            np.pi * (mid_diameter + tip_diameter) / 2 * rear_length
            + np.pi * (tip_diameter / 2) ** 2
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        mid_diameter = inputs[MID_DIAMETER]
        tip_diameter = inputs[TIP_DIAMETER]
        rear_length = inputs[REAR_LENGTH]

        partials[REAR_SURFACE, MID_DIAMETER] = np.pi * rear_length / 2
        partials[REAR_SURFACE, TIP_DIAMETER] = np.pi * rear_length / 2 + np.pi * tip_diameter / 2
        partials[REAR_SURFACE, REAR_LENGTH] = np.pi * (mid_diameter + tip_diameter) / 2


class FuselageMidSurface(om.ExplicitComponent):
    """Wetted surface of the cylindrical part."""

    def setup(self):
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_input(MID_LENGTH, val=np.nan, units="m")
        self.add_output(MID_SURFACE, units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs[MID_SURFACE] = np.pi * inputs[MID_DIAMETER] * inputs[MID_LENGTH]

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        partials[MID_SURFACE, MID_DIAMETER] = np.pi * inputs[MID_LENGTH]
        partials[MID_SURFACE, MID_LENGTH] = np.pi * inputs[MID_DIAMETER]


class FuselageNoseSurface(om.ExplicitComponent):
    """Wetted surface of the half-spherical nose."""

    def setup(self):
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_output(NOSE_SURFACE, units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs[NOSE_SURFACE] = 2 * np.pi * (inputs[MID_DIAMETER] / 2) ** 2

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        partials[NOSE_SURFACE, MID_DIAMETER] = np.pi * inputs[MID_DIAMETER]


class FuselageSurface(om.ExplicitComponent):
    """Total wetted surface of the fuselage."""

    def setup(self):
        self.add_input(REAR_SURFACE, val=np.nan, units="m**2")
        self.add_input(MID_SURFACE, val=np.nan, units="m**2")
        self.add_input(NOSE_SURFACE, val=np.nan, units="m**2")
        self.add_output(SURFACE, units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        outputs[SURFACE] = inputs[REAR_SURFACE] + inputs[MID_SURFACE] + inputs[NOSE_SURFACE]


class FuselageNoseVolume(om.ExplicitComponent):
    """Volume of the nose (half ellipsoid)."""

    def setup(self):
        self.add_input(NOSE_LENGTH, val=np.nan, units="m")
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_output(NOSE_VOLUME, units="m**3", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs[NOSE_VOLUME] = (
            np.pi * (4 / 6) * inputs[NOSE_LENGTH] * (0.5 * inputs[MID_DIAMETER]) ** 2
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        nose_length = inputs[NOSE_LENGTH]
        mid_diameter = inputs[MID_DIAMETER]

        partials[NOSE_VOLUME, NOSE_LENGTH] = np.pi * (4 / 6) * (0.5 * mid_diameter) ** 2
        partials[NOSE_VOLUME, MID_DIAMETER] = np.pi * (4 / 6) * nose_length * 0.5 * mid_diameter


class FuselageMidVolume(om.ExplicitComponent):
    """Volume of the cylindrical part, which houses the payload and the batteries."""

    def setup(self):
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_input(MID_LENGTH, val=np.nan, units="m")
        self.add_output(MID_VOLUME, units="m**3", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        outputs[MID_VOLUME] = np.pi * (inputs[MID_DIAMETER] / 2) ** 2 * inputs[MID_LENGTH]

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        mid_diameter = inputs[MID_DIAMETER]
        mid_length = inputs[MID_LENGTH]

        partials[MID_VOLUME, MID_DIAMETER] = np.pi * mid_diameter / 2 * mid_length
        partials[MID_VOLUME, MID_LENGTH] = np.pi * (mid_diameter / 2) ** 2


class FuselageRearVolume(om.ExplicitComponent):
    """Volume of the rear part (truncated cone)."""

    def setup(self):
        self.add_input(REAR_LENGTH, val=np.nan, units="m")
        self.add_input(MID_DIAMETER, val=np.nan, units="m")
        self.add_input(TIP_DIAMETER, val=np.nan, units="m")
        self.add_output(REAR_VOLUME, units="m**3", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        rear_length = inputs[REAR_LENGTH]
        mid_diameter = inputs[MID_DIAMETER]
        tip_diameter = inputs[TIP_DIAMETER]

        outputs[REAR_VOLUME] = (
            np.pi
            * rear_length
            * (
                (0.5 * mid_diameter) ** 2
                + (0.5 * tip_diameter) ** 2
                + 0.25 * mid_diameter * tip_diameter
            )
            / 3
        )

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        rear_length = inputs[REAR_LENGTH]
        mid_diameter = inputs[MID_DIAMETER]
        tip_diameter = inputs[TIP_DIAMETER]

        partials[REAR_VOLUME, REAR_LENGTH] = (
            np.pi
            * (
                (0.5 * mid_diameter) ** 2
                + (0.5 * tip_diameter) ** 2
                + 0.25 * mid_diameter * tip_diameter
            )
            / 3
        )
        partials[REAR_VOLUME, MID_DIAMETER] = (
            np.pi * rear_length * (0.5 * mid_diameter + 0.25 * tip_diameter) / 3
        )
        partials[REAR_VOLUME, TIP_DIAMETER] = (
            np.pi * rear_length * (0.5 * tip_diameter + 0.25 * mid_diameter) / 3
        )
