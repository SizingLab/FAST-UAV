"""
Horizontal tail geometry, one component per output
"""

import numpy as np
import openmdao.api as om


class HorizontalTailGeometry(om.Group):
    """
    Computes Horizontal Tail geometry
    """

    def setup(self):
        self.add_subsystem("arm", HorizontalTailArm(), promotes=["*"])
        self.add_subsystem("surface", HorizontalTailSurface(), promotes=["*"])
        self.add_subsystem("span", HorizontalTailSpan(), promotes=["*"])
        self.add_subsystem("root_chord", HorizontalTailRootChord(), promotes=["*"])
        self.add_subsystem("tip_chord", HorizontalTailTipChord(), promotes=["*"])
        self.add_subsystem("mac_length", HorizontalTailMACLength(), promotes=["*"])
        self.add_subsystem("root_thickness", HorizontalTailRootThickness(), promotes=["*"])
        self.add_subsystem("tip_thickness", HorizontalTailTipThickness(), promotes=["*"])
        self.add_subsystem("mac_y", HorizontalTailMACSpanwisePosition(), promotes=["*"])
        self.add_subsystem("mac_quarter_chord", HorizontalTailMACQuarterChord(), promotes=["*"])
        self.add_subsystem("mac_leading_edge", HorizontalTailMACLeadingEdge(), promotes=["*"])
        self.add_subsystem("root_leading_edge", HorizontalTailRootLeadingEdge(), promotes=["*"])
        self.add_subsystem("root_trailing_edge", HorizontalTailRootTrailingEdge(), promotes=["*"])


class HorizontalTailArm(om.ExplicitComponent):
    """
    Computes the arm of the horizontal tail
    """

    def setup(self):
        self.add_input(
            "optimization:variables:geometry:tail:horizontal:arm:k", val=0.75, units=None
        )
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:arm", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        k_ht = inputs["optimization:variables:geometry:tail:horizontal:arm:k"]
        b_w = inputs["data:geometry:wing:span"]

        l_ht = (
            k_ht * b_w
        )  # horizontal tail arm: distance between wing MAC quarter chord and HT MAC quarter chord [m]

        outputs["data:geometry:tail:horizontal:arm"] = l_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        k_ht = inputs["optimization:variables:geometry:tail:horizontal:arm:k"]
        b_w = inputs["data:geometry:wing:span"]

        partials[
            "data:geometry:tail:horizontal:arm",
            "optimization:variables:geometry:tail:horizontal:arm:k",
        ] = b_w
        partials["data:geometry:tail:horizontal:arm", "data:geometry:wing:span"] = k_ht


class HorizontalTailSurface(om.ExplicitComponent):
    """
    Computes the surface of the horizontal tail from its volume coefficient
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:coefficient", val=0.5, units=None)
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:MAC:length", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        V_ht = inputs["data:geometry:tail:horizontal:coefficient"]
        S_w = inputs["data:geometry:wing:surface"]
        c_MAC_w = inputs["data:geometry:wing:MAC:length"]
        l_ht = inputs["data:geometry:tail:horizontal:arm"]

        S_ht = V_ht * S_w * c_MAC_w / l_ht  # horizontal tail surface [m2]

        outputs["data:geometry:tail:horizontal:surface"] = S_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        V_ht = inputs["data:geometry:tail:horizontal:coefficient"]
        S_w = inputs["data:geometry:wing:surface"]
        c_MAC_w = inputs["data:geometry:wing:MAC:length"]
        l_ht = inputs["data:geometry:tail:horizontal:arm"]

        partials[
            "data:geometry:tail:horizontal:surface", "data:geometry:tail:horizontal:coefficient"
        ] = S_w * c_MAC_w / l_ht
        partials["data:geometry:tail:horizontal:surface", "data:geometry:wing:surface"] = (
            V_ht * c_MAC_w / l_ht
        )
        partials["data:geometry:tail:horizontal:surface", "data:geometry:wing:MAC:length"] = (
            V_ht * S_w / l_ht
        )
        partials["data:geometry:tail:horizontal:surface", "data:geometry:tail:horizontal:arm"] = (
            -V_ht * S_w * c_MAC_w / l_ht**2
        )


class HorizontalTailSpan(om.ExplicitComponent):
    """
    Computes the span of the horizontal tail
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:tail:horizontal:AR", val=4.0, units=None)
        self.add_input("data:geometry:tail:horizontal:surface", val=np.nan, units="m**2")
        self.add_output("data:geometry:tail:horizontal:span", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        AR_ht = inputs["optimization:variables:geometry:tail:horizontal:AR"]
        S_ht = inputs["data:geometry:tail:horizontal:surface"]

        b_ht = np.sqrt(AR_ht * S_ht)  # HT span [m]

        outputs["data:geometry:tail:horizontal:span"] = b_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        AR_ht = inputs["optimization:variables:geometry:tail:horizontal:AR"]
        S_ht = inputs["data:geometry:tail:horizontal:surface"]

        partials[
            "data:geometry:tail:horizontal:span",
            "optimization:variables:geometry:tail:horizontal:AR",
        ] = S_ht / (2 * np.sqrt(AR_ht * S_ht))
        partials["data:geometry:tail:horizontal:span", "data:geometry:tail:horizontal:surface"] = (
            AR_ht / (2 * np.sqrt(AR_ht * S_ht))
        )


class HorizontalTailRootChord(om.ExplicitComponent):
    """
    Computes the root chord of the horizontal tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:tail:horizontal:span", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:lambda", val=0.9, units=None)
        self.add_output("data:geometry:tail:horizontal:root:chord", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        S_ht = inputs["data:geometry:tail:horizontal:surface"]
        b_ht = inputs["data:geometry:tail:horizontal:span"]
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]

        c_root_ht = 2 * S_ht / b_ht / (1 + lmbda_ht)  # chord at root [m]

        outputs["data:geometry:tail:horizontal:root:chord"] = c_root_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        S_ht = inputs["data:geometry:tail:horizontal:surface"]
        b_ht = inputs["data:geometry:tail:horizontal:span"]
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]

        partials[
            "data:geometry:tail:horizontal:root:chord", "data:geometry:tail:horizontal:surface"
        ] = 2 / b_ht / (1 + lmbda_ht)
        partials[
            "data:geometry:tail:horizontal:root:chord", "data:geometry:tail:horizontal:span"
        ] = -2 * S_ht / b_ht**2 / (1 + lmbda_ht)
        partials[
            "data:geometry:tail:horizontal:root:chord", "data:geometry:tail:horizontal:lambda"
        ] = -2 * S_ht / b_ht / (1 + lmbda_ht) ** 2


class HorizontalTailTipChord(om.ExplicitComponent):
    """
    Computes the tip chord of the horizontal tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:lambda", val=0.9, units=None)
        self.add_input("data:geometry:tail:horizontal:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:tip:chord", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]

        c_tip_ht = lmbda_ht * c_root_ht  # chord at tip [m]

        outputs["data:geometry:tail:horizontal:tip:chord"] = c_tip_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]

        partials[
            "data:geometry:tail:horizontal:tip:chord", "data:geometry:tail:horizontal:lambda"
        ] = c_root_ht
        partials[
            "data:geometry:tail:horizontal:tip:chord", "data:geometry:tail:horizontal:root:chord"
        ] = lmbda_ht


class HorizontalTailMACLength(om.ExplicitComponent):
    """
    Computes the mean aerodynamic chord of the horizontal tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:lambda", val=0.9, units=None)
        self.add_output("data:geometry:tail:horizontal:MAC:length", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]

        c_MAC_ht = (
            (2 / 3) * c_root_ht * (1 + lmbda_ht + lmbda_ht**2) / (1 + lmbda_ht)
        )  # MAC = MGC [m]

        outputs["data:geometry:tail:horizontal:MAC:length"] = c_MAC_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]

        partials[
            "data:geometry:tail:horizontal:MAC:length", "data:geometry:tail:horizontal:root:chord"
        ] = (2 / 3) * (1 + lmbda_ht + lmbda_ht**2) / (1 + lmbda_ht)
        partials[
            "data:geometry:tail:horizontal:MAC:length", "data:geometry:tail:horizontal:lambda"
        ] = (2 / 3) * c_root_ht * (2 * lmbda_ht + lmbda_ht**2) / (1 + lmbda_ht) ** 2


class HorizontalTailRootThickness(om.ExplicitComponent):
    """
    Computes the thickness at the root of the horizontal tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:geometry:tail:horizontal:root:thickness", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        # same profile as the wing
        t_root_ht = c_root_ht * tc_ratio  # HT thickness at root [m]

        outputs["data:geometry:tail:horizontal:root:thickness"] = t_root_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        partials[
            "data:geometry:tail:horizontal:root:thickness",
            "data:geometry:tail:horizontal:root:chord",
        ] = tc_ratio
        partials["data:geometry:tail:horizontal:root:thickness", "data:geometry:wing:tc"] = (
            c_root_ht
        )


class HorizontalTailTipThickness(om.ExplicitComponent):
    """
    Computes the thickness at the tip of the horizontal tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:geometry:tail:horizontal:tip:thickness", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_tip_ht = inputs["data:geometry:tail:horizontal:tip:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        # same profile as the wing
        t_tip_ht = c_tip_ht * tc_ratio  # HT thickness at tip [m]

        outputs["data:geometry:tail:horizontal:tip:thickness"] = t_tip_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_tip_ht = inputs["data:geometry:tail:horizontal:tip:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        partials[
            "data:geometry:tail:horizontal:tip:thickness", "data:geometry:tail:horizontal:tip:chord"
        ] = tc_ratio
        partials["data:geometry:tail:horizontal:tip:thickness", "data:geometry:wing:tc"] = c_tip_ht


class HorizontalTailMACSpanwisePosition(om.ExplicitComponent):
    """
    Computes the spanwise position of the mean aerodynamic chord of the horizontal tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:span", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:lambda", val=0.9, units=None)
        self.add_output("data:geometry:tail:horizontal:MAC:y", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        b_ht = inputs["data:geometry:tail:horizontal:span"]
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]

        y_MAC_ht = (
            (b_ht / 6) * (1 + 2 * lmbda_ht) / (1 + lmbda_ht)
        )  # y-location of MAC (from the root) [m]

        outputs["data:geometry:tail:horizontal:MAC:y"] = y_MAC_ht

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        b_ht = inputs["data:geometry:tail:horizontal:span"]
        lmbda_ht = inputs["data:geometry:tail:horizontal:lambda"]

        partials["data:geometry:tail:horizontal:MAC:y", "data:geometry:tail:horizontal:span"] = (
            (1 / 6) * (1 + 2 * lmbda_ht) / (1 + lmbda_ht)
        )
        partials["data:geometry:tail:horizontal:MAC:y", "data:geometry:tail:horizontal:lambda"] = (
            b_ht / 6
        ) / (1 + lmbda_ht) ** 2


class HorizontalTailMACQuarterChord(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the quarter chord of the tail MAC
    """

    def setup(self):
        self.add_input("data:geometry:wing:MAC:C4:x", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:MAC:C4:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_MAC_c4_w = inputs["data:geometry:wing:MAC:C4:x"]
        l_ht = inputs["data:geometry:tail:horizontal:arm"]

        x_MAC_c4_ht = x_MAC_c4_w + l_ht  # x-location of MAC quarter chord (from nose tip) [m]

        outputs["data:geometry:tail:horizontal:MAC:C4:x"] = x_MAC_c4_ht


class HorizontalTailMACLeadingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the leading edge of the tail MAC
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:MAC:C4:x", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:MAC:length", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:MAC:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:tail:horizontal:MAC:LE:x",
            "data:geometry:tail:horizontal:MAC:C4:x",
            val=1.0,
        )
        self.declare_partials(
            "data:geometry:tail:horizontal:MAC:LE:x",
            "data:geometry:tail:horizontal:MAC:length",
            val=-0.25,
        )

    def compute(self, inputs, outputs):
        x_MAC_c4_ht = inputs["data:geometry:tail:horizontal:MAC:C4:x"]
        c_MAC_ht = inputs["data:geometry:tail:horizontal:MAC:length"]

        x_MAC_LE_ht = (
            x_MAC_c4_ht - 0.25 * c_MAC_ht
        )  # x-location of MAC leading edge (from nose tip) [m]

        outputs["data:geometry:tail:horizontal:MAC:LE:x"] = x_MAC_LE_ht


class HorizontalTailRootLeadingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the leading edge of the tail root
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:MAC:LE:x", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:root:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_MAC_LE_ht = inputs["data:geometry:tail:horizontal:MAC:LE:x"]

        x_MAC_LE_loc_ht = 0  # x-location of MAC leading edge (from the leading edge of the root) [m] TODO: add sweep
        x_root_LE_ht = (
            x_MAC_LE_ht - x_MAC_LE_loc_ht
        )  # x-location of root leading edge (from nose tip) [m]

        outputs["data:geometry:tail:horizontal:root:LE:x"] = x_root_LE_ht


class HorizontalTailRootTrailingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the trailing edge of the tail root
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:root:LE:x", val=np.nan, units="m")
        self.add_input("data:geometry:tail:horizontal:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:tail:horizontal:root:TE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_root_LE_ht = inputs["data:geometry:tail:horizontal:root:LE:x"]
        c_root_ht = inputs["data:geometry:tail:horizontal:root:chord"]

        x_root_TE_ht = (
            x_root_LE_ht + c_root_ht
        )  # x-location of root trailing edge (from nose tip) [m]

        outputs["data:geometry:tail:horizontal:root:TE:x"] = x_root_TE_ht
