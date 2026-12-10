"""
Vertical tail geometry, one component per output
"""

import numpy as np
import openmdao.api as om


class VerticalTailGeometry(om.Group):
    """
    Computes Vertical Tail geometry
    """

    def setup(self):
        self.add_subsystem("arm", VerticalTailArm(), promotes=["*"])
        self.add_subsystem("surface", VerticalTailSurface(), promotes=["*"])
        self.add_subsystem("span", VerticalTailSpan(), promotes=["*"])
        self.add_subsystem("root_chord", VerticalTailRootChord(), promotes=["*"])
        self.add_subsystem("tip_chord", VerticalTailTipChord(), promotes=["*"])
        self.add_subsystem("mac_length", VerticalTailMACLength(), promotes=["*"])
        self.add_subsystem("root_thickness", VerticalTailRootThickness(), promotes=["*"])
        self.add_subsystem("tip_thickness", VerticalTailTipThickness(), promotes=["*"])
        self.add_subsystem("mac_z", VerticalTailMACSpanwisePosition(), promotes=["*"])
        self.add_subsystem("mac_quarter_chord", VerticalTailMACQuarterChord(), promotes=["*"])
        self.add_subsystem("mac_leading_edge", VerticalTailMACLeadingEdge(), promotes=["*"])
        self.add_subsystem("root_leading_edge", VerticalTailRootLeadingEdge(), promotes=["*"])
        self.add_subsystem("root_trailing_edge", VerticalTailRootTrailingEdge(), promotes=["*"])


class VerticalTailArm(om.ExplicitComponent):
    """
    Computes the arm of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:arm", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        l_ht = inputs["data:geometry:tail:horizontal:arm"]

        l_vt = l_ht  # vertical and horizontal tails arms [m]

        outputs["data:geometry:tail:vertical:arm"] = l_vt


class VerticalTailSurface(om.ExplicitComponent):
    """
    Computes the surface of the vertical tail from its volume coefficient
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:coefficient", val=0.04, units=None)
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        V_vt = inputs["data:geometry:tail:vertical:coefficient"]
        S_w = inputs["data:geometry:wing:surface"]
        b_w = inputs["data:geometry:wing:span"]
        l_vt = inputs["data:geometry:tail:vertical:arm"]

        S_vt = V_vt * S_w * b_w / l_vt  # vertical tail surface [m2]

        outputs["data:geometry:tail:vertical:surface"] = S_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        V_vt = inputs["data:geometry:tail:vertical:coefficient"]
        S_w = inputs["data:geometry:wing:surface"]
        b_w = inputs["data:geometry:wing:span"]
        l_vt = inputs["data:geometry:tail:vertical:arm"]

        partials[
            "data:geometry:tail:vertical:surface", "data:geometry:tail:vertical:coefficient"
        ] = S_w * b_w / l_vt
        partials["data:geometry:tail:vertical:surface", "data:geometry:wing:surface"] = (
            V_vt * b_w / l_vt
        )
        partials["data:geometry:tail:vertical:surface", "data:geometry:wing:span"] = (
            V_vt * S_w / l_vt
        )
        partials["data:geometry:tail:vertical:surface", "data:geometry:tail:vertical:arm"] = (
            -V_vt * S_w * b_w / l_vt**2
        )


class VerticalTailSpan(om.ExplicitComponent):
    """
    Computes the span of the vertical tail
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:tail:vertical:AR", val=1.5, units=None)
        self.add_input("data:geometry:tail:vertical:surface", val=np.nan, units="m**2")
        self.add_output("data:geometry:tail:vertical:span", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        AR_vt = inputs["optimization:variables:geometry:tail:vertical:AR"]
        S_vt = inputs["data:geometry:tail:vertical:surface"]

        b_vt = np.sqrt(AR_vt * S_vt)  # VT span [m]

        outputs["data:geometry:tail:vertical:span"] = b_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        AR_vt = inputs["optimization:variables:geometry:tail:vertical:AR"]
        S_vt = inputs["data:geometry:tail:vertical:surface"]

        partials[
            "data:geometry:tail:vertical:span", "optimization:variables:geometry:tail:vertical:AR"
        ] = S_vt / (2 * np.sqrt(AR_vt * S_vt))
        partials["data:geometry:tail:vertical:span", "data:geometry:tail:vertical:surface"] = (
            AR_vt / (2 * np.sqrt(AR_vt * S_vt))
        )


class VerticalTailRootChord(om.ExplicitComponent):
    """
    Computes the root chord of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:tail:vertical:span", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:lambda", val=0.9, units=None)
        self.add_output("data:geometry:tail:vertical:root:chord", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        S_vt = inputs["data:geometry:tail:vertical:surface"]
        b_vt = inputs["data:geometry:tail:vertical:span"]
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]

        c_root_vt = 2 * S_vt / b_vt / (1 + lmbda_vt)  # chord at root [m]

        outputs["data:geometry:tail:vertical:root:chord"] = c_root_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        S_vt = inputs["data:geometry:tail:vertical:surface"]
        b_vt = inputs["data:geometry:tail:vertical:span"]
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]

        partials[
            "data:geometry:tail:vertical:root:chord", "data:geometry:tail:vertical:surface"
        ] = 2 / b_vt / (1 + lmbda_vt)
        partials["data:geometry:tail:vertical:root:chord", "data:geometry:tail:vertical:span"] = (
            -2 * S_vt / b_vt**2 / (1 + lmbda_vt)
        )
        partials["data:geometry:tail:vertical:root:chord", "data:geometry:tail:vertical:lambda"] = (
            -2 * S_vt / b_vt / (1 + lmbda_vt) ** 2
        )


class VerticalTailTipChord(om.ExplicitComponent):
    """
    Computes the tip chord of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:lambda", val=0.9, units=None)
        self.add_input("data:geometry:tail:vertical:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:tip:chord", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]

        c_tip_vt = lmbda_vt * c_root_vt  # chord at tip [m]

        outputs["data:geometry:tail:vertical:tip:chord"] = c_tip_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]

        partials["data:geometry:tail:vertical:tip:chord", "data:geometry:tail:vertical:lambda"] = (
            c_root_vt
        )
        partials[
            "data:geometry:tail:vertical:tip:chord", "data:geometry:tail:vertical:root:chord"
        ] = lmbda_vt


class VerticalTailMACLength(om.ExplicitComponent):
    """
    Computes the mean aerodynamic chord of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:lambda", val=0.9, units=None)
        self.add_output("data:geometry:tail:vertical:MAC:length", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]

        c_MAC_vt = (
            (2 / 3) * c_root_vt * (1 + lmbda_vt + lmbda_vt**2) / (1 + lmbda_vt)
        )  # MAC = MGC [m]

        outputs["data:geometry:tail:vertical:MAC:length"] = c_MAC_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]

        partials[
            "data:geometry:tail:vertical:MAC:length", "data:geometry:tail:vertical:root:chord"
        ] = (2 / 3) * (1 + lmbda_vt + lmbda_vt**2) / (1 + lmbda_vt)
        partials["data:geometry:tail:vertical:MAC:length", "data:geometry:tail:vertical:lambda"] = (
            (2 / 3) * c_root_vt * (2 * lmbda_vt + lmbda_vt**2) / (1 + lmbda_vt) ** 2
        )


class VerticalTailRootThickness(om.ExplicitComponent):
    """
    Computes the thickness at the root of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:geometry:tail:vertical:root:thickness", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        # same profile as the wing
        t_root_vt = c_root_vt * tc_ratio  # VT thickness at root [m]

        outputs["data:geometry:tail:vertical:root:thickness"] = t_root_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        partials[
            "data:geometry:tail:vertical:root:thickness", "data:geometry:tail:vertical:root:chord"
        ] = tc_ratio
        partials["data:geometry:tail:vertical:root:thickness", "data:geometry:wing:tc"] = c_root_vt


class VerticalTailTipThickness(om.ExplicitComponent):
    """
    Computes the thickness at the tip of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:geometry:tail:vertical:tip:thickness", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_tip_vt = inputs["data:geometry:tail:vertical:tip:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        # same profile as the wing
        t_tip_vt = c_tip_vt * tc_ratio  # VT thickness at tip [m]

        outputs["data:geometry:tail:vertical:tip:thickness"] = t_tip_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_tip_vt = inputs["data:geometry:tail:vertical:tip:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        partials[
            "data:geometry:tail:vertical:tip:thickness", "data:geometry:tail:vertical:tip:chord"
        ] = tc_ratio
        partials["data:geometry:tail:vertical:tip:thickness", "data:geometry:wing:tc"] = c_tip_vt


class VerticalTailMACSpanwisePosition(om.ExplicitComponent):
    """
    Computes the spanwise position of the mean aerodynamic chord of the vertical tail
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:span", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:lambda", val=0.9, units=None)
        self.add_output("data:geometry:tail:vertical:MAC:z", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        b_vt = inputs["data:geometry:tail:vertical:span"]
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]

        z_MAC_vt = (
            (b_vt / 6) * (1 + 2 * lmbda_vt) / (1 + lmbda_vt)
        )  # z-location of MAC (from the root) [m]

        outputs["data:geometry:tail:vertical:MAC:z"] = z_MAC_vt

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        b_vt = inputs["data:geometry:tail:vertical:span"]
        lmbda_vt = inputs["data:geometry:tail:vertical:lambda"]

        partials["data:geometry:tail:vertical:MAC:z", "data:geometry:tail:vertical:span"] = (
            (1 / 6) * (1 + 2 * lmbda_vt) / (1 + lmbda_vt)
        )
        partials["data:geometry:tail:vertical:MAC:z", "data:geometry:tail:vertical:lambda"] = (
            b_vt / 6
        ) / (1 + lmbda_vt) ** 2


class VerticalTailMACQuarterChord(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the quarter chord of the tail MAC
    """

    def setup(self):
        self.add_input("data:geometry:wing:MAC:C4:x", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:arm", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:MAC:C4:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_MAC_c4_w = inputs["data:geometry:wing:MAC:C4:x"]
        l_vt = inputs["data:geometry:tail:vertical:arm"]

        x_MAC_c4_vt = x_MAC_c4_w + l_vt  # x-location of MAC quarter chord (from nose tip) [m]

        outputs["data:geometry:tail:vertical:MAC:C4:x"] = x_MAC_c4_vt


class VerticalTailMACLeadingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the leading edge of the tail MAC
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:MAC:C4:x", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:MAC:length", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:MAC:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:tail:vertical:MAC:LE:x", "data:geometry:tail:vertical:MAC:C4:x", val=1.0
        )
        self.declare_partials(
            "data:geometry:tail:vertical:MAC:LE:x",
            "data:geometry:tail:vertical:MAC:length",
            val=-0.25,
        )

    def compute(self, inputs, outputs):
        x_MAC_c4_vt = inputs["data:geometry:tail:vertical:MAC:C4:x"]
        c_MAC_vt = inputs["data:geometry:tail:vertical:MAC:length"]

        x_MAC_LE_vt = (
            x_MAC_c4_vt - 0.25 * c_MAC_vt
        )  # x-location of MAC leading edge (from nose tip) [m]

        outputs["data:geometry:tail:vertical:MAC:LE:x"] = x_MAC_LE_vt


class VerticalTailRootLeadingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the leading edge of the tail root
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:MAC:LE:x", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:root:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_MAC_LE_vt = inputs["data:geometry:tail:vertical:MAC:LE:x"]

        x_MAC_LE_loc_vt = 0  # x-location of MAC leading edge (from the leading edge of the root) [m] TODO: add sweep
        x_root_LE_vt = (
            x_MAC_LE_vt - x_MAC_LE_loc_vt
        )  # x-location of root leading edge (from nose tip) [m]

        outputs["data:geometry:tail:vertical:root:LE:x"] = x_root_LE_vt


class VerticalTailRootTrailingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the trailing edge of the tail root
    """

    def setup(self):
        self.add_input("data:geometry:tail:vertical:root:LE:x", val=np.nan, units="m")
        self.add_input("data:geometry:tail:vertical:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:tail:vertical:root:TE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_root_LE_vt = inputs["data:geometry:tail:vertical:root:LE:x"]
        c_root_vt = inputs["data:geometry:tail:vertical:root:chord"]

        x_root_TE_vt = (
            x_root_LE_vt + c_root_vt
        )  # x-location of root trailing edge (from nose tip) [m]

        outputs["data:geometry:tail:vertical:root:TE:x"] = x_root_TE_vt
