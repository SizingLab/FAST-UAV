"""
Wing geometry, one component per output
"""

import numpy as np
import openmdao.api as om
from scipy.constants import g


class WingGeometry(om.Group):
    """
    Computes Wing geometry
    """

    def setup(self):
        self.add_subsystem("surface", WingSurface(), promotes=["*"])
        self.add_subsystem("span", WingSpan(), promotes=["*"])
        self.add_subsystem("root_chord", WingRootChord(), promotes=["*"])
        self.add_subsystem("tip_chord", WingTipChord(), promotes=["*"])
        self.add_subsystem("mac_length", WingMACLength(), promotes=["*"])
        self.add_subsystem("root_thickness", WingRootThickness(), promotes=["*"])
        self.add_subsystem("tip_thickness", WingTipThickness(), promotes=["*"])
        self.add_subsystem("mac_y", WingMACSpanwisePosition(), promotes=["*"])
        self.add_subsystem("mac_leading_edge", WingMACLeadingEdge(), promotes=["*"])
        self.add_subsystem("mac_quarter_chord", WingMACQuarterChord(), promotes=["*"])
        self.add_subsystem("root_leading_edge", WingRootLeadingEdge(), promotes=["*"])
        self.add_subsystem("root_trailing_edge", WingRootTrailingEdge(), promotes=["*"])
        self.add_subsystem("trailing_edge_sweep", WingTrailingEdgeSweep(), promotes=["*"])


class WingSurface(om.ExplicitComponent):
    """
    Computes the wing surface from the wing loading
    """

    def setup(self):
        self.add_input("data:geometry:wing:loading", val=np.nan, units="N/m**2")
        self.add_input("optimization:variables:weight:mtow:guess", val=np.nan, units="kg")
        self.add_output("data:geometry:wing:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        WS = inputs["data:geometry:wing:loading"]
        m_uav_guess = inputs["optimization:variables:weight:mtow:guess"]

        S_w = m_uav_guess * g / WS  # wing surface [m2]

        outputs["data:geometry:wing:surface"] = S_w

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        WS = inputs["data:geometry:wing:loading"]
        m_uav_guess = inputs["optimization:variables:weight:mtow:guess"]

        partials["data:geometry:wing:surface", "data:geometry:wing:loading"] = (
            -m_uav_guess * g / WS**2
        )
        partials["data:geometry:wing:surface", "optimization:variables:weight:mtow:guess"] = g / WS


class WingSpan(om.ExplicitComponent):
    """
    Computes the span of the wing
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:wing:AR", val=np.nan, units=None)
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_output("data:geometry:wing:span", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        AR_w = inputs["optimization:variables:geometry:wing:AR"]
        S_w = inputs["data:geometry:wing:surface"]

        b_w = np.sqrt(AR_w * S_w)  # wing span [m]

        outputs["data:geometry:wing:span"] = b_w

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        AR_w = inputs["optimization:variables:geometry:wing:AR"]
        S_w = inputs["data:geometry:wing:surface"]

        partials["data:geometry:wing:span", "optimization:variables:geometry:wing:AR"] = S_w / (
            2 * np.sqrt(AR_w * S_w)
        )
        partials["data:geometry:wing:span", "data:geometry:wing:surface"] = AR_w / (
            2 * np.sqrt(AR_w * S_w)
        )


class WingRootChord(om.ExplicitComponent):
    """
    Computes the root chord of the wing
    """

    def setup(self):
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("optimization:variables:geometry:wing:lambda", val=np.nan, units=None)
        self.add_output("data:geometry:wing:root:chord", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        S_w = inputs["data:geometry:wing:surface"]
        b_w = inputs["data:geometry:wing:span"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        c_root = 2 * S_w / b_w / (1 + lambda_w)  # chord at root [m]

        outputs["data:geometry:wing:root:chord"] = c_root

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        S_w = inputs["data:geometry:wing:surface"]
        b_w = inputs["data:geometry:wing:span"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        partials["data:geometry:wing:root:chord", "data:geometry:wing:surface"] = (
            2 / b_w / (1 + lambda_w)
        )
        partials["data:geometry:wing:root:chord", "data:geometry:wing:span"] = (
            -2 * S_w / b_w**2 / (1 + lambda_w)
        )
        partials["data:geometry:wing:root:chord", "optimization:variables:geometry:wing:lambda"] = (
            -2 * S_w / b_w / (1 + lambda_w) ** 2
        )


class WingTipChord(om.ExplicitComponent):
    """
    Computes the tip chord of the wing
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:wing:lambda", val=np.nan, units=None)
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:wing:tip:chord", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]
        c_root = inputs["data:geometry:wing:root:chord"]

        c_tip = lambda_w * c_root  # chord at tip [m]

        outputs["data:geometry:wing:tip:chord"] = c_tip

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]
        c_root = inputs["data:geometry:wing:root:chord"]

        partials["data:geometry:wing:tip:chord", "optimization:variables:geometry:wing:lambda"] = (
            c_root
        )
        partials["data:geometry:wing:tip:chord", "data:geometry:wing:root:chord"] = lambda_w


class WingMACLength(om.ExplicitComponent):
    """
    Computes the mean aerodynamic chord of the wing
    """

    def setup(self):
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("optimization:variables:geometry:wing:lambda", val=np.nan, units=None)
        self.add_output("data:geometry:wing:MAC:length", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_root = inputs["data:geometry:wing:root:chord"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        c_MAC = (2 / 3) * c_root * (1 + lambda_w + lambda_w**2) / (1 + lambda_w)  # MAC = MGC [m]

        outputs["data:geometry:wing:MAC:length"] = c_MAC

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_root = inputs["data:geometry:wing:root:chord"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        partials["data:geometry:wing:MAC:length", "data:geometry:wing:root:chord"] = (
            (2 / 3) * (1 + lambda_w + lambda_w**2) / (1 + lambda_w)
        )
        partials["data:geometry:wing:MAC:length", "optimization:variables:geometry:wing:lambda"] = (
            (2 / 3) * c_root * (2 * lambda_w + lambda_w**2) / (1 + lambda_w) ** 2
        )


class WingRootThickness(om.ExplicitComponent):
    """
    Computes the thickness at the root of the wing
    """

    def setup(self):
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:geometry:wing:root:thickness", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_root = inputs["data:geometry:wing:root:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        t_root = c_root * tc_ratio  # wing thickness at root [m]

        outputs["data:geometry:wing:root:thickness"] = t_root

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_root = inputs["data:geometry:wing:root:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        partials["data:geometry:wing:root:thickness", "data:geometry:wing:root:chord"] = tc_ratio
        partials["data:geometry:wing:root:thickness", "data:geometry:wing:tc"] = c_root


class WingTipThickness(om.ExplicitComponent):
    """
    Computes the thickness at the tip of the wing
    """

    def setup(self):
        self.add_input("data:geometry:wing:tip:chord", val=np.nan, units="m")
        self.add_input("data:geometry:wing:tc", val=0.15, units=None)
        self.add_output("data:geometry:wing:tip:thickness", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        c_tip = inputs["data:geometry:wing:tip:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        t_tip = c_tip * tc_ratio  # wing thickness at tip [m]

        outputs["data:geometry:wing:tip:thickness"] = t_tip

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        c_tip = inputs["data:geometry:wing:tip:chord"]
        tc_ratio = inputs["data:geometry:wing:tc"]

        partials["data:geometry:wing:tip:thickness", "data:geometry:wing:tip:chord"] = tc_ratio
        partials["data:geometry:wing:tip:thickness", "data:geometry:wing:tc"] = c_tip


class WingMACSpanwisePosition(om.ExplicitComponent):
    """
    Computes the spanwise position of the mean aerodynamic chord of the wing
    """

    def setup(self):
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_input("optimization:variables:geometry:wing:lambda", val=np.nan, units=None)
        self.add_output("data:geometry:wing:MAC:y", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        b_w = inputs["data:geometry:wing:span"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        y_MAC = (
            (b_w / 6) * (1 + 2 * lambda_w) / (1 + lambda_w)
        )  # y-location of MAC (from wing root, i.e. symmetry axis of the UAV) [m]

        outputs["data:geometry:wing:MAC:y"] = y_MAC

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        b_w = inputs["data:geometry:wing:span"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        partials["data:geometry:wing:MAC:y", "data:geometry:wing:span"] = (
            (1 / 6) * (1 + 2 * lambda_w) / (1 + lambda_w)
        )
        partials["data:geometry:wing:MAC:y", "optimization:variables:geometry:wing:lambda"] = (
            b_w / 6
        ) / (1 + lambda_w) ** 2


class WingMACLeadingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the leading edge of the wing MAC
    """

    def setup(self):
        self.add_input("optimization:variables:geometry:wing:MAC:LE:x:k", val=0.4, units=None)
        self.add_input("data:geometry:wing:span", val=np.nan, units="m")
        self.add_output("data:geometry:wing:MAC:LE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        k_xw = inputs["optimization:variables:geometry:wing:MAC:LE:x:k"]
        b_w = inputs["data:geometry:wing:span"]

        x_MAC_LE = k_xw * b_w  # x-location of MAC leading edge (from nose tip) [m]

        outputs["data:geometry:wing:MAC:LE:x"] = x_MAC_LE

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        k_xw = inputs["optimization:variables:geometry:wing:MAC:LE:x:k"]
        b_w = inputs["data:geometry:wing:span"]

        partials[
            "data:geometry:wing:MAC:LE:x", "optimization:variables:geometry:wing:MAC:LE:x:k"
        ] = b_w
        partials["data:geometry:wing:MAC:LE:x", "data:geometry:wing:span"] = k_xw


class WingMACQuarterChord(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the quarter chord of the wing MAC
    """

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
        x_MAC_LE = inputs["data:geometry:wing:MAC:LE:x"]
        c_MAC = inputs["data:geometry:wing:MAC:length"]

        x_MAC_c4 = x_MAC_LE + 0.25 * c_MAC  # x-location of MAC quarter chord (from nose tip) [m]

        outputs["data:geometry:wing:MAC:C4:x"] = x_MAC_c4


class WingRootLeadingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the leading edge of the wing root
    """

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
        x_MAC_LE = inputs["data:geometry:wing:MAC:LE:x"]
        y_MAC = inputs["data:geometry:wing:MAC:y"]
        sweep_LE = inputs["data:geometry:wing:sweep:LE"]

        x_MAC_LE_loc = y_MAC * np.tan(
            sweep_LE
        )  # x-location of MAC leading edge (from leading edge of root) [m]
        x_root_LE = x_MAC_LE - x_MAC_LE_loc  # x-location of root leading edge (from nose tip) [m]

        outputs["data:geometry:wing:root:LE:x"] = x_root_LE

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        y_MAC = inputs["data:geometry:wing:MAC:y"]
        sweep_LE = inputs["data:geometry:wing:sweep:LE"]

        partials["data:geometry:wing:root:LE:x", "data:geometry:wing:MAC:y"] = -np.tan(sweep_LE)
        partials["data:geometry:wing:root:LE:x", "data:geometry:wing:sweep:LE"] = (
            -y_MAC / np.cos(sweep_LE) ** 2
        )


class WingRootTrailingEdge(om.ExplicitComponent):
    """
    Computes the distance from the nose tip to the trailing edge of the wing root
    """

    def setup(self):
        self.add_input("data:geometry:wing:root:LE:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:chord", val=np.nan, units="m")
        self.add_output("data:geometry:wing:root:TE:x", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_root_LE = inputs["data:geometry:wing:root:LE:x"]
        c_root = inputs["data:geometry:wing:root:chord"]

        x_root_TE = x_root_LE + c_root  # x-location of root trailing edge (from nose tip) [m]

        outputs["data:geometry:wing:root:TE:x"] = x_root_TE


class WingTrailingEdgeSweep(om.ExplicitComponent):
    """
    Computes the sweep angle of the wing trailing edge
    """

    def setup(self):
        self.add_input("data:geometry:wing:sweep:LE", val=np.nan, units="rad")
        self.add_input("optimization:variables:geometry:wing:AR", val=np.nan, units=None)
        self.add_input("optimization:variables:geometry:wing:lambda", val=np.nan, units=None)
        self.add_output("data:geometry:wing:sweep:TE", units="rad")

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        sweep_LE = inputs["data:geometry:wing:sweep:LE"]
        AR_w = inputs["optimization:variables:geometry:wing:AR"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        sweep_TE = np.arctan(np.tan(sweep_LE) - 4 / AR_w * (1 - lambda_w) / (1 + lambda_w))

        outputs["data:geometry:wing:sweep:TE"] = sweep_TE

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        sweep_LE = inputs["data:geometry:wing:sweep:LE"]
        AR_w = inputs["optimization:variables:geometry:wing:AR"]
        lambda_w = inputs["optimization:variables:geometry:wing:lambda"]

        tan_TE = np.tan(sweep_LE) - 4 / AR_w * (1 - lambda_w) / (1 + lambda_w)

        partials["data:geometry:wing:sweep:TE", "data:geometry:wing:sweep:LE"] = (
            1 / np.cos(sweep_LE) ** 2 / (1 + tan_TE**2)
        )
        partials["data:geometry:wing:sweep:TE", "optimization:variables:geometry:wing:AR"] = (
            4 / AR_w**2 * (1 - lambda_w) / (1 + lambda_w) / (1 + tan_TE**2)
        )
        partials["data:geometry:wing:sweep:TE", "optimization:variables:geometry:wing:lambda"] = (
            8 / AR_w / (1 + lambda_w) ** 2 / (1 + tan_TE**2)
        )
