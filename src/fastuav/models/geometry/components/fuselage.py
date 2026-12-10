"""
Fuselage geometry, one component per output
"""

import numpy as np
import openmdao.api as om


class FuselageGeometry(om.Group):
    """
    Computes Fuselage geometry
    """

    def setup(self):
        self.add_subsystem("length", FuselageLength(), promotes=["*"])
        self.add_subsystem("mid_diameter", FuselageMidDiameter(), promotes=["*"])
        self.add_subsystem("tip_diameter", FuselageTipDiameter(), promotes=["*"])
        self.add_subsystem("nose_length", FuselageNoseLength(), promotes=["*"])
        self.add_subsystem("rear_length", FuselageRearLength(), promotes=["*"])
        self.add_subsystem("mid_length", FuselageMidLength(), promotes=["*"])
        self.add_subsystem("rear_surface", FuselageRearSurface(), promotes=["*"])
        self.add_subsystem("mid_surface", FuselageMidSurface(), promotes=["*"])
        self.add_subsystem("nose_surface", FuselageNoseSurface(), promotes=["*"])
        self.add_subsystem("total_surface", FuselageSurface(), promotes=["*"])
        self.add_subsystem("nose_volume", FuselageNoseVolume(), promotes=["*"])
        self.add_subsystem("mid_volume", FuselageMidVolume(), promotes=["*"])
        self.add_subsystem("rear_volume", FuselageRearVolume(), promotes=["*"])


class FuselageLength(om.ExplicitComponent):
    """
    Computes the fuselage length
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:root:TE:x", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:length", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        x_root_TE_ht = inputs["data:geometry:tail:horizontal:root:TE:x"]

        l_fus = x_root_TE_ht  # fuselage length [m]

        outputs["data:geometry:fuselage:length"] = l_fus


class FuselageMidDiameter(om.ExplicitComponent):
    """
    Computes the maximum diameter of the fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:length", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:fineness", val=5.0, units=None)
        self.add_output("data:geometry:fuselage:diameter:mid", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        l_fus = inputs["data:geometry:fuselage:length"]
        lmbda_f = inputs["data:geometry:fuselage:fineness"]

        d_fus_mid = l_fus / lmbda_f  # max. fuselage diameter (mid) [m]

        outputs["data:geometry:fuselage:diameter:mid"] = d_fus_mid

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        l_fus = inputs["data:geometry:fuselage:length"]
        lmbda_f = inputs["data:geometry:fuselage:fineness"]

        partials["data:geometry:fuselage:diameter:mid", "data:geometry:fuselage:length"] = (
            1 / lmbda_f
        )
        partials["data:geometry:fuselage:diameter:mid", "data:geometry:fuselage:fineness"] = (
            -l_fus / lmbda_f**2
        )


class FuselageTipDiameter(om.ExplicitComponent):
    """
    Computes the diameter of the fuselage at the tail tip
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:k", val=0.2, units=None)
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:diameter:tip", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        k_df = inputs["data:geometry:fuselage:diameter:k"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        d_fus_tip = k_df * d_fus_mid  # min. fuselage diameter (tail tip) [m]

        outputs["data:geometry:fuselage:diameter:tip"] = d_fus_tip

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        k_df = inputs["data:geometry:fuselage:diameter:k"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        partials["data:geometry:fuselage:diameter:tip", "data:geometry:fuselage:diameter:k"] = (
            d_fus_mid
        )
        partials["data:geometry:fuselage:diameter:tip", "data:geometry:fuselage:diameter:mid"] = (
            k_df
        )


class FuselageNoseLength(om.ExplicitComponent):
    """
    Computes the length of the fuselage nose
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:length:nose", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=0.5)

    def compute(self, inputs, outputs):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        l_nose = d_fus_mid / 2  # nose length (half spherical) [m]

        outputs["data:geometry:fuselage:length:nose"] = l_nose


class FuselageRearLength(om.ExplicitComponent):
    """
    Computes the length of the rear fuselage
    """

    def setup(self):
        self.add_input("data:geometry:tail:horizontal:root:TE:x", val=np.nan, units="m")
        self.add_input("data:geometry:wing:root:TE:x", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:length:rear", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:fuselage:length:rear", "data:geometry:tail:horizontal:root:TE:x", val=1.0
        )
        self.declare_partials(
            "data:geometry:fuselage:length:rear", "data:geometry:wing:root:TE:x", val=-1.0
        )

    def compute(self, inputs, outputs):
        x_root_TE_ht = inputs["data:geometry:tail:horizontal:root:TE:x"]
        x_root_TE_w = inputs["data:geometry:wing:root:TE:x"]

        l_rear = (
            x_root_TE_ht - x_root_TE_w
        )  # [m] rear fuselage length: from wing trailing edge to HT trailing edge

        outputs["data:geometry:fuselage:length:rear"] = l_rear


class FuselageMidLength(om.ExplicitComponent):
    """
    Computes the length of the mid fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:length", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:length:rear", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:length:nose", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:length:mid", units="m", lower=0.0)

    def setup_partials(self):
        self.declare_partials(
            "data:geometry:fuselage:length:mid", "data:geometry:fuselage:length", val=1.0
        )
        self.declare_partials(
            "data:geometry:fuselage:length:mid", "data:geometry:fuselage:length:rear", val=-1.0
        )
        self.declare_partials(
            "data:geometry:fuselage:length:mid", "data:geometry:fuselage:length:nose", val=-1.0
        )

    def compute(self, inputs, outputs):
        l_fus = inputs["data:geometry:fuselage:length"]
        l_rear = inputs["data:geometry:fuselage:length:rear"]
        l_nose = inputs["data:geometry:fuselage:length:nose"]

        l_mid = l_fus - l_rear - l_nose  # [m] mid fuselage length (cylindrical part)

        outputs["data:geometry:fuselage:length:mid"] = l_mid


class FuselageRearSurface(om.ExplicitComponent):
    """
    Computes the wetted surface of the rear fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:diameter:tip", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:length:rear", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:surface:rear", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        d_fus_tip = inputs["data:geometry:fuselage:diameter:tip"]
        l_rear = inputs["data:geometry:fuselage:length:rear"]

        S_rear = (
            np.pi * (d_fus_mid + d_fus_tip) / 2 * l_rear + np.pi * (d_fus_tip / 2) ** 2
        )  # rear part of fuselage (conical) [m2]

        outputs["data:geometry:fuselage:surface:rear"] = S_rear

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        d_fus_tip = inputs["data:geometry:fuselage:diameter:tip"]
        l_rear = inputs["data:geometry:fuselage:length:rear"]

        partials["data:geometry:fuselage:surface:rear", "data:geometry:fuselage:diameter:mid"] = (
            np.pi * l_rear / 2
        )
        partials["data:geometry:fuselage:surface:rear", "data:geometry:fuselage:diameter:tip"] = (
            np.pi * l_rear / 2 + np.pi * d_fus_tip / 2
        )
        partials["data:geometry:fuselage:surface:rear", "data:geometry:fuselage:length:rear"] = (
            np.pi * (d_fus_mid + d_fus_tip) / 2
        )


class FuselageMidSurface(om.ExplicitComponent):
    """
    Computes the wetted surface of the mid fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:length:mid", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:surface:mid", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        l_mid = inputs["data:geometry:fuselage:length:mid"]

        S_mid = np.pi * d_fus_mid * l_mid  # mid part of fuselage (cylindrical) [m2]

        outputs["data:geometry:fuselage:surface:mid"] = S_mid

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        l_mid = inputs["data:geometry:fuselage:length:mid"]

        partials["data:geometry:fuselage:surface:mid", "data:geometry:fuselage:diameter:mid"] = (
            np.pi * l_mid
        )
        partials["data:geometry:fuselage:surface:mid", "data:geometry:fuselage:length:mid"] = (
            np.pi * d_fus_mid
        )


class FuselageNoseSurface(om.ExplicitComponent):
    """
    Computes the wetted surface of the fuselage nose
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:surface:nose", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        S_nose = 2 * np.pi * (d_fus_mid / 2) ** 2  # nose part of fuselage (half spherical) [m2]

        outputs["data:geometry:fuselage:surface:nose"] = S_nose

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        partials["data:geometry:fuselage:surface:nose", "data:geometry:fuselage:diameter:mid"] = (
            np.pi * d_fus_mid
        )


class FuselageSurface(om.ExplicitComponent):
    """
    Computes the total wetted surface of the fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:surface:rear", val=np.nan, units="m**2")
        self.add_input("data:geometry:fuselage:surface:mid", val=np.nan, units="m**2")
        self.add_input("data:geometry:fuselage:surface:nose", val=np.nan, units="m**2")
        self.add_output("data:geometry:fuselage:surface", units="m**2", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        S_rear = inputs["data:geometry:fuselage:surface:rear"]
        S_mid = inputs["data:geometry:fuselage:surface:mid"]
        S_nose = inputs["data:geometry:fuselage:surface:nose"]

        S_fus = S_rear + S_mid + S_nose  # total fuselage area [m2]

        outputs["data:geometry:fuselage:surface"] = S_fus


class FuselageNoseVolume(om.ExplicitComponent):
    """
    Computes the volume of the fuselage nose
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:length:nose", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:volume:nose", units="m**3", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        l_nose = inputs["data:geometry:fuselage:length:nose"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        V_nose = (
            np.pi * (4 / 6) * l_nose * (0.5 * d_fus_mid) ** 2
        )  # nose part of fuselage (half ellipsoid) [m3]

        outputs["data:geometry:fuselage:volume:nose"] = V_nose

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        l_nose = inputs["data:geometry:fuselage:length:nose"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]

        partials["data:geometry:fuselage:volume:nose", "data:geometry:fuselage:length:nose"] = (
            np.pi * (4 / 6) * (0.5 * d_fus_mid) ** 2
        )
        partials["data:geometry:fuselage:volume:nose", "data:geometry:fuselage:diameter:mid"] = (
            np.pi * (4 / 6) * l_nose * 0.5 * d_fus_mid
        )


class FuselageMidVolume(om.ExplicitComponent):
    """
    Computes the volume of the mid fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:length:mid", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:volume:mid", units="m**3", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        l_mid = inputs["data:geometry:fuselage:length:mid"]

        V_mid = np.pi * (d_fus_mid / 2) ** 2 * l_mid  # mid part of fuselage (cylindrical) [m3]

        outputs["data:geometry:fuselage:volume:mid"] = V_mid

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        l_mid = inputs["data:geometry:fuselage:length:mid"]

        partials["data:geometry:fuselage:volume:mid", "data:geometry:fuselage:diameter:mid"] = (
            np.pi * d_fus_mid / 2 * l_mid
        )
        partials["data:geometry:fuselage:volume:mid", "data:geometry:fuselage:length:mid"] = (
            np.pi * (d_fus_mid / 2) ** 2
        )


class FuselageRearVolume(om.ExplicitComponent):
    """
    Computes the volume of the rear fuselage
    """

    def setup(self):
        self.add_input("data:geometry:fuselage:length:rear", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:diameter:mid", val=np.nan, units="m")
        self.add_input("data:geometry:fuselage:diameter:tip", val=np.nan, units="m")
        self.add_output("data:geometry:fuselage:volume:rear", units="m**3", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        l_rear = inputs["data:geometry:fuselage:length:rear"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        d_fus_tip = inputs["data:geometry:fuselage:diameter:tip"]

        V_rear = (
            np.pi
            * l_rear
            * ((0.5 * d_fus_mid) ** 2 + (0.5 * d_fus_tip) ** 2 + 0.25 * d_fus_mid * d_fus_tip)
            / 3
        )  # rear part of fuselage (truncated cone) [m3]

        outputs["data:geometry:fuselage:volume:rear"] = V_rear

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        l_rear = inputs["data:geometry:fuselage:length:rear"]
        d_fus_mid = inputs["data:geometry:fuselage:diameter:mid"]
        d_fus_tip = inputs["data:geometry:fuselage:diameter:tip"]

        partials["data:geometry:fuselage:volume:rear", "data:geometry:fuselage:length:rear"] = (
            np.pi
            * ((0.5 * d_fus_mid) ** 2 + (0.5 * d_fus_tip) ** 2 + 0.25 * d_fus_mid * d_fus_tip)
            / 3
        )
        partials["data:geometry:fuselage:volume:rear", "data:geometry:fuselage:diameter:mid"] = (
            np.pi * l_rear * (0.5 * d_fus_mid + 0.25 * d_fus_tip) / 3
        )
        partials["data:geometry:fuselage:volume:rear", "data:geometry:fuselage:diameter:tip"] = (
            np.pi * l_rear * (0.5 * d_fus_tip + 0.25 * d_fus_mid) / 3
        )
