"""
Fixed Wing Airframe Geometry
"""

import fastoad.api as oad
import numpy as np
import openmdao.api as om
from scipy.constants import g

from fastuav.constants import FW_PROPULSION, PROPULSION_ID_LIST
from fastuav.models.geometry.components.fuselage import FuselageGeometry
from fastuav.models.geometry.components.horizontal_tail import HorizontalTailGeometry
from fastuav.models.geometry.components.vertical_tail import VerticalTailGeometry
from fastuav.models.geometry.components.wing import WingGeometry


@oad.RegisterOpenMDAOSystem("fastuav.geometry.fixedwing")
class Geometry(om.Group):
    """
    Group containing the airframe geometries calculation
    """

    def setup(self):
        self.add_subsystem("wing", WingGeometry(), promotes=["*"])
        self.add_subsystem("horizontal_tail", HorizontalTailGeometry(), promotes=["*"])
        self.add_subsystem("vertical_tail", VerticalTailGeometry(), promotes=["*"])
        self.add_subsystem("fuselage", FuselageGeometry(), promotes=["*"])

        constraints = self.add_subsystem("constraints", om.Group(), promotes=["*"])
        # constraints.add_subsystem("projected_areas", ProjectedAreasConstraint(), promotes=["*"])
        constraints.add_subsystem("fuselage_volume", FuselageVolumeConstraint(), promotes=["*"])


class ProjectedAreasGuess(om.ExplicitComponent):
    """
    Computes a rough estimate of the projected area(s) of the UAV from the wing loading.
    """

    def setup(self):
        self.add_input("data:geometry:wing:loading", val=np.nan, units="N/m**2")
        self.add_input("optimization:variables:weight:mtow:guess", val=np.nan, units="kg")
        self.add_input(
            "optimization:variables:geometry:projected_area:top:k", val=np.nan, units=None
        )
        self.add_output("data:geometry:projected_area:top", units="m**2")

    def setup_partials(self):
        self.declare_partials("*", "*", method="fd")

    def compute(self, inputs, outputs):
        WS = inputs["data:geometry:wing:loading"]
        mtow_guess = inputs["optimization:variables:weight:mtow:guess"]
        k_top = inputs["optimization:variables:geometry:projected_area:top:k"]

        S_top = k_top * mtow_guess * g / WS  # [m**2] top area guess

        outputs["data:geometry:projected_area:top"] = S_top


class ProjectedAreasConstraint(om.ExplicitComponent):
    """
    Projected area(s) consistency constraint.
    """

    def setup(self):
        self.add_input("data:geometry:projected_area:top", val=np.nan, units="m**2")
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:tail:horizontal:surface", val=np.nan, units="m**2")
        self.add_input("data:geometry:fuselage:surface", val=np.nan, units="m**2")
        self.add_output("optimization:constraints:geometry:projected_area:top", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        S_top_guess = inputs[
            "data:geometry:projected_area:top"
        ]  # [m**2] projected area initial guess

        S_w = inputs["data:geometry:wing:surface"]
        S_ht = inputs["data:geometry:tail:horizontal:surface"]
        S_fus = inputs["data:geometry:fuselage:surface"]
        S_fus_proj = S_fus / np.pi  # [m**2] projected area of the fuselage
        S_top = S_w + S_ht + S_fus_proj  # [m**2] projected area

        S_constraint = (S_top_guess - S_top) / S_top  # [-] projected area consistency constraint

        outputs["optimization:constraints:geometry:projected_area:top"] = S_constraint

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        S_top_guess = inputs[
            "data:geometry:projected_area:top"
        ]  # [m**2] projected area initial guess
        S_w = inputs["data:geometry:wing:surface"]
        S_ht = inputs["data:geometry:tail:horizontal:surface"]
        S_fus = inputs["data:geometry:fuselage:surface"]
        S_fus_proj = S_fus / np.pi  # [m**2] projected area of the fuselage
        S_top = S_w + S_ht + S_fus_proj  # [m**2] projected area

        partials[
            "optimization:constraints:geometry:projected_area:top",
            "data:geometry:projected_area:top",
        ] = 1 / S_top
        partials[
            "optimization:constraints:geometry:projected_area:top", "data:geometry:wing:surface"
        ] = -S_top_guess / S_top**2
        partials[
            "optimization:constraints:geometry:projected_area:top",
            "data:geometry:tail:horizontal:surface",
        ] = -S_top_guess / S_top**2
        partials[
            "optimization:constraints:geometry:projected_area:top", "data:geometry:fuselage:surface"
        ] = -S_top_guess / np.pi / S_top**2


class FuselageVolumeConstraint(om.ExplicitComponent):
    """
    Fuselage volume constraint definition.
    The mid fuselage part has to house the payload and the batteries.
    Therefore, a constraint is set on the volume of the mid fuselage part.
    """

    def initialize(self):
        self.options.declare(
            "propulsion_id_list",
            default=[FW_PROPULSION],
            values=[[FW_PROPULSION], PROPULSION_ID_LIST],
        )

    def setup(self):
        propulsion_id_list = self.options["propulsion_id_list"]
        for propulsion_id in propulsion_id_list:
            self.add_input(
                "data:propulsion:%s:battery:volume" % propulsion_id, val=np.nan, units="m**3"
            )
        self.add_input("data:geometry:fuselage:volume:mid", val=np.nan, units="m**3")
        self.add_input("mission:sizing:payload:volume", val=np.nan, units="m**3")
        self.add_output("optimization:constraints:geometry:fuselage:volume", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        propulsion_id_list = self.options["propulsion_id_list"]
        V_bat = sum(
            inputs["data:propulsion:%s:battery:volume" % propulsion_id]
            for propulsion_id in propulsion_id_list
        )
        V_fus = inputs[
            "data:geometry:fuselage:volume:mid"
        ]  # only the mid-fuselage part is considered
        V_pay = inputs["mission:sizing:payload:volume"]
        V_req = V_pay + V_bat

        V_cnstr = (V_fus - V_req) / V_req  # mid fuselage volume constraint

        outputs["optimization:constraints:geometry:fuselage:volume"] = V_cnstr

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        propulsion_id_list = self.options["propulsion_id_list"]
        V_bat = sum(
            inputs["data:propulsion:%s:battery:volume" % propulsion_id]
            for propulsion_id in propulsion_id_list
        )
        V_fus = inputs["data:geometry:fuselage:volume:mid"]
        V_pay = inputs["mission:sizing:payload:volume"]
        V_req = V_pay + V_bat

        partials[
            "optimization:constraints:geometry:fuselage:volume", "data:geometry:fuselage:volume:mid"
        ] = 1 / V_req
        partials[
            "optimization:constraints:geometry:fuselage:volume", "mission:sizing:payload:volume"
        ] = -V_fus / V_req**2

        for propulsion_id in propulsion_id_list:
            partials[
                "optimization:constraints:geometry:fuselage:volume",
                "data:propulsion:%s:battery:volume" % propulsion_id,
            ] = -V_fus / V_req**2
