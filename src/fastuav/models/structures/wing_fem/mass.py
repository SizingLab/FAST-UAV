"""
Mass of the FEM wing: the sized box and the covering of the leading and trailing edges.
"""

import numpy as np
import openmdao.api as om


class WingEdgesMass(om.ExplicitComponent):
    """
    Mass of the covering of the leading and trailing edges, outside the box.
    """

    def initialize(self):
        self.options.declare(
            "box_chord_ratio", types=float, default=0.5, desc="Chord fraction covered by the box."
        )

    def setup(self):
        self.add_input("data:geometry:wing:surface", val=np.nan, units="m**2")
        self.add_input("data:weight:airframe:wing:skin:density", val=np.nan, units="kg/m**2")
        self.add_output("data:weight:airframe:wing:edges:mass", units="kg", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        S_w = inputs["data:geometry:wing:surface"]
        rho_skin = inputs["data:weight:airframe:wing:skin:density"]
        edges_ratio = 1.0 - self.options["box_chord_ratio"]

        # Upper and lower surfaces
        outputs["data:weight:airframe:wing:edges:mass"] = 2.0 * edges_ratio * S_w * rho_skin

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        S_w = inputs["data:geometry:wing:surface"]
        rho_skin = inputs["data:weight:airframe:wing:skin:density"]
        edges_ratio = 1.0 - self.options["box_chord_ratio"]

        partials["data:weight:airframe:wing:edges:mass", "data:geometry:wing:surface"] = (
            2.0 * edges_ratio * rho_skin
        )
        partials[
            "data:weight:airframe:wing:edges:mass", "data:weight:airframe:wing:skin:density"
        ] = 2.0 * edges_ratio * S_w


class WingMass(om.ExplicitComponent):
    """
    Total mass of the FEM wing.
    """

    def setup(self):
        self.add_input("data:weight:airframe:wing:box:mass", val=np.nan, units="kg")
        self.add_input("data:weight:airframe:wing:edges:mass", val=np.nan, units="kg")
        self.add_output("data:weight:airframe:wing:mass", units="kg", lower=0.0)

    def setup_partials(self):
        self.declare_partials("*", "*", val=1.0)

    def compute(self, inputs, outputs):
        m_box = inputs["data:weight:airframe:wing:box:mass"]
        m_edges = inputs["data:weight:airframe:wing:edges:mass"]

        outputs["data:weight:airframe:wing:mass"] = m_box + m_edges
