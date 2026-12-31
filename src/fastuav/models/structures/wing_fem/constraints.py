"""
Geometrical constraints of the tapered tube spar of the FEM wing.

The diameters and the wall thicknesses vary linearly along the span, as the wing thickness
does: a constraint met at the root and at the tip is met everywhere.
"""

import numpy as np
import openmdao.api as om


class SparRootDiameterConstraint(om.ExplicitComponent):
    """
    Constraint on the spar diameter at the root: the tube has to fit in the wing.
    """

    def setup(self):
        self.add_input("data:geometry:wing:root:thickness", val=np.nan, units="m")
        self.add_input("data:structures:wing:spar:diameter:outer:root", val=np.nan, units="m")
        self.add_output("optimization:constraints:structures:wing:spar:diameter:root", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        t_wing = inputs["data:geometry:wing:root:thickness"]
        d_out = inputs["data:structures:wing:spar:diameter:outer:root"]

        outputs["optimization:constraints:structures:wing:spar:diameter:root"] = (
            t_wing - d_out
        ) / d_out

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        t_wing = inputs["data:geometry:wing:root:thickness"]
        d_out = inputs["data:structures:wing:spar:diameter:outer:root"]

        partials[
            "optimization:constraints:structures:wing:spar:diameter:root",
            "data:geometry:wing:root:thickness",
        ] = 1.0 / d_out
        partials[
            "optimization:constraints:structures:wing:spar:diameter:root",
            "data:structures:wing:spar:diameter:outer:root",
        ] = -t_wing / d_out**2


class SparTipDiameterConstraint(om.ExplicitComponent):
    """
    Constraint on the spar diameter at the tip: the tube has to fit in the wing.
    """

    def setup(self):
        self.add_input("data:geometry:wing:tip:thickness", val=np.nan, units="m")
        self.add_input("data:structures:wing:spar:diameter:outer:tip", val=np.nan, units="m")
        self.add_output("optimization:constraints:structures:wing:spar:diameter:tip", units=None)

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        t_wing = inputs["data:geometry:wing:tip:thickness"]
        d_out = inputs["data:structures:wing:spar:diameter:outer:tip"]

        outputs["optimization:constraints:structures:wing:spar:diameter:tip"] = (
            t_wing - d_out
        ) / d_out

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        t_wing = inputs["data:geometry:wing:tip:thickness"]
        d_out = inputs["data:structures:wing:spar:diameter:outer:tip"]

        partials[
            "optimization:constraints:structures:wing:spar:diameter:tip",
            "data:geometry:wing:tip:thickness",
        ] = 1.0 / d_out
        partials[
            "optimization:constraints:structures:wing:spar:diameter:tip",
            "data:structures:wing:spar:diameter:outer:tip",
        ] = -t_wing / d_out**2


class SparRootWallThicknessConstraint(om.ExplicitComponent):
    """
    Constraint on the spar wall at the root: it cannot be thicker than the outer radius.
    """

    def setup(self):
        self.add_input("data:structures:wing:spar:diameter:outer:root", val=np.nan, units="m")
        self.add_input("data:structures:wing:spar:wall:thickness:root", val=np.nan, units="m")
        self.add_output(
            "optimization:constraints:structures:wing:spar:wall:thickness:root", units=None
        )

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        d_out = inputs["data:structures:wing:spar:diameter:outer:root"]
        t_wall = inputs["data:structures:wing:spar:wall:thickness:root"]

        outputs["optimization:constraints:structures:wing:spar:wall:thickness:root"] = (
            d_out / 2.0 - t_wall
        ) / t_wall

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        d_out = inputs["data:structures:wing:spar:diameter:outer:root"]
        t_wall = inputs["data:structures:wing:spar:wall:thickness:root"]

        partials[
            "optimization:constraints:structures:wing:spar:wall:thickness:root",
            "data:structures:wing:spar:diameter:outer:root",
        ] = 1.0 / (2.0 * t_wall)
        partials[
            "optimization:constraints:structures:wing:spar:wall:thickness:root",
            "data:structures:wing:spar:wall:thickness:root",
        ] = -d_out / (2.0 * t_wall**2)


class SparTipWallThicknessConstraint(om.ExplicitComponent):
    """
    Constraint on the spar wall at the tip: it cannot be thicker than the outer radius.
    """

    def setup(self):
        self.add_input("data:structures:wing:spar:diameter:outer:tip", val=np.nan, units="m")
        self.add_input("data:structures:wing:spar:wall:thickness:tip", val=np.nan, units="m")
        self.add_output(
            "optimization:constraints:structures:wing:spar:wall:thickness:tip", units=None
        )

    def setup_partials(self):
        self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs):
        d_out = inputs["data:structures:wing:spar:diameter:outer:tip"]
        t_wall = inputs["data:structures:wing:spar:wall:thickness:tip"]

        outputs["optimization:constraints:structures:wing:spar:wall:thickness:tip"] = (
            d_out / 2.0 - t_wall
        ) / t_wall

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        d_out = inputs["data:structures:wing:spar:diameter:outer:tip"]
        t_wall = inputs["data:structures:wing:spar:wall:thickness:tip"]

        partials[
            "optimization:constraints:structures:wing:spar:wall:thickness:tip",
            "data:structures:wing:spar:diameter:outer:tip",
        ] = 1.0 / (2.0 * t_wall)
        partials[
            "optimization:constraints:structures:wing:spar:wall:thickness:tip",
            "data:structures:wing:spar:wall:thickness:tip",
        ] = -d_out / (2.0 * t_wall**2)
