"""
Computes Mach number and unitary Reynolds.
"""

#  This file is part of FAST-OAD_CS23 : A framework for rapid Overall Aircraft Design
#  Copyright (C) 2022  ONERA & ISAE-SUPAERO
#  FAST is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np
import openmdao.api as om
from stdatm import AtmosphereWithPartials


class ComputeUnitReynolds(om.ExplicitComponent):
    """
    Computes the mach number and reynolds number based on inputs and the ISA model.
    """

    def initialize(self):
        self.options.declare("low_speed_aero", default=False, types=bool)

    def setup(self):
        if self.options["low_speed_aero"]:
            self.add_input("data:TLAR:v_approach", val=np.nan, units="m/s")
            self.add_output("data:aerodynamics:low_speed:mach")
            self.add_output("data:aerodynamics:low_speed:unit_reynolds", units="m**-1")
        else:
            self.add_input(
                "mission:sizing:main_route:cruise:speed:fixedwing", val=np.nan, units="m/s"
            )
            self.add_input("mission:sizing:main_route:cruise:altitude", val=np.nan, units="m")
            self.add_output("data:aerodynamics:cruise:mach")
            self.add_output("data:aerodynamics:cruise:unit_reynolds", units="m**-1")

    def setup_partials(self):
        if self.options["low_speed_aero"]:
            # Sea level: both outputs are linear in the approach speed.
            atm = AtmosphereWithPartials(0.0)
            self.declare_partials(
                "data:aerodynamics:low_speed:mach",
                "data:TLAR:v_approach",
                val=1.0 / atm.speed_of_sound,
            )
            self.declare_partials(
                "data:aerodynamics:low_speed:unit_reynolds",
                "data:TLAR:v_approach",
                val=1.0 / atm.kinematic_viscosity,
            )
        else:
            self.declare_partials("*", "*", method="exact")

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        if self.options["low_speed_aero"]:
            regime = "low_speed"
            atm = AtmosphereWithPartials(0.0)
            atm.true_airspeed = inputs["data:TLAR:v_approach"]
        else:
            regime = "cruise"
            altitude = inputs["mission:sizing:main_route:cruise:altitude"].item()
            atm = AtmosphereWithPartials(altitude, altitude_in_feet=False)
            atm.true_airspeed = inputs["mission:sizing:main_route:cruise:speed:fixedwing"]

        outputs["data:aerodynamics:%s:mach" % regime] = atm.mach
        outputs["data:aerodynamics:%s:unit_reynolds" % regime] = atm.unitary_reynolds

    def compute_partials(self, inputs, partials, discrete_inputs=None):
        if self.options["low_speed_aero"]:
            return  # constant partials, declared in setup_partials

        speed = "mission:sizing:main_route:cruise:speed:fixedwing"
        altitude = "mission:sizing:main_route:cruise:altitude"
        atm = AtmosphereWithPartials(inputs[altitude].item(), altitude_in_feet=False)
        atm.true_airspeed = inputs[speed]

        # mach = V / a
        partials["data:aerodynamics:cruise:mach", speed] = 1.0 / atm.speed_of_sound
        partials["data:aerodynamics:cruise:mach", altitude] = (
            -atm.mach / atm.speed_of_sound * atm.partial_speed_of_sound_altitude
        )

        # unit_reynolds = V / nu
        partials["data:aerodynamics:cruise:unit_reynolds", speed] = 1.0 / atm.kinematic_viscosity
        partials["data:aerodynamics:cruise:unit_reynolds", altitude] = (
            -atm.unitary_reynolds
            / atm.kinematic_viscosity
            * atm.partial_kinematic_viscosity_altitude
        )
