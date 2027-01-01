#  This file is part of FAST-OAD_CS23 : A framework for rapid Overall Aircraft Design
#  Copyright (C) 2025  ONERA & ISAE-SUPAERO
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

# Discretization
POLAR_POINT_COUNT = 150
SPAN_MESH_POINT = 50
MACH_NB_PTS = 5

# Airfoil polar computation
ALPHA_STEP = 0.5
DEFAULT_INPUT_AOA = 10.0  # only one value given since calculation is done by default around 0.0!
DEFAULT_2D_CL_MAX = 1.9
DEFAULT_2D_CL_MIN = -1.7
_DEFAULT_AIRFOIL_FILE = "naca23012.af"

# Lift coefficients on which the profile drag of the wing is fitted
PROFILE_DRAG_FIT_LIFT = np.linspace(0.0, 1.0, 21)

# Gap between the fitted parabola and the polar above which a warning is given
PROFILE_DRAG_FIT_ERROR_MAX = 0.15

# Fall of the lift coefficient below its maximum from which an airfoil is stalled
STALL_LIFT_DROP = 0.05

OPTION_ALPHA_START = "alpha_start"
OPTION_ALPHA_END = "alpha_end"
OPTION_COMP_NEG_AIR_SYM = "activate_negative_angle"
