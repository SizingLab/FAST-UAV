"""
Pure-NumPy finite-element cores (no OpenMDAO dependency).

* :mod:`.beam_element`  -- 2-node beam elements (2D Euler-Bernoulli, 3D frame)
                           and tube cross-section properties.
* :mod:`.shell_element` -- 4-node flat shell element (selective reduced integration).
* :mod:`.assembly`      -- generic DOF mapping, assembly, boundary conditions
                           and linear solve, shared by the beam and shell models.
* :mod:`.complex_step`  -- abs/norm/max that keep the imaginary part, so the
                           cores can be differentiated by complex step.
"""
