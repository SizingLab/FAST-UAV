"""
1D Euler-Bernoulli bending solver (pure NumPy).

This is the shared backbone for the ``tube_spar_foam`` wing model. It solves a
clamped-root cantilever under a distributed transverse load q(y), given the
*effective* bending stiffness EI(y) sampled at element midpoints. Decoupling
the solver from the section model lets the bare tube spar and the composite
tube+sandwich section reuse exactly the same (verified) FE assembly.

The element stiffness/recovery routines accept ``(E, Iy)``; we pass ``E = EI``
and ``Iy = 1`` so that ``E*Iy`` equals the supplied effective EI.
"""

from __future__ import annotations

import numpy as np

from .beam_element import BeamElement2D


def solve_bending_beam(y_nodes, EI_mid, q_nodes, element_class=BeamElement2D):
    """
    Solve K u = F for a clamped-root bending beam.

    Parameters
    ----------
    y_nodes : node coordinates root->tip, shape (n_nodes,) [m] (ascending).
    EI_mid  : effective bending stiffness at each element midpoint,
              shape (n_nodes - 1,) [N*m^2].
    q_nodes : distributed transverse load at nodes, shape (n_nodes,) [N/m].
    element_class : 2-DOF/node bending element (default BeamElement2D).

    Returns
    -------
    dict with 'u' (nodal DOFs), 'M_bending' (per-element midpoint moment [N*m]),
    and 'w_tip' (tip transverse displacement [m]).
    """
    y_nodes = np.asarray(y_nodes)
    EI_mid = np.asarray(EI_mid)
    q_nodes = np.asarray(q_nodes)
    dtype = np.result_type(y_nodes, EI_mid, q_nodes, float)

    n_nodes = y_nodes.size
    n_elem = n_nodes - 1
    dpn = element_class.dof_per_node
    n_dof = dpn * n_nodes

    K = np.zeros((n_dof, n_dof), dtype=dtype)
    F = np.zeros(n_dof, dtype=dtype)

    for e in range(n_elem):
        L = y_nodes[e + 1] - y_nodes[e]
        # E := EI_mid[e], Iy := 1  =>  E*Iy = EI_mid[e]
        K_e = element_class.stiffness_matrix(L, EI_mid[e], 0.0, 0.0, 1.0, 1.0, 0.0)
        F_e = element_class.consistent_load_vector(L, q_nodes[e], q_nodes[e + 1])
        i0, i1 = e * dpn, (e + 2) * dpn
        K[i0:i1, i0:i1] += K_e
        F[i0:i1] += F_e

    # Clamp the root node (all its DOFs).
    free = np.arange(dpn, n_dof)
    u = np.zeros(n_dof, dtype=dtype)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])

    M_bending = np.zeros(n_elem, dtype=dtype)
    for e in range(n_elem):
        L = y_nodes[e + 1] - y_nodes[e]
        i0, i1 = e * dpn, (e + 2) * dpn
        M_bending[e] = element_class.bending_moment_at_midpoint(L, EI_mid[e], 1.0, u[i0:i1])

    w_tip = u[(n_nodes - 1) * dpn]
    return {"u": u, "M_bending": M_bending, "w_tip": w_tip}
