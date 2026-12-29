"""
Flat 4-node shell element (membrane + Mindlin-Reissner plate) for the wingbox.

Formulation
-----------
Each node carries 6 DOF ``[u, v, w, theta_x, theta_y, theta_z]`` in the global
frame. The element is flat: it is built in a local frame (origin at node 0,
local z = element normal), where the membrane and bending responses uncouple:

* **Membrane** -- bilinear Q4 plane-stress, 2x2 Gauss with the shear strain taken
  at the centroid, so that a slender web bends in its plane without locking
  (DOFs u, v).
* **Bending + shear** -- Q4 Mindlin-Reissner plate with **selective reduced
  integration** (2x2 Gauss on bending, 1-point on transverse shear) to avoid
  shear locking for thin panels (DOFs w, theta_x, theta_y).
* **Drilling** -- a penalty ties the local theta_z to the in-plane rotation
  ``(dv/dx - du/dy) / 2`` of the membrane: it stabilises the assembled system
  without resisting a rigid rotation.

This selective-reduced-integration element is a standard, robust, locking-free
flat shell; it is used here in place of the MITC4 assumed-strain element named
in the plan because it is materially simpler to implement correctly and
validate, and is fully adequate for the spanwise-bending stress objective.

Sign convention (local plate): a normal fibre rotates by ``theta_x`` about x and
``theta_y`` about y, giving curvatures
``kx = d(theta_y)/dx``, ``ky = -d(theta_x)/dy``,
``kxy = d(theta_y)/dy - d(theta_x)/dx`` and transverse shears
``gxz = dw/dx + theta_y``, ``gyz = dw/dy - theta_x``.
"""

from __future__ import annotations

import numpy as np

# Per-node DOF order in the local/global element vector.
DOF_PER_NODE = 6
_GAUSS2 = np.array([-1.0, 1.0]) / np.sqrt(3.0)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def quad_local_frame(coords):
    """
    Local orthonormal triads and in-plane 2D coordinates of the quads.

    ``coords`` is (n, 4, 3) global node coordinates. Returns ``(R, xy)`` where
    ``R`` (n, 3, 3) has the local x, y, z axes as rows (local = R @ global) and
    ``xy`` (n, 4, 2) are the node coordinates projected into the local plane
    (local z dropped; the quads are treated as flat).
    """
    coords = np.asarray(coords)
    # Local x along edge 0->1; normal from the two diagonals.
    ex = coords[:, 1] - coords[:, 0]
    ex = ex / np.sqrt(np.sum(ex**2, axis=1, keepdims=True))
    n = np.cross(coords[:, 2] - coords[:, 0], coords[:, 3] - coords[:, 1])
    ez = n / np.sqrt(np.sum(n**2, axis=1, keepdims=True))
    ey = np.cross(ez, ex)
    R = np.stack([ex, ey, ez], axis=1)
    xy = (coords - coords[:, :1]) @ np.swapaxes(R[:, :2], 1, 2)
    return R, xy


def _shape_q4(xi, eta):
    """Bilinear shape functions and natural-coord derivatives at (xi, eta)."""
    s = np.array([-1.0, 1.0, 1.0, -1.0])
    t = np.array([-1.0, -1.0, 1.0, 1.0])
    N = 0.25 * (1 + s * xi) * (1 + t * eta)
    dN_dxi = 0.25 * s * (1 + t * eta)
    dN_deta = 0.25 * t * (1 + s * xi)
    return N, dN_dxi, dN_deta


def _jacobian(xy, dN_dxi, dN_deta):
    """Shape function derivatives (n, 4) in the local plane and determinants (n,)."""
    J = np.stack([dN_dxi @ xy, dN_deta @ xy], axis=1)
    detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    dN_dx = (J[:, 1, 1, None] * dN_dxi - J[:, 0, 1, None] * dN_deta) / detJ[:, None]
    dN_dy = (J[:, 0, 0, None] * dN_deta - J[:, 1, 0, None] * dN_dxi) / detJ[:, None]
    return dN_dx, dN_dy, detJ


# ---------------------------------------------------------------------------
# Local stiffness blocks
# ---------------------------------------------------------------------------


def _membrane_stiffness(xy, E, nu, t):
    """
    (n, 8, 8) plane-stress membrane stiffness (DOF order per node: u, v), selective
    reduced integration (2x2 direct strains, shear strain of the centroid).
    """
    D = (
        E
        / (1.0 - nu**2)
        * np.array(
            [
                [1.0, nu, 0.0],
                [nu, 1.0, 0.0],
                [0.0, 0.0, 0.5 * (1.0 - nu)],
            ]
        )
    )
    dtype = np.result_type(xy, E, nu, t, float)
    K = np.zeros((len(xy), 8, 8), dtype=dtype)
    _, dxi0, deta0 = _shape_q4(0.0, 0.0)
    dNx0, dNy0, _ = _jacobian(xy, dxi0, deta0)
    for xi in _GAUSS2:
        for eta in _GAUSS2:
            _, dxi, deta = _shape_q4(xi, eta)
            dNx, dNy, detJ = _jacobian(xy, dxi, deta)
            B = np.zeros((len(xy), 3, 8), dtype=dtype)
            B[:, 0, 0::2] = dNx
            B[:, 1, 1::2] = dNy
            B[:, 2, 0::2] = dNy0
            B[:, 2, 1::2] = dNx0
            K += (t * detJ)[:, None, None] * (np.swapaxes(B, 1, 2) @ D @ B)
    return K


def _plate_stiffness(xy, E, nu, t, kappa=5.0 / 6.0):
    """
    (n, 12, 12) Mindlin plate stiffness (DOF order per node: w, theta_x, theta_y),
    selective reduced integration (2x2 bending, 1-point shear).
    """
    # Per unit thickness**3 (bending) and thickness (shear): t varies per element.
    Db = (E / (12.0 * (1.0 - nu**2))) * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ]
    )
    G = E / (2.0 * (1.0 + nu))

    dtype = np.result_type(xy, E, nu, t, float)
    K = np.zeros((len(xy), 12, 12), dtype=dtype)

    def B_bending(dNx, dNy):
        B = np.zeros((len(xy), 3, 12), dtype=dtype)
        # kx = d(theta_y)/dx ; theta_y is local DOF index 2 within node block
        B[:, 0, 2::3] = dNx
        # ky = -d(theta_x)/dy ; theta_x is index 1
        B[:, 1, 1::3] = -dNy
        # kxy = d(theta_y)/dy - d(theta_x)/dx
        B[:, 2, 2::3] = dNy
        B[:, 2, 1::3] = -dNx
        return B

    def B_shear(N, dNx, dNy):
        B = np.zeros((len(xy), 2, 12), dtype=dtype)
        # gxz = dw/dx + theta_y ; w index 0, theta_y index 2
        B[:, 0, 0::3] = dNx
        B[:, 0, 2::3] = N
        # gyz = dw/dy - theta_x ; theta_x index 1
        B[:, 1, 0::3] = dNy
        B[:, 1, 1::3] = -N
        return B

    # Bending: full 2x2 Gauss.
    for xi in _GAUSS2:
        for eta in _GAUSS2:
            _, dxi, deta = _shape_q4(xi, eta)
            dNx, dNy, detJ = _jacobian(xy, dxi, deta)
            Bb = B_bending(dNx, dNy)
            K += (t**3 * detJ)[:, None, None] * (np.swapaxes(Bb, 1, 2) @ Db @ Bb)

    # Shear: 1-point (reduced) at the centroid, weight 4.
    N0, dxi0, deta0 = _shape_q4(0.0, 0.0)
    dNx0, dNy0, detJ0 = _jacobian(xy, dxi0, deta0)
    Bs = B_shear(N0, dNx0, dNy0)
    # Residual bending flexibility (MacNeal, 1978): the element has no S-shaped bending, and
    # would hold it by its transverse shear, far too stiff in a thin panel of one element.
    sides = 2.0 * np.stack([dxi0 @ xy[:, :, 0].T, deta0 @ xy[:, :, 1].T], axis=1)
    Ds = 1.0 / (1.0 / (kappa * G * t[:, None]) + sides**2 / (E / (1.0 - nu**2) * t[:, None] ** 3))
    K += (4.0 * detJ0)[:, None, None] * (np.swapaxes(Bs, 1, 2) @ (Ds[:, :, None] * Bs))
    return K


def _drilling_stiffness(xy, E, nu, t, stabilisation=1.0e-3):
    """
    (n, 24, 24) penalty ``G t (theta_z - (dv/dx - du/dy) / 2)**2`` (all the local DOFs).

    One point is enough and does not lock. A small share on 2x2 points removes the
    two linear theta_z modes that the centroid does not see.
    """
    G = E / (2.0 * (1.0 + nu))
    points = [(0.0, 0.0, 4.0)] + [(xi, eta, stabilisation) for xi in _GAUSS2 for eta in _GAUSS2]
    dtype = np.result_type(xy, E, nu, t, float)
    K = np.zeros((len(xy), 24, 24), dtype=dtype)
    for xi, eta, weight in points:
        N, dxi, deta = _shape_q4(xi, eta)
        dNx, dNy, detJ = _jacobian(xy, dxi, deta)
        B = np.zeros((len(xy), 1, 24), dtype=dtype)
        B[:, 0, 0::6] = 0.5 * dNy
        B[:, 0, 1::6] = -0.5 * dNx
        B[:, 0, 5::6] = N
        K += (weight * G * t * detJ)[:, None, None] * (np.swapaxes(B, 1, 2) @ B)
    return K


def _transformation(R):
    """(n, 24, 24) global-to-local transformations, block-diagonal in ``R``."""
    T = np.zeros((len(R), 24, 24), dtype=R.dtype)
    for b in range(8):  # 8 triads (2 per node)
        T[:, 3 * b : 3 * b + 3, 3 * b : 3 * b + 3] = R
    return T


def shell_stiffness(coords, E, nu, t):
    """
    **Global** stiffness of flat shell quads and their transformations.

    The elements are computed together: one call for all the panels of a kind is
    much faster than one call per panel.

    Parameters
    ----------
    coords : (n, 4, 3) global node coordinates.
    E, nu : Young's modulus [Pa], Poisson ratio [-].
    t : (n,) thicknesses [m].

    Returns
    -------
    K_glob : (n, 24, 24) stiffness in global DOFs, node-major order
             ``[u, v, w, theta_x, theta_y, theta_z] x 4``.
    R : (n, 3, 3) local frames (rows = local axes in global coords).
    """
    R, xy = quad_local_frame(coords)
    Km = _membrane_stiffness(xy, E, nu, t)
    Kp = _plate_stiffness(xy, E, nu, t)

    K_loc = _drilling_stiffness(xy, E, nu, t)
    # Scatter membrane (u,v -> local indices 0,1 of each node block).
    m_idx = np.array([0, 1, 6, 7, 12, 13, 18, 19])
    p_idx = np.array([2, 3, 4, 8, 9, 10, 14, 15, 16, 20, 21, 22])
    K_loc[:, m_idx[:, None], m_idx] += Km
    K_loc[:, p_idx[:, None], p_idx] += Kp

    # Transform local -> global. T maps global DOFs to local (loc = T @ glob),
    # so K_glob = T^T K_loc T with T block-diagonal in R.
    T = _transformation(R)
    K_glob = np.swapaxes(T, 1, 2) @ K_loc @ T
    return K_glob, R


def membrane_stress(coords, E, nu, t, u_elem_global):
    """
    Membrane + bending outer-fibre stresses at the element centroids.

    Returns ``(sigma_local, svm_top, svm_bot)`` where ``sigma_local`` (n, 3) are
    the centroid membrane stresses ``[sx, sy, txy]`` in the local frames and
    ``svm_top/bot`` (n,) are von Mises stresses on the two surfaces (membrane +/-
    bending). ``u_elem_global`` (n, 24) are the element nodal DOFs, ``coords``
    and ``t`` are as in :func:`shell_stiffness`.
    """
    R, xy = quad_local_frame(coords)
    u_loc = (_transformation(R) @ np.asarray(u_elem_global)[:, :, None])[:, :, 0]

    u_mem = u_loc[:, [0, 1, 6, 7, 12, 13, 18, 19]]
    u_pl = u_loc[:, [2, 3, 4, 8, 9, 10, 14, 15, 16, 20, 21, 22]]

    Dm = (
        E / (1.0 - nu**2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    )

    _, dxi, deta = _shape_q4(0.0, 0.0)
    dNx, dNy, _ = _jacobian(xy, dxi, deta)
    Bm = np.zeros((len(xy), 3, 8), dtype=dNx.dtype)
    Bm[:, 0, 0::2] = dNx
    Bm[:, 1, 1::2] = dNy
    Bm[:, 2, 0::2] = dNy
    Bm[:, 2, 1::2] = dNx
    sigma_m = (Dm @ Bm @ u_mem[:, :, None])[:, :, 0]

    Db = (E / (1.0 - nu**2)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]]
    )
    Bb = np.zeros((len(xy), 3, 12), dtype=dNx.dtype)
    Bb[:, 0, 2::3] = dNx
    Bb[:, 1, 1::3] = -dNy
    Bb[:, 2, 2::3] = dNy
    Bb[:, 2, 1::3] = -dNx
    sigma_b = (t / 2.0)[:, None] * (Db @ Bb @ u_pl[:, :, None])[:, :, 0]  # outer fibre

    def vm(s):
        return np.sqrt(s[:, 0] ** 2 - s[:, 0] * s[:, 1] + s[:, 1] ** 2 + 3.0 * s[:, 2] ** 2)

    return sigma_m, vm(sigma_m + sigma_b), vm(sigma_m - sigma_b)
