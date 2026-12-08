"""Modal DG element matrices on a rectangle with a tensor-product Legendre basis.

Mass, stiffness, trace (restriction) and lift operators used by the HN-closure DG solver
(bte_hnc_path_dg_2d.py) and by the DG1 discrete-velocity timing run (time_dvm_dg1.py).
"""
import numpy as np
from dataclasses import dataclass

# ============================================================
# 1) 1D Legendre analytic matrices (NO quadrature)
# ============================================================

def legendre_mass_1d(p: int) -> np.ndarray:
    """
    M_ij = ∫_{-1}^1 P_i(x) P_j(x) dx = 2/(2i+1) δ_ij
    """
    M = np.zeros((p + 1, p + 1))
    for i in range(p + 1):
        M[i, i] = 2.0 / (2 * i + 1)
    return M

def legendre_dmass_1d(p: int) -> np.ndarray:
    """
    S_ij = ∫_{-1}^1 P_i'(x) P_j(x) dx

    Analytic identity:
      S_ij = 2  if i > j and (i + j) is odd
           = 0  otherwise
    """
    S = np.zeros((p + 1, p + 1))
    for i in range(p + 1):
        for j in range(p + 1):
            if i > j and ((i + j) % 2 == 1):
                S[i, j] = 2.0
    return S

def legendre_endpoint_values(p: int, sign: int) -> np.ndarray:
    """
    e_i = P_i(±1). For Legendre:
      P_i(1) = 1
      P_i(-1) = (-1)^i
    sign = +1 -> x=+1
    sign = -1 -> x=-1
    """
    if sign not in (-1, +1):
        raise ValueError("sign must be ±1")
    if sign == +1:
        return np.ones(p + 1, dtype=float)
    return np.array([(-1.0) ** i for i in range(p + 1)], dtype=float)

# ============================================================
# 2) Element matrices on a physical rectangle, tensor-product basis
#    Faces use trace (restriction) and lift operators.
# ============================================================

@dataclass
class ElementMatrices:
    # volume
    M: np.ndarray     # Nloc x Nloc
    Gx: np.ndarray    # Nloc x Nloc  (∫ (∂x test) * trial )
    Gy: np.ndarray    # Nloc x Nloc
    # 1D mass in transverse directions (for exact face integration)
    Mx: np.ndarray    # (px+1)x(px+1)
    My: np.ndarray    # (py+1)x(py+1)
    # trace operators:
    # vertical faces: map vol coeffs (Nloc) -> y-face coeffs (py+1)
    Rx_minus: np.ndarray  # (py+1) x Nloc
    Rx_plus:  np.ndarray  # (py+1) x Nloc
    # horizontal faces: map vol coeffs (Nloc) -> x-face coeffs (px+1)
    Ry_minus: np.ndarray  # (px+1) x Nloc
    Ry_plus:  np.ndarray  # (px+1) x Nloc
    # lifted (test) operators:
    # map face coeffs -> volume test residual (Nloc)
    Lx_minus: np.ndarray  # Nloc x (py+1)
    Lx_plus:  np.ndarray  # Nloc x (py+1)
    Ly_minus: np.ndarray  # Nloc x (px+1)
    Ly_plus:  np.ndarray  # Nloc x (px+1)

def build_element_matrices(px: int, py: int, hx: float, hy: float) -> ElementMatrices:
    """
    Basis: φ_{i,j}(ξ,η) = P_i(ξ) P_j(η), i=0..px, j=0..py on reference [-1,1]^2
    Map: x = x_c + (hx/2) ξ, y = y_c + (hy/2) η

    Volume (exact):
      M  = (hx*hy/4) (Mx ⊗ My)
      Gx = (hy/2)    (Sx ⊗ My)   for ∫ (∂x v) u dA
      Gy = (hx/2)    (Mx ⊗ Sy)

    Faces (exact, modal, no quadrature):
      For vertical face ξ=±1, restriction:
         u_face_y(j) = Σ_i u_{i,j} P_i(±1)
      So Rx± is (py+1)xNloc.
      Face integration uses My (in η) with weight hy/2.

      Lift operator for test:
         ∫_{face} v(±1,η) f(η) ds = (hy/2) (Rx± v)^T My f
      Thus Lx± = Rx±^T * (hy/2) * My  maps face coeffs to volume residual.

      Analogous for horizontal faces with Mx and hx/2.
    """
    Mx = legendre_mass_1d(px)
    My = legendre_mass_1d(py)
    Sx = legendre_dmass_1d(px)
    Sy = legendre_dmass_1d(py)

    Nloc = (px + 1) * (py + 1)

    # ordering consistent with kron(Mx,My): idx(i,j) = i*(py+1) + j (y fastest)
    def idx(i: int, j: int) -> int:
        return i * (py + 1) + j

    exm = legendre_endpoint_values(px, -1)
    exp = legendre_endpoint_values(px, +1)
    eym = legendre_endpoint_values(py, -1)
    eyp = legendre_endpoint_values(py, +1)

    # Restriction matrices
    Rx_minus = np.zeros((py + 1, Nloc), dtype=float)
    Rx_plus  = np.zeros((py + 1, Nloc), dtype=float)
    for j in range(py + 1):
        for i in range(px + 1):
            Rx_minus[j, idx(i, j)] = exm[i]
            Rx_plus[j,  idx(i, j)] = exp[i]

    Ry_minus = np.zeros((px + 1, Nloc), dtype=float)
    Ry_plus  = np.zeros((px + 1, Nloc), dtype=float)
    for i in range(px + 1):
        for j in range(py + 1):
            Ry_minus[i, idx(i, j)] = eym[j]
            Ry_plus[i,  idx(i, j)] = eyp[j]

    # Volume matrices (exact)
    M  = (hx * hy / 4.0) * np.kron(Mx, My)
    Gx = (hy / 2.0)      * np.kron(Sx, My)
    Gy = (hx / 2.0)      * np.kron(Mx, Sy)

    # Lift operators (exact face integration)
    Wx = (hy / 2.0) * My   # vertical faces integrate over η
    Wy = (hx / 2.0) * Mx   # horizontal faces integrate over ξ

    Lx_minus = Rx_minus.T @ Wx
    Lx_plus  = Rx_plus.T  @ Wx
    Ly_minus = Ry_minus.T @ Wy
    Ly_plus  = Ry_plus.T  @ Wy

    return ElementMatrices(
        M=M, Gx=Gx, Gy=Gy,
        Mx=Mx, My=My,
        Rx_minus=Rx_minus, Rx_plus=Rx_plus,
        Ry_minus=Ry_minus, Ry_plus=Ry_plus,
        Lx_minus=Lx_minus, Lx_plus=Lx_plus,
        Ly_minus=Ly_minus, Ly_plus=Ly_plus
    )
