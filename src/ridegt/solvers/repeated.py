"""Module 2A Solvers: Infinitely Repeated Game Geometry, Security Bounds, and Folk Theorem Polygon."""

from __future__ import annotations
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional


@dataclass
class SecurityBounds:
    """Security floors for Player A and Player B."""
    pure_m_A: float          # m_A = min_{a_B} max_{a_A} u_A(a_A, a_B)
    pure_m_B: float          # m_B = min_{a_A} max_{a_B} u_B(a_A, a_B)
    mixed_mu_A: float        # mu_A = min_{alpha_B} max_{a_A} E[u_A] <= m_A
    mixed_mu_B: float        # mu_B = min_{alpha_A} max_{a_B} E[u_B] <= m_B
    punisher_strat_A: np.ndarray  # Player B's mixed strategy holding Player A to mu_A
    punisher_strat_B: np.ndarray  # Player A's mixed strategy holding Player B to mu_B


@dataclass
class FolkTheoremGeometry:
    """Geometric regions V and V* for the infinitely repeated game."""
    pure_payoffs: List[Tuple[float, float]] # All m x n pure outcome payoff pairs
    feasible_hull_vertices: np.ndarray     # Convex hull vertices of V
    individually_rational_vertices: np.ndarray # Vertices of green region V* (clipped by v_i >= mu_i)
    security_bounds: SecurityBounds
    stage_nash_payoffs: List[Tuple[float, float]] # Stage NE payoffs for Nash reversion


def compute_pure_minmax(A: np.ndarray, B: np.ndarray) -> Tuple[float, float]:
    """Compute pure minmax security levels (Equation 8).

    m_A = min_j max_i A[i, j]
    m_B = min_i max_j B[i, j]
    """
    m_A = float(np.min(np.max(A, axis=0)))
    m_B = float(np.min(np.max(B, axis=1)))
    return m_A, m_B


def compute_mixed_minmax(A: np.ndarray, B: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Compute mixed minmax security levels via Linear Programming (Equation 8).

    For Player A:
      mu_A = min_{alpha_B, v} v
      s.t. sum_l alpha_{B, l} * A[k, l] <= v   for all k = 0...m-1
           sum_l alpha_{B, l} = 1, alpha_B >= 0

    For Player B:
      mu_B = min_{alpha_A, w} w
      s.t. sum_k alpha_{A, k} * B[k, l] <= w   for all l = 0...n-1
           sum_k alpha_{A, k} = 1, alpha_A >= 0
    """
    m, n = A.shape

    # 1. Player A's mixed minmax floor mu_A: punisher is Player B (size n + 1: [alpha_0...alpha_{n-1}, v])
    c_A = np.zeros(n + 1)
    c_A[-1] = 1.0  # minimize v

    # Constraints: sum_l alpha_l * A[k, l] - v <= 0
    A_ub_A = np.zeros((m, n + 1))
    b_ub_A = np.zeros(m)
    for k in range(m):
        A_ub_A[k, :n] = A[k, :]
        A_ub_A[k, -1] = -1.0

    A_eq_A = np.zeros((1, n + 1))
    A_eq_A[0, :n] = 1.0
    b_eq_A = np.array([1.0])

    bounds_A = [(0.0, 1.0) for _ in range(n)] + [(None, None)]
    res_A = linprog(c_A, A_ub=A_ub_A, b_ub=b_ub_A, A_eq=A_eq_A, b_eq=b_eq_A, bounds=bounds_A, method="highs")
    if not res_A.success:
        raise RuntimeError(f"Mixed minmax LP failed for Player A: {res_A.message}")

    punisher_B = res_A.x[:n]
    mu_A = float(res_A.x[-1])

    # 2. Player B's mixed minmax floor mu_B: punisher is Player A (size m + 1: [beta_0...beta_{m-1}, w])
    c_B = np.zeros(m + 1)
    c_B[-1] = 1.0  # minimize w

    # Constraints: sum_k beta_k * B[k, l] - w <= 0
    A_ub_B = np.zeros((n, m + 1))
    b_ub_B = np.zeros(n)
    for l in range(n):
        A_ub_B[l, :m] = B[:, l]
        A_ub_B[l, -1] = -1.0

    A_eq_B = np.zeros((1, m + 1))
    A_eq_B[0, :m] = 1.0
    b_eq_B = np.array([1.0])

    bounds_B = [(0.0, 1.0) for _ in range(m)] + [(None, None)]
    res_B = linprog(c_B, A_ub=A_ub_B, b_ub=b_ub_B, A_eq=A_eq_B, b_eq=b_eq_B, bounds=bounds_B, method="highs")
    if not res_B.success:
        raise RuntimeError(f"Mixed minmax LP failed for Player B: {res_B.message}")

    punisher_A = res_B.x[:m]
    mu_B = float(res_B.x[-1])

    return mu_A, mu_B, punisher_B, punisher_A


def _clip_polygon_with_halfplane(
    polygon_pts: np.ndarray,
    normal: np.ndarray,
    d: float,
) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping against half-plane normal . x >= d."""
    if len(polygon_pts) == 0:
        return np.zeros((0, 2))

    def inside(p: np.ndarray) -> bool:
        return float(np.dot(normal, p)) >= d - 1e-9

    def intersection(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        d1 = np.dot(normal, p1) - d
        d2 = np.dot(normal, p2) - d
        t = d1 / (d1 - d2)
        return p1 + t * (p2 - p1)

    clipped = []
    num_pts = len(polygon_pts)
    for i in range(num_pts):
        curr_p = polygon_pts[i]
        prev_p = polygon_pts[(i - 1 + num_pts) % num_pts]

        if inside(curr_p):
            if not inside(prev_p):
                clipped.append(intersection(prev_p, curr_p))
            clipped.append(curr_p)
        elif inside(prev_p):
            clipped.append(intersection(prev_p, curr_p))

    return np.array(clipped) if clipped else np.zeros((0, 2))


def _compute_2d_convex_hull(points: np.ndarray) -> np.ndarray:
    """Safely compute 2D convex hull vertices, handling degenerate/collinear points without QhullError."""
    if len(points) == 0:
        return np.zeros((0, 2))
    # Deduplicate points up to numerical tolerance
    unique_pts = np.unique(np.round(points, decimals=6), axis=0)
    if len(unique_pts) < 3:
        return unique_pts

    # Check linear rank (span dimension)
    diff = unique_pts - unique_pts[0]
    rank = np.linalg.matrix_rank(diff, tol=1e-5)
    if rank < 2:
        # Collinear: return endpoints
        proj = np.dot(diff, diff[np.argmax(np.linalg.norm(diff, axis=1))])
        order = np.argsort(proj)
        return unique_pts[order[[0, -1]]]

    try:
        hull = ConvexHull(unique_pts)
        return unique_pts[hull.vertices]
    except Exception:
        return unique_pts


def compute_folk_theorem_geometry(
    A: np.ndarray,
    B: np.ndarray,
    stage_nash_payoffs: Optional[List[Tuple[float, float]]] = None,
) -> FolkTheoremGeometry:
    """Compute the Feasible Set V and Individually Rational Set V* for repeated game G^inf(delta)."""
    m, n = A.shape
    pts = []
    for i in range(m):
        for j in range(n):
            pts.append((float(A[i, j]), float(B[i, j])))

    unique_pts = np.unique(np.array(pts), axis=0)

    # Convex hull of V
    feasible_hull = _compute_2d_convex_hull(unique_pts)

    # Security bounds
    m_A, m_B = compute_pure_minmax(A, B)
    mu_A, mu_B, punisher_B, punisher_A = compute_mixed_minmax(A, B)

    bounds = SecurityBounds(
        pure_m_A=m_A,
        pure_m_B=m_B,
        mixed_mu_A=mu_A,
        mixed_mu_B=mu_B,
        punisher_strat_A=punisher_B,
        punisher_strat_B=punisher_A,
    )

    # Clip feasible polygon with v_A >= mu_A and v_B >= mu_B
    clipped = _clip_polygon_with_halfplane(feasible_hull, np.array([1.0, 0.0]), mu_A)
    clipped = _clip_polygon_with_halfplane(clipped, np.array([0.0, 1.0]), mu_B)

    # Re-order vertices clockwise/counter-clockwise safely
    ir_vertices = _compute_2d_convex_hull(clipped)

    return FolkTheoremGeometry(
        pure_payoffs=pts,
        feasible_hull_vertices=feasible_hull,
        individually_rational_vertices=ir_vertices,
        security_bounds=bounds,
        stage_nash_payoffs=stage_nash_payoffs or [],
    )
