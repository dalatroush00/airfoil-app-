"""Flow around an airfoil from a 2D panel method (linear-strength vortex panels, as in XFOIL's inviscid core).

The air is treated as having no viscosity: this gives the pressure along the surface, the lift and the
moment, and the streamlines around the airfoil, but no drag and no stall. Lift keeps growing with angle.

    sol = solve(outline_points)        # one linear solve per shape (about 160 panels)
    r = sol.at(alpha)                  # any angle is instant after that: Cp, CL, Cm, stagnation point
    lines = sol.streamlines(alpha)     # streamlines in the airfoil's own frame

Works with NumPy, or in plain Python with fewer panels and streamlines when NumPy is missing.
"""
from __future__ import annotations

import math

try:
    import numpy as np
except Exception:          # no NumPy on this device
    np = None

TWO_PI = 2 * math.pi


def available_fast() -> bool:
    return np is not None


# ---------------------------------------------------------------- geometry
def _spline_dense(pts, n_out=700):
    """Pass a smooth curve (natural cubic spline in arc length, as XFOIL does) through the points and
    return n_out points along it, bunched where the curve bends, so sparse files don't give kinks."""
    m = len(pts)
    if m < 4:
        return pts
    s = [0.0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        s.append(s[-1] + max(math.hypot(x1 - x0, y1 - y0), 1e-12))

    def second_derivs(v):
        # natural spline: tridiagonal system for the second derivatives
        a, b, c, d = [0.0] * m, [1.0] * m, [0.0] * m, [0.0] * m
        for i in range(1, m - 1):
            h0, h1 = s[i] - s[i - 1], s[i + 1] - s[i]
            a[i], b[i], c[i] = h0 / 6, (h0 + h1) / 3, h1 / 6
            d[i] = (v[i + 1] - v[i]) / h1 - (v[i] - v[i - 1]) / h0
        for i in range(1, m):
            w = a[i] / b[i - 1]
            b[i] -= w * c[i - 1]
            d[i] -= w * d[i - 1]
        out = [0.0] * m
        out[-1] = d[-1] / b[-1]
        for i in range(m - 2, -1, -1):
            out[i] = (d[i] - c[i] * out[i + 1]) / b[i]
        return out

    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = second_derivs(xs), second_derivs(ys)

    def ev(v, mv, i, t):
        h = s[i + 1] - s[i]
        A, B = (s[i + 1] - t) / h, (t - s[i]) / h
        return A * v[i] + B * v[i + 1] + ((A ** 3 - A) * mv[i] + (B ** 3 - B) * mv[i + 1]) * h * h / 6

    out, j = [], 0
    for k in range(n_out):
        t = s[-1] * k / (n_out - 1)
        while j < m - 2 and s[j + 1] < t:
            j += 1
        out.append((ev(xs, mx, j, t), ev(ys, my, j, t)))
    out[0], out[-1] = pts[0], pts[-1]
    return out


def panel_nodes(points, n_panels: int):
    """Resample an outline (any order, closed or not) to n_panels+1 nodes, clockwise:
    trailing edge -> lower surface -> leading edge -> upper surface -> trailing edge.
    Nodes are bunched at both edges (cosine spacing). n_panels is rounded up to an even number."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) > 2 and abs(pts[0][0] - pts[-1][0]) < 1e-12 and abs(pts[0][1] - pts[-1][1]) < 1e-12:
        pts = pts[:-1]
    i_le = min(range(len(pts)), key=lambda i: (pts[i][0], abs(pts[i][1])))
    i_te = max(range(len(pts)), key=lambda i: (pts[i][0] - pts[i_le][0]) ** 2 + (pts[i][1] - pts[i_le][1]) ** 2)
    if 0 < i_te < len(pts) - 1:                 # the list doesn't start at the tail: treat it as a loop
        pts = pts[i_te:] + pts[:i_te] + [pts[i_te]]
        i_le = min(range(len(pts)), key=lambda i: (pts[i][0], abs(pts[i][1])))
    if len(pts) < 300:
        pts = _spline_dense(pts)
        i_le = min(range(len(pts)), key=lambda i: (pts[i][0], abs(pts[i][1])))
    a, b = pts[:i_le + 1], pts[i_le:]           # first-to-LE and LE-to-last
    # which half is the upper surface? the one with the larger mean height
    ya = sum(p[1] for p in a) / len(a)
    yb = sum(p[1] for p in b) / len(b)
    if ya >= yb:
        upper, lower = a[::-1], b                # both run LE -> TE
    else:
        upper, lower = b, a[::-1]
    n_panels += n_panels % 2
    n_up = n_panels // 2
    n_lo = n_panels - n_up
    # close a blunt trailing edge: shift each surface towards the middle of the gap, growing from zero at
    # the nose to the full gap at the tail (changes the thickness by at most half the gap)
    mx, my = (upper[-1][0] + lower[-1][0]) / 2, (upper[-1][1] + lower[-1][1]) / 2
    x_le = upper[0][0]

    def close(side):
        ex, ey = side[-1][0] - mx, side[-1][1] - my
        span = (side[-1][0] - x_le) or 1.0
        return [(x - ex * (x - x_le) / span, y - ey * (x - x_le) / span) for x, y in side]

    upper, lower = close(upper), close(lower)

    def resample(side, n):
        s = [0.0]
        for (x0, y0), (x1, y1) in zip(side, side[1:]):
            s.append(s[-1] + math.hypot(x1 - x0, y1 - y0))
        total = s[-1]
        out, j = [], 0
        for i in range(n + 1):
            t = total * (1 - math.cos(math.pi * i / n)) / 2
            while j < len(s) - 2 and s[j + 1] < t:
                j += 1
            ds = s[j + 1] - s[j]
            f = 0.0 if ds <= 0 else min(1.0, max(0.0, (t - s[j]) / ds))
            out.append((side[j][0] + f * (side[j + 1][0] - side[j][0]),
                        side[j][1] + f * (side[j + 1][1] - side[j][1])))
        return out

    def monotone(side):
        return all(b[0] >= a[0] for a, b in zip(side, side[1:]))

    x_te = mx
    if n_up == n_lo and monotone(upper) and monotone(lower) and x_te > x_le:
        # both surfaces are y(x): sample them at the same cosine-spaced x stations, so the two sides can be
        # kept apart where a file has them touching or crossing near the tail (that breaks the solve)
        xs = [x_le + (x_te - x_le) * (1 - math.cos(math.pi * i / n_up)) / 2 for i in range(n_up + 1)]

        def y_on(side):
            out, j = [], 0
            for x in xs:
                while j < len(side) - 2 and side[j + 1][0] < x:
                    j += 1
                (x0, y0), (x1, y1) = side[j], side[j + 1]
                out.append(y0 if x1 <= x0 else y0 + (min(max(x, x0), x1) - x0) * (y1 - y0) / (x1 - x0))
            return out

        yu, yl = y_on(upper), y_on(lower)
        c = x_te - x_le
        for i, x in enumerate(xs):
            f = (x - x_le) / c
            t_min = 0.004 * min(1.0, f / 0.05) * (1 - f)      # 0.4% of the chord, easing to 0 at both ends
            if yu[i] - yl[i] < t_min:
                m = (yu[i] + yl[i]) / 2
                yu[i], yl[i] = m + t_min / 2, m - t_min / 2
        lo = list(zip(xs, yl))[::-1]
        up = list(zip(xs, yu))
        return lo + up[1:]
    lo = resample(lower, n_lo)[::-1]             # TE -> LE
    up = resample(upper, n_up)                   # LE -> TE
    return lo + up[1:]


# ---------------------------------------------------------------- influence of one panel
def _coeffs_np(px, py, x0, y0, tx, ty, L):
    """Velocity at points (px, py) from linear vortex panels with unit strength at their start (a) and end (b).
    Arrays broadcast: points along axis 0, panels along axis 1. Returns (ua, va, ub, vb) in global axes."""
    dx, dy = px - x0, py - y0
    x = dx * tx + dy * ty                        # along the panel
    y = -dx * ty + dy * tx                       # to its left (outside the airfoil)
    r1 = x * x + y * y
    r2 = (x - L) ** 2 + y * y
    dth = np.arctan2(y, x - L) - np.arctan2(y, x)
    lam = 0.5 * np.log(np.maximum(r1, 1e-30) / np.maximum(r2, 1e-30))
    iu1 = (x * dth - y * lam) / L
    iv1 = (x * lam - L + y * dth) / L
    ua_l, ub_l = (dth - iu1) / TWO_PI, iu1 / TWO_PI
    va_l, vb_l = -(lam - iv1) / TWO_PI, -iv1 / TWO_PI
    # back to global axes: local x = (tx, ty), local y = (-ty, tx)
    return (ua_l * tx - va_l * ty, ua_l * ty + va_l * tx, ub_l * tx - vb_l * ty, ub_l * ty + vb_l * tx)


def _coeffs_py(px, py, x0, y0, tx, ty, L):
    dx, dy = px - x0, py - y0
    x = dx * tx + dy * ty
    y = -dx * ty + dy * tx
    r1 = max(x * x + y * y, 1e-30)
    r2 = max((x - L) ** 2 + y * y, 1e-30)
    dth = math.atan2(y, x - L) - math.atan2(y, x)
    lam = 0.5 * math.log(r1 / r2)
    iu1 = (x * dth - y * lam) / L
    iv1 = (x * lam - L + y * dth) / L
    ua_l, ub_l = (dth - iu1) / TWO_PI, iu1 / TWO_PI
    va_l, vb_l = -(lam - iv1) / TWO_PI, -iv1 / TWO_PI
    return (ua_l * tx - va_l * ty, ua_l * ty + va_l * tx, ub_l * tx - vb_l * ty, ub_l * ty + vb_l * tx)


def _self_coeffs(tx, ty, L):
    """A panel's own effect at its midpoint, seen from outside (the angle term is +pi, the log term is 0)."""
    dth, lam, x, y = math.pi, 0.0, L / 2, 0.0
    iu1 = (x * dth - y * lam) / L
    iv1 = (x * lam - L + y * dth) / L
    ua_l, ub_l = (dth - iu1) / TWO_PI, iu1 / TWO_PI
    va_l, vb_l = -(lam - iv1) / TWO_PI, -iv1 / TWO_PI
    return (ua_l * tx - va_l * ty, ua_l * ty + va_l * tx, ub_l * tx - vb_l * ty, ub_l * ty + vb_l * tx)


def _psi_np(px, py, x0, y0, tx, ty, L):
    """Stream function at points from linear vortex panels: unit strength at the start (a) and end (b)."""
    dx, dy = px - x0, py - y0
    x = dx * tx + dy * ty
    y = -dx * ty + dy * tx
    r1 = np.sqrt(x * x + y * y)
    r2 = np.sqrt((x - L) ** 2 + y * y)
    l1, l2 = np.log(np.maximum(r1, 1e-300)), np.log(np.maximum(r2, 1e-300))
    dth = np.arctan2(y, x - L) - np.arctan2(y, x)
    i0 = x * l1 - (x - L) * l2 - L + y * dth
    i1 = x * i0 - (0.5 * r1 * r1 * l1 - 0.25 * r1 * r1 - 0.5 * r2 * r2 * l2 + 0.25 * r2 * r2)
    return (i0 - i1 / L) / TWO_PI, (i1 / L) / TWO_PI


def _psi_py(px, py, x0, y0, tx, ty, L):
    dx, dy = px - x0, py - y0
    x = dx * tx + dy * ty
    y = -dx * ty + dy * tx
    r1 = math.hypot(x, y)
    r2 = math.hypot(x - L, y)
    l1, l2 = math.log(max(r1, 1e-300)), math.log(max(r2, 1e-300))
    dth = math.atan2(y, x - L) - math.atan2(y, x)
    i0 = x * l1 - (x - L) * l2 - L + y * dth
    i1 = x * i0 - (0.5 * r1 * r1 * l1 - 0.25 * r1 * r1 - 0.5 * r2 * r2 * l2 + 0.25 * r2 * r2)
    return (i0 - i1 / L) / TWO_PI, (i1 / L) / TWO_PI



def _solve_py(A, rhs_list):
    """Gaussian elimination with partial pivoting; several right-hand sides at once."""
    n = len(A)
    M = [row[:] + [r[i] for r in rhs_list] for i, row in enumerate(A)]
    k = len(rhs_list)
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        rowc = M[c]
        for r in range(c + 1, n):
            f = M[r][c] / piv
            if f:
                rowr = M[r]
                for j in range(c, n + k):
                    rowr[j] -= f * rowc[j]
    out = []
    for q in range(k):
        x = [0.0] * n
        for r in range(n - 1, -1, -1):
            s = M[r][n + q] - sum(M[r][j] * x[j] for j in range(r + 1, n))
            x[r] = s / M[r][r]
        out.append(x)
    return out


# ---------------------------------------------------------------- the solution
class FlowSolution:
    def __init__(self, nodes):
        self.nodes = nodes
        n = len(nodes) - 1
        self.n = n
        xs, ys = [p[0] for p in nodes], [p[1] for p in nodes]
        self.L = [math.hypot(xs[j + 1] - xs[j], ys[j + 1] - ys[j]) or 1e-12 for j in range(n)]
        self.tx = [(xs[j + 1] - xs[j]) / self.L[j] for j in range(n)]
        self.ty = [(ys[j + 1] - ys[j]) / self.L[j] for j in range(n)]
        self.cx = [(xs[j] + xs[j + 1]) / 2 for j in range(n)]
        self.cy = [(ys[j] + ys[j + 1]) / 2 for j in range(n)]
        self.x_le = min(xs)
        self.chord = max(xs) - self.x_le or 1.0
        if np is not None:
            self._solve_np()
        else:
            self._solve_plain()

    # One solve, two right-hand sides: free stream along x (0°) and along y (90°). Any other angle is a mix
    # of the two. Like XFOIL, the stream function is made the same at every node (the surface is a
    # streamline), with the Kutta condition at the trailing edge, which is always sharp here.
    def _te_point(self):
        (x0, y0), (x1, y1), (xn1, yn1) = self.nodes[0], self.nodes[1], self.nodes[-2]
        d1x, d1y = x1 - x0, y1 - y0
        d2x, d2y = xn1 - x0, yn1 - y0
        l1, l2 = math.hypot(d1x, d1y) or 1e-12, math.hypot(d2x, d2y) or 1e-12
        bx, by = d1x / l1 + d2x / l2, d1y / l1 + d2y / l2
        lb = math.hypot(bx, by)
        if lb < 1e-9:                             # cusp: the two sides leave the tail along the same line
            bx, by = -d1y / l1, d1x / l1
            lb = 1.0
        bx, by = bx / lb, by / lb
        d = 0.1 * min(l1, l2)
        return x0 + d * bx, y0 + d * by, -by, bx  # point just inside the tail, and the normal to the bisector

    def _solve_np(self):
        n = self.n
        X = np.array([p[0] for p in self.nodes])
        Y = np.array([p[1] for p in self.nodes])
        x0, y0, x1, y1 = X[:-1], Y[:-1], X[1:], Y[1:]
        tx, ty, L = np.array(self.tx), np.array(self.ty), np.array(self.L)
        self._x0, self._y0, self._x1, self._y1, self._tx, self._ty, self._L = x0, y0, x1, y1, tx, ty, L
        self._cx, self._cy = np.array(self.cx), np.array(self.cy)
        pa, pb = _psi_np(X[:, None], Y[:, None], x0[None, :], y0[None, :], tx[None, :], ty[None, :], L[None, :])
        A = np.zeros((n + 2, n + 2))
        A[:n + 1, :n] += pa
        A[:n + 1, 1:n + 1] += pb
        A[:n + 1, n + 1] = -1.0                   # the unknown constant value of the stream function
        rhs = np.zeros((n + 2, 2))
        rhs[:n + 1, 0] = -Y
        rhs[:n + 1, 1] = X
        # the first and last nodes are the same point, so that row is replaced: no flow across the tail
        # bisector just inside the trailing edge
        A[n, :] = 0.0
        A[n, 0] = 1.0                             # sharp trailing edge: the air stops there ...
        rhs[n] = 0.0
        A[n + 1, n] = 1.0                         # ... on both sides (Kutta condition)
        g = np.linalg.solve(A, rhs)
        self.g0, self.g90 = g[:n + 1, 0], g[:n + 1, 1]
        self.vt0, self.vt90 = list(self.g0), list(self.g90)   # surface speed at the nodes

    def _solve_plain(self):
        n = self.n
        A = [[0.0] * (n + 2) for _ in range(n + 2)]
        r0, r90 = [0.0] * (n + 2), [0.0] * (n + 2)
        for i, (px, py) in enumerate(self.nodes):
            row = A[i]
            for j in range(n):
                pa, pb = _psi_py(px, py, self.nodes[j][0], self.nodes[j][1], self.tx[j], self.ty[j], self.L[j])
                row[j] += pa
                row[j + 1] += pb
            row[n + 1] = -1.0
            r0[i], r90[i] = -py, px
        bx, by, nbx, nby = self._te_point()
        A[n] = [0.0] * (n + 2)
        for j in range(n):
            ua, va, ub, vb = _coeffs_py(bx, by, self.nodes[j][0], self.nodes[j][1], self.tx[j], self.ty[j],
                                        self.L[j])
            A[n][j] += ua * nbx + va * nby
            A[n][j + 1] += ub * nbx + vb * nby
        r0[n], r90[n] = -nbx, -nby
        A[n + 1][0] = A[n + 1][n] = 1.0
        g0, g90 = _solve_py(A, [r0, r90])
        self.g0, self.g90 = g0[:n + 1], g90[:n + 1]
        self.vt0, self.vt90 = list(self.g0), list(self.g90)

    # ---- one angle ---------------------------------------------------------
    def at(self, alpha: float) -> dict:
        """Pressure, lift and moment at alpha degrees (free stream speed 1, chord length 1)."""
        ca, sa = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))
        n = self.n
        vt = [ca * a + sa * b for a, b in zip(self.vt0, self.vt90)]
        cp = [1 - v * v for v in vt]
        # forces from pressure: -Cp * outward normal * length, Cp averaged over each panel
        fx = fy = m = 0.0
        xq = self.x_le + 0.25 * self.chord
        for j in range(n):
            nx, ny = -self.ty[j], self.tx[j]
            cpj = (cp[j] + cp[j + 1]) / 2
            dfx, dfy = -cpj * nx * self.L[j], -cpj * ny * self.L[j]
            fx += dfx
            fy += dfy
            m += (self.cx[j] - xq) * dfy - self.cy[j] * dfx
        c = self.chord
        cl_p = (fy * ca - fx * sa) / c
        gamma = sum(self.L[j] * (vt[j] + vt[j + 1]) / 2 for j in range(n))
        cl = 2 * gamma / c                         # Kutta-Joukowski
        cm = -m / (c * c)                          # nose-up positive, about the quarter chord
        # stagnation point: where the surface speed changes sign closest to the nose
        stag, best = None, None
        for i in range(1, n - 1):
            if vt[i] * vt[i + 1] <= 0:
                (xa, ya), (xb, yb) = self.nodes[i], self.nodes[i + 1]
                d = abs(xa - self.x_le)
                if best is None or d < best:
                    f = vt[i] / (vt[i] - vt[i + 1]) if vt[i] != vt[i + 1] else 0.5
                    stag, best = (xa + f * (xb - xa), ya + f * (yb - ya)), d
        i_le = n - n // 2
        # lower surface: nodes 0 .. i_le (tail to nose); upper: i_le .. n (nose to tail)
        xl = [(self.nodes[i][0] - self.x_le) / c for i in range(i_le + 1)][::-1]
        cpl = cp[:i_le + 1][::-1]
        xu = [(self.nodes[i][0] - self.x_le) / c for i in range(i_le, n + 1)]
        cpu = cp[i_le:]
        return {"alpha": alpha, "cl": cl, "cl_pressure": cl_p, "cm": cm, "stag": stag,
                "x_upper": xu, "cp_upper": cpu, "x_lower": xl, "cp_lower": cpl, "cp_min": min(cp)}

    def zero_lift_alpha(self) -> float:
        """Angle (degrees) where the lift is zero."""
        g0 = sum(self.L[j] * (self.vt0[j] + self.vt0[j + 1]) / 2 for j in range(self.n))
        g90 = sum(self.L[j] * (self.vt90[j] + self.vt90[j + 1]) / 2 for j in range(self.n))
        return math.degrees(math.atan2(-g0, g90))

    def lift_slope(self) -> float:
        """dCL/d(alpha) per degree, at the zero-lift angle."""
        g0 = sum(self.L[j] * (self.vt0[j] + self.vt0[j + 1]) / 2 for j in range(self.n))
        g90 = sum(self.L[j] * (self.vt90[j] + self.vt90[j + 1]) / 2 for j in range(self.n))
        return 2 * math.hypot(g0, g90) / self.chord * math.pi / 180

    # ---- velocity anywhere ----------------------------------------------------
    def velocity(self, px, py, alpha: float):
        """Velocity (u, v) at points px, py (NumPy arrays, or plain lists) at alpha degrees."""
        ca, sa = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))
        if np is not None:
            g = ca * self.g0 + sa * self.g90
            ua, va, ub, vb = _coeffs_np(px[:, None], py[:, None], self._x0[None, :], self._y0[None, :],
                                        self._tx[None, :], self._ty[None, :], self._L[None, :])
            u = ca + ua @ g[:-1] + ub @ g[1:]
            v = sa + va @ g[:-1] + vb @ g[1:]
            return u, v
        g = [ca * a + sa * b for a, b in zip(self.g0, self.g90)]
        us, vs = [], []
        for x, y in zip(px, py):
            u, v = ca, sa
            for j in range(self.n):
                ua, va, ub, vb = _coeffs_py(x, y, self.nodes[j][0], self.nodes[j][1], self.tx[j], self.ty[j],
                                            self.L[j])
                u += ua * g[j] + ub * g[j + 1]
                v += va * g[j] + vb * g[j + 1]
            us.append(u)
            vs.append(v)
        return us, vs

    def inside(self, px, py):
        """True for points inside the airfoil (even-odd rule)."""
        xs = [p[0] for p in self.nodes]
        ys = [p[1] for p in self.nodes]
        if np is not None:
            x1, y1 = self._x0[None, :], self._y0[None, :]
            x2, y2 = self._x1[None, :], self._y1[None, :]
            X, Y = px[:, None], py[:, None]
            cross = (y1 > Y) != (y2 > Y)
            dy = np.where(y2 != y1, y2 - y1, 1e-30)
            xi = x1 + (Y - y1) * (x2 - x1) / dy
            return (np.count_nonzero(cross & (X < xi), axis=1) % 2) == 1
        out = []
        for x, y in zip(px, py):
            c = False
            for j in range(self.n):
                x1, y1, x2, y2 = xs[j], ys[j], xs[j + 1], ys[j + 1]
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    c = not c
            out.append(c)
        return out

    def streamlines(self, alpha: float, n_lines: int | None = None, window=(-0.55, 1.65, 0.55)):
        """Streamlines at alpha degrees, as lists of (x, y, speed) in the airfoil's own frame.

        They start on a line across the free stream, ahead of the airfoil, and are traced until they leave
        the window (x from window[0] to window[1] and |y| up to window[2], measured along and across the
        free stream from the quarter chord) or touch the airfoil."""
        fast = np is not None
        if n_lines is None:
            n_lines = 19 if fast else 9
        x_start, x_end, half = window
        ca, sa = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))
        qx, qy = self.x_le + 0.25 * self.chord, 0.0
        ws = [-half + 2 * half * (i + 0.5) / n_lines for i in range(n_lines)]
        # a seed exactly on the line that hits the nose stops there; nudge seeds off it
        sx = [qx + x_start * ca - w * sa for w in ws]
        sy = [qy + x_start * sa + w * ca for w in ws]
        h_far, h_near = (0.03, 0.004) if fast else (0.05, 0.01)
        max_steps = 600 if fast else 160

        def to_wind(x, y):
            dx, dy = x - qx, y - qy
            return dx * ca + dy * sa, -dx * sa + dy * ca

        if fast:
            X, Y = np.array(sx), np.array(sy)
            alive = np.ones(n_lines, dtype=bool)
            lines = [[(float(x), float(y), 1.0)] for x, y in zip(X, Y)]
            cxa, cya = self._cx, self._cy
            for _ in range(max_steps):
                if not alive.any():
                    break
                ia = np.nonzero(alive)[0]
                x, y = X[ia], Y[ia]
                d = np.sqrt(((x[:, None] - cxa[None, :]) ** 2 + (y[:, None] - cya[None, :]) ** 2).min(axis=1))
                h = np.clip(0.4 * d, h_near, h_far)
                u, v = self.velocity(x, y, alpha)
                sp = np.maximum(np.hypot(u, v), 1e-9)
                xm, ym = x + 0.5 * h * u / sp, y + 0.5 * h * v / sp
                u2, v2 = self.velocity(xm, ym, alpha)
                sp2 = np.maximum(np.hypot(u2, v2), 1e-9)
                xn, yn = x + h * u2 / sp2, y + h * v2 / sp2
                ins = self.inside(xn, yn)
                wx, wy = to_wind(xn, yn)
                out = (wx > x_end) | (np.abs(wy) > half * 1.6) | ins | (sp2 < 1e-4)
                for k, i in enumerate(ia):
                    if not ins[k]:
                        lines[i].append((float(xn[k]), float(yn[k]), float(sp2[k])))
                X[ia], Y[ia] = xn, yn
                alive[ia[out]] = False
            for ln in lines:
                if len(ln) > 1:
                    ln[0] = (ln[0][0], ln[0][1], ln[1][2])
            return lines
        lines = []
        for x, y in zip(sx, sy):
            ln = [(x, y, 1.0)]
            for _ in range(max_steps):
                d = min(math.hypot(x - a, y - b) for a, b in zip(self.cx, self.cy))
                h = min(h_far, max(h_near, 0.4 * d))
                (u,), (v,) = self.velocity([x], [y], alpha)
                sp = max(math.hypot(u, v), 1e-9)
                xm, ym = x + 0.5 * h * u / sp, y + 0.5 * h * v / sp
                (u2,), (v2,) = self.velocity([xm], [ym], alpha)
                sp2 = max(math.hypot(u2, v2), 1e-9)
                xn, yn = x + h * u2 / sp2, y + h * v2 / sp2
                if self.inside([xn], [yn])[0]:
                    break
                ln.append((xn, yn, sp2))
                x, y = xn, yn
                wx, wy = to_wind(x, y)
                if wx > x_end or abs(wy) > half * 1.6:
                    break
            if len(ln) > 1:
                ln[0] = (ln[0][0], ln[0][1], ln[1][2])
            lines.append(ln)
        return lines


def solve(points, n_panels: int | None = None) -> FlowSolution:
    if n_panels is None:
        n_panels = 160 if np is not None else 80
    return FlowSolution(panel_nodes(points, n_panels))


# ---------------------------------------------------------------- reference values
def thin_airfoil(points, alpha: float) -> dict:
    """Thin-airfoil theory from the camber line: zero-lift angle and CL = 2*pi*(alpha - alpha_0)."""
    nodes = panel_nodes(points, 200)
    n = len(nodes) - 1
    lo = nodes[:n - n // 2 + 1][::-1]           # LE -> TE
    up = nodes[n - n // 2:]                      # LE -> TE
    x_le, x_te = lo[0][0], up[-1][0]
    c = x_te - x_le

    def y_at(side, x):
        for (x0, y0), (x1, y1) in zip(side, side[1:]):
            if x0 <= x <= x1 or x1 <= x <= x0:
                return y0 if x1 == x0 else y0 + (x - x0) * (y1 - y0) / (x1 - x0)
        return side[-1][1]

    # alpha_0 = -(1/pi) * integral of dyc/dx * (cos(theta) - 1) dtheta, x = (1 - cos theta)/2
    m = 400
    a0 = 0.0
    for i in range(m):
        th = math.pi * (i + 0.5) / m
        xa = (1 - math.cos(th - math.pi / (2 * m))) / 2
        xb = (1 - math.cos(th + math.pi / (2 * m))) / 2
        xa_, xb_ = x_le + xa * c, x_le + xb * c
        yca = (y_at(up, xa_) + y_at(lo, xa_)) / 2
        ycb = (y_at(up, xb_) + y_at(lo, xb_)) / 2
        slope = (ycb - yca) / ((xb - xa) * c) if xb > xa else 0.0
        a0 += slope * (math.cos(th) - 1) * (math.pi / m)
    a0 = -a0 / math.pi
    alpha0 = math.degrees(a0)
    return {"alpha0": alpha0, "cl": TWO_PI * math.radians(alpha - alpha0)}


def thin_airfoil_alpha0(sol: FlowSolution) -> float:
    """Thin-airfoil zero-lift angle for a solved shape (worked out once, then kept)."""
    a0 = getattr(sol, "_thin_a0", None)
    if a0 is None:
        a0 = sol._thin_a0 = thin_airfoil(sol.nodes, 0.0)["alpha0"]
    return a0
