"""Frenet optimal-trajectory planner for a closed track (replaces the A* racing line).

Idea (Werling et al.): describe the car's position as (s, d) = distance along the track centreline
and sideways offset from it. From the current lateral state (d, d', d'') sample many quintic
polynomials d(s) that end parallel to the centreline at different offsets, throw away the ones that
get too close to a cone, keep the one with the lowest cost (curvature + closeness to cones +
distance from the centre), commit the first part of it and re-plan from there. Because the track is
a loop, the planner is driven around it several times and the last lap is kept, so the start and
end of the line match up.

Public function: frenet_line(L, R, d_hard, d_soft, W) -> (n, 2) array of racing-line points,
one per virtual gate (same shape and meaning as the old astar_line).
"""
import math

import numpy as np
from scipy.spatial import cKDTree

FRENET_HORIZON = 10.0    # m, length of each candidate trajectory
FRENET_STEP = 2.5        # m, how much of the chosen trajectory is committed before re-planning
FRENET_K = 21            # sampled end offsets per planning step
FRENET_LAPS = 4          # laps driven around the loop; the last one is the result
W_CURV = 60.0            # weight on sum(kappa^2 * ds): smooth, flat path
W_CENTRE = 0.3           # weight on how far from the centreline (0..1 scale): mild pull to the middle
FRENET_SMOOTH = 3        # light wrap-around smoothing passes at the end


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _best_step(n, target):
    """Replan step in stations: a divisor of n near the target, so every lap re-plans at the same
    stations (makes the loop close exactly). Falls back to the target if n has no good divisor."""
    target = max(int(round(target)), 1)
    divs = [d for d in range(max(1, target // 2), 2 * target + 1) if n % d == 0]
    return min(divs, key=lambda d: abs(d - target)) if divs else target


def frenet_line(L, R, d_hard, d_soft, W=6.0, horizon=FRENET_HORIZON, step=FRENET_STEP,
                K=FRENET_K, laps=FRENET_LAPS, verbose=True):
    L = np.asarray(L, dtype=float)
    R = np.asarray(R, dtype=float)
    n = len(L)

    # Frenet frame: centreline M, unit sideways vector u (left cone -> right cone), width
    M = (L + R) / 2.0
    Wv = R - L
    width = np.maximum(np.hypot(Wv[:, 0], Wv[:, 1]), 1e-3)
    u = Wv / width[:, None]
    seg = np.hypot(*(np.roll(M, -1, axis=0) - M).T)
    s_c = np.concatenate([[0.0], np.cumsum(seg[:-1])])        # arc length of each station
    total = float(s_c[-1] + seg[-1])
    ds_mean = total / n

    tree = cKDTree(np.vstack([L, R]))                         # cones (real + virtual)

    H = max(int(horizon / ds_mean), 4)                        # stations per candidate
    step_st = _best_step(n, step / ds_mean)
    n_total = laps * n
    d_ext = np.zeros(n_total + H + step_st + 2)               # chosen offset for every station driven

    d0, v0, a0 = 0.0, 0.0, 0.0                                # start on the centreline, parallel
    k = 0
    while k < n_total:
        j = np.arange(k, k + H + 1)
        gi = j % n
        s_rel = s_c[gi] + (j // n) * total
        s_rel = s_rel - s_rel[0]
        T = float(s_rel[-1])

        # sampled end offsets (fractions of the end gate's width, kept d_hard away from the edges)
        w_end = width[gi[-1]]
        lo = min(0.45, d_hard / w_end)
        d1 = (np.linspace(lo, 1.0 - lo, K) - 0.5) * w_end

        # quintic d(s): start (d0, v0, a0), end (d1, 0, 0)
        A = np.array([[T ** 3, T ** 4, T ** 5],
                      [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
                      [6 * T, 12 * T ** 2, 20 * T ** 3]])
        rhs = np.stack([d1 - (d0 + v0 * T + 0.5 * a0 * T ** 2),
                        np.full(K, -(v0 + a0 * T)),
                        np.full(K, -a0)])
        c3, c4, c5 = np.linalg.solve(A, rhs)                   # each (K,)
        S = s_rel[None, :]
        dd = (d0 + v0 * S + 0.5 * a0 * S ** 2
              + c3[:, None] * S ** 3 + c4[:, None] * S ** 4 + c5[:, None] * S ** 5)   # (K, H+1)

        pos = M[gi][None, :, :] + dd[:, :, None] * u[gi][None, :, :]                 # (K, H+1, 2)

        # clearance to the cones
        dist, _ = tree.query(pos.reshape(-1, 2))
        dist = dist.reshape(K, -1)
        hard = (dist < d_hard).any(axis=1)
        pen = np.where(dist < d_soft, ((d_soft - dist) / max(d_soft - d_hard, 1e-6)) ** 2, 0.0)

        # curvature of the real path
        dp = np.diff(pos, axis=1)
        sl = np.maximum(np.hypot(dp[..., 0], dp[..., 1]), 1e-6)
        th = np.arctan2(dp[..., 1], dp[..., 0])
        dth = _wrap(np.diff(th, axis=1))
        savg = 0.5 * (sl[:, 1:] + sl[:, :-1])
        curv = np.sum(dth ** 2 / savg, axis=1)

        centre = np.mean((dd / (0.5 * width[gi])[None, :]) ** 2, axis=1)
        cost = W_CURV * curv + W_CENTRE * centre + W * pen.mean(axis=1)

        if hard.all():                                         # nothing is clear: take the least bad
            best = int(np.argmax(dist.min(axis=1)))
        else:
            cost[hard] = np.inf
            best = int(np.argmin(cost))

        # commit the first step and continue from the state where it ends
        d_ext[k:k + step_st] = dd[best, :step_st]
        se = float(s_rel[step_st])
        c0, c1, c2 = d0, v0, 0.5 * a0
        k3, k4, k5 = float(c3[best]), float(c4[best]), float(c5[best])
        d0 = c0 + c1 * se + c2 * se ** 2 + k3 * se ** 3 + k4 * se ** 4 + k5 * se ** 5
        v0 = c1 + 2 * c2 * se + 3 * k3 * se ** 2 + 4 * k4 * se ** 3 + 5 * k5 * se ** 4
        a0 = 2 * c2 + 6 * k3 * se + 12 * k4 * se ** 2 + 20 * k5 * se ** 3
        k += step_st

    # last lap = result; compare with the lap before to see how well the loop closes
    last = d_ext[(laps - 1) * n:laps * n]
    prev = d_ext[(laps - 2) * n:(laps - 1) * n]
    seam = float(np.max(np.abs(last - prev)))

    alpha = 0.5 + last / width
    lo = np.minimum(0.45, d_hard / width)
    hi = 1.0 - lo
    alpha = np.clip(alpha, lo, hi)
    for _ in range(FRENET_SMOOTH):
        alpha = 0.25 * np.roll(alpha, 1) + 0.5 * alpha + 0.25 * np.roll(alpha, -1)
        alpha = np.clip(alpha, lo, hi)
    if verbose:
        print(f"Frenet: {n} stations, step {step_st * ds_mean:.1f} m, last-lap vs previous-lap max diff {seam:.3f} m")
    return L + alpha[:, None] * Wv