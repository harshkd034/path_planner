#replace curvature only cost with a time based cost

import json
import math
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

try:
    import cvxpy as cp
except ImportError:
    cp = None


MAX_STEER = math.radians(25)
WHEELBASE = 1.53
STEER_SIGN = -1.0
STEER_RATE = 4.0
LOOP_DT = 0.05
STEER_MODE = "PID"
KP_STEER = 1.0
KI_STEER = 0.0
KD_STEER = 0.1

CONE_RANGE = 7.0
GROUP_GAP = 0.1
MIN_GROUP_POINTS = 3
MAX_CONE_SIZE = 0.5
MIN_TRACK_WIDTH = 2.0
MAX_TRACK_WIDTH = 6.0
MIN_AHEAD = 1.0
LOOKAHEAD = 3.0

MAP_SPEED = 1.2
LOST_SPEED_FACTOR = 0.6
LOST_TIMEOUT = 2.0
MIN_GATES = 15
MIN_LAP_DIST = 40.0
GATE_DEDUP = 1.5

MAX_GATE_SKEW = 0.6
MAX_STEER_SKEW = 0.85

LABEL_X_MAX = 5.0
LABEL_X_MIN = -1.5

LABEL_MIN_Y = 0.4
MATCH_DIST = 0.6

V_TOP = 6.0
A_LAT = 1.6
A_ACC = 2.0
A_BRK = 2.5

GATE_SPACING = 0.5
LD_MIN = 1.8
LD_GAIN = 0.3
LD_MAX = 12.0
RACE_LAPS = 1
SPEED_LOOKAHEAD_T = 0.4
MAX_CROSS_TRACK = 2.5
STOP_DECEL = 0.7 * A_BRK

RECOVER_SPEED = 0.8
RECOVER_TIMEOUT = 45.0
MAX_RECOVERIES = 5
REJOIN_CTE = 1.0
SWEEP_AMPLITUDE = 0.5
SWEEP_PERIOD = 6.0
MAPPED_NEAR = 3.0
FRONTIER_AHEAD = 4

USE_REVERSE = True
LEG_DIST = 1.5
LEG_TIMEOUT = 4.0
STOP_SPEED = 0.15
MIN_BRAKE_TIME = 0.3
MAX_TURN_LEGS = 8
REVERSE_THROTTLE = 0.4
REVERSE_MAX_SPEED = 1.0
REVERSE_STEER_SIGN = 1.0
TURN_DONE_ERR = 1.2

BREADCRUMB_SPACING = 1.0
BREADCRUMB_KEEP = 40
CRUMB_REACHED = 1.0
HOME_BEHIND_ANGLE = 1.8
HOME_HYST = 0.3
KP_REVERSE = 1.5
REJOIN_ANGLE = 0.6
RECOVER_TURN_ANGLE = 1.6
RECOVER_TURN_TOL = 1.0
RECOVER_RETURN_ANGLE = 2.4
RECOVER_PROGRESS_DIST = 0.5
RECOVER_PROGRESS_TIME = 4.0
NUDGE_DIST = 2.0
NUDGE_TIMEOUT = 3.0
MAX_NUDGES = 4
STUCK_CMD_SPEED = 0.5
STUCK_SPEED = 0.1
STUCK_TIME = 1.5
RECOVERY_RESET_DIST = 25.0

KP_V = 0.3
KI_V = 0.1
THROTTLE_FF = 0.2

d_hard = 1.3
d_soft = 1.8
PLAN_W = 6.0
KAPPA_WIN = 9

FRENET_HORIZON = 10.0
FRENET_STEP = 2.5
FRENET_K = 21
FRENET_LAPS = 4

FRENET_LAPS_MAX=8
FRENET_SEAM_TOL=0.02

W_TIME=1.0

FRENET_SMOOTH = 3

LOCATE_BACK = 2.5
LOCATE_AHEAD = 20.0

USE_MPC = True
MPC_N = 26
MPC_DT = 0.1
MPC_V_MIN = 1.0
MPC_Q_Y = 20.0
MPC_Q_PSI = 1.0
MPC_Q_END = 5.0
MPC_R_D = 10.0
MPC_LATENCY = 0.32
MPC_OFF_SPEED = 1.5


def get_pose(client):
    state = client.getCarState()
    k = state.kinematics_estimated
    yaw = fsds.utils.to_eularian_angles(k.orientation)[2]
    return k.position.x_val, k.position.y_val, yaw, state.speed, state.timestamp / 1e9


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(value, high))


def car_to_world(mx, my, x, y, yaw):
    return (x + mx * math.cos(yaw) - my * math.sin(yaw),
            y + mx * math.sin(yaw) + my * math.cos(yaw))


class Controller:
    def __init__(self, client):
        self.client = client
        self.controls = fsds.CarControls()
        self.int_v = 0.0
        self.steer_cmd = 0.0
        self.prev_t = None
        self.int_e = 0.0
        self.prev_e = None
        self.d_filt = 0.0
        self.v_target = 0.0

    def drive(self, pose, target, v_target, delta=None):
        x, y, yaw, speed, t = pose
        dt = LOOP_DT if self.prev_t is None else clamp(t - self.prev_t, 0.0, 0.2)
        self.prev_t = t
        self.v_target = v_target

        self.controls.is_manual_gear = False
        self.controls.manual_gear = 0
        self.controls.handbrake = False

        dx, dy = target[0] - x, target[1] - y
        error = wrap(math.atan2(dy, dx) - yaw)
        if delta is not None:
            delta = clamp(delta, -MAX_STEER, MAX_STEER)
            self.prev_e = error
        elif STEER_MODE == "PID":
            D = 0.0
            if self.prev_e is not None and dt > 0:
                raw = wrap(error - self.prev_e) / dt
                self.d_filt = 0.7 * self.d_filt + 0.3 * clamp(raw, -5.0, 5.0)
                D = self.d_filt
            self.prev_e = error
            if dt > 0:
                self.int_e = clamp(self.int_e + error * dt, -1.0, 1.0)
            delta = clamp(KP_STEER * error + KI_STEER * self.int_e + KD_STEER * D,
                          -MAX_STEER, MAX_STEER)
        else:
            ld = max(math.hypot(dx, dy), 0.5)
            delta = clamp(math.atan2(2.0 * WHEELBASE * math.sin(error), ld), -MAX_STEER, MAX_STEER)
            if abs(error) > math.pi / 2:
                delta = math.copysign(MAX_STEER, error)
        cmd = STEER_SIGN * delta / MAX_STEER
        if dt > 0:
            step = STEER_RATE * dt
            cmd = clamp(cmd, self.steer_cmd - step, self.steer_cmd + step)
        self.steer_cmd = cmd
        self.controls.steering = cmd

        v_err = v_target - speed
        ff = THROTTLE_FF if v_target > 0.3 else 0.0
        u = ff + KP_V * v_err + KI_V * self.int_v
        saturated = (u > 1.0 and v_err > 0) or (u < -1.0 and v_err < 0)
        if dt > 0 and not saturated:
            self.int_v = clamp(self.int_v + v_err * dt, -2.0, 2.0)
        self.controls.throttle = clamp(u, 0.0, 1.0)
        self.controls.brake = clamp(-u, 0.0, 1.0)
        self.client.setCarControls(self.controls)

    def reverse(self, steer, speed):
        c = self.controls
        self.v_target = 0.0
        c.is_manual_gear = True
        c.manual_gear = -1
        c.gear_immediate = True
        c.handbrake = False
        c.brake = 0.0
        c.throttle = REVERSE_THROTTLE if abs(speed) < REVERSE_MAX_SPEED else 0.0
        c.steering = steer
        self.steer_cmd = steer
        self.int_v = 0.0
        self.client.setCarControls(c)

    def hold(self, steer=None):
        c = self.controls
        self.v_target = 0.0
        c.is_manual_gear = False
        c.manual_gear = 0
        c.throttle = 0.0
        c.brake = 1.0
        c.handbrake = False
        if steer is not None:
            c.steering = steer
            self.steer_cmd = steer
        self.int_v = 0.0
        self.client.setCarControls(c)

    def stop(self):
        self.v_target = 0.0
        self.controls.is_manual_gear = False
        self.controls.manual_gear = 0
        self.controls.throttle = 0.0
        self.controls.brake = 1.0
        self.controls.handbrake = True
        self.client.setCarControls(self.controls)


def find_cones(client, lidar1, lidar2, cones_range_cutoff=CONE_RANGE):
    raw = (list(client.getLidarData(lidar_name=lidar1).point_cloud)
           + list(client.getLidarData(lidar_name=lidar2).point_cloud))
    if len(raw) < 3:
        return []
    pts = np.array(raw, dtype=np.float32)
    pts = pts[:(len(pts) // 3) * 3].reshape(-1, 3)
    xy = pts[:, :2].astype(float)
    n = len(xy)

    pairs = cKDTree(xy).query_pairs(GROUP_GAP, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    k, labels = connected_components(graph, directed=False)

    counts = np.bincount(labels, minlength=k).astype(float)
    cx = np.bincount(labels, weights=xy[:, 0], minlength=k) / counts
    cy = np.bincount(labels, weights=xy[:, 1], minlength=k) / counts
    lo = np.full((k, 2), np.inf)
    hi = np.full((k, 2), -np.inf)
    np.minimum.at(lo, labels, xy)
    np.maximum.at(hi, labels, xy)
    size = np.max(hi - lo, axis=1)

    keep = ((counts >= MIN_GROUP_POINTS) & (size <= MAX_CONE_SIZE)
            & (np.hypot(cx, cy) < cones_range_cutoff))
    return [{'x': float(cx[i]), 'y': float(cy[i])} for i in np.flatnonzero(keep)]


def pair_cones(blue, yellow):
    cones = blue + yellow
    if not blue or not yellow or len(cones) < 3:
        return []
    points = np.array([[c["x"], c["y"]] for c in cones])
    side = np.array([0] * len(blue) + [1] * len(yellow))
    try:
        tri = Delaunay(points)
    except Exception:
        return []

    edges = set()
    for simplex in tri.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            edges.add(tuple(sorted((int(simplex[a]), int(simplex[b])))))

    gates = []
    for i, j in edges:
        if side[i] == side[j]:
            continue
        width = float(np.linalg.norm(points[i] - points[j]))
        if not (MIN_TRACK_WIDTH < width < MAX_TRACK_WIDTH):
            continue
        b, y = (i, j) if side[i] == 0 else (j, i)
        gates.append({
            "x": (points[i][0] + points[j][0]) / 2,
            "y": (points[i][1] + points[j][1]) / 2,
            "blue": (float(points[b][0]), float(points[b][1])),
            "yellow": (float(points[y][0]), float(points[y][1])),
            "width": width,
        })
    return gates


def record_gates(gates, pairs, x, y, yaw):
    for g in sorted(pairs, key=lambda g: g["x"]):
        bx, by = g["blue"]
        yx, yy = g["yellow"]
        if abs(bx - yx) / g["width"] > MAX_GATE_SKEW:
            continue
        B = car_to_world(bx, by, x, y, yaw)
        Y = car_to_world(yx, yy, x, y, yaw)
        mid = ((B[0] + Y[0]) / 2, (B[1] + Y[1]) / 2)
        if any(math.hypot(mid[0] - (a[0][0] + a[1][0]) / 2,
                          mid[1] - (a[0][1] + a[1][1]) / 2) < GATE_DEDUP for a in gates):
            continue
        if gates:
            pb, py = gates[-1]
            if (B[0] - Y[0]) * (pb[0] - py[0]) + (B[1] - Y[1]) * (pb[1] - py[1]) < 0:
                B, Y = Y, B
        gates.append([list(B), list(Y)])


def resample_gates(gates, spacing):
    G = np.asarray(gates, dtype=float)
    L, R = G[:, 0, :], G[:, 1, :]
    M = (L + R) / 2.0

    seg = np.hypot(*(np.roll(M, -1, axis=0) - M).T)
    s_m = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    total = float(s_m[-1] + seg[-1])
    n = max(int(total / spacing), 10)
    s_new = np.linspace(0.0, total, n, endpoint=False)

    def interp(A):
        return np.column_stack(
            [np.interp(s_new, s_m, A[:, k], period=total) for k in range(2)])

    return interp(L), interp(R)


def mapped_mids(gates):
    G = np.asarray(gates, dtype=float)
    return (G[:, 0, :] + G[:, 1, :]) / 2.0


def mapped_state(pose, gates):
    if len(gates) < 3:
        return False, False, None, None
    x, y, yaw = pose[:3]
    M = mapped_mids(gates)
    d = np.hypot(M[:, 0] - x, M[:, 1] - y)
    i = int(np.argmin(d))
    if d[i] > MAPPED_NEAR:
        return False, False, None, None
    a, b = M[max(i - 1, 0)], M[min(i + 1, len(M) - 1)]
    tx, ty = b[0] - a[0], b[1] - a[1]
    norm = math.hypot(tx, ty)
    if norm < 1e-6:
        return True, False, None, None
    backwards = (tx * math.cos(yaw) + ty * math.sin(yaw)) / norm < 0.0
    j = min(i + FRONTIER_AHEAD, len(M) - 1)
    return True, backwards, (float(M[j, 0]), float(M[j, 1])), math.atan2(ty, tx)


def best_step(n, target):
    target = max(int(round(target)), 1)
    divs = [d for d in range(max(1, target // 2), 2 * target + 1) if n % d == 0]
    return min(divs, key=lambda d: abs(d - target)) if divs else target


def frenet_line(L, R, d_hard, d_soft, W=PLAN_W, horizon=FRENET_HORIZON, step=FRENET_STEP,
                K=FRENET_K, laps=FRENET_LAPS):
    L = np.asarray(L, dtype=float)
    R = np.asarray(R, dtype=float)
    n = len(L)

    M = (L + R) / 2.0
    Wv = R - L
    width = np.maximum(np.hypot(Wv[:, 0], Wv[:, 1]), 1e-3)
    u = Wv / width[:, None]
    seg = np.hypot(*(np.roll(M, -1, axis=0) - M).T)
    s_c = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    total = float(s_c[-1] + seg[-1])
    ds_mean = total / n

    tree = cKDTree(np.vstack([L, R]))

    H = max(int(horizon / ds_mean), 4)
    step_st = best_step(n, step / ds_mean)
    n_total = laps * n
    d_ext = np.zeros(n_total + H + step_st + 2)

    d0, v0, a0 = 0.0, 0.0, 0.0
    k = 0
    while k < n_total:
        j = np.arange(k, k + H + 1)
        gi = j % n
        s_rel = s_c[gi] + (j // n) * total
        s_rel = s_rel - s_rel[0]
        T = float(s_rel[-1])

        w_end = width[gi[-1]]
        lo = min(0.45, d_hard / w_end)
        d1 = (np.linspace(lo, 1.0 - lo, K) - 0.5) * w_end

        A = np.array([[T ** 3, T ** 4, T ** 5],
                      [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
                      [6 * T, 12 * T ** 2, 20 * T ** 3]])
        rhs = np.stack([d1 - (d0 + v0 * T + 0.5 * a0 * T ** 2),
                        np.full(K, -(v0 + a0 * T)),
                        np.full(K, -a0)])
        c3, c4, c5 = np.linalg.solve(A, rhs)
        S = s_rel[None, :]
        dd = (d0 + v0 * S + 0.5 * a0 * S ** 2
              + c3[:, None] * S ** 3 + c4[:, None] * S ** 4 + c5[:, None] * S ** 5)

        pos = M[gi][None, :, :] + dd[:, :, None] * u[gi][None, :, :]

        dist, _ = tree.query(pos.reshape(-1, 2))
        dist = dist.reshape(K, -1)
        hard = (dist < d_hard).any(axis=1)
        pen = np.where(dist < d_soft, ((d_soft - dist) / max(d_soft - d_hard, 1e-6)) ** 2, 0.0)

        # curvature per segment, per candidate -> speed each segment could sustain -> traversal time
        dp = np.diff(pos, axis=1)
        sl = np.maximum(np.hypot(dp[..., 0], dp[..., 1]), 1e-6)
        th = np.arctan2(dp[..., 1], dp[..., 0])
        dth = (np.diff(th, axis=1) + np.pi) % (2 * np.pi) - np.pi
        savg = 0.5 * (sl[:, 1:] + sl[:, :-1])
        kappa_seg = np.abs(dth) / savg

        v_local = np.minimum(V_TOP, np.sqrt(A_LAT / np.maximum(kappa_seg, 1e-6)))
        time_cost = np.sum(savg / np.maximum(v_local, 0.5), axis=1)

        cost = W_TIME * time_cost + W * pen.mean(axis=1)

        if hard.all():
            best = int(np.argmax(dist.min(axis=1)))
        else:
            cost[hard] = np.inf
            best = int(np.argmin(cost))

        d_ext[k:k + step_st] = dd[best, :step_st]
        se = float(s_rel[step_st])
        c0, c1, c2 = d0, v0, 0.5 * a0
        k3, k4, k5 = float(c3[best]), float(c4[best]), float(c5[best])
        d0 = c0 + c1 * se + c2 * se ** 2 + k3 * se ** 3 + k4 * se ** 4 + k5 * se ** 5
        v0 = c1 + 2 * c2 * se + 3 * k3 * se ** 2 + 4 * k4 * se ** 3 + 5 * k5 * se ** 4
        a0 = 2 * c2 + 6 * k3 * se + 12 * k4 * se ** 2 + 20 * k5 * se ** 3
        k += step_st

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
    print(f"Frenet: {n} stations, step {step_st * ds_mean:.1f} m, lap-to-lap difference {seam:.3f} m")
    return L + alpha[:, None] * Wv


def speed_profile(P, v_top, a_lat, a_acc, a_brk):
    d = np.roll(P, -1, axis=0) - P
    ds = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(d[:, 1], d[:, 0])
    raw = th - np.roll(th, 1)
    dth = (raw + np.pi) % (2 * np.pi) - np.pi
    kappa = np.abs(dth) / (0.5 * (ds + np.roll(ds, 1)))

    half = KAPPA_WIN // 2
    kappa = np.convolve(np.pad(kappa, half, mode='wrap'),
                        np.ones(2 * half + 1) / (2 * half + 1), mode='valid')

    v = np.minimum(v_top, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))

    n = len(v)
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2.0 * a_acc * ds[i]))
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2.0 * a_brk * ds[i]))

    s = np.concatenate([[0.0], np.cumsum(ds[:-1])])
    lap_time = float(np.sum(ds / np.maximum(0.5 * (v + np.roll(v, -1)), 0.5)))
    return v, s, float(ds.sum()), lap_time


class RacingLine:
    def __init__(self, gates):
        Lb, Rb = resample_gates(gates, GATE_SPACING)
        self.P = frenet_line(Lb, Rb, d_hard, d_soft, PLAN_W)
        self.v, self.s, self.total, self.est = speed_profile(self.P, V_TOP, A_LAT, A_ACC, A_BRK)
        self.n = len(self.P)
        self.ds = self.total / self.n
        self.idx = None
        print(f"Racing line: {self.n} points, {self.total:.0f} m, predicted lap {self.est:.1f} s, "
              f"v {self.v.min():.1f}-{self.v.max():.1f} m/s")

    def locate(self, x, y):
        if self.idx is None:
            cand = np.arange(self.n)
        else:
            back = int(LOCATE_BACK / self.ds) + 1
            ahead = int(LOCATE_AHEAD / self.ds) + 1
            cand = np.arange(self.idx - back, self.idx + ahead) % self.n
        d = np.hypot(self.P[cand, 0] - x, self.P[cand, 1] - y)
        k = int(np.argmin(d))
        self.idx = int(cand[k])
        return self.idx, float(d[k])

    def target(self, idx, speed):
        ld = clamp(LD_MIN + LD_GAIN * speed, LD_MIN, LD_MAX)
        j = int(np.searchsorted(self.s, (self.s[idx] + ld) % self.total)) % self.n
        return float(self.P[j, 0]), float(self.P[j, 1])

    def speed_ref(self, idx, speed):
        k = (idx + 1 + int(speed * SPEED_LOOKAHEAD_T / self.ds)) % self.n
        return float(self.v[k])


class RacingMPC:
    def __init__(self, racing):
        self.P, self.v_line, self.s = racing.P, racing.v, racing.s
        self.total, self.n = racing.total, racing.n
        self.times = []
        self.log = []

        P = self.P
        d = np.roll(P, -1, axis=0) - P
        ds = np.hypot(d[:, 0], d[:, 1])
        self.d = d
        self.ds = np.maximum(ds, 1e-6)
        self.th = np.arctan2(d[:, 1], d[:, 0])
        dth = (self.th - np.roll(self.th, 1) + np.pi) % (2 * np.pi) - np.pi
        kappa = dth / (0.5 * (self.ds + np.roll(self.ds, 1)))
        half = KAPPA_WIN // 2
        self.kappa = np.convolve(np.pad(kappa, half, mode="wrap"),
                                 np.ones(2 * half + 1) / (2 * half + 1), mode="valid")

        N = MPC_N
        self.ey = cp.Variable(N + 1)
        self.epsi = cp.Variable(N + 1)
        self.delta = cp.Variable(N)
        self.ey0 = cp.Parameter()
        self.epsi0 = cp.Parameter()
        self.dprev = cp.Parameter()
        self.a = cp.Parameter(N)
        self.b = cp.Parameter(N)
        self.g = cp.Parameter(N)

        step_limit = STEER_RATE * MAX_STEER * MPC_DT
        ey, epsi, delta = self.ey, self.epsi, self.delta
        constraints = [
            ey[0] == self.ey0,
            epsi[0] == self.epsi0,
            ey[1:] == ey[:-1] + cp.multiply(self.a, epsi[:-1]),
            epsi[1:] == epsi[:-1] + cp.multiply(self.b, delta) - self.g,
            cp.abs(delta) <= MAX_STEER,
            cp.abs(delta[0] - self.dprev) <= step_limit,
            cp.abs(cp.diff(delta)) <= step_limit,
        ]
        cost = (MPC_Q_Y * cp.sum_squares(ey[1:])
                + MPC_Q_PSI * cp.sum_squares(epsi[1:])
                + MPC_Q_END * (MPC_Q_Y * cp.square(ey[N]) + MPC_Q_PSI * cp.square(epsi[N]))
                + MPC_R_D * (cp.square(delta[0] - self.dprev) + cp.sum_squares(cp.diff(delta))))
        self.problem = cp.Problem(cp.Minimize(cost), constraints)

        self.a.value = np.full(N, MPC_DT * 2.0)
        self.b.value = np.full(N, MPC_DT * 2.0 / WHEELBASE)
        self.g.value = np.zeros(N)
        self.ey0.value, self.epsi0.value, self.dprev.value = 0.2, 0.0, 0.0
        self.problem.solve(solver=cp.OSQP, warm_start=True)

    def _project(self, x, y, i):
        p = np.array([x, y])
        best = None
        for j in ((i - 1) % self.n, i):
            t = np.clip(np.dot(p - self.P[j], self.d[j]) / self.ds[j] ** 2, 0.0, 1.0)
            foot = self.P[j] + t * self.d[j]
            dist = np.hypot(*(p - foot))
            if best is None or dist < best[0]:
                best = (dist, j, t, foot)
        _, j, t, foot = best
        normal = np.array([-math.sin(self.th[j]), math.cos(self.th[j])])
        e_y = float(np.dot(p - foot, normal))
        s0 = (self.s[j] + t * self.ds[j]) % self.total
        return e_y, j, s0

    def _reference(self, s0):
        vs = np.zeros(MPC_N)
        ks = np.zeros(MPC_N)
        sk = s0
        for k in range(MPC_N):
            vs[k] = max(np.interp(sk, self.s, self.v_line, period=self.total), MPC_V_MIN)
            ks[k] = np.interp(sk, self.s, self.kappa, period=self.total)
            sk += vs[k] * MPC_DT
        return vs, ks

    @staticmethod
    def _compensate(e_y, e_psi, speed, kappa0, prev_delta):
        v = max(speed, MPC_V_MIN)
        tau = MPC_LATENCY
        e_y_new = e_y + v * e_psi * tau
        e_psi_new = e_psi + tau * v * (math.tan(prev_delta) / WHEELBASE - kappa0)
        return e_y_new, e_psi_new

    def steer(self, pose, idx, prev_delta):
        x, y, yaw = pose[:3]
        e_y, j, s0 = self._project(x, y, idx)
        e_psi = wrap(yaw - self.th[j])
        vs, ks = self._reference(s0)
        e_y_raw, e_psi_raw = e_y, e_psi
        if MPC_LATENCY > 0.0:
            e_y, e_psi = self._compensate(e_y, e_psi, pose[3], ks[0], prev_delta)

        self.a.value = MPC_DT * vs
        self.b.value = MPC_DT * vs / WHEELBASE * (1.0 + (WHEELBASE * ks) ** 2)
        self.g.value = self.b.value * np.arctan(WHEELBASE * ks)
        self.ey0.value = e_y
        self.epsi0.value = e_psi
        self.dprev.value = prev_delta

        t0 = time.time()
        try:
            self.problem.solve(solver=cp.OSQP, warm_start=True)
        except cp.SolverError:
            return None
        self.times.append(time.time() - t0)
        if self.delta.value is None:
            return None
        out = float(self.delta.value[0])
        self.log.append((float(s0), e_y_raw, e_psi_raw, out, float(pose[3])))
        return out


class ConeMap:
    def __init__(self):
        self.xy = np.empty((0, 2))
        self.label = []

    def _match(self, wx, wy):
        if not len(self.label):
            return None
        d = np.hypot(self.xy[:, 0] - wx, self.xy[:, 1] - wy)
        k = int(np.argmin(d))
        return k if d[k] < MATCH_DIST else None

    def update(self, cones, pose):
        x, y, yaw = pose[:3]

        blue, yellow = [], []
        for c in cones:
            wx, wy = car_to_world(c["x"], c["y"], x, y, yaw)
            k = self._match(wx, wy)

            if k is None:
                self.xy = np.vstack([self.xy, [wx, wy]])
                self.label.append(-1)
                k = len(self.label) - 1
            if (self.label[k] == -1 and LABEL_X_MIN < c["x"] < LABEL_X_MAX and abs(c["y"]) > LABEL_MIN_Y):
                self.label[k] = 0 if c["y"] > 0 else 1
            if self.label[k] == 0:
                blue.append(c)
            elif self.label[k] == 1:
                yellow.append(c)
        return blue, yellow


cone_map = ConeMap()


def mapping_target(client, pose, gates):
    x, y, yaw = pose[:3]
    data = find_cones(client, "Lidar1", "Lidar2")

    blue, yellow = cone_map.update(data, pose)

    mids = [m for m in pair_cones(blue, yellow)
            if m["x"] > MIN_AHEAD
            and m["blue"][1] > m["yellow"][1]
            and abs(m["blue"][0] - m["yellow"][0]) / m["width"] <= MAX_STEER_SKEW]
    if not mids:
        return None
    record_gates(gates, mids, x, y, yaw)
    target = min(mids, key=lambda m: abs(math.hypot(m["x"], m["y"]) - LOOKAHEAD))
    return car_to_world(target["x"], target["y"], x, y, yaw)


def sweep_target(pose, last_target, t):
    x, y, yaw = pose[:3]
    base = 0.0
    if last_target is not None:
        base = clamp(wrap(math.atan2(last_target[1] - y, last_target[0] - x) - yaw), -0.8, 0.8)
    a = base + SWEEP_AMPLITUDE * math.sin(2.0 * math.pi * t / SWEEP_PERIOD)
    return car_to_world(3.0 * math.cos(a), 3.0 * math.sin(a), x, y, yaw)


class ThreePointTurn:
    def __init__(self, heading, pose, tol=TURN_DONE_ERR):
        self.heading = heading
        self.tol = tol
        self.dir = 1.0 if wrap(heading - pose[2]) >= 0 else -1.0
        self.legs = 0
        self.phase = None
        self.next = None
        self.xy = (pose[0], pose[1])
        self.t0 = time.time()
        self._enter("FWD", pose)

    def _enter(self, phase, pose, nxt=None):
        self.phase, self.next = phase, nxt
        self.xy = (pose[0], pose[1])
        self.t0 = time.time()

    def _fwd_cmd(self):
        return STEER_SIGN * self.dir

    def _rev_cmd(self):
        return -STEER_SIGN * self.dir * REVERSE_STEER_SIGN

    def step(self, ctrl, pose):
        x, y, yaw, speed, _ = pose
        err = wrap(self.heading - yaw)
        moved = math.hypot(x - self.xy[0], y - self.xy[1])
        elapsed = time.time() - self.t0
        leg_over = moved >= LEG_DIST or elapsed > LEG_TIMEOUT
        aligned = abs(err) < self.tol

        if self.phase == "BRAKE":
            if self.next == "REV":
                ctrl.hold(self._rev_cmd())
            elif self.next == "FWD":
                ctrl.hold(self._fwd_cmd())
            else:
                ctrl.hold()
            if abs(speed) < STOP_SPEED and elapsed > MIN_BRAKE_TIME:
                if self.next == "DONE" or aligned:
                    return "DONE"
                self._enter(self.next, pose)
            return "RUNNING"

        if aligned:
            if self.phase == "REV":
                self._enter("BRAKE", pose, "DONE")
                ctrl.hold()
                return "RUNNING"
            return "DONE"

        if self.legs >= MAX_TURN_LEGS:
            return "FAILED"

        if self.phase == "FWD":
            ctrl.drive(pose, car_to_world(0.0, 3.0 * self.dir, x, y, yaw), RECOVER_SPEED)
            if USE_REVERSE and leg_over:
                self.legs += 1
                print(f"Three-point turn: leg {self.legs}, reversing.")
                self._enter("BRAKE", pose, "REV")
        else:
            ctrl.reverse(self._rev_cmd(), speed)
            if leg_over:
                self.legs += 1
                print(f"Three-point turn: leg {self.legs}, going forward.")
                self._enter("BRAKE", pose, "FWD")
        return "RUNNING"


def reverse_steer(pose, target):
    x, y, yaw = pose[:3]
    e = wrap(math.atan2(target[1] - y, target[0] - x) - (yaw + math.pi))
    delta = -clamp(KP_REVERSE * e, -MAX_STEER, MAX_STEER)
    return STEER_SIGN * delta / MAX_STEER * REVERSE_STEER_SIGN


class Approach:
    def __init__(self):
        self.mode = None
        self.pending = None
        self.t0 = time.time()

    def step(self, ctrl, pose, fwd_target, rev_target):
        x, y, yaw, speed, _ = pose
        e = wrap(math.atan2(rev_target[1] - y, rev_target[0] - x) - yaw)
        if self.mode is None:
            self.mode = "FWD" if abs(e) <= HOME_BEHIND_ANGLE else "REV"
        want = self.mode
        if self.mode == "FWD" and abs(e) > HOME_BEHIND_ANGLE + HOME_HYST:
            want = "REV"
        elif self.mode == "REV" and abs(e) < HOME_BEHIND_ANGLE - HOME_HYST:
            want = "FWD"
        if self.mode != "BRAKE" and want != self.mode:
            self.pending, self.mode, self.t0 = want, "BRAKE", time.time()
        if self.mode == "BRAKE":
            ctrl.hold()
            if abs(speed) < STOP_SPEED and time.time() - self.t0 > MIN_BRAKE_TIME:
                self.mode = self.pending
            return
        if self.mode == "FWD":
            ctrl.drive(pose, fwd_target, RECOVER_SPEED)
        else:
            ctrl.reverse(reverse_steer(pose, rev_target), speed)


class Nudge:
    def __init__(self, direction, pose):
        self.dir = direction
        self.phase = "BRAKE"
        self.xy = (pose[0], pose[1])
        self.t0 = time.time()

    def step(self, ctrl, pose):
        x, y, yaw, speed, _ = pose
        elapsed = time.time() - self.t0
        if self.phase == "BRAKE":
            ctrl.hold(0.0)
            if abs(speed) < STOP_SPEED and elapsed > MIN_BRAKE_TIME:
                self.phase, self.xy, self.t0 = "MOVE", (x, y), time.time()
            return "RUNNING"
        if math.hypot(x - self.xy[0], y - self.xy[1]) >= NUDGE_DIST or elapsed > NUDGE_TIMEOUT:
            return "DONE"
        if self.dir < 0:
            ctrl.reverse(0.0, speed)
        else:
            ctrl.drive(pose, car_to_world(3.0, 0.0, x, y, yaw), RECOVER_SPEED)
        return "RUNNING"


class Recovery:
    def __init__(self, resume, pose, nudge_first=False):
        self.resume = resume
        self.t0 = time.time()
        self.turn = None
        self.turns = 0
        self.approach = Approach()
        self.nudge = Nudge(-1, pose) if nudge_first else None
        self.nudges = 1 if nudge_first else 0
        self.next_dir = 1 if nudge_first else -1
        self.best = math.inf
        self.best_t = time.time()

    def watch(self, dist, pose):
        now = time.time()
        if dist < self.best - RECOVER_PROGRESS_DIST:
            self.best, self.best_t = dist, now
        elif now - self.best_t > RECOVER_PROGRESS_TIME and self.nudges < MAX_NUDGES:
            self.nudge = Nudge(self.next_dir, pose)
            self.next_dir = -self.next_dir
            self.nudges += 1
            self.best_t = now


def run_summary(racing, mpc, stats):
    """Everything worth filing with a run, as ordered sections."""
    algo = {
        "Cone detection": "LiDAR radius clustering (KD-tree + connected components)",
        "Cone side / map": "World-frame cone map, nearest-neighbour association",
        "Gate pairing": "Delaunay triangulation",
        "Mapping steering": f"{STEER_MODE} on heading error to lookahead gate",
        "Racing line": "Frenet lattice planner (quintic d(s), rolling horizon)",
        "Speed profile": "Curvature limit + forward/backward accel pass",
        "Racing steering": "Linear MPC (cvxpy + OSQP)" if mpc is not None
                           else f"{STEER_MODE} to lookahead point (no MPC)",
        "Speed control": "PI + feedforward",
        "Recovery": "Breadcrumb return (fwd/reverse), turn-around, nudge on no progress, stuck detection",
    }
    params = {
        "Frenet": {
            "horizon [m]": FRENET_HORIZON, "step [m]": FRENET_STEP,
            "candidates K": FRENET_K, "laps": FRENET_LAPS,
            "W_TIME": W_TIME, "W_pen": PLAN_W, "smooth passes": FRENET_SMOOTH,
            "d_hard / d_soft [m]": f"{d_hard} / {d_soft}",
            "gate spacing [m]": GATE_SPACING,
        },
        "Speed profile": {
            "V_TOP": V_TOP, "A_LAT": A_LAT, "A_ACC": A_ACC, "A_BRK": A_BRK,
        },
        "MPC": {
            "N / dt": f"{MPC_N} / {MPC_DT}", "Q_Y": MPC_Q_Y, "Q_PSI": MPC_Q_PSI,
            "Q_END": MPC_Q_END, "R_D": MPC_R_D, "latency [s]": MPC_LATENCY,
        } if mpc is not None else {"MPC": "off"},
        "Controller": {
            "Kp/Ki/Kd steer": f"{KP_STEER}/{KI_STEER}/{KD_STEER}",
            "Kp/Ki speed": f"{KP_V}/{KI_V}",
            "lookahead": f"{LD_MIN} + {LD_GAIN}*v (max {LD_MAX})",
            "MAP_SPEED": MAP_SPEED,
        },
    }
    laps = stats.get("race_laps_s", [])
    results = {
        "Gates mapped": stats.get("gates"),
        "Track length [m]": f"{racing.total:.0f}" if racing is not None else None,
        "Predicted lap [s]": f"{racing.est:.1f}" if racing is not None else None,
        "Actual lap(s) [s]": ", ".join(f"{t:.1f}" for t in laps) or None,
        "Deviation mean [m]": stats.get("dev_mean"),
        "Deviation 95% [m]": stats.get("dev_p95"),
        "Deviation max [m]": stats.get("dev_max"),
        "MPC solve mean/max [ms]": stats.get("mpc_ms"),
        "Recoveries": stats.get("recoveries"),
    }
    results = {k: (f"{v:.2f}" if isinstance(v, float) else v)
               for k, v in results.items() if v is not None}
    out = {"Algorithms": algo, "Results": results}
    for name, p in params.items():
        out[f"Params: {name}"] = p
    return out


def summary_text(summary, width=46):
    lines = []
    for title, items in summary.items():
        lines.append(title.upper())
        for k, v in items.items():
            lines.append(f"  {k}: {v}"[:width + 14])
        lines.append("")
    return "\n".join(lines)


#finding out what happens at the corner
def plot_cone_map(cm, filename="cone_map.png"):
    if not len(cm.label):
        return
    lab = np.array(cm.label)
    fig, ax = plt.subplots(figsize=(10, 10))
    for val, col, name in ((0, "tab:blue", "blue"), (1, "gold", "yellow"), (-1, "grey", "unlabelled")):
        m = lab == val
        ax.scatter(cm.xy[m, 0], cm.xy[m, 1], c=col, edgecolors="k", linewidths=0.4, s=30, label=name)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)

def plot_paths(gates, racing, trail, mpc=None, stats=None):
    stats = {} if stats is None else stats
    stamp = time.strftime("%Y%m%d_%H%M%S")
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1])
    ax = fig.add_subplot(gs[0])
    axi = fig.add_subplot(gs[1])
    axi.axis("off")

    if gates:
        G = np.asarray(gates, dtype=float)
        ax.scatter(G[:, 0, 0], G[:, 0, 1], c="tab:blue", s=25, zorder=3, label="blue cones")
        ax.scatter(G[:, 1, 0], G[:, 1, 1], c="gold", edgecolors="k", linewidths=0.4,
                   s=25, zorder=3, label="yellow cones")

    title = "Planned vs driven path"
    if racing is not None:
        P = np.vstack([racing.P, racing.P[:1]])
        ax.plot(P[:, 0], P[:, 1], "--", color="green", lw=1.5, zorder=2, label="planned line")

    if trail:
        T = np.array([(t[0], t[1]) for t in trail])
        race = np.array([t[2] in ("RACING", "STOPPING") for t in trail])
        spd = np.array([t[3] for t in trail])

        if (~race).any():
            ax.plot(T[~race, 0], T[~race, 1], color="grey", lw=1.0, zorder=1, label="mapping / recovery")
        if race.any():
            sc = ax.scatter(T[race, 0], T[race, 1], c=spd[race], cmap="plasma", s=6, zorder=4)
            fig.colorbar(sc, ax=ax, shrink=0.7, label="driven speed [m/s]")
            ax.plot([], [], "o", color="purple", ms=4, label="driven path (racing)")

            if racing is not None:
                dev, _ = cKDTree(racing.P).query(T[race])
                stats["dev_mean"] = float(dev.mean())
                stats["dev_p95"] = float(np.percentile(dev, 95))
                stats["dev_max"] = float(dev.max())
                title += f"   |   deviation: mean {dev.mean():.2f} m, max {dev.max():.2f} m"
                print(f"Deviation from planned line: mean {dev.mean():.2f} m, "
                      f"95% {stats['dev_p95']:.2f} m, max {dev.max():.2f} m")

    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.legend(loc="best")

    summary = run_summary(racing, mpc, stats)
    axi.text(0.0, 1.0, f"Run {stamp}\n\n" + summary_text(summary), va="top", ha="left",
             family="monospace", fontsize=8, transform=axi.transAxes)

    png, js = f"paths_{stamp}.png", f"run_{stamp}.json"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    with open(js, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"saved plot to {png} and summary to {js}")
    plt.show()


def plot_mpc(mpc, filename="mpc_log.png"):
    if mpc is None or not mpc.log:
        return
    L = np.array(mpc.log)
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(L[:, 0], L[:, 1], ".", ms=2)
    ax[0].set_ylabel("e_y [m]  (+ = left of line)")
    ax[1].plot(L[:, 0], np.degrees(L[:, 3]), ".", ms=2)
    ax[1].set_ylabel("MPC steering [deg]")
    ax[2].plot(L[:, 0], L[:, 4], ".", ms=2)
    ax[2].set_ylabel("speed [m/s]")
    ax[2].set_xlabel("distance along line [m]")
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(filename, dpi=130, bbox_inches="tight")
    plt.close(fig)
    ey = L[:, 1]
    print(f"e_y: mean |e_y| {np.abs(ey).mean():.2f} m, max {np.abs(ey).max():.2f} m, "
          f"zero crossings per 10 m: {np.sum(np.diff(np.sign(ey)) != 0) / max(L[-1, 0] - L[0, 0], 1.0) * 10:.1f}")
    print(f"saved {filename}")


def main():
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)
    ctrl = Controller(client)

    gates = []
    crumbs = []
    racing = None
    mpc = None
    state = "MAPPING"
    rec = None
    laps_done = 0
    lap_dist = 0.0
    prev_idx = None
    progress = 0
    last_target = None
    lost_since = None
    stuck_since = None
    stop_v = 0.0
    recoveries = 0
    total_recoveries = 0
    run_dist = 0.0
    sx, sy = get_pose(client)[:2]
    last_xy = (sx, sy)
    prev_xy = (sx, sy)
    lap_t0 = time.time()
    last_print = 0.0
    trail = []
    race_lap_times = []

    def begin_recovery(resume, pose, why, nudge_first=False):
        nonlocal recoveries, total_recoveries, run_dist, stuck_since
        recoveries += 1
        total_recoveries += 1
        run_dist = 0.0
        stuck_since = None
        if recoveries > MAX_RECOVERIES:
            print("Too many recoveries, stopping.")
            return "DONE", None
        print(f"{why}: recovery {recoveries}/{MAX_RECOVERIES}.")
        return "RECOVER", Recovery(resume, pose, nudge_first)

    try:
        while state != "DONE":
            loop_start = time.time()
            pose = get_pose(client)
            x, y, yaw, speed, _ = pose
            trail.append((x, y, state, speed))

            if state in ("MAPPING", "RACING"):
                run_dist += math.hypot(x - prev_xy[0], y - prev_xy[1])
                if run_dist > RECOVERY_RESET_DIST:
                    recoveries = 0
                if ctrl.v_target > STUCK_CMD_SPEED and speed < STUCK_SPEED:
                    stuck_since = stuck_since or time.time()
                    if time.time() - stuck_since > STUCK_TIME:
                        state, rec = begin_recovery(state, pose, "Car is stuck", nudge_first=True)
                else:
                    stuck_since = None
            prev_xy = (x, y)

            if state == "MAPPING":
                near, backwards, _, _ = mapped_state(pose, gates)
                if near and backwards:
                    state, rec = begin_recovery("MAPPING", pose, "Facing backwards on the mapped track")

            if state == "MAPPING":
                target = mapping_target(client, pose, gates)
                if target is not None:
                    last_target, lost_since = target, None
                    if not crumbs or math.hypot(x - crumbs[-1][0], y - crumbs[-1][1]) >= BREADCRUMB_SPACING:
                        crumbs.append((x, y, yaw))
                        del crumbs[:-BREADCRUMB_KEEP]
                    ctrl.drive(pose, target, MAP_SPEED)
                else:
                    lost_since = lost_since or time.time()
                    if last_target is None or time.time() - lost_since > LOST_TIMEOUT:
                        state, rec = begin_recovery("MAPPING", pose, "Lost the track")
                        lost_since = None
                    else:
                        ctrl.drive(pose, last_target, MAP_SPEED * LOST_SPEED_FACTOR)

            elif state in ("RACING", "STOPPING"):
                idx, cte = racing.locate(x, y)
                if cte > MAX_CROSS_TRACK and state == "STOPPING":
                    ctrl.hold()
                    if speed < 0.2:
                        state = "DONE"
                elif cte > MAX_CROSS_TRACK:
                    state, rec = begin_recovery("RACING", pose, f"Off the racing line by {cte:.1f} m")
                else:
                    if prev_idx is not None:
                        half = racing.n // 2
                        progress += (idx - prev_idx + half) % racing.n - half
                    prev_idx = idx
                    if progress >= (laps_done + 1) * racing.n:
                        laps_done += 1
                        lap_s = time.time() - lap_t0
                        race_lap_times.append(lap_s)
                        print(f"Racing lap {laps_done}: {lap_s:.1f} s")
                        lap_t0 = time.time()
                        if laps_done >= RACE_LAPS and state == "RACING":
                            print("Race laps finished, slowing down.")
                            state, stop_v = "STOPPING", speed
                    target = racing.target(idx, speed)

                    mpc_delta = None
                    if mpc is not None and not (state == "STOPPING" and speed < MPC_OFF_SPEED):
                        prev_delta = STEER_SIGN * ctrl.steer_cmd * MAX_STEER
                        mpc_delta = mpc.steer(pose, idx, prev_delta)

                    if state == "STOPPING":
                        stop_v = max(0.0, stop_v - STOP_DECEL * LOOP_DT)
                        ctrl.drive(pose, target, min(stop_v, racing.speed_ref(idx, speed)), mpc_delta)
                        if stop_v == 0.0 and speed < 0.2:
                            state = "DONE"
                    else:
                        ctrl.drive(pose, target, racing.speed_ref(idx, speed), mpc_delta)

            elif state == "RECOVER":
                if time.time() - rec.t0 > RECOVER_TIMEOUT:
                    print("Recovery timed out, stopping.")
                    state = "DONE"

                elif rec.nudge is not None:
                    if rec.nudge.step(ctrl, pose) == "DONE":
                        rec.nudge = None
                        rec.best_t = time.time()

                elif rec.resume == "MAPPING":
                    near, backwards, _, heading = mapped_state(pose, gates)

                    if rec.turn is None and near and backwards and heading is not None:
                        rec.turn = ThreePointTurn(heading, pose)
                        print("Facing backwards: starting turn.")

                    if rec.turn is not None:
                        status = rec.turn.step(ctrl, pose)
                        if status == "DONE":
                            rec.turn = None
                            ctrl.drive(pose, car_to_world(3.0, 0.0, x, y, yaw), RECOVER_SPEED)
                        elif status == "FAILED":
                            print("Turn failed after too many legs, stopping.")
                            state = "DONE"
                    else:
                        target = mapping_target(client, pose, gates)
                        if target is not None:
                            print("Track found again, resuming mapping.")
                            state, last_target, lost_since = "MAPPING", target, None
                            ctrl.drive(pose, target, MAP_SPEED)
                        else:
                            home = None
                            if crumbs:
                                cx, cy, cyaw = crumbs[-1]
                                home = math.hypot(cx - x, cy - y)
                                if home < CRUMB_REACHED and len(crumbs) > 1:
                                    crumbs.pop()
                                    rec.best = math.inf
                                    cx, cy, cyaw = crumbs[-1]
                                    home = math.hypot(cx - x, cy - y)
                            if home is None or home < CRUMB_REACHED:
                                ctrl.drive(pose, sweep_target(pose, last_target, time.time() - rec.t0),
                                           RECOVER_SPEED)
                            else:
                                rec.approach.step(ctrl, pose,
                                                  (cx + 1.5 * math.cos(cyaw), cy + 1.5 * math.sin(cyaw)),
                                                  (cx, cy))
                                rec.watch(home, pose)

                else:
                    racing.idx = None
                    idx, cte = racing.locate(x, y)
                    d = racing.P[(idx + 1) % racing.n] - racing.P[idx]
                    tang = math.atan2(d[1], d[0])
                    ang = abs(wrap(tang - yaw))
                    if cte < REJOIN_CTE and ang < REJOIN_ANGLE:
                        print("Back on the racing line, resuming.")
                        state = rec.resume
                        ctrl.drive(pose, racing.target(idx, 0.0), RECOVER_SPEED)
                    elif rec.turn is not None:
                        status = rec.turn.step(ctrl, pose)
                        if status == "DONE":
                            rec.turn = None
                        elif status == "FAILED":
                            print("Turn failed after too many legs, stopping.")
                            state = "DONE"
                    elif ang > (RECOVER_TURN_ANGLE if rec.turns == 0 else RECOVER_RETURN_ANGLE):
                        rec.turn = ThreePointTurn(tang, pose, RECOVER_TURN_TOL)
                        rec.turns += 1
                        print("Facing against the racing line: starting turn.")
                    else:
                        rec.approach.step(ctrl, pose, racing.target(idx, 0.0),
                                          (float(racing.P[idx, 0]), float(racing.P[idx, 1])))
                        rec.watch(cte, pose)

            if state == "MAPPING":
                lap_dist += math.hypot(x - last_xy[0], y - last_xy[1])
                last_xy = (x, y)
                if lap_dist > MIN_LAP_DIST and math.hypot(x - sx, y - sy) < 3.0:
                    print(f"Lap 1 done: {time.time() - lap_t0:.1f} s, {lap_dist:.0f} m, {len(gates)} gates")
                    if len(gates) < MIN_GATES:
                        print("Too few gates recorded; mapping another lap.")
                    else:
                        ctrl.hold()
                        try:
                            racing = RacingLine(gates)
                            state, prev_idx = "RACING", None
                        except Exception as e:
                            print(f"Racing line failed: {e}. Mapping another lap.")
                        if racing is not None and state == "RACING" and USE_MPC:
                            if cp is None:
                                print("cvxpy not installed: racing without MPC.")
                            else:
                                try:
                                    mpc = RacingMPC(racing)
                                    print("MPC ready.")
                                except Exception as e:
                                    mpc = None
                                    print(f"MPC setup failed ({e}): racing without MPC.")
                    lap_dist = 0.0
                    lap_t0 = time.time()

            if time.time() - last_print > 1.0:
                last_print = time.time()
                print(f"[{state}] v={speed:.1f} m/s gates={len(gates)}")

            time.sleep(max(0.0, LOOP_DT - (time.time() - loop_start)))
    finally:
        ctrl.stop()
        print("stopped")
        with open("gates.json", "w") as f:
            json.dump(gates, f)
        if racing is not None:
            with open("racing_line.json", "w") as f:
                json.dump({"line": racing.P.tolist(), "speed": racing.v.tolist()}, f)
        print(f"saved {len(gates)} gates" + (", racing line" if racing is not None else ""))

        stats = {
            "gates": len(gates),
            "race_laps_s": race_lap_times,
            "recoveries": total_recoveries,
        }
        if mpc is not None and mpc.times:
            t = np.array(mpc.times) * 1000.0
            stats["mpc_ms"] = f"{t.mean():.1f} / {t.max():.1f}"
            print(f"MPC solve time: mean {t.mean():.1f} ms, max {t.max():.1f} ms over {len(t)} solves "
                  f"(loop period {1000 * LOOP_DT:.0f} ms)")
        client.enableApiControl(False)
        if mpc is not None and mpc.log:
            with open("mpc_log.json", "w") as f:
                json.dump(mpc.log, f)
            try:
                plot_mpc(mpc)
            except Exception as e:
                print(f"mpc plot failed: {e}")
        with open("trail.json", "w") as f:
            json.dump(trail, f)

        try:
            plot_cone_map(cone_map)
        except Exception as e:
            print(f"cone map plot failed: {e}")
        
        try:
            plot_paths(gates, racing, trail, mpc, stats)
        except Exception as e:
            print(f"plot failed: {e}")


if __name__ == "__main__":
    main()