# racing script with Dubins path planner (replaces the min curvature line)
# handbrake-free three-point turn (state machine: FWD -> BRAKE -> REV -> BRAKE -> FWD ...)
#ading planned apth vs the actual path taken
# + lateral MPC steering on the racing line (falls back to the old target steering if MPC is off / fails)


#min-0.16n
#max-0.50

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
except ImportError:                       # MPC is optional: without cvxpy the car uses the old steering
    cp = None


# car/sensor
MAX_STEER = math.radians(25)   # max steering angle of the car [rad]
WHEELBASE = 1.53
STEER_SIGN = -1.0
STEER_RATE = 4.0               # max change of normalised steering command per second
LOOP_DT = 0.05                 # s, control loop period
STEER_MODE = "PID"             # "P" = pure pursuit, "PID" = PID on heading error
KP_STEER = 1.0
KI_STEER = 0.0
KD_STEER = 0.1

# cone detection
CONE_RANGE = 7.0
GROUP_GAP = 0.1         # lidar points closer than this belong to one cone
MIN_GROUP_POINTS = 3    # a cone needs at least this many lidar points
MAX_CONE_SIZE = 0.5     # clusters wider than this are not cones (walls, ground)
MIN_TRACK_WIDTH = 2.0
MAX_TRACK_WIDTH = 6.0
MIN_AHEAD = 1.0
LOOKAHEAD = 3.0         # mapping-lap target distance [m]

# mapping lap
MAP_SPEED = 1.2
LOST_SPEED_FACTOR = 0.6 # slow down when no gate is visible
LOST_TIMEOUT = 2.0      # s without any gate -> recovery
MIN_GATES = 15
MIN_LAP_DIST = 40.0
GATE_DEDUP = 1.5

MAX_GATE_SKEW = 0.6
MAX_STEER_SKEW = 0.85   # largest forward offset that is acceptable between the 2 cones of a gate

# fixing two yellow cones taken as a gate
LABEL_X_MAX = 5.0
LABEL_X_MIN = -1.5
LABEL_MIN_Y = 0.4
MATCH_DIST = 0.6

# racing lap
V_TOP =4.7
A_LAT = 1.6
A_ACC = 2.0
A_BRK = 2.5

CAR_MARGIN = 1.0    # min safe distance from the cones [m]
GATE_SPACING = 0.5  # spacing for the virtual gates [m] (smaller = more virtual gates after mapping)
LD_MIN = 1.8
LD_GAIN = 0.3       # extra metres of lookahead per m/s of speed
LD_MAX = 12.0
RACE_LAPS = 1
SPEED_LOOKAHEAD_T = 0.4  # read the speed profile this far ahead to hide actuator lag
MAX_CROSS_TRACK = 2.5    # farther from the line than this -> recovery
STOP_DECEL = 0.7 * A_BRK

# recovery
RECOVER_SPEED = 0.8
RECOVER_TIMEOUT = 45.0
MAX_RECOVERIES = 5
REJOIN_CTE = 1.0
SWEEP_AMPLITUDE = 0.5
SWEEP_PERIOD = 6.0
MAPPED_NEAR = 3.0     # closer than this to a mapped gate = on the mapped section
FRONTIER_AHEAD = 4    # gates ahead of the car used to decide when retracing

# reverse / three-point turn
USE_REVERSE = True
LEG_DIST = 1.5              # m travelled before a leg ends
LEG_TIMEOUT = 4.0           # s, backup if the car is blocked / not moving
STOP_SPEED = 0.15           # m/s, "stopped" threshold between legs
MIN_BRAKE_TIME = 0.3        # s, minimum dwell before changing gear
MAX_TURN_LEGS = 8
REVERSE_THROTTLE = 0.4
REVERSE_MAX_SPEED = 1.0     # m/s, lift off the throttle above this
REVERSE_STEER_SIGN = 1.0    # flip to -1.0 only if the car turns the wrong way when reversing
TURN_DONE_ERR = 1.2         # rad, heading error to the track direction that ends the turn

# speed PI
KP_V = 0.3
KI_V = 0.1
THROTTLE_FF = 0.2


# path planner (Dubins)
d_hard = 1.3                 # closer than this to a cone: forbidden
d_soft = 1.8                 # between d_hard and d_soft: penalised
PLAN_W = 6.0                 # weight of the soft-zone penalty
PLAN_LANES = 7               # sideways candidates per waypoint
PLAN_WP_SPACING = 3.0        # distance between waypoints along the track [m]
PLAN_RADIUS = 5.0            # turning radius of the Dubins paths [m]
PLAN_ARC_W = 1.0             # extra cost per metre driven on an arc (prefers straighter paths)
PLAN_CENTRE_SMOOTH = 6       # smoothing passes on the track centre before planning
PLAN_SMOOTH_ITERS = 10       # smoothing passes on the planned path
KAPPA_WIN = 9        # points used to smooth curvature (odd number)

# racing-line point search windows, in metres (converted to points using the point spacing)
LOCATE_BACK = 2.5
LOCATE_AHEAD = 20.0

# lateral MPC (racing laps only)
USE_MPC = True
MPC_N = 20           # prediction steps
MPC_DT = 0.1         # s per prediction step (horizon = MPC_N * MPC_DT)
MPC_V_MIN = 1.0      # m/s, lowest speed used inside the model
MPC_Q_Y = 20.0       # weight on sideways error
MPC_Q_PSI = 1.0      # weight on heading error
MPC_Q_END = 5.0      # extra weight on the final step
MPC_R_D = 10.0        # weight on steering changes
MPC_LATENCY = 0.32    # s, delay between command and car response; the MPC starts from the state
                     # predicted this far ahead (0 = off). 0.15-0.2 removed the wobble at 4 m/s; raise it
                     # a little (0.25) if it wobbles at higher speed.
MPC_OFF_SPEED = 1.5  # m/s, while STOPPING below this speed the plain steering is used (the model is poor near standstill)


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

    def drive(self, pose, target, v_target, delta=None):
        # delta: optional steering angle [rad] from the MPC (same sign convention as the PID's delta:
        # positive = turn toward increasing yaw). If given, it replaces the target-based steering.
        x, y, yaw, speed, t = pose
        dt = LOOP_DT if self.prev_t is None else clamp(t - self.prev_t, 0.0, 0.2)
        self.prev_t = t

        # always go back to forward automatic gear, handbrake off
        self.controls.is_manual_gear = False
        self.controls.manual_gear = 0
        self.controls.handbrake = False

        # steering
        dx, dy = target[0] - x, target[1] - y
        error = wrap(math.atan2(dy, dx) - yaw)            # heading error to the target
        if delta is not None:                              # steering angle supplied by the MPC
            delta = clamp(delta, -MAX_STEER, MAX_STEER)
            self.prev_e = error                            # keep the PID derivative state fresh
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
        else:                                              # pure pursuit
            ld = max(math.hypot(dx, dy), 0.5)
            delta = clamp(math.atan2(2.0 * WHEELBASE * math.sin(error), ld), -MAX_STEER, MAX_STEER)
            if abs(error) > math.pi / 2:                   # target behind: full lock
                delta = math.copysign(MAX_STEER, error)
        cmd = STEER_SIGN * delta / MAX_STEER
        if dt > 0:                                         # steering rate limit
            step = STEER_RATE * dt
            cmd = clamp(cmd, self.steer_cmd - step, self.steer_cmd + step)
        self.steer_cmd = cmd
        self.controls.steering = cmd

        # speed: PI with anti-windup, positive = throttle, negative = brake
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
        """Drive backwards. steer in [-1, 1] is the raw steering command."""
        c = self.controls
        c.is_manual_gear = True
        c.manual_gear = -1
        c.gear_immediate = True
        c.handbrake = False
        c.brake = 0.0
        c.throttle = REVERSE_THROTTLE if abs(speed) < REVERSE_MAX_SPEED else 0.0
        c.steering = steer
        self.steer_cmd = steer          # keep the steering rate limiter in sync
        self.int_v = 0.0                # don't carry speed-integral windup into the next drive
        self.client.setCarControls(c)

    def hold(self, steer=None):
        """Stand still (no handbrake) so the gear can be changed safely."""
        c = self.controls
        c.is_manual_gear = False
        c.manual_gear = 0
        c.throttle = 0.0
        c.brake = 1.0
        c.handbrake = False
        if steer is not None:           # pre-set the wheels for the next leg
            c.steering = steer
            self.steer_cmd = steer
        self.int_v = 0.0
        self.client.setCarControls(c)

    def stop(self):
        self.controls.is_manual_gear = False
        self.controls.manual_gear = 0
        self.controls.throttle = 0.0
        self.controls.brake = 1.0
        self.controls.handbrake = True   # hold the car still at the end
        self.client.setCarControls(self.controls)


# perception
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
    # Gates = Delaunay edges joining a blue cone to a yellow cone.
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
    # Store new gates [blue_xy, yellow_xy] in driving order (world frame).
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
        if gates:       # keep left/right consistent even if the y>0 rule flips in a tight bend
            pb, py = gates[-1]
            if (B[0] - Y[0]) * (pb[0] - py[0]) + (B[1] - Y[1]) * (pb[1] - py[1]) < 0:
                B, Y = Y, B
        gates.append([list(B), list(Y)])


# racing line math (no simulator)

def resample_gates(gates, spacing):
    G = np.asarray(gates, dtype=float)
    L, R = G[:, 0, :], G[:, 1, :]
    M = (L + R) / 2.0

    # distance between the midpoints of the gates
    seg = np.hypot(*(np.roll(M, -1, axis=0) - M).T)

    # cumulative distance from the initial point
    s_m = np.concatenate([[0.0], np.cumsum(seg[:-1])])

    # total distance - to find the virtual cone positions
    total = float(s_m[-1] + seg[-1])
    n = max(int(total / spacing), 10)

    # virtual cones
    s_new = np.linspace(0.0, total, n, endpoint=False)

    def interp(A):
        return np.column_stack(
            [np.interp(s_new, s_m, A[:, k], period=total) for k in range(2)])

    return interp(L), interp(R)   # coordinates of the virtual cones


def mapped_mids(gates):
    G = np.asarray(gates, dtype=float)               # (n, 2, 2): [gate][blue/yellow][x/y]
    return (G[:, 0, :] + G[:, 1, :]) / 2.0


def mapped_state(pose, gates):
    # returns (near a mapped gate, facing backwards, point a few gates ahead, track heading)
    if len(gates) < 3:
        return False, False, None, None
    x, y, yaw = pose[:3]
    M = mapped_mids(gates)
    d = np.hypot(M[:, 0] - x, M[:, 1] - y)
    i = int(np.argmin(d))
    if d[i] > MAPPED_NEAR:
        return False, False, None, None
    a, b = M[max(i - 1, 0)], M[min(i + 1, len(M) - 1)]
    tx, ty = b[0] - a[0], b[1] - a[1]                # local track direction (driving order)
    norm = math.hypot(tx, ty)
    if norm < 1e-6:
        return True, False, None, None
    backwards = (tx * math.cos(yaw) + ty * math.sin(yaw)) / norm < 0.0
    j = min(i + FRONTIER_AHEAD, len(M) - 1)
    return True, backwards, (float(M[j, 0]), float(M[j, 1])), math.atan2(ty, tx)


# Dubins planner

def mod2pi(a):
    return a - 2.0 * math.pi * math.floor(a / (2.0 * math.pi))


def dubins_words(alpha, beta, d):
    sa, sb = math.sin(alpha), math.sin(beta)
    ca, cb = math.cos(alpha), math.cos(beta)
    cab = math.cos(alpha - beta)
    out = []

    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        t = math.atan2(cb - ca, d + sa - sb)
        out.append(("LSL", mod2pi(-alpha + t), math.sqrt(p2), mod2pi(beta - t)))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        t = math.atan2(ca - cb, d - sa + sb)
        out.append(("RSR", mod2pi(alpha - t), math.sqrt(p2), mod2pi(-beta + t)))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        q = math.sqrt(p2)
        t = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, q)
        out.append(("LSR", mod2pi(-alpha + t), q, mod2pi(-mod2pi(beta) + t)))
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        q = math.sqrt(p2)
        t = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, q)
        out.append(("RSL", mod2pi(alpha - t), q, mod2pi(beta - t)))
    t = (6.0 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8.0
    if abs(t) <= 1.0:
        p = mod2pi(2 * math.pi - math.acos(t))
        a = mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        out.append(("RLR", a, p, mod2pi(alpha - beta - a + p)))
    t = (6.0 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8.0
    if abs(t) <= 1.0:
        p = mod2pi(2 * math.pi - math.acos(t))
        a = mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        out.append(("LRL", a, p, mod2pi(mod2pi(beta) - alpha - a + p)))
    return out


def dubins(p0, p1, rho):
    c, s = math.cos(p0[2]), math.sin(p0[2])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    theta = mod2pi(math.atan2(ly, lx))
    best = None
    for word, a, b, cc in dubins_words(mod2pi(-theta), mod2pi(p1[2] - p0[2] - theta), math.hypot(lx, ly) / rho):
        lens = (a, b, cc)
        cost = sum(ln if m == "S" else (1.0 + PLAN_ARC_W) * ln for m, ln in zip(word, lens)) * rho
        if best is None or cost < best[0]:
            best = (cost, word, lens)
    return best


def dubins_points(p0, word, lens, rho, spacing):
    x = y = yaw = 0.0
    out = []
    for m, ln in zip(word, lens):
        if ln <= 1e-9:
            continue
        t = np.linspace(0.0, ln, max(int(math.ceil(ln * rho / spacing)), 1) + 1)[1:]
        if m == "S":
            px, py, nyaw = x + rho * t * math.cos(yaw), y + rho * t * math.sin(yaw), yaw
        elif m == "L":
            px = x + rho * (np.sin(yaw + t) - math.sin(yaw))
            py = y - rho * (np.cos(yaw + t) - math.cos(yaw))
            nyaw = yaw + ln
        else:
            px = x - rho * (np.sin(yaw - t) - math.sin(yaw))
            py = y + rho * (np.cos(yaw - t) - math.cos(yaw))
            nyaw = yaw - ln
        out.append(np.column_stack([px, py]))
        x, y, yaw = float(px[-1]), float(py[-1]), nyaw
    if not out:
        return np.empty((0, 2))
    local = np.vstack(out)
    c, s = math.cos(p0[2]), math.sin(p0[2])
    return np.column_stack([p0[0] + c * local[:, 0] - s * local[:, 1],
                            p0[1] + s * local[:, 0] + c * local[:, 1]])


def dubins_plan(C, th, hw, cone_tree, centre_tree, step_idx, d_hard, d_soft, W, rho):
    n = len(C)
    K = PLAN_LANES
    stride = max(int(round(PLAN_WP_SPACING / step_idx)), 1)
    wp = np.arange(0, n - stride + 1, stride)
    M = len(wp)
    nrm = np.column_stack([-np.sin(th), np.cos(th)])
    lim = np.maximum(hw - d_hard, 0.05)
    lanes = np.linspace(-1.0, 1.0, K)
    poses = [[(C[i, 0] + lim[i] * u * nrm[i, 0], C[i, 1] + lim[i] * u * nrm[i, 1], th[i]) for u in lanes]
             for i in wp]

    E = np.full((M, K, K), np.inf)
    for i in range(M):
        i2 = (i + 1) % M
        pts_all, base, sizes = [], [], []
        for k in range(K):
            for j in range(K):
                res = dubins(poses[i][k], poses[i2][j], rho)
                pts = dubins_points(poses[i][k], res[1], res[2], rho, GATE_SPACING)
                pts_all.append(pts)
                base.append(res[0])
                sizes.append(len(pts))
        allp = np.vstack(pts_all)
        dc = cone_tree.query(allp)[0]
        dm, im = centre_tree.query(allp)
        ok = (dc >= d_hard) & (dm <= hw[im])
        pen = np.where(dc < d_soft, ((d_soft - dc) / (d_soft - d_hard)) ** 2, 0.0)
        pos = 0
        for e, sz in enumerate(sizes):
            seg_ok, seg_pen = ok[pos:pos + sz], pen[pos:pos + sz]
            if sz and seg_ok.all():
                E[i, e // K, e % K] = base[e] + W * (base[e] / step_idx) * float(seg_pen.mean())
            pos += sz

    best_total, best_lanes = math.inf, None
    for s0 in range(K):
        V = np.full(K, np.inf)
        V[s0] = 0.0
        back = np.zeros((M, K), dtype=int)
        for i in range(M):
            tot = V[:, None] + E[i]
            back[i] = np.argmin(tot, axis=0)
            V = tot[back[i], np.arange(K)]
        if V[s0] < best_total:
            best_total = V[s0]
            seq = [s0]
            j = s0
            for i in range(M - 1, -1, -1):
                j = int(back[i][j])
                seq.append(j)
            best_lanes = seq[::-1]

    if best_lanes is None or not math.isfinite(best_total):
        return None

    out = []
    for i in range(M):
        p0, p1 = poses[i][best_lanes[i]], poses[(i + 1) % M][best_lanes[i + 1]]
        res = dubins(p0, p1, rho)
        out.append(dubins_points(p0, res[1], res[2], rho, GATE_SPACING))
    return np.vstack(out)


def dubins_line(L, R, d_hard, d_soft, W=PLAN_W, smooth_iters=PLAN_SMOOTH_ITERS):
    C = (L + R) / 2.0
    hw = np.hypot(*(R - L).T) / 2.0
    for _ in range(PLAN_CENTRE_SMOOTH):
        C = 0.25 * np.roll(C, 1, axis=0) + 0.5 * C + 0.25 * np.roll(C, -1, axis=0)
        hw = 0.25 * np.roll(hw, 1) + 0.5 * hw + 0.25 * np.roll(hw, -1)
    tang = np.roll(C, -1, axis=0) - np.roll(C, 1, axis=0)
    th = np.arctan2(tang[:, 1], tang[:, 0])
    step_idx = float(np.hypot(*(np.roll(C, -1, axis=0) - C).T).mean())
    cone_tree, centre_tree = cKDTree(np.vstack([L, R])), cKDTree(C)

    min_r = 1.02 * WHEELBASE / math.tan(MAX_STEER)
    radii = [r for r in (PLAN_RADIUS, 4.0) if r > min_r] + [min_r]
    raw, used = None, d_hard
    for scale in (1.0, 0.85, 0.7):
        used = d_hard * scale
        for rho in radii:
            raw = dubins_plan(C, th, hw, cone_tree, centre_tree, step_idx, used, d_soft, W, rho)
            if raw is not None:
                break
        if raw is not None:
            break
    if raw is None:
        raise RuntimeError("Dubins planner found no feasible loop (track too narrow)")

    closed = np.vstack([raw, raw[:1]])
    seg = np.maximum(np.hypot(*np.diff(closed, axis=0).T), 1e-6)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    m = max(int(s[-1] / GATE_SPACING), 10)
    s_new = np.linspace(0.0, s[-1], m, endpoint=False)
    P = np.column_stack([np.interp(s_new, s, closed[:, k]) for k in range(2)])
    for _ in range(smooth_iters):
        P = 0.25 * np.roll(P, 1, axis=0) + 0.5 * P + 0.25 * np.roll(P, -1, axis=0)

    nrm = np.column_stack([-np.sin(th), np.cos(th)])
    ic = centre_tree.query(P)[1]
    off = np.sum((P - C[ic]) * nrm[ic], axis=1)
    lim = np.maximum(hw[ic] - used, 0.05)
    return P + (np.clip(off, -lim, lim) - off)[:, None] * nrm[ic]


def speed_profile(P, v_top, a_lat, a_acc, a_brk):
    # P - the racing line coordinates

    # vector between the racing points
    d = np.roll(P, -1, axis=0) - P

    # distance between the racing points
    ds = np.hypot(d[:, 0], d[:, 1])

    # heading between the racing points
    th = np.arctan2(d[:, 1], d[:, 0])

    # how much the heading changes
    raw = th - np.roll(th, 1)
    dth = (raw + np.pi) % (2 * np.pi) - np.pi

    # kappa = rate of change of heading wrt arc length
    kappa = np.abs(dth) / (0.5 * (ds + np.roll(ds, 1)))

    # smoothen kappa over KAPPA_WIN points, wrapping around the loop
    half = KAPPA_WIN // 2
    kappa = np.convolve(np.pad(kappa, half, mode='wrap'),
                        np.ones(2 * half + 1) / (2 * half + 1), mode='valid')

    # a_lat = v^2 / R  -->  v = sqrt(a_lat * R)
    v = np.minimum(v_top, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))

    n = len(v)
    for _ in range(2):
        # forward pass (acceleration limit)
        for i in range(n):
            j = (i + 1) % n
            v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2.0 * a_acc * ds[i]))

        # backward pass (braking limit)
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2.0 * a_brk * ds[i]))

    s = np.concatenate([[0.0], np.cumsum(ds[:-1])])   # distance of path points from the start
    lap_time = float(np.sum(ds / np.maximum(0.5 * (v + np.roll(v, -1)), 0.5)))
    return v, s, float(ds.sum()), lap_time


class RacingLine:
    def __init__(self, gates):
        Lb, Rb = resample_gates(gates, GATE_SPACING)
        self.P = dubins_line(Lb, Rb, d_hard, d_soft)
        self.v, self.s, self.total, self.est = speed_profile(self.P, V_TOP, A_LAT, A_ACC, A_BRK)
        self.n = len(self.P)
        self.ds = self.total / self.n
        self.idx = None
        print(f"Racing line: {self.n} points, {self.total:.0f} m, predicted lap {self.est:.1f} s, "
              f"v {self.v.min():.1f}-{self.v.max():.1f} m/s")

    def locate(self, x, y):
        # locating the car on the racing line
        if self.idx is None:
            cand = np.arange(self.n)
        else:
            back = int(LOCATE_BACK / self.ds) + 1
            ahead = int(LOCATE_AHEAD / self.ds) + 1
            cand = np.arange(self.idx - back, self.idx + ahead) % self.n
        d = np.hypot(self.P[cand, 0] - x, self.P[cand, 1] - y)
        k = int(np.argmin(d))
        self.idx = int(cand[k])
        return self.idx, float(d[k])   # nearest index, distance from the path point

    def target(self, idx, speed):
        # the look ahead distance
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
        self.times = []                                       # solve times [s], printed at the end
        self.log = []                                         # (s, e_y, e_psi, delta, speed) per step

        P = self.P
        d = np.roll(P, -1, axis=0) - P
        ds = np.hypot(d[:, 0], d[:, 1])   #distance between each segments
        self.d = d
        self.ds = np.maximum(ds, 1e-6)
        self.th = np.arctan2(d[:, 1], d[:, 0])  #heading angle of each segment
        dth = (self.th - np.roll(self.th, 1) + np.pi) % (2 * np.pi) - np.pi #wraping
        kappa = dth / (0.5 * (self.ds + np.roll(self.ds, 1)))     #1/radius of curvature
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

        step_limit = STEER_RATE * MAX_STEER * MPC_DT           # max steering-angle change per step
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

        # warm-up solve so the problem is compiled now (car standing still), not in the first race step
        self.a.value = np.full(N, MPC_DT * 2.0)
        self.b.value = np.full(N, MPC_DT * 2.0 / WHEELBASE)
        self.g.value = np.zeros(N)
        self.ey0.value, self.epsi0.value, self.dprev.value = 0.2, 0.0, 0.0
        self.problem.solve(solver=cp.OSQP, warm_start=True)

    def _project(self, x, y, i):
        # foot point of the car on the line segment next to the nearest point i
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
        # speed and curvature along the line over the horizon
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
        # The command we compute now only takes effect MPC_LATENCY seconds later. Roll the error
        # state forward over that time with the same model, using the steering we are already applying.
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


# lap 1 target selection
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
        # cones: car-frame detections. Returns (blue, yellow) lists in the car frame.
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
    x, y, yaw = pose[:3]                      # pose BEFORE the lidar read -> same instant
    data = find_cones(client, "Lidar1", "Lidar2")

    blue, yellow = cone_map.update(data, pose)

    # convention: left = positive y, right = negative y
    mids = [m for m in pair_cones(blue, yellow)
            if m["x"] > MIN_AHEAD
            and m["blue"][1] > m["yellow"][1]                                       # blue left of yellow
            and abs(m["blue"][0] - m["yellow"][0]) / m["width"] <= MAX_STEER_SKEW]  # edge goes ACROSS the track
    if not mids:
        return None
    record_gates(gates, mids, x, y, yaw)
    target = min(mids, key=lambda m: abs(math.hypot(m["x"], m["y"]) - LOOKAHEAD))
    return car_to_world(target["x"], target["y"], x, y, yaw)


# in case no cone is in sight
def sweep_target(pose, last_target, t):
    x, y, yaw = pose[:3]
    base = 0.0
    if last_target is not None:
        base = clamp(wrap(math.atan2(last_target[1] - y, last_target[0] - x) - yaw), -0.8, 0.8)
    a = base + SWEEP_AMPLITUDE * math.sin(2.0 * math.pi * t / SWEEP_PERIOD)
    return car_to_world(3.0 * math.cos(a), 3.0 * math.sin(a), x, y, yaw)


# three-point turn
class ThreePointTurn:
    """FWD (full lock) -> BRAKE -> REV (opposite lock) -> BRAKE -> FWD ... until the car
    points along the track. Legs end on distance (timeout as backup), never on a bare timer.
    The gear is only changed while the car is standing still."""

    def __init__(self, heading, pose):
        self.heading = heading                                     # latched target heading (world frame)
        self.dir = 1.0 if wrap(heading - pose[2]) >= 0 else -1.0   # +1 = turn left (CCW)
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
        return STEER_SIGN * self.dir                               # full lock toward the turn

    def _rev_cmd(self):
        # opposite lock, so the nose keeps rotating in the same direction while reversing
        return -STEER_SIGN * self.dir * REVERSE_STEER_SIGN

    def step(self, ctrl, pose):
        x, y, yaw, speed, _ = pose
        err = wrap(self.heading - yaw)
        moved = math.hypot(x - self.xy[0], y - self.xy[1])
        elapsed = time.time() - self.t0
        leg_over = moved >= LEG_DIST or elapsed > LEG_TIMEOUT
        aligned = abs(err) < TURN_DONE_ERR

        if self.phase == "BRAKE":
            if self.next == "REV":
                ctrl.hold(self._rev_cmd())
            elif self.next == "FWD":
                ctrl.hold(self._fwd_cmd())
            else:
                ctrl.hold()
            if abs(speed) < STOP_SPEED and elapsed > MIN_BRAKE_TIME:
                if self.next == "DONE" or aligned:             # standing still and pointing the right way
                    return "DONE"
                self._enter(self.next, pose)
            return "RUNNING"

        if aligned:
            if self.phase == "REV":                            # stop before going forward again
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
        else:                                                  # REV
            ctrl.reverse(self._rev_cmd(), speed)
            if leg_over:
                self.legs += 1
                print(f"Three-point turn: leg {self.legs}, going forward.")
                self._enter("BRAKE", pose, "FWD")
        return "RUNNING"


# plotting

def run_summary(racing, mpc, stats):
    """Everything worth filing with a run, as ordered sections."""
    algo = {
        "Cone detection": "LiDAR radius clustering (KD-tree + connected components)",
        "Cone side / map": "World-frame cone map, nearest-neighbour association",
        "Gate pairing": "Delaunay triangulation",
        "Mapping steering": f"{STEER_MODE} on heading error to lookahead gate",
        "Racing line": "Dubins path planner (lane lattice + dynamic programming)",
        "Line post-processing": "Resample + smoothing + clip to track limits",
        "Speed profile": "Curvature limit + forward/backward accel pass",
        "Racing steering": "Linear MPC (cvxpy + OSQP)" if mpc is not None
                           else f"{STEER_MODE} to lookahead point (no MPC)",
        "Speed control": "PI + feedforward",
    }
    params = {
        "Dubins planner": {
            "lanes per waypoint": PLAN_LANES,
            "waypoint spacing [m]": PLAN_WP_SPACING,
            "turn radius [m]": PLAN_RADIUS,
            "arc cost weight": PLAN_ARC_W,
            "W (soft penalty)": PLAN_W,
            "d_hard / d_soft [m]": f"{d_hard} / {d_soft}",
            "centre smooth passes": PLAN_CENTRE_SMOOTH,
            "path smooth passes": PLAN_SMOOTH_ITERS,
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

    title = "Planned vs driven path (Dubins)"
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

    png, js = f"paths_dubins_{stamp}.png", f"run_dubins_{stamp}.json"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    with open(js, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"saved plot to {png} and summary to {js}")
    plt.show()


def plot_mpc(mpc, filename="mpc_log.png"):
    # sideways error, steering and speed against distance along the line (racing laps only)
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


# maindef main():
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)
    ctrl = Controller(client)

    gates = []
    racing = None
    mpc = None                # RacingMPC, built together with the racing line
    state = "MAPPING"
    laps_done = 0
    lap_dist = 0.0
    prev_idx = None
    progress = 0              # racing-line points travelled
    turn = None               # active ThreePointTurn, or None
    last_target = None
    lost_since = None
    stop_v = 0.0
    resume_state = None
    recover_t0 = 0.0
    recoveries = 0
    sx, sy = get_pose(client)[:2]
    last_xy = (sx, sy)
    lap_t0 = time.time()
    last_print = 0.0
    trail = []                # (x, y, state, speed) every loop, for the plot
    race_lap_times = []       # NEW

    try:
        while state != "DONE":
            loop_start = time.time()
            pose = get_pose(client)   # current position
            x, y, yaw, speed, _ = pose
            trail.append((x, y, state, speed))

            # control
            if state == "MAPPING":
                near, backwards, _, _ = mapped_state(pose, gates)
                if near and backwards:
                    print("Facing backwards on the mapped track, turning around.")
                    state, resume_state, recover_t0 = "RECOVER", "MAPPING", time.time()
                    turn = None

            if state == "MAPPING":
                target = mapping_target(client, pose, gates)
                if target is not None:
                    last_target, lost_since = target, None
                    ctrl.drive(pose, target, MAP_SPEED)
                else:
                    lost_since = lost_since or time.time()
                    if last_target is None or time.time() - lost_since > LOST_TIMEOUT:
                        recoveries += 1
                        if recoveries > MAX_RECOVERIES:
                            print("Too many recoveries, stopping.")
                            state = "DONE"
                        else:
                            print(f"Lost the track, recovery {recoveries}/{MAX_RECOVERIES}.")
                            state, resume_state, recover_t0 = "RECOVER", "MAPPING", time.time()
                            turn = None
                            lost_since = None
                    else:                                   # coast toward the last target, slower
                        ctrl.drive(pose, last_target, MAP_SPEED * LOST_SPEED_FACTOR)

            elif state in ("RACING", "STOPPING"):
                idx, cte = racing.locate(x, y)
                if cte > MAX_CROSS_TRACK and state == "STOPPING":
                    ctrl.hold()                 # off the line while stopping: just brake to a halt, no recovery
                    if speed < 0.2:
                        state = "DONE"
                elif cte > MAX_CROSS_TRACK:
                    recoveries += 1
                    if recoveries > MAX_RECOVERIES:
                        print("Too many recoveries, stopping.")
                        state = "DONE"
                    else:
                        print(f"Off the racing line by {cte:.1f} m, recovery {recoveries}/{MAX_RECOVERIES}.")
                        state, resume_state, recover_t0 = "RECOVER", state, time.time()
                else:
                    if prev_idx is not None:
                        half = racing.n // 2
                        progress += (idx - prev_idx + half) % racing.n - half
                    prev_idx = idx
                    if progress >= (laps_done + 1) * racing.n:
                        laps_done += 1
                        lap_s = time.time() - lap_t0                      # CHANGED
                        race_lap_times.append(lap_s)                      # NEW
                        print(f"Racing lap {laps_done}: {lap_s:.1f} s")   # CHANGED
                        lap_t0 = time.time()
                        if laps_done >= RACE_LAPS and state == "RACING":
                            print("Race laps finished, slowing down.")
                            state, stop_v = "STOPPING", speed
                    target = racing.target(idx, speed)

                    # MPC steering angle (None -> the old target-based steering is used instead)
                    mpc_delta = None
                    if mpc is not None and not (state == "STOPPING" and speed < MPC_OFF_SPEED):
                        prev_delta = STEER_SIGN * ctrl.steer_cmd * MAX_STEER   # last applied steering angle
                        mpc_delta = mpc.steer(pose, idx, prev_delta)

                    if state == "STOPPING":
                        stop_v = max(0.0, stop_v - STOP_DECEL * LOOP_DT)
                        # still slow down for corners while stopping
                        ctrl.drive(pose, target, min(stop_v, racing.speed_ref(idx, speed)), mpc_delta)
                        if stop_v == 0.0 and speed < 0.2:
                            state = "DONE"
                    else:
                        ctrl.drive(pose, target, racing.speed_ref(idx, speed), mpc_delta)

            elif state == "RECOVER":
                if time.time() - recover_t0 > RECOVER_TIMEOUT:
                    print("Recovery timed out, stopping.")
                    turn = None
                    state = "DONE"

                elif resume_state == "MAPPING":
                    near, backwards, _, heading = mapped_state(pose, gates)

                    if turn is None and near and backwards and heading is not None:
                        turn = ThreePointTurn(heading, pose)
                        print("Facing backwards: starting turn.")

                    if turn is not None:
                        status = turn.step(ctrl, pose)
                        if status == "DONE":
                            turn = None
                            ctrl.drive(pose, car_to_world(3.0, 0.0, x, y, yaw), RECOVER_SPEED)
                        elif status == "FAILED":
                            print("Turn failed after too many legs, stopping.")
                            turn = None
                            state = "DONE"
                    else:
                        target = mapping_target(client, pose, gates)
                        if target is not None:
                            print("Track found again, resuming mapping.")
                            state, last_target, lost_since = "MAPPING", target, None
                            ctrl.drive(pose, target, MAP_SPEED)
                        else:
                            ctrl.drive(pose, sweep_target(pose, last_target, time.time() - recover_t0),
                                       RECOVER_SPEED)

                else:
                    # racing line is known: drive back toward it, then resume
                    racing.idx = None                       # global search, we may be far away
                    idx, cte = racing.locate(x, y)
                    d = racing.P[(idx + 1) % racing.n] - racing.P[idx]
                    aligned = d[0] * math.cos(yaw) + d[1] * math.sin(yaw) > 0
                    if cte < REJOIN_CTE and aligned:
                        print("Back on the racing line, resuming.")
                        state = resume_state      # keep prev_idx so lap progress stays right
                    ctrl.drive(pose, racing.target(idx, 0.0), RECOVER_SPEED)

            # mapping
            if state == "MAPPING":
                lap_dist += math.hypot(x - last_xy[0], y - last_xy[1])
                last_xy = (x, y)
                if lap_dist > MIN_LAP_DIST and math.hypot(x - sx, y - sy) < 3.0:
                    print(f"Lap 1 done: {time.time() - lap_t0:.1f} s, {lap_dist:.0f} m, {len(gates)} gates")
                    if len(gates) < MIN_GATES:
                        print("Too few gates recorded; mapping another lap.")
                    else:
                        ctrl.hold()          # stand still while the line + MPC are built (this blocks the loop)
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
        ctrl.stop()                         # always runs (also on Ctrl+C or an error)
        print("stopped")
        with open("gates.json", "w") as f:
            json.dump(gates, f)
        if racing is not None:
            with open("racing_line.json", "w") as f:
                json.dump({"line": racing.P.tolist(), "speed": racing.v.tolist()}, f)
        print(f"saved {len(gates)} gates" + (", racing line" if racing is not None else ""))

        stats = {                                            # NEW
            "gates": len(gates),
            "race_laps_s": race_lap_times,
            "recoveries": recoveries,
        }
        if mpc is not None and mpc.times:
            t = np.array(mpc.times) * 1000.0
            stats["mpc_ms"] = f"{t.mean():.1f} / {t.max():.1f}"   # NEW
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
            plot_paths(gates, racing, trail, mpc, stats)     # CHANGED (last, plt.show() blocks)
        except Exception as e:
            print(f"plot failed: {e}")

def main():
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)
    ctrl = Controller(client)

    gates = []
    racing = None
    mpc = None                # RacingMPC, built together with the racing line
    state = "MAPPING"
    laps_done = 0
    lap_dist = 0.0
    prev_idx = None
    progress = 0              # racing-line points travelled
    turn = None               # active ThreePointTurn, or None
    last_target = None
    lost_since = None
    stop_v = 0.0
    resume_state = None
    recover_t0 = 0.0
    recoveries = 0
    sx, sy = get_pose(client)[:2]
    last_xy = (sx, sy)
    lap_t0 = time.time()
    last_print = 0.0
    trail = []                # (x, y, state, speed) every loop, for the plot
    race_lap_times = []       # NEW

    try:
        while state != "DONE":
            loop_start = time.time()
            pose = get_pose(client)   # current position
            x, y, yaw, speed, _ = pose
            trail.append((x, y, state, speed))

            # control
            if state == "MAPPING":
                near, backwards, _, _ = mapped_state(pose, gates)
                if near and backwards:
                    print("Facing backwards on the mapped track, turning around.")
                    state, resume_state, recover_t0 = "RECOVER", "MAPPING", time.time()
                    turn = None

            if state == "MAPPING":
                target = mapping_target(client, pose, gates)
                if target is not None:
                    last_target, lost_since = target, None
                    ctrl.drive(pose, target, MAP_SPEED)
                else:
                    lost_since = lost_since or time.time()
                    if last_target is None or time.time() - lost_since > LOST_TIMEOUT:
                        recoveries += 1
                        if recoveries > MAX_RECOVERIES:
                            print("Too many recoveries, stopping.")
                            state = "DONE"
                        else:
                            print(f"Lost the track, recovery {recoveries}/{MAX_RECOVERIES}.")
                            state, resume_state, recover_t0 = "RECOVER", "MAPPING", time.time()
                            turn = None
                            lost_since = None
                    else:                                   # coast toward the last target, slower
                        ctrl.drive(pose, last_target, MAP_SPEED * LOST_SPEED_FACTOR)

            elif state in ("RACING", "STOPPING"):
                idx, cte = racing.locate(x, y)
                if cte > MAX_CROSS_TRACK and state == "STOPPING":
                    ctrl.hold()                 # off the line while stopping: just brake to a halt, no recovery
                    if speed < 0.2:
                        state = "DONE"
                elif cte > MAX_CROSS_TRACK:
                    recoveries += 1
                    if recoveries > MAX_RECOVERIES:
                        print("Too many recoveries, stopping.")
                        state = "DONE"
                    else:
                        print(f"Off the racing line by {cte:.1f} m, recovery {recoveries}/{MAX_RECOVERIES}.")
                        state, resume_state, recover_t0 = "RECOVER", state, time.time()
                else:
                    if prev_idx is not None:
                        half = racing.n // 2
                        progress += (idx - prev_idx + half) % racing.n - half
                    prev_idx = idx
                    if progress >= (laps_done + 1) * racing.n:
                        laps_done += 1
                        lap_s = time.time() - lap_t0                      # CHANGED
                        race_lap_times.append(lap_s)                      # NEW
                        print(f"Racing lap {laps_done}: {lap_s:.1f} s")   # CHANGED
                        lap_t0 = time.time()
                        if laps_done >= RACE_LAPS and state == "RACING":
                            print("Race laps finished, slowing down.")
                            state, stop_v = "STOPPING", speed
                    target = racing.target(idx, speed)

                    # MPC steering angle (None -> the old target-based steering is used instead)
                    mpc_delta = None
                    if mpc is not None and not (state == "STOPPING" and speed < MPC_OFF_SPEED):
                        prev_delta = STEER_SIGN * ctrl.steer_cmd * MAX_STEER   # last applied steering angle
                        mpc_delta = mpc.steer(pose, idx, prev_delta)

                    if state == "STOPPING":
                        stop_v = max(0.0, stop_v - STOP_DECEL * LOOP_DT)
                        # still slow down for corners while stopping
                        ctrl.drive(pose, target, min(stop_v, racing.speed_ref(idx, speed)), mpc_delta)
                        if stop_v == 0.0 and speed < 0.2:
                            state = "DONE"
                    else:
                        ctrl.drive(pose, target, racing.speed_ref(idx, speed), mpc_delta)

            elif state == "RECOVER":
                if time.time() - recover_t0 > RECOVER_TIMEOUT:
                    print("Recovery timed out, stopping.")
                    turn = None
                    state = "DONE"

                elif resume_state == "MAPPING":
                    near, backwards, _, heading = mapped_state(pose, gates)

                    if turn is None and near and backwards and heading is not None:
                        turn = ThreePointTurn(heading, pose)
                        print("Facing backwards: starting turn.")

                    if turn is not None:
                        status = turn.step(ctrl, pose)
                        if status == "DONE":
                            turn = None
                            ctrl.drive(pose, car_to_world(3.0, 0.0, x, y, yaw), RECOVER_SPEED)
                        elif status == "FAILED":
                            print("Turn failed after too many legs, stopping.")
                            turn = None
                            state = "DONE"
                    else:
                        target = mapping_target(client, pose, gates)
                        if target is not None:
                            print("Track found again, resuming mapping.")
                            state, last_target, lost_since = "MAPPING", target, None
                            ctrl.drive(pose, target, MAP_SPEED)
                        else:
                            ctrl.drive(pose, sweep_target(pose, last_target, time.time() - recover_t0),
                                       RECOVER_SPEED)

                else:
                    # racing line is known: drive back toward it, then resume
                    racing.idx = None                       # global search, we may be far away
                    idx, cte = racing.locate(x, y)
                    d = racing.P[(idx + 1) % racing.n] - racing.P[idx]
                    aligned = d[0] * math.cos(yaw) + d[1] * math.sin(yaw) > 0
                    if cte < REJOIN_CTE and aligned:
                        print("Back on the racing line, resuming.")
                        state = resume_state      # keep prev_idx so lap progress stays right
                    ctrl.drive(pose, racing.target(idx, 0.0), RECOVER_SPEED)

            # mapping
            if state == "MAPPING":
                lap_dist += math.hypot(x - last_xy[0], y - last_xy[1])
                last_xy = (x, y)
                if lap_dist > MIN_LAP_DIST and math.hypot(x - sx, y - sy) < 3.0:
                    print(f"Lap 1 done: {time.time() - lap_t0:.1f} s, {lap_dist:.0f} m, {len(gates)} gates")
                    if len(gates) < MIN_GATES:
                        print("Too few gates recorded; mapping another lap.")
                    else:
                        ctrl.hold()          # stand still while the line + MPC are built (this blocks the loop)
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
        ctrl.stop()                         # always runs (also on Ctrl+C or an error)
        print("stopped")
        with open("gates.json", "w") as f:
            json.dump(gates, f)
        if racing is not None:
            with open("racing_line.json", "w") as f:
                json.dump({"line": racing.P.tolist(), "speed": racing.v.tolist()}, f)
        print(f"saved {len(gates)} gates" + (", racing line" if racing is not None else ""))

        stats = {                                            # NEW
            "gates": len(gates),
            "race_laps_s": race_lap_times,
            "recoveries": recoveries,
        }
        if mpc is not None and mpc.times:
            t = np.array(mpc.times) * 1000.0
            stats["mpc_ms"] = f"{t.mean():.1f} / {t.max():.1f}"   # NEW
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
            plot_paths(gates, racing, trail, mpc, stats)     # CHANGED (last, plt.show() blocks)
        except Exception as e:
            print(f"plot failed: {e}")


if __name__ == "__main__":
    main()