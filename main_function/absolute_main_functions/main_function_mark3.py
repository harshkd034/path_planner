# FSDS cascaded controller - mark3
# lap 1: map the track slowly, then build a min-curvature racing line + speed profile,
# then race RACE_LAPS laps with pure pursuit and stop smoothly.
#
# Changes vs mark2 (see bottom of file for the short list):
#   persistent controller, real pure pursuit, steering rate limit, spatial cone clustering,
#   gate-orientation fix, lap counting by line progress, lost-track / off-line failsafes,
#   smooth final stop, no more nested drive_to() loops.

import json
import math
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay, cKDTree
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# ---------------- car / sensor ----------------
MAX_STEER = math.radians(25)   # max steering angle of the car [rad]
WHEELBASE = 1.53               # m, CHECK against your vehicle settings
STEER_SIGN = -1.0              # same convention as mark2 (controls.steering = -steer/MAX_STEER)
STEER_RATE = 4.0               # max change of normalised steering command per second
LOOP_DT = 0.05                 # s, control loop period

# ---------------- cone detection ----------------
CONE_RANGE = 7.0        # ignore cones farther than this from the car [m]
GROUP_GAP = 0.1         # lidar points closer than this belong to one cone [m]
MIN_GROUP_POINTS = 3    # a cone needs at least this many lidar points
MAX_CONE_SIZE = 0.5     # clusters wider than this are not cones (walls, ground) [m]
MIN_TRACK_WIDTH = 2.0
MAX_TRACK_WIDTH = 6.0
MIN_AHEAD = 1.0
LOOKAHEAD = 3.0         # mapping-lap target distance [m]

# ---------------- mapping lap ----------------
MAP_SPEED = 1.2         # m/s
LOST_SPEED_FACTOR = 0.6 # slow down when no gate is visible
LOST_TIMEOUT = 2.0      # s without any gate -> stop
MIN_GATES = 15
MIN_LAP_DIST = 40.0
GATE_DEDUP = 1.5
MAX_GATE_SKEW = 0.6     # gate recording: |cos| of angle between gate edge and car heading
MAX_STEER_SKEW = 0.85   # same test for steering targets (looser, bends need it)

# persistent cone side labels (fixes "two yellow cones taken as a gate")
LABEL_X_MAX = 5.0       # m, only label a cone once it is this close ahead (y-sign is reliable near the car)
LABEL_X_MIN = -1.5      # m, ... and not more than this far behind
LABEL_MIN_Y = 0.4       # m, cones this close to the car's x-axis are too ambiguous to label yet
MATCH_DIST = 0.6        # m, a detection this close to a known cone is that cone

# ---------------- racing ----------------
V_TOP = 6.0
A_LAT = 3.0
A_ACC = 2.0
A_BRK = 4.0
CAR_MARGIN = 1.0
GATE_SPACING = 1.0
LD_MIN = 3.0
LD_GAIN = 0.5
LD_MAX = 12.0
RACE_LAPS = 3
SPEED_LOOKAHEAD_T = 0.3 # s, read the speed profile this far ahead to hide actuator lag
MAX_CROSS_TRACK = 2.5   # m, farther from the line than this -> stop
STOP_DECEL = 0.7 * A_BRK

# ---------------- recovery (lost track / off the line) ----------------
RECOVER_SPEED = 0.8     # m/s while searching
RECOVER_TIMEOUT = 20.0  # s per recovery attempt before giving up
MAX_RECOVERIES = 5      # total attempts before giving up
REJOIN_CTE = 1.0        # m, close enough to the racing line to resume racing
SWEEP_AMPLITUDE = 0.5   # rad, how far the search sweeps left/right
SWEEP_PERIOD = 6.0      # s

# ---------------- speed PI ----------------
KP_V = 0.3
KI_V = 0.1
THROTTLE_FF = 0.2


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


# ======================================================================
# controller (state persists between steps, unlike mark2's drive_to)
# ======================================================================
class Controller:
    def __init__(self, client):
        self.client = client
        self.controls = fsds.CarControls()
        self.int_v = 0.0
        self.steer_cmd = 0.0
        self.prev_t = None

    def drive(self, pose, target, v_target):
        x, y, yaw, speed, t = pose
        dt = LOOP_DT if self.prev_t is None else clamp(t - self.prev_t, 0.0, 0.2)
        self.prev_t = t

        # --- steering: pure pursuit  delta = atan(2 L sin(alpha) / ld)
        dx, dy = target[0] - x, target[1] - y
        alpha = wrap(math.atan2(dy, dx) - yaw)
        ld = max(math.hypot(dx, dy), 0.5)
        delta = clamp(math.atan2(2.0 * WHEELBASE * math.sin(alpha), ld), -MAX_STEER, MAX_STEER)
        cmd = STEER_SIGN * delta / MAX_STEER
        if dt > 0:                                   # steering rate limit
            step = STEER_RATE * dt
            cmd = clamp(cmd, self.steer_cmd - step, self.steer_cmd + step)
        self.steer_cmd = cmd
        self.controls.steering = cmd

        # --- speed: PI with anti-windup, positive = throttle, negative = brake
        v_err = v_target - speed
        ff = THROTTLE_FF if v_target > 0.3 else 0.0
        u = ff + KP_V * v_err + KI_V * self.int_v
        saturated = (u > 1.0 and v_err > 0) or (u < -1.0 and v_err < 0)
        if dt > 0 and not saturated:
            self.int_v = clamp(self.int_v + v_err * dt, -2.0, 2.0)
        self.controls.throttle = clamp(u, 0.0, 1.0)
        self.controls.brake = clamp(-u, 0.0, 1.0)
        self.client.setCarControls(self.controls)

    def stop(self):
        self.controls.throttle = 0.0
        self.controls.brake = 1.0
        self.client.setCarControls(self.controls)


# ======================================================================
# perception
# ======================================================================
def find_cones(client, lidar1, lidar2, cones_range_cutoff=CONE_RANGE):
    """Cluster lidar points spatially (connected components within GROUP_GAP).
    Unlike scan-order grouping this also merges points of one cone that are not
    consecutive in the cloud (two lidars, scan wrap-around)."""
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


def sep_cones(data):
    # side of the car: y > 0 one side, y <= 0 the other
    blue = [c for c in data if c["y"] > 0]
    yellow = [c for c in data if c["y"] <= 0]
    return blue, yellow


def pair_cones(blue, yellow):
    """Gates = Delaunay edges joining a blue cone to a yellow cone."""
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
    """Store new gates [blue_xy, yellow_xy] in driving order (world frame)."""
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


# ======================================================================
# racing line math (no simulator)
# ======================================================================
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


def min_curvature_line(L, R, car_margin):
    n = len(L)
    W = R - L
    width = np.maximum(np.hypot(W[:, 0], W[:, 1]), 1e-3)
    lo = np.minimum(0.45, car_margin / width)
    hi = 1.0 - lo
    I = np.eye(n)
    D = -2.0 * I + np.roll(I, 1, axis=1) + np.roll(I, -1, axis=1)
    A = np.vstack([D * W[:, 0][None, :], D * W[:, 1][None, :], 0.01 * I])
    b = np.concatenate([-D @ L[:, 0], -D @ L[:, 1], 0.005 * np.ones(n)])
    alpha = lsq_linear(A, b, bounds=(lo, hi)).x
    return L + alpha[:, None] * W


def speed_profile(P, v_top, a_lat, a_acc, a_brk):
    d = np.roll(P, -1, axis=0) - P
    ds = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(d[:, 1], d[:, 0])
    dth = np.angle(np.exp(1j * (th - np.roll(th, 1))))
    kappa = np.abs(dth) / (0.5 * (ds + np.roll(ds, 1)))
    kappa = np.convolve(np.pad(kappa, 2, mode='wrap'), np.ones(5) / 5.0, mode='valid')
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
        self.P = min_curvature_line(Lb, Rb, CAR_MARGIN)
        self.v, self.s, self.total, self.est = speed_profile(self.P, V_TOP, A_LAT, A_ACC, A_BRK)
        self.n = len(self.P)
        self.ds = self.total / self.n
        self.idx = None
        print(f"Racing line: {self.n} points, {self.total:.0f} m, predicted lap {self.est:.1f} s, "
              f"v {self.v.min():.1f}-{self.v.max():.1f} m/s")

    def locate(self, x, y):
        """Nearest line index (global search first time, then a window) and cross-track distance."""
        if self.idx is None:
            cand = np.arange(self.n)
        else:
            cand = np.arange(self.idx - 5, self.idx + 40) % self.n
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


# ======================================================================
# lap 1 target selection
# ======================================================================
class ConeMap:
    """World-frame memory of cones with a persistent side label (0 = blue, 1 = yellow).
    A cone is labelled once, while it is close to the car and clearly on one side; after that
    the label sticks, even if the car later drifts so that the cone is on the 'other' side
    of its x-axis. Cones not labelled yet are never used for gates."""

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
        """cones: car-frame detections. Returns (blue, yellow) lists in the car frame."""
        x, y, yaw = pose[:3]
        blue, yellow = [], []
        for c in cones:
            wx, wy = car_to_world(c["x"], c["y"], x, y, yaw)
            k = self._match(wx, wy)
            if k is None:
                self.xy = np.vstack([self.xy, [wx, wy]])
                self.label.append(-1)
                k = len(self.label) - 1
            if (self.label[k] == -1 and LABEL_X_MIN < c["x"] < LABEL_X_MAX
                    and abs(c["y"]) > LABEL_MIN_Y):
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
    mids = [m for m in pair_cones(blue, yellow)
            if m["x"] > MIN_AHEAD
            and m["blue"][1] > m["yellow"][1]                                   # blue left of yellow
            and abs(m["blue"][0] - m["yellow"][0]) / m["width"] <= MAX_STEER_SKEW]  # edge goes ACROSS the track
    if not mids:
        return None
    record_gates(gates, mids, x, y, yaw)
    target = min(mids, key=lambda m: abs(math.hypot(m["x"], m["y"]) - LOOKAHEAD))
    return car_to_world(target["x"], target["y"], x, y, yaw)


def sweep_target(pose, last_target, t):
    """Search target: aim toward the last good target, swinging left/right so the lidar
    sees new cones. Pure pursuit then creeps the car in that direction."""
    x, y, yaw = pose[:3]
    base = 0.0
    if last_target is not None:
        base = clamp(wrap(math.atan2(last_target[1] - y, last_target[0] - x) - yaw), -0.8, 0.8)
    a = base + SWEEP_AMPLITUDE * math.sin(2.0 * math.pi * t / SWEEP_PERIOD)
    return car_to_world(3.0 * math.cos(a), 3.0 * math.sin(a), x, y, yaw)


# ======================================================================
# main
# ======================================================================
def main():
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)
    ctrl = Controller(client)

    gates = []
    racing = None
    state = "MAPPING"
    laps_done = 0
    lap_dist = 0.0
    prev_idx = None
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

    try:
        while state != "DONE":
            loop_start = time.time()
            pose = get_pose(client)
            x, y, yaw, speed, _ = pose

            # ---------------- control ----------------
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
                    else:                                   # coast toward the last target, slower
                        ctrl.drive(pose, last_target, MAP_SPEED * LOST_SPEED_FACTOR)

            elif state in ("RACING", "STOPPING"):
                idx, cte = racing.locate(x, y)
                if cte > MAX_CROSS_TRACK:
                    recoveries += 1
                    if recoveries > MAX_RECOVERIES:
                        print("Too many recoveries, stopping.")
                        state = "DONE"
                    else:
                        print(f"Off the racing line by {cte:.1f} m, recovery {recoveries}/{MAX_RECOVERIES}.")
                        state, resume_state, recover_t0 = "RECOVER", state, time.time()
                else:
                    if prev_idx is not None and idx < prev_idx - racing.n // 2:
                        laps_done += 1                      # index wrapped = crossed the lap start
                        print(f"Racing lap {laps_done}: {time.time() - lap_t0:.1f} s")
                        lap_t0 = time.time()
                        if laps_done >= RACE_LAPS and state == "RACING":
                            print("Race laps finished, slowing down.")
                            state, stop_v = "STOPPING", speed
                    prev_idx = idx
                    target = racing.target(idx, speed)
                    if state == "STOPPING":
                        stop_v = max(0.0, stop_v - STOP_DECEL * LOOP_DT)
                        ctrl.drive(pose, target, stop_v)
                        if stop_v == 0.0 and speed < 0.2:
                            state = "DONE"
                    else:
                        ctrl.drive(pose, target, racing.speed_ref(idx, speed))

            elif state == "RECOVER":
                if time.time() - recover_t0 > RECOVER_TIMEOUT:
                    print("Recovery timed out, stopping.")
                    state = "DONE"
                elif resume_state == "MAPPING":
                    # creep and sweep until the lidar sees gates again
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
                    if cte < REJOIN_CTE:
                        print("Back on the racing line, resuming.")
                        state, prev_idx = resume_state, None   # None: don't miscount a lap
                    ctrl.drive(pose, racing.target(idx, 0.0), RECOVER_SPEED)

            # ---------------- mapping-lap bookkeeping ----------------
            if state == "MAPPING":
                lap_dist += math.hypot(x - last_xy[0], y - last_xy[1])
                last_xy = (x, y)
                if lap_dist > MIN_LAP_DIST and math.hypot(x - sx, y - sy) < 3.0:
                    print(f"Lap 1 done: {time.time() - lap_t0:.1f} s, {lap_dist:.0f} m, {len(gates)} gates")
                    if len(gates) < MIN_GATES:
                        print("Too few gates recorded; mapping another lap.")
                    else:
                        try:
                            racing = RacingLine(gates)
                            state, prev_idx = "RACING", None
                        except Exception as e:
                            print(f"Racing line failed: {e}. Mapping another lap.")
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


if __name__ == "__main__":
    main()