#dense virtual gates (spline) + lap-count fix on top of: mapped-section check, handbrake + reverse gear (three-point turn)
#nto mucch differenc - 71.3 s slows it down

import json
import math
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay, cKDTree
from scipy.interpolate import CubicSpline
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# car/sensor
MAX_STEER = math.radians(25)   # max steering angle of the car [rad]
WHEELBASE = 1.53
STEER_SIGN = -1.0
STEER_RATE = 5.0               # max change of normalised steering command per second
LOOP_DT = 0.05                 # s, control loop period
STEER_MODE="P"                 # NOTE: only "PID" uses the PID branch; anything else runs pure pursuit
KP_STEER=1.0
KI_STEER=0.0
KD_STEER=0.0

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
LOST_TIMEOUT = 2.0      # s without any gate -> stop
MIN_GATES = 15
MIN_LAP_DIST = 40.0
GATE_DEDUP = 1.5

#NOTE
MAX_GATE_SKEW = 0.6     #
MAX_STEER_SKEW = 0.85   # largest forward offset that is acceptabel between ghe gaete 2 coens

# fixng two yellow cones taken as a gate
LABEL_X_MAX = 5.0
LABEL_X_MIN = -1.5
LABEL_MIN_Y = 0.4
MATCH_DIST = 0.6

# racing lap
V_TOP = 6.5
A_LAT = 1.6
A_ACC = 2.0
A_BRK = 2.5

CAR_MARGIN = 1.0  #mi safe distacbne the car mist be fo rsafety
GATE_SPACING = 0.5  #spacing of the DENSE virtual gates built from the mapped gates (was 1.0)
MAX_LINE_POINTS = 800   # cap on racing-line points so the optimiser stays fast on long tracks
CURV_SMOOTH_DIST = 3.0  # m, curvature is averaged over this distance (independent of spacing)
LD_MIN = 3.0
LD_GAIN = 0.5  #extra meters you add for evry increase in speed
LD_MAX = 12.0
RACE_LAPS = 3
SPEED_LOOKAHEAD_T = 0.4 #read the speed profile this far ahead to hide actuator lag
MAX_CROSS_TRACK = 2.5   #farther from the line than this -> stop
STOP_DECEL = 0.7 * A_BRK

# recovery
RECOVER_SPEED = 0.8
RECOVER_TIMEOUT = 30.0
MAX_RECOVERIES = 5
REJOIN_CTE = 1.0
SWEEP_AMPLITUDE = 0.5
SWEEP_PERIOD = 6.0
MAPPED_NEAR=3.0   #closert thsan this to the maoppedd gate, on mapped section
FRONTIER_AHEAD=4   #gatedd  ahead of the caar t decdie when is retracing

# reverse / three-point turn (used when the car faces backwards on the mapped track)
USE_REVERSE = True
REVERSE_TIME = 1.5          # s of reversing per attempt
FORWARD_TIME = 1.5          # s of driving forward before deciding to reverse again
REVERSE_THROTTLE = 0.4      # throttle while in reverse gear
REVERSE_STEER_SIGN = 1.0    # flip to -1.0 if the car turns the wrong way when reversing
TURN_DONE_ERR = 1.2         # rad: heading error to the frontier above which we still need to turn

#speed PI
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

    def drive(self, pose, target, v_target):
        x, y, yaw, speed, t = pose
        dt = LOOP_DT if self.prev_t is None else clamp(t - self.prev_t, 0.0, 0.2)
        self.prev_t = t

        # always go back to forward automatic gear, handbrake off
        self.controls.is_manual_gear = False
        self.controls.manual_gear = 0
        self.controls.handbrake = False

        #steering
        dx, dy = target[0] - x, target[1] - y
        error = wrap(math.atan2(dy, dx) - yaw)            # heading error to the target
        if STEER_MODE == "PID":
            D = 0.0
            if self.prev_e is not None and dt > 0:
                raw = wrap(error - self.prev_e) / dt
                self.d_filt = 0.7 * self.d_filt + 0.3 * clamp(raw, -5.0, 5.0)   # filtered, no spikes
                D = self.d_filt
            self.prev_e = error
            if dt > 0:
                self.int_e = clamp(self.int_e + error * dt, -1.0, 1.0)
            delta = clamp(KP_STEER * error + KI_STEER * self.int_e + KD_STEER * D,
                          -MAX_STEER, MAX_STEER)
        else:                                              # pure pursuit
            ld = max(math.hypot(dx, dy), 0.5)
            delta = clamp(math.atan2(2.0 * WHEELBASE * math.sin(error), ld), -MAX_STEER, MAX_STEER)
        cmd = STEER_SIGN * delta / MAX_STEER
        if dt > 0:                                   # steering rate limit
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

    def reverse(self, steer, throttle=REVERSE_THROTTLE):
        """Drive backwards. steer in [-1, 1] is the raw steering command (same units as controls.steering)."""
        c = self.controls
        c.is_manual_gear = True
        c.manual_gear = -1
        c.gear_immediate = True
        c.handbrake = False
        c.brake = 0.0
        c.throttle = throttle
        c.steering = steer
        self.steer_cmd = steer          # keep the steering rate limiter in sync
        self.int_v = 0.0                # don't carry speed-integral windup into the next forward drive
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


def sep_cones(data):
    # side of the car: y > 0 one side, y <= 0 the other
    blue = [c for c in data if c["y"] > 0]
    yellow = [c for c in data if c["y"] <= 0]
    return blue, yellow


def pair_cones(blue, yellow):
    #Gates = Delaunay edges joining a blue cone to a yellow cone.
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
    #Store new gates [blue_xy, yellow_xy] in driving order (world frame).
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
    """Dense VIRTUAL gates on a smooth closed curve (periodic cubic spline, not straight lines).
    Left and right boundaries use the same distance parameter (distance along the centre line),
    so row i of L and row i of R still lie on one cross-section of the track."""
    G = np.asarray(gates, dtype=float)

    # drop gates sitting on top of the next one (the spline needs strictly increasing distance)
    M = (G[:, 0, :] + G[:, 1, :]) / 2.0
    seg = np.hypot(*(np.roll(M, -1, axis=0) - M).T)
    G = G[seg > 0.05]
    L, R = G[:, 0, :], G[:, 1, :]
    M = (L + R) / 2.0

    #distance between the midpoints of the gates (closing step included)
    seg = np.hypot(*(np.roll(M, -1, axis=0) - M).T)

    #cumulative distance from the initial gate
    s_m = np.concatenate([[0.0], np.cumsum(seg[:-1])])

    #total lap length - used to place the virtual gates
    total = float(s_m[-1] + seg[-1])

    spacing = max(spacing, total / MAX_LINE_POINTS)          # never more than MAX_LINE_POINTS
    n = max(int(total / spacing), 10)

    #distances of the virtual gates
    s_new = np.linspace(0.0, total, n, endpoint=False)
    s_closed = np.append(s_m, total)                         # close the loop: point `total` == point 0

    #coordinates of the virtual gates
    def smooth(A):
        Ac = np.vstack([A, A[:1]])
        try:
            return CubicSpline(s_closed, Ac, bc_type='periodic')(s_new)
        except Exception:                                    # fall back to straight-line interpolation
            return np.column_stack(
                [np.interp(s_new, s_m, A[:, k], period=total) for k in range(2)])

    return smooth(L), smooth(R)


def mapped_mids(gates):
    G = np.asarray(gates, dtype=float)               # (n, 2, 2): [gate][blue/yellow][x/y]
    return (G[:, 0, :] + G[:, 1, :]) / 2.0


def mapped_state(pose, gates):

    if len(gates) < 3:
        return False, False, None
    x, y, yaw = pose[:3]
    M = mapped_mids(gates)
    d = np.hypot(M[:, 0] - x, M[:, 1] - y)
    i = int(np.argmin(d))
    if d[i] > MAPPED_NEAR:
        return False, False, None
    a, b = M[max(i - 1, 0)], M[min(i + 1, len(M) - 1)]
    tx, ty = b[0] - a[0], b[1] - a[1]                # local track direction (driving order)
    norm = math.hypot(tx, ty)
    if norm < 1e-6:
        return True, False, None
    backwards = (tx * math.cos(yaw) + ty * math.sin(yaw)) / norm < 0.0
    j = min(i + FRONTIER_AHEAD, len(M) - 1)
    return True, backwards, (float(M[j, 0]), float(M[j, 1]))

def min_curvature_line(L, R, car_margin, spacing=1.0):
    n = len(L)

    #vector from left cone to right cone
    W = R - L

    #track width at every gate; 1e-3 avoids a zero division
    width = np.maximum(np.hypot(W[:, 0], W[:, 1]), 1e-3)

    #creating fractions for the bounds
    lo = np.minimum(0.45, car_margin / width)  #the min safety distance is 0.45 of the track width

    hi = 1.0 - lo#highest bound

    I = np.eye(n)
    D = -2.0 * I + np.roll(I, 1, axis=1) + np.roll(I, -1, axis=1)

    # a second difference of positions is ~ curvature * spacing^2, so the pull-to-centre rows
    # must shrink with spacing^2 too, otherwise denser points make the line hug the centre
    reg = 0.01 * spacing ** 2
    A = np.vstack([D * W[:, 0][None, :], D * W[:, 1][None, :], reg * I])
    b = np.concatenate([-D @ L[:, 0], -D @ L[:, 1], 0.5 * reg * np.ones(n)])

    #for now the placeholder for the path planning algorithm
    alpha = lsq_linear(A, b, bounds=(lo, hi)).x
    return L + alpha[:, None] * W


def speed_profile(P, v_top, a_lat, a_acc, a_brk):

    #P-the min curvature path coordinates

    #the vector between the racing points
    d = np.roll(P, -1, axis=0) - P

    #distance between the racing points
    ds = np.hypot(d[:, 0], d[:, 1])

    #angle between the racing points-heading
    th = np.arctan2(d[:, 1], d[:, 0])

    #finding how much the heading will change
    raw = th - np.roll(th, 1)
    dth = (raw + np.pi) % (2 * np.pi) - np.pi
    #kappa--> 1/radius- more the curvature less the lateral force
    #kappa = total angle/arc length = rate of change of heading angle wrt arc length
    #average arc length- (ds+ the next ds)/2

    kappa = np.abs(dth) / (0.5 * (ds + np.roll(ds, 1)))

    #speed varies inversely with kappa
    #smoothing the kappa so speed doesn't vary recklessly: average over a DISTANCE
    #(CURV_SMOOTH_DIST), not a fixed 5 samples, because the spacing is now 0.5 m
    w = max(5, int(round(CURV_SMOOTH_DIST / max(float(ds.mean()), 1e-3))))
    w += (w % 2 == 0)                                        # odd window

    #using wrap to make the loop
    kappa = np.convolve(np.pad(kappa, w // 2, mode='wrap'), np.ones(w) / w, mode='valid')

    #a_lat=v^2/R --> v= np.sqrt(a_lat*R)
    #maximum safe velocity
    v = np.minimum(v_top, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))  # also make sure to avoid zero division error

    n = len(v)
    for _ in range(2):

        #forward pass
        for i in range(n):
            j = (i + 1) % n##for getting wrap around from last point

            #making sure the vel when car reaches that point is less than the max safe vel
            v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2.0 * a_acc * ds[i]))

        #backward pass- travelling backwards with a_brk to find what velocity I must have now to be able to brake to the limit ahead
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n

            #taking min velocity from forward and backward
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2.0 * a_brk * ds[i]))

    s = np.concatenate([[0.0], np.cumsum(ds[:-1])])#distance of pathpoints from the starting point
    lap_time = float(np.sum(ds / np.maximum(0.5 * (v + np.roll(v, -1)), 0.5)))
    return v, s, float(ds.sum()), lap_time


class RacingLine:
    def __init__(self, gates):
        Lb, Rb = resample_gates(gates, GATE_SPACING)
        Mb = (Lb + Rb) / 2.0
        spacing = float(np.mean(np.hypot(*(np.roll(Mb, -1, axis=0) - Mb).T)))   # actual centre-line spacing
        self.P = min_curvature_line(Lb, Rb, CAR_MARGIN, spacing)
        self.v, self.s, self.total, self.est = speed_profile(self.P, V_TOP, A_LAT, A_ACC, A_BRK)
        self.n = len(self.P)
        self.ds = self.total / self.n
        self.idx = None
        print(f"Racing line: {self.n} points, {self.total:.0f} m, predicted lap {self.est:.1f} s, "
              f"v {self.v.min():.1f}-{self.v.max():.1f} m/s")

    def locate(self, x, y):

        #locating yourself in the world coordinate
        if self.idx is None:
            cand = np.arange(self.n)
        else:
            # window is in INDEX units: 5 behind, 40 ahead (with 0.5 m spacing that is 2.5 m / 20 m)
            cand = np.arange(self.idx - 5, self.idx + 40) % self.n
        #distance between the path points and myself
        d = np.hypot(self.P[cand, 0] - x, self.P[cand, 1] - y)

        #the index where the distance is min
        k = int(np.argmin(d))

        self.idx = int(cand[k])
        return self.idx, float(d[k]) #index of the nearest path point, offset distance from it

    def target(self, idx, speed):

        #the look ahead distance
        ld = clamp(LD_MIN + LD_GAIN * speed, LD_MIN, LD_MAX)  #clamping it between the min and max

        j = int(np.searchsorted(self.s, (self.s[idx] + ld) % self.total)) % self.n

        #returning the point of the lookahead path point
        return float(self.P[j, 0]), float(self.P[j, 1])

    def speed_ref(self, idx, speed):
        k = (idx + 1 + int(speed * SPEED_LOOKAHEAD_T / self.ds)) % self.n  #converting the lookahead distance to index points
        return float(self.v[k])  #velocity at that point as reference


# lap 1 target selection
class ConeMap:

    """World-frame memory of cones with a persistent side label (0 = blue, 1 = yellow).
    A cone is labelled once, while it is close to the car and clearly on one side; after that
    the label sticks, even if the car later drifts so that the cone is on the 'other' side
    of its x-axis. Cones not labelled yet are never used for gates."""

    def __init__(self):
        self.xy = np.empty((0, 2))  #for the cones in world coordinates
        self.label = []

    #func to match with the same cone or not
    def _match(self, wx, wy):
        if not len(self.label):
            return None
        d = np.hypot(self.xy[:, 0] - wx, self.xy[:, 1] - wy) #distance between every cone
        k = int(np.argmin(d))
        #if the min dist is less than MATCH_DIST, then it's the same cone
        return k if d[k] < MATCH_DIST else None  #

    #splitting the cones to blue and yellow
    def update(self, cones, pose):
        #cones: car-frame detections. Returns (blue, yellow) lists in the car frame.
        x, y, yaw = pose[:3]
        #lidar only tells the distance with respect to the car

        blue, yellow = [], []
        for c in cones:
            wx, wy = car_to_world(c["x"], c["y"], x, y, yaw)  #converting the cone positions from car frame to world frame
            k = self._match(wx, wy) #checking if there is a cone already

            if k is None:
                self.xy = np.vstack([self.xy, [wx, wy]])
                self.label.append(-1)
                k = len(self.label) - 1
            if (self.label[k] == -1 and LABEL_X_MIN < c["x"] < LABEL_X_MAX  and abs(c["y"]) > LABEL_MIN_Y): #only label cones within range and clearly on one side
                self.label[k] = 0 if c["y"] > 0 else 1
            if self.label[k] == 0:
                blue.append(c)
            elif self.label[k] == 1:
                yellow.append(c)
        return blue, yellow


cone_map = ConeMap()


def mapping_target(client, pose, gates):
    x, y, yaw = pose[:3]                      # pose BEFORE the lidar read -> same instant
    data = find_cones(client, "Lidar1", "Lidar2")  #get the point cloud from both lidar 1 and lidar 2

    #sep cones to blue and yellow
    blue, yellow = cone_map.update(data, pose)


    #convention left - positive, right - negative
    mids = [m for m in pair_cones(blue, yellow) #find mid points of the cone pairs
            if m["x"] > MIN_AHEAD
            and m["blue"][1] > m["yellow"][1]                                   # blue left of yellow
            and abs(m["blue"][0] - m["yellow"][0]) / m["width"] <= MAX_STEER_SKEW]  # edge goes ACROSS the track
    if not mids:
        return None
    record_gates(gates, mids, x, y, yaw)
    target = min(mids, key=lambda m: abs(math.hypot(m["x"], m["y"]) - LOOKAHEAD)) #picks the gate that is closest to the lookahead distance
    return car_to_world(target["x"], target["y"], x, y, yaw)

 #in case no cone is in sight

def sweep_target(pose, last_target, t):
    x, y, yaw = pose[:3]
    base = 0.0
    if last_target is not None: #the last world frame coords the car was aiming at

        base = clamp(wrap(math.atan2(last_target[1] - y, last_target[0] - x) - yaw), -0.8, 0.8)  #finding the direction to the last target
    a = base + SWEEP_AMPLITUDE * math.sin(2.0 * math.pi * t / SWEEP_PERIOD)
    return car_to_world(3.0 * math.cos(a), 3.0 * math.sin(a), x, y, yaw)


# main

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
    race_prog = 0             # unwrapped progress along the racing line, in index steps (lap = racing.n)
    lap_dist = 0.0
    prev_idx = None
    last_target = None
    lost_since = None
    stop_v = 0.0
    resume_state = None
    recover_t0 = 0.0
    recoveries = 0
    maneuver = "FWD"          # three-point turn phase: "FWD" or "REV"
    maneuver_t0 = 0.0
    sx, sy = get_pose(client)[:2]
    last_xy = (sx, sy)
    lap_t0 = time.time()
    last_print = 0.0

    try:
        while state != "DONE":
            loop_start = time.time()
            pose = get_pose(client)   #current position
            x, y, yaw, speed, _ = pose

            # control
            if state == "MAPPING":
                near, backwards, _ = mapped_state(pose, gates)
                if near and backwards:
                    print("Facing backwards on the mapped track, turning around.")
                    state, resume_state, recover_t0 = "RECOVER", "MAPPING", time.time()
                    maneuver, maneuver_t0 = "FWD", 0.0     # start the turn-around fresh

            if state == "MAPPING":
                target = mapping_target(client, pose, gates)
                if target is not None:
                    last_target, lost_since = target, None  #get your target, and drive to the position
                    ctrl.drive(pose, target, MAP_SPEED)
                else:
                    lost_since = lost_since or time.time()
                    if last_target is None or time.time() - lost_since > LOST_TIMEOUT:  #timeout so it doesn't get stuck there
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
                idx, cte = racing.locate(x, y)   #locate the car on the racing line
                if cte > MAX_CROSS_TRACK: #if the cross-track error is greater than MAX_CROSS_TRACK
                    recoveries += 1
                    if recoveries > MAX_RECOVERIES:
                        print("Too many recoveries, stopping.")
                        state = "DONE"
                    else:
                        print(f"Off the racing line by {cte:.1f} m, recovery {recoveries}/{MAX_RECOVERIES}.")
                        state, resume_state, recover_t0 = "RECOVER", state, time.time()
                else:
                    if prev_idx is not None:                # unwrapped progress along the line
                        race_prog += (idx - prev_idx + racing.n // 2) % racing.n - racing.n // 2
                    if race_prog >= (laps_done + 1) * racing.n:
                        laps_done += 1                      # one full circuit from where racing began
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
                    near, backwards, frontier = mapped_state(pose, gates)
                    if near and backwards and frontier is not None:
                        # facing against the mapped track: turn around and follow the mapped
                        # gates forward to the frontier instead of mapping backwards
                        if USE_REVERSE:
                            now = time.time()
                            err = wrap(math.atan2(frontier[1] - y, frontier[0] - x) - yaw)
                            rev_steer = REVERSE_STEER_SIGN * (1.0 if err >= 0 else -1.0)
                            if maneuver == "REV" and now - maneuver_t0 > REVERSE_TIME:
                                maneuver, maneuver_t0 = "FWD", now      # done reversing, go forward
                            elif maneuver == "FWD" and now - maneuver_t0 > FORWARD_TIME and abs(err) > TURN_DONE_ERR:
                                maneuver, maneuver_t0 = "REV", now      # still facing away, back up again
                                print("Three-point turn: reversing.")
                            if maneuver == "REV":
                                ctrl.reverse(rev_steer)
                            else:
                                ctrl.drive(pose, frontier, RECOVER_SPEED)
                        else:
                            ctrl.drive(pose, frontier, RECOVER_SPEED)
                    else:
                        maneuver = "FWD"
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

            #mapping
            if state == "MAPPING":
                lap_dist += math.hypot(x - last_xy[0], y - last_xy[1])
                last_xy = (x, y)
                if lap_dist > MIN_LAP_DIST and math.hypot(x - sx, y - sy) < 3.0:
                    print(f"Lap 1 done: {time.time() - lap_t0:.1f} s, {lap_dist:.0f} m, {len(gates)} gates")
                    if len(gates) < MIN_GATES:
                        print("Too few gates recorded; mapping another lap.")
                    else:
                        ctrl.stop()          # hold still while the racing line is being built (it blocks the loop)
                        try:
                            racing = RacingLine(gates)
                            state, prev_idx, race_prog, laps_done = "RACING", None, 0, 0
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
        #print(gates)
        client.enableApiControl(False)


if __name__ == "__main__":
    main()


#problems to solve:
#give separate acc for mapping and racing
#recovery check for the world coords of the new mapping - at the end only after completing everything and making the car faster

#hitting cones
#change path planning algorithm