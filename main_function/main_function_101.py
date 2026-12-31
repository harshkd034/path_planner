#TUNING THE CASCADED PID  (now with lap-1 mapping + racing line + race laps, mark2 logic)

import json
import math
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay
from scipy.optimize import lsq_linear


MAX_STEER = math.radians(25)   # max steering angle of the car [rad]
CONE_RANGE = 7.0        # ignore cones farther than this from the car [m]
GROUP_GAP = 0.1         # lidar points closer than this belong to one cone [m]
MIN_GROUP_POINTS = 3    # a cone needs at least this many lidar points
MIN_TRACK_WIDTH = 2.0   # blue-yellow pair closer than this is rejected [m]
MAX_TRACK_WIDTH = 6.0   # blue-yellow pair farther than this is rejected [m]
MIN_AHEAD = 1.0         # ignore midpoints less than this far ahead of the car [m]
LOOKAHEAD = 3.0         # preferred distance of the target point ahead [m]

# ---- mark2 parameters ----
MAP_SPEED = 1.2         # m/s on the mapping lap
V_TOP = 6.0             # m/s top speed on the racing line
A_LAT = 3.0             # m/s^2 lateral grip you trust (raise slowly)
A_ACC = 2.0             # m/s^2
A_BRK = 4.0             # m/s^2
CAR_MARGIN = 1.0        # m: keep the line this far from every cone
LD_MIN = 3.0            # m, pure-pursuit lookahead at standstill
LD_GAIN = 0.5           # s, extra lookahead per m/s
RACE_LAPS = 3           # racing laps before stopping
MIN_LAP_DIST = 40.0     # m driven before a lap can count as complete
GATE_SPACING = 1.0      # m, racing-line resolution
GATE_DEDUP = 1.5        # m, a new gate must be this far from every recorded gate
MAX_GATE_SKEW = 0.6     # |cos| of angle between gate edge and car heading (rejects diagonal pairs)


def get_pose(client):
    # position, heading, speed and time of the car in the world frame
    state = client.getCarState()
    k = state.kinematics_estimated
    yaw = fsds.utils.to_eularian_angles(k.orientation)[2]
    return k.position.x_val, k.position.y_val, yaw, state.speed, state.timestamp / 1e9


def wrap(angle):
    # bring an angle into -pi..pi
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(value, high))


def drive_to(client, x_target, y_target, v_target=1.2,
             Kp=1.0, Ki=0.0, Kd=0.0, Kp_v=0.3, Ki_v=0.1, throttle_ff=0.2,
             stop_distance=1.0, timeout=60.0, brake_at_end=True):
    """Drive to (x_target, y_target). Brakes at the end only if brake_at_end.
    Returns (reached, xs, ys)."""
    controls = fsds.CarControls()
    xs, ys = [], []
    integral, integral_v, prev_error = 0.0, 0.0, None
    reached = False
    t0 = prev_t = get_pose(client)[4]

    try:
        while True:
            x, y, yaw, speed, t = get_pose(client)
            dt = t - prev_t
            prev_t = t
            xs.append(x)
            ys.append(y)

            if math.hypot(x_target - x, y_target - y) < stop_distance:
                reached = True
                break
            if t - t0 > timeout:
                break

            # steering PID
            error = wrap(math.atan2(y_target - y, x_target - x) - yaw)
            D = 0.0
            if prev_error is not None and dt > 0:
                D = wrap(error - prev_error) / dt
            prev_error = error
            integral = clamp(integral + error * dt, -1.0, 1.0)
            steer = clamp(Kp * error + Ki * integral + Kd * D, -MAX_STEER, MAX_STEER)
            controls.steering = -steer / MAX_STEER      # FSDS: + is right

            # speed PI: positive = throttle, negative = brake
            v_error = v_target - speed
            integral_v = clamp(integral_v + v_error * dt, -2.0, 2.0)
            u = throttle_ff + Kp_v * v_error + Ki_v * integral_v
            controls.throttle = clamp(u, 0.0, 1.0)
            controls.brake = clamp(-u, 0.0, 1.0)

            client.setCarControls(controls)
            time.sleep(0.05)
    finally:
        if brake_at_end:
            controls.throttle = 0
            controls.brake = 1
            client.setCarControls(controls)

    return reached, xs, ys


def pointgroup_to_cone(group):
    # cone position = average of its lidar points
    average_x = 0.0
    average_y = 0.0
    for point in group:
        average_x += point['x']
        average_y += point['y']
    average_x = average_x / len(group)
    average_y = average_y / len(group)
    return {'x': average_x, 'y': average_y}


def distance(x1, y1, x2, y2):
    return math.hypot(x1 - x2, y1 - y2)


def find_cones(client, lidar1, lidar2, cones_range_cutoff=CONE_RANGE):
    # get the point cloud of both lidars
    lidardata = (list(client.getLidarData(lidar_name=lidar1).point_cloud)
                 + list(client.getLidarData(lidar_name=lidar2).point_cloud))
    if len(lidardata) < 3:
        return []

    # flat list of floats -> list of [x, y, z]
    points = np.array(lidardata, dtype=np.dtype('f4'))
    points = points[:(points.shape[0] // 3) * 3]      # drop any incomplete trailing point
    points = np.reshape(points, (points.shape[0] // 3, 3))

    cones = []
    current_group = []

    def flush_group():
        # turn the finished group into a cone if it is big enough and close enough
        if len(current_group) >= MIN_GROUP_POINTS:
            cone = pointgroup_to_cone(current_group)
            if distance(0, 0, cone['x'], cone['y']) < cones_range_cutoff:
                cones.append(cone)

    for i in range(len(points)):
        point = {'x': float(points[i][0]), 'y': float(points[i][1])}
        close_to_last = (i > 0 and
                         distance(points[i][0], points[i][1],
                                  points[i - 1][0], points[i - 1][1]) < GROUP_GAP)
        if close_to_last:
            # points closer than 10 cm are part of the same cone
            current_group.append(point)
        else:
            # a gap means the previous group is finished, so this point starts a new one
            flush_group()
            current_group = [point]
    flush_group()                       # the last group is also a cone
    return cones


def sep_cones(data):
    # split cones by side of the car: y > 0 one side, y <= 0 the other.
    # (which side is blue depends on the sensor frame; midpoints only need opposite sides)
    blue = []
    yellow = []
    for i in data:
        if i["y"] > 0:
            blue.append(i)
        else:
            yellow.append(i)

    return blue, yellow


def midpoint(x1, y1, x2, y2):
    return {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2}


def pair_cones(blue, yellow):
    """Gates = Delaunay edges that join a blue cone to a yellow cone.
    Each gate is a dict: midpoint x,y (on the centerline) plus the two cones and the width.
    Edges between cones of the same side are ignored."""
    cones = blue + yellow
    if not blue or not yellow or len(cones) < 3:     # Delaunay needs 3 points
        return []

    points = np.array([[c["x"], c["y"]] for c in cones])
    side = np.array([0] * len(blue) + [1] * len(yellow))

    try:
        tri = Delaunay(points)
    except Exception:                                # e.g. all cones on one line
        return []

    # every triangle has 3 edges; collect each edge once
    edges = set()
    for simplex in tri.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            edges.add(tuple(sorted((int(simplex[a]), int(simplex[b])))))

    gates = []
    for i, j in edges:
        if side[i] == side[j]:
            continue                                 # same side: not across the track
        width = float(np.linalg.norm(points[i] - points[j]))
        if not (MIN_TRACK_WIDTH < width < MAX_TRACK_WIDTH):
            continue                                 # too narrow or too wide to be the track
        b, y = (i, j) if side[i] == 0 else (j, i)    # b = blue index, y = yellow index
        m = midpoint(points[i][0], points[i][1], points[j][0], points[j][1])
        m["blue"] = (float(points[b][0]), float(points[b][1]))
        m["yellow"] = (float(points[y][0]), float(points[y][1]))
        m["width"] = width
        gates.append(m)
    return gates


# ======================================================================
# mark2 math (no simulator) - racing line and speed profile
# ======================================================================
def car_to_world(mx, my, x, y, yaw):
    # car frame -> world frame
    return (x + mx * math.cos(yaw) - my * math.sin(yaw),
            y + mx * math.sin(yaw) + my * math.cos(yaw))


def record_gates(gates, pairs, x, y, yaw):
    """Store new gates (blue world xy, yellow world xy) in driving order."""
    for g in sorted(pairs, key=lambda g: g["x"]):          # nearest-ahead first = driving order
        bx, by = g["blue"]
        yx, yy = g["yellow"]
        if abs(bx - yx) / g["width"] > MAX_GATE_SKEW:      # edge not across the track (diagonal)
            continue
        B = car_to_world(bx, by, x, y, yaw)
        Y = car_to_world(yx, yy, x, y, yaw)
        mid = ((B[0] + Y[0]) / 2, (B[1] + Y[1]) / 2)
        if any(math.hypot(mid[0] - (a[0][0] + a[1][0]) / 2,
                          mid[1] - (a[0][1] + a[1][1]) / 2) < GATE_DEDUP for a in gates):
            continue                                       # already have a gate here (also stops lap-end duplicates)
        gates.append([list(B), list(Y)])


def resample_gates(gates, spacing):
    """Left and right boundary points at roughly uniform spacing along the closed track."""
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
    """Point i = L_i + alpha_i * (R_i - L_i); minimise squared second differences."""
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
    """Grip-limited corner speed, then forward (accel) and backward (brake) passes."""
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


# ======================================================================
# lap 1: mapping (same centerline steering as before, plus gate recording)
# ======================================================================
def centerline_steering(client, gates=None):
    data = find_cones(client, "Lidar1", "Lidar2")
    blue, yellow = sep_cones(data)

    mids = pair_cones(blue, yellow)
    mids = [m for m in mids if m["x"] > MIN_AHEAD]       # only points in front of the car
    if not mids:
        return None

    x, y, yaw = get_pose(client)[:3]
    if gates is not None:                                # mapping lap: remember every gate
        record_gates(gates, mids, x, y, yaw)

    # target = midpoint closest to the lookahead distance (not the closest one, which jitters)
    target = min(mids, key=lambda m: abs(math.hypot(m["x"], m["y"]) - LOOKAHEAD))
    mx, my = target["x"], target["y"]
    print(f"midpoint: ahead={mx:.1f} side={my:.1f}   cones: {len(blue)}+{len(yellow)}")

    X, Y = car_to_world(mx, my, x, y, yaw)
    drive_to(client, X, Y, v_target=MAP_SPEED, timeout=3.0, brake_at_end=False)
    return X, Y


def build_racing_line(gates):
    Lb, Rb = resample_gates(gates, GATE_SPACING)
    line = min_curvature_line(Lb, Rb, CAR_MARGIN)
    v_ref, s, total, est = speed_profile(line, V_TOP, A_LAT, A_ACC, A_BRK)
    print(f"Racing line: {len(line)} points, {total:.0f} m, predicted lap {est:.1f} s, "
          f"v {v_ref.min():.1f}-{v_ref.max():.1f} m/s")
    return line, v_ref, s, total


# ======================================================================
# lap 2+: pure pursuit on the racing line, speed from the profile
# ======================================================================
def race_steering(client, line, v_ref, s, total, idx):
    x, y, yaw, speed, _ = get_pose(client)
    n = len(line)
    if idx is None:
        idx = int(np.argmin(np.hypot(line[:, 0] - x, line[:, 1] - y)))
    else:
        w = np.arange(idx - 5, idx + 40) % n
        idx = int(w[np.argmin(np.hypot(line[w, 0] - x, line[w, 1] - y))])

    ld = clamp(LD_MIN + LD_GAIN * speed, LD_MIN, 12.0)
    j = int(np.searchsorted(s, (s[idx] + ld) % total)) % n
    X, Y = float(line[j, 0]), float(line[j, 1])
    v_target = float(v_ref[(idx + 2) % n])
    drive_to(client, X, Y, v_target=v_target, stop_distance=0.5, timeout=0.15, brake_at_end=False)
    return idx, X, Y


def stop_car(client):
    controls = fsds.CarControls()
    controls.throttle = 0
    controls.brake = 1
    client.setCarControls(controls)


if __name__ == "__main__":
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)

    mid = []                    # targets driven to (lap 1)
    gates = []                  # [[blue xy], [yellow xy]] per gate, driving order
    line = v_ref = None
    state = "MAPPING"
    laps_done = 0
    lap_dist = 0.0
    idx = None
    sx, sy, _, _, _ = get_pose(client)
    last_xy = (sx, sy)
    lap_t0 = time.time()
    try:
        while state != "DONE":
            if state == "MAPPING":
                result = centerline_steering(client, gates)
                if result is not None:
                    mid.append(result)
            else:
                idx, X, Y = race_steering(client, line, v_ref, s, total, idx)
                mid.append((X, Y))

            # lap bookkeeping
            x, y = get_pose(client)[:2]
            lap_dist += math.hypot(x - last_xy[0], y - last_xy[1])
            last_xy = (x, y)
            lap_done = lap_dist > MIN_LAP_DIST and math.hypot(x - sx, y - sy) < 3.0

            if lap_done and state == "MAPPING":
                print(f"Lap 1 done: {time.time() - lap_t0:.1f} s, {lap_dist:.0f} m, {len(gates)} gates")
                if len(gates) < 15:
                    print("Too few gates recorded; mapping another lap.")
                else:
                    try:
                        line, v_ref, s, total = build_racing_line(gates)
                        state = "RACING"
                        idx = None
                    except Exception as e:      # keep the car safe if the optimiser fails
                        print(f"Racing line failed: {e}. Mapping another lap.")
                lap_dist = 0.0
                lap_t0 = time.time()
            elif lap_done and state == "RACING":
                laps_done += 1
                print(f"Racing lap {laps_done}: {time.time() - lap_t0:.1f} s")
                lap_dist = 0.0
                lap_t0 = time.time()
                if laps_done >= RACE_LAPS:
                    print("Race laps finished, stopping.")
                    state = "DONE"
    finally:
        stop_car(client)        # final brake, always runs (also on Ctrl+C or an error)
        print("stopped")
        with open("gates.json", "w") as f:
            json.dump(gates, f)
        if line is not None:
            with open("racing_line.json", "w") as f:
                json.dump({"line": line.tolist(), "speed": v_ref.tolist()}, f)
        print(f"saved {len(gates)} gates" + (", racing line" if line is not None else ""))
        print(mid)
