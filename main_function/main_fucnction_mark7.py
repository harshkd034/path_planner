"""
import math
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay

# Tunable settings
MAX_STEER = math.radians(25)   # max steering angle of the car [rad]
CONE_RANGE = 7.0        # ignore cones farther than this from the car [m]
GROUP_GAP = 0.1         # lidar points closer than this belong to one cone [m]
MIN_GROUP_POINTS = 3    # a cone needs at least this many lidar points
MIN_TRACK_WIDTH = 2.0   # blue-yellow pair closer than this is rejected [m]
MAX_TRACK_WIDTH = 6.0   # blue-yellow pair farther than this is rejected [m]
MIN_AHEAD = 1.0         # ignore midpoints less than this far ahead of the car [m]
LOOKAHEAD = 3.0         # preferred distance of the target point ahead [m]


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
    #Drive to (x_target, y_target). Brakes at the end only if brake_at_end.Returns (reached, xs, ys).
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
    #Midpoints of Delaunay edges that join a blue cone to a yellow cone.
    #These lie on the centerline. Edges between cones of the same side are ignored.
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

    mids = []
    for i, j in edges:
        if side[i] == side[j]:
            continue                                 # same side: not across the track
        width = float(np.linalg.norm(points[i] - points[j]))
        if not (MIN_TRACK_WIDTH < width < MAX_TRACK_WIDTH):
            continue                                 # too narrow or too wide to be the track
        mids.append(midpoint(points[i][0], points[i][1], points[j][0], points[j][1]))
    return mids


def centerline_steering(client):
    data = find_cones(client, "Lidar1", "Lidar2")
    blue, yellow = sep_cones(data)

    mids = pair_cones(blue, yellow)
    mids = [m for m in mids if m["x"] > MIN_AHEAD]       # only points in front of the car
    if not mids:
        return False

    # target = midpoint closest to the lookahead distance (not the closest one, which jitters)
    target = min(mids, key=lambda m: abs(math.hypot(m["x"], m["y"]) - LOOKAHEAD))
    mx, my = target["x"], target["y"]
    print(f"midpoint: ahead={mx:.1f} side={my:.1f}   cones: {len(blue)}+{len(yellow)}")

    # car frame -> world frame
    x, y, yaw = get_pose(client)[:3]
    X = x + mx * math.cos(yaw) - my * math.sin(yaw)
    Y = y + mx * math.sin(yaw) + my * math.cos(yaw)
    drive_to(client, X, Y, timeout=3.0, brake_at_end=False)
    return True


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

    # keep going until no usable cone pair is seen several times in a row
    misses = 0
    try:
        for _ in range(500):
            if centerline_steering(client):
                misses = 0
            else:
                misses += 1
                if misses >= 5:
                    break
                time.sleep(0.1)
    finally:
        stop_car(client)        # final brake, always runs (also on Ctrl+C or an error)
        print("stopped")
    """

import math
import os
import sys
import time

import numpy as np
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay
import cv2
import conedetect          # your camera cone detector (HSV colour masks)

# ---------------------------------------------------------------
# Tunable settings
# ---------------------------------------------------------------
MAX_STEER = math.radians(25)   # max steering angle of the car [rad]
CONE_RANGE = 7.0        # ignore cones farther than this from the car [m]
GROUP_GAP = 0.1         # lidar points closer than this belong to one cone [m]
MIN_GROUP_POINTS = 3    # a cone needs at least this many lidar points
MIN_TRACK_WIDTH = 2.0   # blue-yellow pair closer than this is rejected [m]
MAX_TRACK_WIDTH = 6.0   # blue-yellow pair farther than this is rejected [m]
MIN_AHEAD = 1.0         # ignore midpoints less than this far ahead of the car [m]
LOOKAHEAD = 3.0         # preferred distance of the target point ahead [m]

# camera
CAMERA_NAME = "cam1"    # must match the camera name in settings.json
CAMERA_FOV = 90.0       # must equal FOV_Degrees of that camera in settings.json
CAMERA_RANGE = 10.0     # ignore cones farther than this (depth gets noisy) [m]
CAMERA_IS_RGB = False   # set True if reds look blue in the detection window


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
    """Midpoints of Delaunay edges that join a blue cone to a yellow cone.
    These lie on the centerline. Edges between cones of the same side are ignored."""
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

    mids = []
    for i, j in edges:
        if side[i] == side[j]:
            continue                                 # same side: not across the track
        width = float(np.linalg.norm(points[i] - points[j]))
        if not (MIN_TRACK_WIDTH < width < MAX_TRACK_WIDTH):
            continue                                 # too narrow or too wide to be the track
        mids.append(midpoint(points[i][0], points[i][1], points[j][0], points[j][1]))
    return mids


def get_camera_image(client):
    request = fsds.ImageRequest(camera_name=CAMERA_NAME,
                                image_type=fsds.ImageType.Scene,
                                pixels_as_float=False,
                                compress=False)
    [img] = client.simGetImages([request], vehicle_name="FSCar")
    if img.width == 0 or img.height == 0:
        return None
    frame = np.frombuffer(img.image_data_uint8, dtype=np.uint8).reshape(img.height, img.width, 3).copy()
    if CAMERA_IS_RGB:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


def find_cones_camera(client):
    # blue and yellow cones from the camera frame, in the car frame (x forward, y right)
    frame = get_camera_image(client)
    if frame is None:
        return [], []

    # tell the detector the real image size and field of view
    conedetect.IMG_H, conedetect.IMG_W = frame.shape[:2]
    conedetect.HFOV = CAMERA_FOV
    conedetect.FOCAL = conedetect.IMG_W / (2 * np.tan(np.radians(CAMERA_FOV / 2)))

    left, right = conedetect.detect_cones_frame(frame)      # lists of (depth, lateral)
    blue = [{"x": float(d), "y": float(l)} for d, l in left if d < CAMERA_RANGE]
    yellow = [{"x": float(d), "y": float(l)} for d, l in right if d < CAMERA_RANGE]
    return blue, yellow


def pair_nearest(blue, yellow, n=2):
    # Pair each blue cone (nearest first) with its closest unused yellow cone and return the
    # midpoints of the first n valid pairs, nearer one first. No triangulation.
    mids = []
    used = set()
    for b in sorted(blue, key=lambda c: math.hypot(c["x"], c["y"])):
        best = None
        for j, yc in enumerate(yellow):
            if j in used:
                continue
            w = math.hypot(b["x"] - yc["x"], b["y"] - yc["y"])
            if MIN_TRACK_WIDTH < w < MAX_TRACK_WIDTH and (best is None or w < best[0]):
                best = (w, j)
        if best is None:
            continue                                 # no yellow cone across the track from this one
        used.add(best[1])
        yc = yellow[best[1]]
        mids.append(midpoint(b["x"], b["y"], yc["x"], yc["y"]))
        if len(mids) == n:
            break
    mids = [m for m in mids if m["x"] > MIN_AHEAD]   # only points in front of the car
    return sorted(mids, key=lambda m: m["x"])


def centerline_steering(client):
    blue, yellow = find_cones_camera(client)         # colours come from the camera

    mids = pair_nearest(blue, yellow, n=2)           # midpoints of the 2 nearest blue-yellow pairs
    if not mids:
        return False
    print(f"cones: {len(blue)} blue + {len(yellow)} yellow   midpoints (ahead, side): "
          + "  ".join(f"({m['x']:.1f}, {m['y']:.1f})" for m in mids))

    # car frame -> world frame (done once, so the targets stay fixed while the car drives)
    x, y, yaw = get_pose(client)[:3]
    targets = []
    for m in mids:
        X = x + m["x"] * math.cos(yaw) - m["y"] * math.sin(yaw)
        Y = y + m["x"] * math.sin(yaw) + m["y"] * math.cos(yaw)
        targets.append((X, Y))

    for X, Y in targets:                             # drive through the midpoints one after another
        drive_to(client, X, Y, timeout=3.0, brake_at_end=False)
    return True, targets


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

    request=fsds.ImageRequest(camera_name="cam1",
                              image_type=fsds.ImageType.Scene,
                              pixels_as_float=False,
                              compress=False)

    [img]=client.simGetImages([request],vehicle_name="FSCar")

    frame=np.frombuffer(img.image_data_uint8,dtype=np.uint8).reshape(img.height,img.width,3)

    cv2.imwrite("frame.png",frame)
    cv2.imshow("camera",frame)
    cv2.waitKey(0)

    #exp1
    frame=get_camera_image(client)
    cv2.imwrite("frmae.png",frame)
    conedetect.diagnose_frame(frame)

    # keep going until no usable cone pair is seen several times in a row
    misses = 0
    mid = []
    try:
        for _ in range(500):
            result = centerline_steering(client)      # False, or (True, [(X, Y), ...])
            if result:
                misses = 0
                mid.extend(result[1])
            else:
                misses += 1
                if misses >= 5:
                    break
                time.sleep(0.1)
    finally:
        stop_car(client)        # final brake, always runs (also on Ctrl+C or an error)
        print("stopped")
        print(mid)

    blue, yellow = find_cones_camera(client)
    print("blue", [(round(c["x"],1), round(c["y"],1)) for c in blue])
    print("yellow", [(round(c["x"],1), round(c["y"],1)) for c in yellow])

    client.enableApiControl(False)

