import math
import os
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import numpy as np
sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

from scipy.spatial import Delaunay

client=fsds.FSDSClient()
client.confirmConnection()
client.reset()                    # NEW
client.enableApiControl(True)
time.sleep(1)                     # NEW

def get_pose(client):
    state = client.getCarState()
    k = state.kinematics_estimated
    yaw = fsds.utils.to_eularian_angles(k.orientation)[2]
    return k.position.x_val, k.position.y_val, yaw, state.speed, state.timestamp / 1e9


def wrap(angle):
    #Bring an angle into -pi..pi.
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(value, high))


def drive_to(client, x_target, y_target,MAX_STEER=math.radians(25), v_target=1.2,
             Kp=1.0, Ki=0.0, Kd=0.0, Kp_v=0.3, Ki_v=0.1, throttle_ff=0.2,
             stop_distance=1.0, timeout=60.0):
    """Drive to (x_target, y_target), then brake. Returns (reached, xs, ys)."""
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
        controls.throttle = 0
        controls.brake = 1
        client.setCarControls(controls)

    return reached, xs, ys


def pointgroup_to_cone(group):
    average_x = 0
    average_y = 0
    for point in group:
        average_x += point['x']
        average_y += point['y']
    average_x = average_x / len(group)
    average_y = average_y / len(group)
    return {'x': average_x, 'y': average_y}

def distance(x1, y1, x2, y2):
    return math.sqrt(math.pow(abs(x1-x2), 2) + math.pow(abs(y1-y2), 2))

def find_cones(lidar1,lidar2,cones_range_cutoff=7):
    # Get the pointcloud
    lidardata = (client.getLidarData(lidar_name=lidar1).point_cloud
                 + client.getLidarData(lidar_name=lidar2).point_cloud)
    # no points
    if len(lidardata) < 3:
        return []

    # Convert the list of floats into a list of xyz coordinates
    points = np.array(lidardata, dtype=np.dtype('f4'))
    points = np.reshape(points, (int(points.shape[0]/3), 3))

    # Go through all the points and find nearby groups of points that are close together as those will probably be cones.

    current_group = []
    cones = []
    for i in range(1, len(points)):

        # Get the distance from current to previous point
        distance_to_last_point = distance(points[i][0], points[i][1], points[i-1][0], points[i-1][1])

        if distance_to_last_point < 0.1:
            # Points closer together then 10 cm are part of the same group
            current_group.append({'x': points[i][0], 'y': points[i][1]})
        else:
            # points further away indiate a split between groups
            if len(current_group) > 0:
                cone = pointgroup_to_cone(current_group)
                # calculate distance between lidar and cone
                if distance(0, 0, cone['x'], cone['y']) < cones_range_cutoff:
                    cones.append(cone)
                current_group = []
    return cones


def sep_cones(data):
    state=client.getCarState()
    #car_y=state.kinematics_estimated.position.y_val
    blue=[]
    yellow=[]
    for i in data:
        if i["y"]>0:
            blue.append(i)
        else:
            yellow.append(i)

    return blue,yellow


def pair_cones(blue,yellow):
    pass

def midpoint(x1,y1,x2,y2):
    return {"x":(x1+x2)/2,"y":(y1+y2)/2}

def centerline_steering():

    data=find_cones("Lidar1","Lidar2")
    blue,yellow=sep_cones(data)


    cones=blue+yellow
    if len(cones)<3:               # needs at least 3 cones
        return False
    points=np.array([[c["x"],c["y"]] for c in cones])

    tri = Delaunay(points)

    centroids = points[tri.simplices].mean(axis=1)   # use points, not cones

    nearest_midpoint = min(centroids, key=lambda c: math.hypot(c[0], c[1]))
    print(nearest_midpoint)
    """"
    # NEW: only cones ahead of the car
    blue=[c for c in blue if c["x"]>2]
    yellow=[c for c in yellow if c["x"]>2]

    if not blue or not yellow:
        return False                  
    nearest_blue = min(blue, key=lambda c: math.hypot(c["x"], c["y"]))
    nearest_yellow=min(yellow, key=lambda c: math.hypot(c["x"], c["y"]))
    m=midpoint(nearest_blue["x"],nearest_blue["y"],nearest_yellow["x"],nearest_yellow["y"])
    """

    mx,my=nearest_midpoint[0],nearest_midpoint[1]
    print(f"midpoint: ahead={mx:.1f} left={my:.1f}")     #
    


    x, y, yaw = get_pose(client)[:3]
    X = x + mx*math.cos(yaw) - my*math.sin(yaw)
    Y = y + mx*math.sin(yaw) + my*math.cos(yaw)
    reached,xs,ys=drive_to(client, X, Y)      
    return reached


#keep going until no pair is found or a drive times out
"""
while centerline_steering():
    pass
print("stopped")
"""

centerline_steering()
centerline_steering()