import numpy as np
import math,os,sys
import matplotlib.pyplot as plt

import fsds
import time

client=fsds.FSDSClient()

client.confirmConnection()

client.reset()

client.enableApiControl(True)
time.sleep(1)
controls=fsds.CarControls()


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
    car_y=state.kinematics_estimated.position.y_val
    blue=[]
    yellow=[]
    for i in data:
        dy=i["y"]-car_y

        if dy<0:
            blue.append(i)
        else:
            yellow.append(i)

    return blue,yellow


def pair_cones(blue,yellow):
    pass
data=find_cones("Lidar1","Lidar2")

blue,yellow=sep_cones(data)
print(len(blue))
print(len(yellow))


controls.throttle=0.0
controls.brake=1.0
controls.steering=0
client.setCarControls(controls)
time.sleep(1)

print(blue[0])
print(yellow[0])
