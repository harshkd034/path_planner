"""
import math
import os
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

MAX_STEER = math.radians(25)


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


def drive_to(client, x_target, y_target, v_target=1.2,
             Kp=1.0, Ki=0.0, Kd=0.0, Kp_v=0.3, Ki_v=0.1, throttle_ff=0.2,
             stop_distance=1.0, timeout=60.0):
    #Drive to (x_target, y_target), then brake. Returns (reached, xs, ys).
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


def animate_path(xs, ys, x_target, y_target):
    fig, ax = plt.subplots()
    ax.plot(xs, ys, "--", color="gray")
    ax.plot(x_target, y_target, "rx")
    ax.axis("equal")
    trail, = ax.plot([], [], "b-")
    dot, = ax.plot([], [], "ro")

    def update(i):
        trail.set_data(xs[:i + 1], ys[:i + 1])
        dot.set_data([xs[i]], [ys[i]])

    ani = FuncAnimation(fig, update, frames=range(0, len(xs), 5), interval=50)
    plt.show()


if __name__ == "__main__":
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)

    x0, y0 = get_pose(client)[:2]
    x_target, y_target = x0 + 20, y0 + 30

    reached, xs, ys = drive_to(client, x_target, y_target)
    print("Target reached" if reached else "Timed out")
    animate_path(xs, ys, x_target, y_target)

import math
import os
import sys
import time
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

MAX_STEER = math.radians(25)
MAX_YAW_RATE = math.radians(60)   # NEW: limit on the rate the outer loop can ask for


def get_pose(client):
    state = client.getCarState()
    k = state.kinematics_estimated
    yaw = fsds.utils.to_eularian_angles(k.orientation)[2]
    yaw_rate = k.angular_velocity.z_val   # NEW: gyro yaw rate (rad/s)
    return k.position.x_val, k.position.y_val, yaw, state.speed, state.timestamp / 1e9, yaw_rate


def wrap(angle):
    #Bring an angle into -pi..pi.
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(value, high))


def drive_to(client, x_target, y_target, v_target=5,
             Kp=2.0,                              # outer loop: angle error -> desired yaw rate
             Kp_r=1.0, Ki_r=0.0, Kd_r=0.0,        # inner loop: yaw rate error -> steering
             Kp_v=0.3, Ki_v=0.1, throttle_ff=0.2,
             stop_distance=1.0, timeout=60.0):
    #drive to (x_target, y_target), then brake. Returns (reached, xs, ys).
    controls = fsds.CarControls()
    xs, ys = [], []
    integral_r, integral_v, prev_rate = 0.0, 0.0, None
    reached = False
    t0 = prev_t = get_pose(client)[4]

    try:
        t0=time.time()
        while True:
            x, y, yaw, speed, t, yaw_rate = get_pose(client)
            dt = t - prev_t
            prev_t = t
            xs.append(x)
            ys.append(y)

            if math.hypot(x_target - x, y_target - y) < stop_distance:
                reached = True
                break
            if t - t0 > timeout:
                break

            # outer loop (P): angle error -> desired yaw rate
            error = wrap(math.atan2(y_target - y, x_target - x) - yaw)
            rate_target = clamp(Kp * error, -MAX_YAW_RATE, MAX_YAW_RATE)

            # inner loop (PID): yaw rate error -> steering
            rate_error = rate_target - yaw_rate
            D = 0.0
            if prev_rate is not None and dt > 0:
                D = -(yaw_rate - prev_rate) / dt   # derivative on measurement
            prev_rate = yaw_rate
            integral_r = clamp(integral_r + rate_error * dt, -1.0, 1.0)
            steer = clamp(Kp_r * rate_error + Ki_r * integral_r + Kd_r * D,
                          -MAX_STEER, MAX_STEER)
            controls.steering = -steer / MAX_STEER      # FSDS: + is right

            # speed PI: positive = throttle, negative = brake
            v_error = v_target - speed
            integral_v = clamp(integral_v + v_error * dt, -2.0, 2.0)
            u = throttle_ff + Kp_v * v_error + Ki_v * integral_v
            controls.throttle = clamp(u, 0.0, 1.0)
            controls.brake = clamp(-u, 0.0, 1.0)

            
            #print(f"currently as x={x}m and y={y}m.")
            client.setCarControls(controls)
            time.sleep(0.05)
        plt.plot(xs,ys,label=f"{v_target} m/s")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        ts=time.time()
        print(v_target)
    finally:
        print(f"Total time taken is {ts-t0} s.")
        controls.throttle = 0
        controls.brake = 1
        client.setCarControls(controls)

    return reached, xs, ys


def animate_path(xs, ys, x_target, y_target):
    fig, ax = plt.subplots()
    ax.plot(xs, ys, "--", color="gray")
    ax.plot(x_target, y_target, "rx")
    ax.axis("equal")
    trail, = ax.plot([], [], "b-")
    dot, = ax.plot([], [], "ro")

    def update(i):
        trail.set_data(xs[:i + 1], ys[:i + 1])
        dot.set_data([xs[i]], [ys[i]])

    ani = FuncAnimation(fig, update, frames=range(0, len(xs), 5), interval=50)
    plt.show()


if __name__ == "__main__":
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)

    x0, y0 = get_pose(client)[:2]
    x_target, y_target = x0 + 20, y0 + 30

    vs=[1,2,3,4,5,6,7,8,9,10]
    for i in vs:
        reached, xs, ys = drive_to(client, x_target, y_target,i)
        print("Target reached" if reached else "Timed out")
        #animate_path(xs, ys, x_target, y_target)
        client.reset()
        time.sleep(1)
    plt.show()

    """



import math
import os
import sys
import time
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, os.path.expanduser("~/Formula-Student-Driverless-Simulator/python"))
import fsds

MAX_STEER = math.radians(25)
MAX_YAW_RATE = math.radians(60)   # NEW: limit on the rate the outer loop can ask for


def get_pose(client):
    state = client.getCarState()
    k = state.kinematics_estimated
    yaw = fsds.utils.to_eularian_angles(k.orientation)[2]
    yaw_rate = k.angular_velocity.z_val   # NEW: gyro yaw rate (rad/s)
    return k.position.x_val, k.position.y_val, yaw, state.speed, state.timestamp / 1e9, yaw_rate


def wrap(angle):
    #Bring an angle into -pi..pi.
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(value, high))


def drive_to(client, x_target, y_target, v_target=5,
             Kp=2.0,                              # outer loop: angle error -> desired yaw rate
             Kp_r=1.0, Ki_r=0.0, Kd_r=0.0,        # inner loop: yaw rate error -> steering
             Kp_v=0.3, Ki_v=0.1, throttle_ff=0.2,
             stop_distance=1.0, timeout=60.0):
    #drive to (x_target, y_target), then brake. Returns (reached, xs, ys).
    controls = fsds.CarControls()
    xs, ys = [], []
    integral_r, integral_v, prev_rate = 0.0, 0.0, None
    reached = False
    t0 = prev_t = get_pose(client)[4]

    try:
        t0=time.time()
        while True:
            x, y, yaw, speed, t, yaw_rate = get_pose(client)
            dt = t - prev_t
            prev_t = t
            xs.append(x)
            ys.append(y)

            if math.hypot(x_target - x, y_target - y) < stop_distance:
                reached = True
                break
            if t - t0 > timeout:
                break

            # outer loop (P): angle error -> desired yaw rate
            error = wrap(math.atan2(y_target - y, x_target - x) - yaw)
            rate_target = clamp(Kp * error, -MAX_YAW_RATE, MAX_YAW_RATE)

            # inner loop (PID): yaw rate error -> steering
            rate_error = rate_target - yaw_rate
            D = 0.0
            if prev_rate is not None and dt > 0:
                D = -(yaw_rate - prev_rate) / dt   # derivative on measurement
            prev_rate = yaw_rate
            integral_r = clamp(integral_r + rate_error * dt, -1.0, 1.0)
            steer = clamp(Kp_r * rate_error + Ki_r * integral_r + Kd_r * D,
                          -MAX_STEER, MAX_STEER)
            controls.steering = -steer / MAX_STEER      # FSDS: + is right

            # speed PI: positive = throttle, negative = brake
            v_error = v_target - speed
            integral_v = clamp(integral_v + v_error * dt, -2.0, 2.0)
            u = throttle_ff + Kp_v * v_error + Ki_v * integral_v
            controls.throttle = clamp(u, 0.0, 1.0)
            controls.brake = clamp(-u, 0.0, 1.0)

            
            #print(f"currently as x={x}m and y={y}m.")
            client.setCarControls(controls)
            time.sleep(0.05)
        """
        plt.plot(xs,ys,label=f"{v_target} m/s")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()"""
        ts=time.time()
        #print(v_target)
    finally:
        print(f"Total time taken is {ts-t0} s.")
        controls.throttle = 0
        controls.brake = 1
        client.setCarControls(controls)

    return reached, xs, ys


def animate_path(xs, ys, x_target, y_target):
    fig, ax = plt.subplots()
    ax.plot(xs, ys, "--", color="gray")
    ax.plot(x_target, y_target, "rx")
    ax.axis("equal")
    trail, = ax.plot([], [], "b-")
    dot, = ax.plot([], [], "ro")

    def update(i):
        trail.set_data(xs[:i + 1], ys[:i + 1])
        dot.set_data([xs[i]], [ys[i]])

    ani = FuncAnimation(fig, update, frames=range(0, len(xs), 5), interval=50)
    plt.show()


if __name__ == "__main__":
    client = fsds.FSDSClient()
    client.confirmConnection()
    client.reset()
    client.enableApiControl(True)
    time.sleep(1)

    x0, y0 = get_pose(client)[:2]
    x_target, y_target = x0 + 20, y0 + 30

    reached, xs, ys = drive_to(client, x_target, y_target,5)
    print("Target reached" if reached else "Timed out")
    animate_path(xs, ys, x_target, y_target)
 