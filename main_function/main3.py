import airsim
import numpy as np
import math
import time
import threading
import matplotlib.pyplot as plt

from conedetect import get_cone_observations

# =========================================================
# CLIENT
# =========================================================

client = airsim.CarClient()
client.confirmConnection()

# IMPORTANT:
# FALSE = MANUAL KEYBOARD DRIVING
client.enableApiControl(False)



mu = np.zeros(3)

Sigma = np.eye(3) * 0.5

# landmark_id -> (state_index, side)
landmark_ids = {}
slam_lock = threading.Lock()
trajectory = []
errorHistory=[]
time_history=[]
starttime=time.time()

latest_actual_position = (0.0,0.0)
last_yaw = [0.0]
last_gps_pos = [None, None]

# =========================================================
# NOISE MATRICES
# =========================================================

R_motion = np.diag([
    0.03,
    0.03,
    0.005
])

R_gps = np.diag([
    5**2,
    5**2
])

R_obs = np.diag([
    1.5**2,
    (10*np.pi/180)**2
])
MAHA_THRESH = 6.0

gps = client.getGpsData()

lat0 = gps.gnss.geo_point.latitude
lon0 = gps.gnss.geo_point.longitude

R_earth = 6378137

# =========================================================
# HELPERS
# =========================================================

def wrap(a):

    return (a + np.pi) % (2*np.pi) - np.pi

def get_yaw_from_car(car):
    q = car.kinematics_estimated.orientation
    # AirSim quaternion: w, x, y, z
    siny = 2.0 * (q.w_val * q.z_val + q.x_val * q.y_val)
    cosy = 1.0 - 2.0 * (q.y_val * q.y_val + q.z_val * q.z_val)
    return math.atan2(siny, cosy)


def gps_to_local(lat, lon):

    x = (
        (lon - lon0)
        * math.cos(math.radians(lat0))
        * R_earth
    )

    y = (
        (lat - lat0)
        * R_earth
    )

    return x, y


# =========================================================
# PREDICTION STEP
# =========================================================

def prediction_step(dt, imu, car):
    global mu, Sigma

    x, y, theta = mu[:3]
    theta_old = theta

    # Get true yaw from quaternion
    current_yaw = get_yaw_from_car(car)
    
    # Yaw rate from diff (properly wrapped)
    w = wrap(current_yaw - last_yaw[0]) / dt
    last_yaw[0] = current_yaw

    # Use current_yaw directly instead of integrating
    theta = current_yaw

    vx = car.kinematics_estimated.linear_velocity.x_val
    vy = car.kinematics_estimated.linear_velocity.y_val
    v = math.sqrt(vx**2 + vy**2)

    if abs(w) < 1e-5:
        x += v * dt * math.cos(theta_old)
        y += v * dt * math.sin(theta_old)
    else:
        x += (v / w) * (math.sin(theta_old + w*dt) - math.sin(theta_old))
        y += (v / w) * (-math.cos(theta_old + w*dt) + math.cos(theta_old))

    mu[0] = x
    mu[1] = y
    mu[2] = theta

    G = np.eye(len(mu))
    G[0, 2] = -v * dt * math.sin(theta_old)
    G[1, 2] =  v * dt * math.cos(theta_old)

    R_big = np.zeros_like(Sigma)
    R_big[:3, :3] = R_motion

    Sigma[:] = G @ Sigma @ G.T + R_big
    Sigma[:] = 0.5 * (Sigma + Sigma.T)

    print(f"vx={vx:.3f} vy={vy:.3f} v={v:.3f} w={w:.3f} theta_deg={math.degrees(theta):.1f} timestep={dt}")


def gps_update(gps_data):

    global mu, Sigma

    lat = gps_data.gnss.geo_point.latitude
    lon = gps_data.gnss.geo_point.longitude

    x_gps, y_gps = gps_to_local(lat, lon)
    print(
    f"GPS LOCAL: "
    f"x={x_gps:.2f} "
    f"y={y_gps:.2f}"
    )


    z = np.array([
        x_gps,
        y_gps
    ])

    # =====================================================
    # OBSERVATION MATRIX
    # =====================================================

    H = np.zeros((2, len(mu)))

    H[0,0] = 1
    H[1,1] = 1

    # =====================================================
    # KALMAN GAIN
    # =====================================================

    S = H @ Sigma @ H.T + R_gps

    K = Sigma @ H.T @ np.linalg.inv(S)

    innovation = z - mu[:2]

    mu[:] = mu + K @ innovation

    mu[2] = wrap(mu[2])

    # =====================================================
    # JOSEPH FORM
    # =====================================================

    I = np.eye(len(mu))

    Sigma[:] = (
        (I - K @ H)
        @ Sigma
        @ (I - K @ H).T
        + K @ R_gps @ K.T
    )

    Sigma[:] = 0.5 * (
        Sigma + Sigma.T
    )


# =========================================================
# LANDMARK UPDATE
# =========================================================

def process_camera_observations(
    left_cones,
    right_cones
):

    global mu, Sigma, landmark_ids

    observations = []

    for (x, y) in left_cones:
        observations.append((x, y, "L"))

    for (x, y) in right_cones:
        observations.append((x, y, "R"))

    # =====================================================
    # PROCESS EACH OBSERVATION
    # =====================================================

    for z_x, z_y, side in observations:

        r = math.sqrt(z_x**2 + z_y**2)

        if r < 0.5 or r > 30:
            continue

        b = math.atan2(z_y, z_x)

        z = np.array([r, b])

        best_id = None
        best_dist = float("inf")

        best_H = None
        best_S = None
        best_diff = None

        # =================================================
        # GLOBAL POSITION OF OBSERVED CONE
        # =================================================

        lx_global = (
            mu[0]
            + r * math.cos(mu[2] + b)
        )

        ly_global = (
            mu[1]
            + r * math.sin(mu[2] + b)
        )

        # =================================================
        # DATA ASSOCIATION
        # =================================================

        for lm_id, (idx, lm_side) in landmark_ids.items():

            if lm_side != side:
                continue

            euclid = math.sqrt(
                (mu[idx] - lx_global)**2
                + (mu[idx+1] - ly_global)**2
            )

            # nearest-neighbour gate
            if euclid > 5.0:
                continue

            dx = mu[idx] - mu[0]
            dy = mu[idx+1] - mu[1]

            q = dx**2 + dy**2

            if q < 1e-6:
                continue

            r_pred = math.sqrt(q)

            b_pred = wrap(
                math.atan2(dy, dx)
                - mu[2]
            )

            z_pred = np.array([
                r_pred,
                b_pred
            ])

            # =============================================
            # OBSERVATION JACOBIAN
            # =============================================

            H = np.zeros((2, len(mu)))

            H[0,0] = -dx / r_pred
            H[0,1] = -dy / r_pred

            H[1,0] = dy / q
            H[1,1] = -dx / q
            H[1,2] = -1

            H[0,idx] = dx / r_pred
            H[0,idx+1] = dy / r_pred

            H[1,idx] = -dy / q
            H[1,idx+1] = dx / q

            S = H @ Sigma @ H.T + R_obs

            diff = z - z_pred

            diff[1] = wrap(diff[1])

            maha = (
                diff.T
                @ np.linalg.inv(S)
                @ diff
            )

            if maha < best_dist:

                best_dist = maha
                best_id = lm_id

                best_H = H
                best_S = S
                best_diff = diff

        # =================================================
        # NEW LANDMARK
        # =================================================

        if (
            best_id is None
            or
            best_dist > MAHA_THRESH
        ):

            idx = len(mu)

            new_id = max(
                landmark_ids.keys(),
                default=-1
            ) + 1

            landmark_ids[new_id] = (
                idx,
                side
            )

            lx = (
                mu[0]
                + r * math.cos(mu[2] + b)
            )

            ly = (
                mu[1]
                + r * math.sin(mu[2] + b)
            )

            mu = np.append(mu, [lx, ly])

            # =============================================
            # EXPAND COVARIANCE
            # =============================================

            new_Sigma = np.zeros((
                len(mu),
                len(mu)
            ))

            new_Sigma[
                :len(Sigma),
                :len(Sigma)
            ] = Sigma

            sigma_r = 0.4
            sigma_b = np.deg2rad(5)

            J = np.array([
                [
                    math.cos(mu[2] + b),
                    -r * math.sin(mu[2] + b)
                ],
                [
                    math.sin(mu[2] + b),
                    r * math.cos(mu[2] + b)
                ]
            ])

            R_cart = (
                J
                @ np.diag([
                    sigma_r**2,
                    sigma_b**2
                ])
                @ J.T
            )

            new_Sigma[
                idx:idx+2,
                idx:idx+2
            ] = R_cart

            Sigma = new_Sigma

        # =================================================
        # EXISTING LANDMARK UPDATE
        # =================================================

        else:

            K = (
                Sigma
                @ best_H.T
                @ np.linalg.inv(best_S)
            )

            mu[:] = mu + K @ best_diff

            mu[2] = wrap(mu[2])

            I = np.eye(len(mu))

            Sigma[:] = (
                (I - K @ best_H)
                @ Sigma
                @ (I - K @ best_H).T
                + K @ R_obs @ K.T
            )

            Sigma[:] = 0.5 * (
                Sigma + Sigma.T
            )

def slam_loop():

    global mu, Sigma, latest_actual_position

    last_time = time.time()

    while True:

        try:

            now = time.time()

            dt = now - last_time
            last_time = now

            #dt = max(dt, 0.001)

            # =============================================
            # SINGLE RPC THREAD
            # =============================================

            imu = client.getImuData()

            gps_data = client.getGpsData()

            car = client.getCarState()
            pose = client.simGetVehiclePose()
            latest_actual_position = (
                pose.position.x_val,
                pose.position.y_val
            )


            left_cones, right_cones = (
                get_cone_observations(client)
            )

            # =============================================
            # DEBUG
            # =============================================

            print(
                f"[VISION] "
                f"L={len(left_cones)} "
                f"R={len(right_cones)}"
            )

            # =============================================
            # EKF UPDATE
            # =============================================

            with slam_lock:

                prediction_step(
                    dt,
                    imu,
                    car
                )

                lat = gps_data.gnss.geo_point.latitude
                lon = gps_data.gnss.geo_point.longitude

                if (lat != last_gps_pos[0]) or (lon != last_gps_pos[1]):
                    last_gps_pos[0] = lat
                    last_gps_pos[1] = lon
                    gps_update(gps_data)

                process_camera_observations(
                    left_cones,
                    right_cones
                )

        except Exception as e:

            print("SLAM ERROR:", e)

        time.sleep(0.02)


# =========================================================
# MATPLOTLIB VISUALIZATION
# =========================================================

def visualization_loop():

    global trajectory

    plt.ion()

    fig, ax = plt.subplots(figsize=(10,10))
    fig_err, ax_err = plt.subplots(figsize=(8,4))

    while True:

        try:

            with slam_lock:

                mu_copy = mu.copy()

                landmark_copy = (
                    landmark_ids.copy()
                )

            x = float(mu_copy[0])
            y = float(mu_copy[1])
            theta = float(mu_copy[2])

            # =============================================
            # ACTUAL CAR POSITION
            # =============================================

            actual_x, actual_y = latest_actual_position

            # =============================================
            # INSTANTANEOUS DISTANCE ERROR
            # =============================================

            position_error = math.sqrt(
                (x - actual_x)**2
                +
                (y - actual_y)**2
            )

            time_now = time.time() - starttime

            errorHistory.append(position_error)
            errorHistory[:] = errorHistory[-1000:]
            time_history.append(time_now)
            time_history[:] = time_history[-1000:]

            # =============================================
            # NAN PROTECTION
            # =============================================

            if (
                np.isnan(x)
                or np.isnan(y)
                or np.isnan(theta)
            ):

                print("NAN DETECTED")
                continue

            # =============================================
            # SAVE TRAJECTORY
            # =============================================

            trajectory.append((x, y))

            if len(trajectory) > 3000:
                trajectory[:] = trajectory[-3000:]

            # =============================================
            # CLEAR
            # =============================================

            ax.clear()

            # =============================================
            # TRAJECTORY
            # =============================================

            if len(trajectory) > 1:

                traj_x = [p[0] for p in trajectory]
                traj_y = [p[1] for p in trajectory]

                ax.plot(
                    traj_x,
                    traj_y,
                    'g-',
                    linewidth=2,
                    label='Trajectory'
                )

            # =============================================
            # LANDMARKS
            # =============================================

            left_x = []
            left_y = []

            right_x = []
            right_y = []

            for lm_id, (
                idx,
                side
            ) in landmark_copy.items():

                if idx + 1 >= len(mu_copy):
                    continue

                lx = mu_copy[idx]
                ly = mu_copy[idx+1]

                if np.isnan(lx) or np.isnan(ly):
                    continue

                if side == "L":

                    left_x.append(lx)
                    left_y.append(ly)

                else:

                    right_x.append(lx)
                    right_y.append(ly)

            # left cones
            ax.scatter(
                left_x,
                left_y,
                c='blue',
                s=10,
                label='Left Cones'
            )

            # right cones
            ax.scatter(
                right_x,
                right_y,
                c='yellow',
                s=10,
                label='Right Cones'
            )

            # =============================================
            # VEHICLE
            # =============================================

            ax.scatter(
                [x],
                [y],
                c='red',
                s=120,
                label='Vehicle'
            )

            # heading arrow
            ax.arrow(
                x,
                y,
                2 * math.cos(theta),
                2 * math.sin(theta),
                head_width=0.5,
                color='white'
            )

            # =============================================
            # AUTO SCALE
            # =============================================

            all_x = [x]
            all_y = [y]

            if len(trajectory) > 0:

                all_x.extend(
                    [p[0] for p in trajectory]
                )

                all_y.extend(
                    [p[1] for p in trajectory]
                )

            all_x.extend(left_x)
            all_x.extend(right_x)

            all_y.extend(left_y)
            all_y.extend(right_y)

            max_extent = max(

                max(np.abs(all_x))
                if len(all_x) > 0 else 10,

                max(np.abs(all_y))
                if len(all_y) > 0 else 10,

                20
            )

            ax.set_xlim(
                -max_extent - 5,
                max_extent + 5
            )

            ax.set_ylim(
                -max_extent - 5,
                max_extent + 5
            )

            # =============================================
            # STYLE
            # =============================================

            ax.set_facecolor('black')

            fig.patch.set_facecolor('black')

            ax.grid(True, color='gray')

            ax.set_title(
                "EKF SLAM MAP",
                color='white'
            )

            ax.tick_params(colors='white')

            ax.set_xlabel(
                "X (meters)",
                color='white'
            )

            ax.set_ylabel(
                "Y (meters)",
                color='white'
            )

            legend = ax.legend()

            if legend:

                for text in legend.get_texts():
                    text.set_color("white")

            # =============================================
            # HUD
            # =============================================

            ax.text(
                0.02,
                0.98,
                (
                    f"x={x:.2f}\n"
                    f"y={y:.2f}\n"
                    f"theta={math.degrees(theta):.1f}\n"
                    f"landmarks={len(landmark_copy)}"
                ),
                transform=ax.transAxes,
                verticalalignment='top',
                color='white',
                fontsize=10
            )
            # =============================================
            # ERROR WINDOW
            # =============================================

            ax_err.clear()

            ax_err.plot(
                time_history,
                errorHistory,
                'r-',
                linewidth=2
            )

            ax_err.set_title(
                "EKF Position Error",
                color='white'
            )

            ax_err.set_xlabel(
                "Time (s)",
                color='white'
            )

            ax_err.set_ylabel(
                "Position Error (m)",
                color='white'
            )

            ax_err.grid(True,color='gray')

            ax_err.set_facecolor('black')
            fig_err.patch.set_facecolor('black')

            ax_err.tick_params(colors='white')

            plt.pause(0.01)

        except Exception as e:

            print("VIS ERROR:", e)

        


# =========================================================
# START THREAD
# =========================================================

threading.Thread(
    target=slam_loop,
    daemon=True
).start()

# =========================================================
# MAIN THREAD VISUALIZATION
# =========================================================

print("\n=== EKF SLAM ACTIVE ===")
print("Drive manually using AirSim controls")
print("Close matplotlib window to quit\n")

visualization_loop()