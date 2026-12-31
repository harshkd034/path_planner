import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp

lf = lr = 0.765
L = lf + lr
max_steer = math.radians(25)
steer_rate = 4.0 * max_steer

DT = 0.05
MPC_DT = 0.1
N = 20
V_MIN = 1.0

Q_Y = 10.0
Q_PSI = 1.0
Q_END = 5.0
R_D = 5.0

LD_MIN = 2.0
LD_GAIN = 0.3
KP = 1.0

START_OFFSET = 0.5

with open("racing_line.json") as f:
    data = json.load(f)

P = np.array(data["line"])
v_line = np.array(data["speed"])
n = len(P)

d = np.roll(P, -1, axis=0) - P
ds = np.hypot(d[:, 0], d[:, 1])
s = np.concatenate([[0.0], np.cumsum(ds[:-1])])
total = ds.sum()
th = np.arctan2(d[:, 1], d[:, 0])

dth = np.arctan2(np.sin(th - np.roll(th, 1)), np.cos(th - np.roll(th, 1)))
kappa = dth / (0.5 * (ds + np.roll(ds, 1)))
kappa = np.convolve(np.pad(kappa, 4, mode="wrap"), np.ones(9) / 9, mode="valid")


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def steps(state, steer, dt):
    x, y, yaw, v = state
    steer = max(-max_steer, min(steer, max_steer))
    beta = math.atan(lr / (lf + lr) * math.tan(steer))
    x += v * math.cos(yaw + beta) * dt
    y += v * math.sin(yaw + beta) * dt
    yaw += (v / lr) * math.sin(beta) * dt
    return x, y, yaw, v


def project(x, y, yaw):
    p = np.array([x, y])
    i = int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y)))
    best = None
    for j in ((i - 1) % n, i):
        t = np.clip(np.dot(p - P[j], d[j]) / ds[j] ** 2, 0.0, 1.0)
        foot = P[j] + t * d[j]
        dist = np.hypot(*(p - foot))
        if best is None or dist < best[0]:
            best = (dist, j, t, foot)
    _, j, t, foot = best
    normal = np.array([-math.sin(th[j]), math.cos(th[j])])
    ey = float(np.dot(p - foot, normal))
    epsi = wrap(yaw - th[j])
    s0 = (s[j] + t * ds[j]) % total
    return ey, epsi, s0


def reference(s0):
    vs = np.zeros(N)
    ks = np.zeros(N)
    sk = s0
    for k in range(N):
        vs[k] = max(np.interp(sk, s, v_line, period=total), V_MIN)
        ks[k] = np.interp(sk, s, kappa, period=total)
        sk += vs[k] * MPC_DT
    return vs, ks


ey = cp.Variable(N + 1)
epsi = cp.Variable(N + 1)
delta = cp.Variable(N)

ey0 = cp.Parameter()
epsi0 = cp.Parameter()
dprev = cp.Parameter()
a = cp.Parameter(N)
b = cp.Parameter(N)
g = cp.Parameter(N)

step_limit = steer_rate * MPC_DT

constraints = [
    ey[0] == ey0,
    epsi[0] == epsi0,
    ey[1:] == ey[:-1] + cp.multiply(a, epsi[:-1]),
    epsi[1:] == epsi[:-1] + cp.multiply(b, delta) - g,
    cp.abs(delta) <= max_steer,
    cp.abs(delta[0] - dprev) <= step_limit,
    cp.abs(cp.diff(delta)) <= step_limit,
]

cost = (Q_Y * cp.sum_squares(ey[1:])
        + Q_PSI * cp.sum_squares(epsi[1:])
        + Q_END * (Q_Y * cp.square(ey[N]) + Q_PSI * cp.square(epsi[N]))
        + R_D * (cp.square(delta[0] - dprev) + cp.sum_squares(cp.diff(delta))))

problem = cp.Problem(cp.Minimize(cost), constraints)


def mpc_steer(e_y, e_psi, s0, prev):
    vs, ks = reference(s0)
    a.value = MPC_DT * vs
    b.value = MPC_DT * vs / L * (1.0 + (L * ks) ** 2)
    g.value = b.value * np.arctan(L * ks)
    ey0.value = e_y
    epsi0.value = e_psi
    dprev.value = prev
    try:
        problem.solve(solver=cp.OSQP, warm_start=True)
    except cp.SolverError:
        return prev
    if delta.value is None:
        return prev
    return float(delta.value[0])


def pursuit(state, prev):
    x, y, yaw, v = state
    e_y, e_psi, s0 = project(x, y, yaw)
    ld = LD_MIN + LD_GAIN * v
    tx = np.interp(s0 + ld, s, P[:, 0], period=total)
    ty = np.interp(s0 + ld, s, P[:, 1], period=total)
    return KP * wrap(math.atan2(ty - y, tx - x) - yaw)


def mpc(state, prev):
    x, y, yaw, v = state
    e_y, e_psi, s0 = project(x, y, yaw)
    return mpc_steer(e_y, e_psi, s0, prev)


def run(controller):
    normal = np.array([-math.sin(th[0]), math.cos(th[0])])
    x, y = P[0] + START_OFFSET * normal
    state = (x, y, th[0], v_line[0])
    steer = 0.0
    travelled = 0.0
    path, err, times = [], [], []
    for _ in range(int(3 * total / 0.5 / DT)):
        if travelled >= total:
            break
        e_y, e_psi, s0 = project(*state[:3])
        v = max(np.interp(s0, s, v_line, period=total), 0.5)
        state = (state[0], state[1], state[2], v)
        t0 = time.time()
        cmd = controller(state, steer)
        times.append(time.time() - t0)
        cmd = max(-max_steer, min(cmd, max_steer))
        limit = steer_rate * DT
        steer += max(-limit, min(cmd - steer, limit))
        state = steps(state, steer, DT)
        travelled += v * DT
        path.append(state[:2])
        err.append((s0, e_y))
    return np.array(path[1:]), np.array(err[1:]), np.array(times)


results = {}
for name, controller in (("pursuit", pursuit), ("mpc", mpc)):
    path, err, times = run(controller)
    results[name] = (path, err)
    dev = np.abs(err[err[:, 0] > 15, 1])
    print(f"{name}: mean {dev.mean():.3f} m, max {dev.max():.3f} m, "
          f"compute mean {1000 * times.mean():.1f} ms, max {1000 * times.max():.1f} ms")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.plot(P[:, 0], P[:, 1], "k--", label="line")
for name, (path, err) in results.items():
    ax1.plot(path[:, 0], path[:, 1], label=name)
    ax2.plot(err[:, 0], err[:, 1], ".", ms=2, label=name)
ax1.set_aspect("equal")
ax1.legend()
ax2.set_xlabel("distance along line [m]")
ax2.set_ylabel("sideways error e_y [m]")
ax2.grid(alpha=0.3)
ax2.legend()
plt.show()