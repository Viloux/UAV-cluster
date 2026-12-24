"""Two virtual drones swap places and avoid each other with a QP.

Install:  pip install numpy scipy matplotlib
Run:      python drone_sim.py
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

D, UMAX, DT, K0, K1 = 0.5, 2.0, 0.05, 4.0, 4.0

pos = np.array([[-2.0, 0.05], [2.0, -0.05]])  # small offset avoids deadlock
goal = np.array([[2.0, 0.05], [-2.0, -0.05]])
vel = np.zeros((2, 2))


def safe_accel(i, u_nom):
    """QP: stay close to u_nom, keep distance D (each drone does half)."""
    j = 1 - i
    p, v = pos[i] - pos[j], vel[i] - vel[j]
    b = 2 * v @ v + 2 * K1 * p @ v + K0 * (p @ p - D**2)
    res = minimize(
        lambda u: np.sum((u - u_nom) ** 2),
        np.zeros(2),
        jac=lambda u: 2 * (u - u_nom),
        bounds=[(-UMAX, UMAX)] * 2,
        constraints={"type": "ineq", "fun": lambda u: b / 2 + 2 * p @ u},
        method="SLSQP",
    )
    return res.x if res.success else np.clip(-2 * vel[i], -UMAX, UMAX)  # brake


paths, min_dist = [pos.copy()], np.inf
for _ in range(400):  # 20 seconds
    u = [safe_accel(i, np.clip(goal[i] - pos[i] - 2 * vel[i], -UMAX, UMAX))
         for i in range(2)]
    vel += np.array(u) * DT
    pos += vel * DT
    paths.append(pos.copy())
    min_dist = min(min_dist, np.linalg.norm(pos[0] - pos[1]))

print(f"Closest distance: {min_dist:.2f} m (target {D} m)")
print(f"Distance to goals: {np.linalg.norm(pos - goal, axis=1).round(2)} m")

paths = np.array(paths)
for i in range(2):
    plt.plot(paths[:, i, 0], paths[:, i, 1], label=f"Drone {i + 1}")
    plt.plot(*goal[i], "x")
plt.axis("equal")
plt.legend()
plt.savefig("paths.png")
plt.show()
