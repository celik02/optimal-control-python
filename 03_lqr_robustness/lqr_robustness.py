import numpy as np
from scipy.integrate import odeint
import scipy.linalg as la
import matplotlib.pyplot as plt

# Nominal plant
A = np.array(
    [[0, 1],
     [1, 1]]
)

# Perturbed plant used at runtime to test robustness
A_perturbed = np.array(
    [[0, 1],
     [-4.1, 1]]
)

B = np.array(
    [[0],
     [1]]
)

L = np.array(
    [[10, 0],
     [0, 10]]
)

# Design LQR gain on nominal plant
K = la.solve_continuous_are(A, B, L, 1)

x0 = np.array([5, -5])
T = np.linspace(0, 20, 200)


def dynamic_system(x, t, A, B, K):
    """Closed-loop dynamics using nominal K applied to perturbed plant."""
    u = -B.T @ K @ x
    x_dot = A_perturbed @ x + B @ u
    return x_dot


x_sol = odeint(dynamic_system, x0, T, args=(A, B, K))

u_vals = [-B.T @ K @ xi for xi in x_sol]
u_vals = [u[0] for u in u_vals]

cost = 0
for i in range(len(T) - 2):
    dt = T[i + 1] - T[i]
    x_i = x_sol[i]
    u_i = -B.T @ K @ x_i
    cost += (x_i @ L @ x_i + u_i.T @ u_i) * abs(dt)

print('Cost (discrete integration):', cost)
print('Cost (continuous, Riccati):  ', x_sol[0] @ K @ x_sol[0])

plt.figure()
plt.plot(T, x_sol[:, 0], label='x1')
plt.plot(T, x_sol[:, 1], label='x2')
plt.plot(T, u_vals, label='u')
plt.legend()
plt.title(f'State Trajectories T = {T[-1]}')
plt.xlabel('Time')
plt.ylabel('States')
plt.show()
