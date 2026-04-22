import numpy as np
from scipy.integrate import odeint
import scipy.linalg as la
import matplotlib.pyplot as plt
import scipy.signal as signal


def riccati_equation(P, t, A, B, L):
    """Continuous-time Riccati differential equation (backward in time)."""
    n = A.shape[0]
    P_matrix = P.reshape((n, n))
    P_dot = -A.T @ P_matrix - P_matrix @ A + P_matrix @ B @ B.T @ P_matrix - L
    return P_dot.flatten()


def dynamic_system(x, t, A, B, T_array, K):
    """Continuous-time closed-loop system with state feedback u = -B^T K x."""
    K_t = K
    u = -B.T @ K_t @ x
    x_dot = A @ x + B @ u
    return x_dot


def observer_system(xhat, t, A, B, C, L_obs, y_func, K):
    """
    Luenberger observer dynamics:
        x̂'(t) = A x̂ + B u + L_obs [y - C x̂]
    """
    yhat = C @ xhat
    y_meas = y_func(t)
    u = -B.T @ K @ xhat
    xhat_dot = A @ xhat + B @ u + L_obs @ (y_meas - yhat)
    return xhat_dot


def y_func(t):
    x_real = x_sol[np.searchsorted(T, t) - 1]
    return C @ x_real


A = np.array([[0, 1],
              [-1, 0]])

C = np.array([[0, 1]])

B = np.array([[0],
              [1]])

L = np.array([[2, 0],
              [0, 4]])

Q_T = np.array([[1, 0],
                [0, 10]])

T = np.linspace(10, 0, 20)
n = A.shape[0]
K_T_flat = Q_T.flatten()
sol_K = odeint(riccati_equation, K_T_flat, T, args=(A, B, L))

# Infinite-horizon Riccati solution
K = la.solve_continuous_are(A, B, L, 1)
print("Riccati for T=inf:", K)

T = T[::-1]
sol_K = sol_K[::-1]

x0 = np.array([10.0, 0.0])
x_sol = odeint(dynamic_system, x0, T, args=(A, B, T, K))

L_obs = signal.place_poles(A.T, C.T, [-1, -3]).gain_matrix.T
x_sol_observed = odeint(observer_system, x0, T, args=(A, B, C, L_obs, y_func, K))

Pvals = sol_K.reshape(len(T), n, n)
P0 = K
cost_est = x_sol[0] @ P0 @ x_sol[0]
print("Estimated cost at t=0:", cost_est)

u_vals = [-B.T @ K @ xi for xi in x_sol]
u_vals = [u[0] for u in u_vals]

u_vals_hat = [-B.T @ K @ xi for xi in x_sol_observed]
u_vals_hat = [u[0] for u in u_vals_hat]

cost = 0.0
for i in range(len(T) - 2):
    dt = T[i + 1] - T[i]
    x_i = x_sol_observed[i]
    u_i = -B.T @ K @ x_i
    cost += (x_i @ L @ x_i + u_i.T @ u_i) * abs(dt)
cost += x_sol_observed[-1] @ Q_T @ x_sol_observed[-1]
print("True cost observed:", cost)

plt.figure()
plt.plot(T, x_sol[:, 0], label='x1')
plt.plot(T, x_sol[:, 1], label='x2')
plt.plot(T, x_sol_observed[:, 0], label='x1_hat')
plt.plot(T, x_sol_observed[:, 1], label='x2_hat')
plt.plot(T, u_vals, label='u')
plt.plot(T, u_vals_hat, label='u_hat')
plt.legend()
plt.title(f'State Trajectories T = {T[-1]} cost = {cost_est:.2f}')
plt.xlabel('Time')
plt.ylabel('States')
plt.show()

fig, axs = plt.subplots(2, 2, figsize=(8, 6))
fig.suptitle(f'Riccati Matrix Elements T = {T[-1]} cost = {cost_est:.2f}')
axs[0, 0].plot(T, Pvals[:, 0, 0])
axs[0, 0].set_title('P11')
axs[0, 1].plot(T, Pvals[:, 0, 1])
axs[0, 1].set_title('P12')
axs[1, 0].plot(T, Pvals[:, 1, 0])
axs[1, 0].set_title('P21')
axs[1, 1].plot(T, Pvals[:, 1, 1])
axs[1, 1].set_title('P22')
plt.tight_layout()
plt.show()
