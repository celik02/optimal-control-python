import numpy as np
from scipy.integrate import odeint
import scipy.linalg as la
from scipy.linalg import solve_discrete_are, block_diag
import matplotlib.pyplot as plt
import cvxpy as cp

A = np.array(
    [[0, 1],
     [-1, 0]]
)

B = np.array(
    [[0],
     [1]]
)

# Terminal cost weight
P = np.array(
    [[2, 0],
     [0, 1]]
)

Q = np.array(
    [[1, 0],
     [0, 1]]
)

R = np.array([[1]])

x0 = np.array(
    [[4],
     [-1]]
)

# MPC horizon and control weight
N = 100      # preview horizon (try 1, 3, 10, 100)
alpha = 10   # control penalty scaling (try 0.1, 1, 10)
R = alpha * R


def calculate_k_inf(A, B, Q, R):
    p = solve_discrete_are(A, B, Q, R)
    k = np.linalg.inv(R + B.T @ p @ B) @ B.T @ p @ A
    return k


def simulate_closed_loop(A, B, x0, steps, control_func=None, K=None, N=None):
    """Simulate x[k+1] = A x[k] + B u[k]; returns state trajectory X and control U."""
    x = x0.copy()
    X = [x]
    U = []

    for _ in range(steps):
        if control_func is not None:
            u = control_func(N, x)
        else:
            u = -K @ x
        U.append(u.item())
        x = A @ x + B * u
        X.append(x)

    X = np.hstack(X)   # shape: (n, steps+1)
    U = np.hstack(U)   # shape: (steps,)
    return X, U


def create_S_matrix(A, B, N):
    n = A.shape[0]
    m = B.shape[1]
    S = np.zeros((n * N, m * N))
    for i in range(N):
        for j in range(i + 1):
            S[i * n:(i + 1) * n, j * m:(j + 1) * m] = np.linalg.matrix_power(A, i - j) @ B
    return S


def create_T_matrix(A, N):
    n = A.shape[0]
    T = np.zeros((n * N, n))
    for i in range(N):
        T[i * n:(i + 1) * n, :] = np.linalg.matrix_power(A, i + 1)
    return T


def form_mpc_matrices(A, B, Q, R, N):
    Q_bar = block_diag(*([Q] * (N - 1)), P)
    R_bar = block_diag(*([R] * N))
    S_bar = create_S_matrix(A, B, N)
    T_bar = create_T_matrix(A, N)
    return Q_bar, R_bar, T_bar, S_bar


def solve_unconstrained_mpc(N, x=None):
    Q_bar, R_bar, T_bar, S_bar = form_mpc_matrices(A, B, Q, R, N)
    H = 2 * (R_bar + S_bar.T @ Q_bar @ S_bar)
    F = 2 * S_bar.T @ Q_bar @ T_bar
    if x is None:
        return np.hstack(([1], np.zeros(N - 1))) @ np.linalg.inv(H) @ F
    else:
        return -np.hstack(([1], np.zeros(N - 1))) @ np.linalg.inv(H) @ F @ x


def solve_constrained_mpc(N, x0=None):
    Q_bar, R_bar, T_bar, S_bar = form_mpc_matrices(A, B, Q, R, N)
    H = 2 * (R_bar + S_bar.T @ Q_bar @ S_bar)
    F = 2 * S_bar.T @ Q_bar @ T_bar
    G = np.vstack((np.eye(N), -np.eye(N)))
    h = np.hstack((np.ones(N), np.ones(N))).T[:, None]

    m = B.shape[1]
    z = cp.Variable((m, N)).T
    cost = cp.quad_form(z, H) + cp.trace(x0.T @ F.T @ z)
    constraints = [G @ z <= h]
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve()
    return z.value[0]


def plot_trajectory(X, U, title):
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(X[0, :], label='x1')
    plt.plot(X[1, :], label='x2')
    plt.title(title)
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(U, label='u')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    time_len = 40

    k_inf = calculate_k_inf(A, B, Q, R)
    X_inf, U_inf = simulate_closed_loop(A, B, x0, time_len, K=k_inf)
    formatted_k = ", ".join(f"{elem:.2f}" for elem in k_inf.ravel())
    plot_trajectory(X_inf, U_inf, f'Infinite Horizon LQR K = [{formatted_k}], $\\alpha$={alpha}')

    k_mpc = solve_unconstrained_mpc(N)
    formatted_k = ", ".join(f"{elem:.2f}" for elem in k_mpc.ravel())
    X_mpc, U_mpc = simulate_closed_loop(A, B, x0, time_len,
                                        control_func=solve_unconstrained_mpc, N=N)
    plot_trajectory(X_mpc, U_mpc,
                    f'Unconstrained MPC N={N}, $\\alpha$={alpha}, K(initial) = {formatted_k}')

    X_con, U_con = simulate_closed_loop(A, B, x0, time_len,
                                        control_func=solve_constrained_mpc, N=N)
    plot_trajectory(X_con, U_con, f'Constrained MPC  N={N}, $\\alpha$={alpha}')
