import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt


def odes(t, Y):
    """
    ODE right-hand side for the augmented state-costate system:
      Y = [x1, x2, p1, p2]
    Optimal control law from Pontryagin's minimum principle: u* = (x2*p2 - p1) / 2
    """
    x1, x2, p1, p2 = Y

    u = (x2 * p2 - p1) / 2.0

    dx1 = x1 * x2 + u
    dx2 = x1 - x2 * u
    dp1 = -p1 * x2 - p2 - 2 * x1
    dp2 = -p1 * x1 + p2 * u - 2 * x2

    return np.array([dx1, dx2, dp1, dp2])


def bc(Ya, Yb):
    """
    Boundary conditions:
      t=0: x1=0, x2=0
      t=1: x1^2 + x2^2 = 3  (terminal state constraint)
           p1 = 2*x1*p2       (transversality condition)
    """
    x10, x20, p10, p20 = Ya
    x1f, x2f, p1f, p2f = Yb

    return np.array([
        x10,                    # x1(0) = 0
        x20,                    # x2(0) = 0
        x1f ** 2 + x2f - 3,    # terminal constraint
        p1f - 2 * x1f * p2f    # transversality condition
    ])


t_guess = np.linspace(0, 1, 20)
Y_guess = np.ones((4, t_guess.size))
Y_guess[2, 0] = -4
Y_guess[3, 0] = -8

sol = solve_bvp(odes, bc, t_guess, Y_guess, max_nodes=10000, tol=1e-10)

if sol.status == 0:
    print("Converged successfully!")
    t_plot = np.linspace(0, 1, 200)
    x1_sol, x2_sol, p1_sol, p2_sol = sol.sol(t_plot)

    print(f"Terminal constraint residual: x1(1)^2 + x2(1) - 3 = {x1_sol[-1]**2 + x2_sol[-1] - 3:.2e}")
    print(f"Transversality residual:      p1(1) - 2*x1(1)*p2(1) = {p1_sol[-1] - 2*x1_sol[-1]*p2_sol[-1]:.2e}")

    plt.figure()
    plt.plot(t_plot, x1_sol, label='x1')
    plt.plot(t_plot, x2_sol, label='x2')
    plt.plot(t_plot, p1_sol, label='p1')
    plt.plot(t_plot, p2_sol, label='p2')
    plt.xlabel('t')
    plt.title('Optimal State and Costate Trajectories')
    plt.legend()
    plt.show()
else:
    print("solve_bvp did not converge, status =", sol.status)
