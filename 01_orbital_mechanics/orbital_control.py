# %%
import math
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import place_poles

r0 = 10
beta = 10
w0 = math.sqrt(beta / pow(r0, 3))


def non_linear_system(x, t, r0, beta, K=None, B=0):
    if K is not None:
        error = np.array(x) - np.array([r0, 0, w0 * t, w0])
        feedback = B @ K @ error
    else:
        feedback = np.zeros(4)

    x1, x2, x3, x4 = x

    dx1dt = x2 - feedback[0]
    dx2dt = x1 * (x4 ** 2) - beta / (x1 ** 2) - feedback[1]
    dx3dt = x4 - feedback[2]
    dx4dt = -2 * x2 * x4 / x1 - feedback[3]
    return [dx1dt, dx2dt, dx3dt, dx4dt]


def linearized(x, t, r0, beta, K=None, B=0):
    """
    Linearized system dynamics around nominal circular orbit.
    x = [r, r_dot, theta, theta_dot]
    nominal trajectory: [r0, 0, w0*t, w0]
    """
    if K is not None:
        feedback = B @ K @ np.array(x)
    else:
        feedback = np.zeros(4)

    x1, x2, x3, x4 = x

    dx1dt = x2 - feedback[0]
    dx2dt = (pow(w0, 2) + 2 * beta / pow(r0, 3)) * x1 + (2 * r0 * w0) * x4 - feedback[1]
    dx3dt = x4 - feedback[2]
    dx4dt = (-2 * w0 / r0) * x2 - feedback[3]
    return [dx1dt, dx2dt, dx3dt, dx4dt]


# %% Uncontrolled trajectories
nonlinear_initial_conditions = [1.1 * r0, 0, 0, w0]
tspan = np.linspace(0, 150, 1000)

sol_non = odeint(non_linear_system, nonlinear_initial_conditions, tspan, args=(r0, beta))

linearized_initial_conditions = [1.1 * r0, 0, 0, w0] - np.array([r0, 0, 0, w0])
sol_lin = odeint(linearized, linearized_initial_conditions, tspan, args=(r0, beta))
sol_lin[:, 0] += r0
sol_lin[:, 2] += w0 * tspan
sol_lin[:, 3] += w0

plt.polar(sol_non[:, 2], sol_non[:, 0], label='non-linear system')
plt.polar(sol_lin[:, 2], sol_lin[:, 0], label='linearized system')
plt.polar(w0 * tspan, r0 * np.ones_like(tspan), label='nominal circular orbit')
plt.title('Uncontrolled system r(0) = 1.1*r0')
plt.legend()
plt.show()

# %% Pole placement controller design
A = np.array([
    [0, 1, 0, 0],
    [pow(w0, 2) + (2 * beta) / pow(r0, 3), 0, 0, 2 * r0 * w0],
    [0, 0, 0, 1],
    [0, -2 * w0 / r0, 0, 0]])

B = np.array([
    [0, 0],
    [1, 0],
    [0, 0],
    [0, 1 / r0]])

k = place_poles(A, B, [-1, -2, -3, -4])

# %% Controlled trajectories with large perturbation
nonlinear_initial_conditions = [2.4 * r0, 0, 0, w0]
linearized_initial_conditions = nonlinear_initial_conditions - np.array([r0, 0, 0, w0])
tspan = np.linspace(0, 150, 1000)

sol_non = odeint(non_linear_system, nonlinear_initial_conditions, tspan,
                 args=(r0, beta, k.gain_matrix, B))
sol_lin = odeint(linearized, linearized_initial_conditions, tspan,
                 args=(r0, beta, k.gain_matrix, B))
sol_lin[:, 0] += r0
sol_lin[:, 2] += w0 * tspan
sol_lin[:, 3] += w0

plt.figure()
plt.polar(sol_non[:, 2], sol_non[:, 0], label='non-linear system')
plt.polar(sol_lin[:, 2], sol_lin[:, 0], label='linearized system')
plt.polar(w0 * tspan, r0 * np.ones_like(tspan), label='nominal circular orbit')
plt.title('Controlled system r(0) = ' + str(nonlinear_initial_conditions[0] / r0) + '*r0')
plt.legend()
plt.show()
# %%
