import numpy as np
import scipy.linalg as la

# Simple harmonic oscillator: x'' + x = u
A = np.array([[0, 1], [-1, 0]])
B = np.array([[0], [1]])
Q = np.array([[0, 0], [0, 1]])
R = np.array([[1]])

# Solve the continuous-time algebraic Riccati equation
P = la.solve_continuous_are(A, B, Q, R)
print("Riccati solution P:")
print(P)
