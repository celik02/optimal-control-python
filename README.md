# Optimal Control

Python implementations of classical optimal control techniques, organized by topic.

## Topics

| Folder | Topic |
|--------|-------|
| `01_orbital_mechanics/` | Nonlinear orbital dynamics, linearization, and pole-placement control |
| `02_lqr_observer/` | LQR, Riccati equations, Luenberger observer, and Model Predictive Control |
| `03_lqr_robustness/` | LQR robustness analysis under plant perturbations |
| `04_pontryagin/` | Optimal control via Pontryagin's Minimum Principle and BVP solving |

## Setup

```bash
pip install -r requirements.txt
```

## Running

Each script is self-contained and can be run directly:

```bash
python 01_orbital_mechanics/orbital_control.py
python 02_lqr_observer/riccati_equation.py
python 02_lqr_observer/lqr_observer.py
python 02_lqr_observer/mpc_lqr_comparison.py
python 03_lqr_robustness/lqr_robustness.py
python 04_pontryagin/pontryagin_bvp.py
```

## Dependencies

- [NumPy](https://numpy.org/) — numerical arrays and linear algebra
- [SciPy](https://scipy.org/) — ODE/BVP solvers, Riccati equation, pole placement
- [Matplotlib](https://matplotlib.org/) — plotting
- [CVXPY](https://www.cvxpy.org/) — convex optimization for constrained MPC
