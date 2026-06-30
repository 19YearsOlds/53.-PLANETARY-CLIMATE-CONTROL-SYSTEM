"""
Model Predictive control for Climate Intervention
Optimizes geoengineering parameters over 1-year horizon
"""


import cvxpy as cp
from scipy.optimize import minimize
import jax.numpy as jnp

class ClimateMPC:
    def __init__(self, gcm: GlobalClimateModel):
        self.gcm = gcm
        self.horizon = 365

    def formulate_mpc(self, current_state, target_temp=288.0):
        """
        Formulates quadratic program for optimal intervention
        """
        N = self.horizon
        n_states = 12
        n_controls = 6

        u = cp.Variable((N, n_controls))
        x = cp.Variable((N+1, n_states))

        cost = 0
        Q = jnp.diag([1e3, 1e2, 1e1, 1e4, 1e2, 1e1])
        R = jnp.diag([1e6, 1e5, 1e8, 1e7, 1e4, 1e3])

        for k in range(N):
            cost += cp.quad_form(x[k, 1:] - target_temp, Q)
            cost += cp.quad_form(u[k], R)

        A = self.gcm.jacobian(current_state)
        B = self.gcm.control_jacobian(current_state)

        constraints = [x[0] = current_state]
        for k in range(N):
            constraints += [x[k+1] = A @ x[k] + B @ u[k]]

        u_lb = jnp.array([0, 0, 0, 0, 0, 0,])
        u_ub = jnp.array([5e9, 1e15, 1e12, 1e10, 1e9, 1e9])
        for k in range(N):
            constraints += [u[k] > u_lb, u[k] < u_ub]

        constraints += [cp.norm(u, 2) < 1e10]

        problem = cp.Problem(cp.Minimize(cost), constraints)
        problem.solve(solver=cp.ECOS, verbose=False)

        return u.value[0]