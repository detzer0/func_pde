"""Adjoint/state residuals and their block Jacobian."""

import jax
import jax.numpy as jnp
from jax import value_and_grad, vmap
from jax.flatten_util import ravel_pytree

from .derivatives import laplace


def build_kernels(problem):
    """Attach compiled residual, Jacobian, and merit functions to problem."""

    y_model, p_model = problem.y_model, problem.p_model
    alpha, project = problem.alpha, problem.project_control

    def assemble(params, X):
        """Assemble the linearized optimality system at X.

        Inputs: params = (y_params, p_params), X (n, d).
        Returns: (J_Sy, J_Ly, J_p, J_Lp, J_u, R_1, R_2), where
            J_Sy = S*D_theta y, J_Ly = L D_theta y,
            J_p = D_psi p, J_Lp = L D_psi p, J_u = D_psi u.
        Here S = 1 + N''(y)*p, L = -Delta + N'(y), u = projection(p/alpha).
        J_Delta_y = D_theta(Delta y), J_Delta_p = D_psi(Delta p).
        State blocks have shape (n, n_y), adjoint blocks (n, n_p);
        R_1 (adjoint) and R_2 (state) have shape (n,).
        """

        y_flat, y_unravel = ravel_pytree(params[0])
        p_flat, p_unravel = ravel_pytree(params[1])

        y = lambda q, x: y_model(y_unravel(q), x)
        p = lambda q, x: p_model(p_unravel(q), x)

        value_y, J_y = vmap(value_and_grad(y), (None, 0))(y_flat, X)
        value_p, J_p = vmap(value_and_grad(p), (None, 0))(p_flat, X)

        laplace_y = lambda q, x: laplace(y, argnums=1)(q, x)
        laplace_p = lambda q, x: laplace(p, argnums=1)(q, x)

        Delta_y, J_Delta_y = vmap(value_and_grad(laplace_y), (None, 0))(y_flat, X)
        Delta_p, J_Delta_p = vmap(value_and_grad(laplace_p), (None, 0))(p_flat, X)

        control = lambda q, x: project(p(q, x) / alpha)
        value_u, J_u = vmap(value_and_grad(control), (None, 0))(p_flat, X)

        V_diag = problem.d_nonlinearity(value_y)
        S_diag = 1.0 + problem.dd_nonlinearity(value_y) * value_p

        # adjoint residual assembly
        R_1 = -Delta_p + V_diag * value_p + value_y - problem.y_data(X).reshape(-1)

        # state residual assembly
        R_2 = -Delta_y + problem.nonlinearity(value_y) - value_u - problem.f(X).reshape(-1)

        J_Sy = S_diag[:, None] * J_y
        J_Ly = -J_Delta_y + V_diag[:, None] * J_y
        J_Lp = -J_Delta_p + V_diag[:, None] * J_p

        return J_Sy, J_Ly, J_p, J_Lp, J_u, R_1, R_2

    problem.assemble = jax.jit(assemble)

    def residuals(params, X):
        """Return R_1, R_2 of shape (n,) for params = (y_params, p_params), X (n, d)."""

        y = lambda x: y_model(params[0], x)
        p = lambda x: p_model(params[1], x)

        value_y, value_p = vmap(y)(X), vmap(p)(X)
        Delta_y, Delta_p = vmap(laplace(y))(X), vmap(laplace(p))(X)

        R_1 = (
            -Delta_p
            + problem.d_nonlinearity(value_y) * value_p
            + value_y
            - problem.y_data(X).reshape(-1)
        )

        R_2 = (
            -Delta_y
            + problem.nonlinearity(value_y)
            - project(value_p / alpha)
            - problem.f(X).reshape(-1)
        )

        return R_1, R_2

    problem.residuals = jax.jit(residuals)
    problem.boundary = problem.boundary_residuals = None

    if problem.soft_bc:

        def boundary(params, Xb):
            """Return (R_b_y, J_b_y, R_b_p, J_b_p) at Xb (nb, d).

            R_b_y = y-g and R_b_p = p have shape (nb,); their Jacobians
            J_b_y and J_b_p have shapes (nb, n_y) and (nb, n_p).
            """

            y_flat, y_unravel = ravel_pytree(params[0])
            p_flat, p_unravel = ravel_pytree(params[1])

            y = lambda q, x: y_model(y_unravel(q), x)
            p = lambda q, x: p_model(p_unravel(q), x)

            value_y, J_b_y = vmap(value_and_grad(y), (None, 0))(y_flat, Xb)
            value_p, J_b_p = vmap(value_and_grad(p), (None, 0))(p_flat, Xb)

            return value_y - problem.g(Xb).reshape(-1), J_b_y, value_p, J_b_p

        def boundary_residuals(params, Xb):
            y = vmap(lambda x: y_model(params[0], x))(Xb)
            p = vmap(lambda x: p_model(params[1], x))(Xb)

            return y - problem.g(Xb).reshape(-1), p

        problem.boundary = jax.jit(boundary)
        problem.boundary_residuals = jax.jit(boundary_residuals)

    def merit(params, X, Xb, weights):
        R_1, R_2 = residuals(params, X)
        value = 0.5 * (weights[0] * jnp.mean(R_1**2) + weights[1] * jnp.mean(R_2**2))

        if problem.soft_bc:
            Xb = problem.X_bdry if Xb is None else Xb
            R_b_y, R_b_p = problem.boundary_residuals(params, Xb)
            value += 0.5 * (weights[2] * jnp.mean(R_b_y**2) + weights[3] * jnp.mean(R_b_p**2))

        return value

    problem.loss_fn = jax.jit(lambda params, X, Xb=None: merit(params, X, Xb, (1.0, 1.0, 1.0, 1.0)))
    problem.loss_weighted = jax.jit(
        lambda params, X, Xb=None: merit(params, X, Xb, problem.weights)
    )

    problem.stacked_system = make_stacked_system(
        problem, *(value**0.5 for value in problem.weights)
    )


def make_stacked_system(problem, sqrt_rho_1, sqrt_rho_2, sqrt_beta_y, sqrt_beta_p):
    """Construct the weighted residual vector and parameter Jacobian.

    Inputs: problem and square-root weights for the adjoint, state, and two
    boundary residuals. Each block is divided by sqrt(number of points).
    Returns: stacked_system(params, X, Xb=None) -> (R_w, J_R_w), with shapes
    (m,) and (m, n_y+n_p), where m = 2*n + 2*nb when boundary terms are used.
    The arguments are params = (y_params, p_params), X (n, d), Xb (nb, d).
    R_w = sqrt(W) R and J_R_w = sqrt(W) J_R include the quadrature weights.
    """

    @jax.jit
    def stacked_system(params, X, Xb=None):
        J_Sy, J_Ly, _, J_Lp, J_u, R_1, R_2 = problem.assemble(params, X)
        scale = jnp.sqrt(X.shape[0])

        # weighted interior residuals and Jacobian
        R_w = jnp.concatenate((sqrt_rho_1 * R_1, sqrt_rho_2 * R_2)) / scale

        J_R1 = jnp.concatenate((J_Sy, J_Lp), axis=1)
        J_R2 = jnp.concatenate((J_Ly, -J_u), axis=1)
        J_R_w = jnp.concatenate((sqrt_rho_1 * J_R1, sqrt_rho_2 * J_R2), axis=0) / scale

        # soft boundary constraints
        if problem.soft_bc:
            Xb = problem.X_bdry if Xb is None else Xb
            R_b_y, J_b_y, R_b_p, J_b_p = problem.boundary(params, Xb)

            nb = Xb.shape[0]
            boundary_scale = jnp.sqrt(nb)

            zero_p = jnp.zeros((nb, J_b_p.shape[1]), dtype=J_R_w.dtype)
            zero_y = jnp.zeros((nb, J_b_y.shape[1]), dtype=J_R_w.dtype)
            J_R_b_y = jnp.concatenate((J_b_y, zero_p), axis=1)
            J_R_b_p = jnp.concatenate((zero_y, J_b_p), axis=1)

            R_w = jnp.concatenate(
                (R_w, sqrt_beta_y * R_b_y / boundary_scale, sqrt_beta_p * R_b_p / boundary_scale)
            )
            J_R_w = jnp.concatenate(
                (
                    J_R_w,
                    sqrt_beta_y * J_R_b_y / boundary_scale,
                    sqrt_beta_p * J_R_b_p / boundary_scale,
                ),
                axis=0,
            )

        return R_w, J_R_w

    return stacked_system
