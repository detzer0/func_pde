"""Damped Gauss--Newton with backtracking."""

import jax
import jax.numpy as jnp
import optax

from .linalg import (
    levenberg_shift,
    linesearch_chain,
    linesearch_info,
    make_step_state,
    reject_nonfinite,
    safeguard_direction,
    spd_solve,
)


def make_step(problem):
    """Construct the Gauss--Newton update on fixed collocation points.

    Input: problem with state/adjoint networks, residual assembly, and settings.
    Returns: (step, state0), where
        step(params, state) -> (params_new, state_new, loss, info).
    params = (y_params, p_params); loss is evaluated before the update.
    The increment solves (G_GN + mu*I) delta_xi = -grad_L and is added to params.
    info contains the step size, backtracking count, and safeguard flags.
    """

    cfg = problem.cfg
    X, Xb = problem.X_train, problem.X_bdry
    objective = problem.loss_weighted

    optimizer = linesearch_chain(cfg.linesearch_steps)
    initial_state = make_step_state(optimizer.init(problem.params0), cfg.seed, problem.n_params)

    @jax.jit
    def step(params, state):
        # residual assembly
        R_w, J_R_w = problem.stacked_system(params, X, Xb)

        loss = 0.5 * jnp.vdot(R_w, R_w)
        grad_L = J_R_w.T @ R_w

        mu = jnp.minimum(0.001 * loss, cfg.damping) if cfg.adaptive_damping else cfg.damping
        mu = levenberg_shift(J_R_w, mu, cfg.rel_floor)

        # regularized Gauss–Newton increment
        if cfg.linear_solver == "svd-on-J":
            U, singular_values, Vh = jnp.linalg.svd(J_R_w, full_matrices=False)
            delta_xi = -Vh.T @ ((singular_values / (singular_values**2 + mu)) * (U.T @ R_w))
        elif cfg.use_kernel:
            z_w = spd_solve(J_R_w @ J_R_w.T, R_w, mu)
            delta_xi = -J_R_w.T @ z_w
        else:
            G_GN = J_R_w.T @ J_R_w
            delta_xi = spd_solve(G_GN, -grad_L, mu)

        # line search
        delta_xi, fallback = safeguard_direction(delta_xi, grad_L)

        updates, opt_state = optimizer.update(
            problem.unravel(delta_xi),
            state.opt,
            params,
            value=loss,
            grad=problem.unravel(grad_L),
            value_fn=objective,
            X=X,
            Xb=Xb,
        )

        new_params, rejected = reject_nonfinite(optax.apply_updates(params, updates), params)

        step_size, search_steps = linesearch_info(opt_state)
        info = {
            "step_size": step_size,
            "ls_steps": search_steps,
            "fallback": fallback.astype(float),
            "rejected": rejected.astype(float),
        }

        return new_params, state._replace(opt=opt_state, count=state.count + 1), loss, info

    return step, initial_state
