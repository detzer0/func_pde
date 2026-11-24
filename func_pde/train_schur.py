"""Newton--Schur with least-squares state recovery."""

import jax
import jax.numpy as jnp
import optax

from .linalg import (
    linesearch_chain,
    linesearch_info,
    make_step_state,
    reject_nonfinite,
    safeguard_direction,
    spd_solve,
)


def make_step(problem):
    """Construct a Schur update for the linear PDE with hard Dirichlet data.

    Input: problem with unit interior residual weights and control projection.
    Returns: (step, state0), where
        step(params, state) -> (params_new, state_new, loss, info).
    params = (y_params, p_params); loss is evaluated before the update.
    The parameter update is eta*(delta_theta, delta_psi), added to params.
    """

    if problem.soft_bc or problem.cfg.example == "semilinear":
        raise ValueError("Newton--Schur requires a linear PDE with hard boundary conditions.")

    cfg = problem.cfg
    if cfg.weight_adjoint != 1.0 or cfg.weight_state != 1.0:
        raise ValueError("Newton--Schur requires weight_adjoint = weight_state = 1.0.")

    X = problem.X_train
    objective = problem.loss_fn

    optimizer = linesearch_chain(cfg.linesearch_steps)
    initial_state = make_step_state(optimizer.init(problem.params0), cfg.seed, problem.n_params)

    @jax.jit
    def step(params, state):
        J_Sy, J_Ly, J_p, J_Lp, J_u, R_1, R_2 = problem.assemble(params, X)

        J_Delta_y, J_Delta_p = -J_Ly, -J_Lp
        n = X.shape[0]

        # adjoint Schur solve
        G_K = (J_Delta_p.T @ J_Delta_p + J_p.T @ J_u) / n
        g_p = (J_p.T @ R_2 + J_Delta_p.T @ R_1) / n

        delta_psi = spd_solve(G_K, g_p, cfg.damping, cfg.rel_floor)

        # least-squares state recovery
        G_A = (J_Delta_y.T @ J_Delta_y) / n
        g_y = (J_Delta_y.T @ (R_2 - J_u @ delta_psi)) / n

        delta_theta = spd_solve(G_A, g_y, cfg.damping, cfg.rel_floor)
        delta_xi = jnp.concatenate((delta_theta, delta_psi))

        loss = 0.5 * (jnp.mean(R_1**2) + jnp.mean(R_2**2))
        grad_L = jnp.concatenate((J_Sy.T @ R_1 + J_Ly.T @ R_2, J_Lp.T @ R_1 - J_u.T @ R_2)) / n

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
