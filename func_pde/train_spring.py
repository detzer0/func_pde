"""SPRING with batched residuals and a norm-bounded update."""

import math

import jax
import jax.numpy as jnp
import optax

from .linalg import levenberg_shift, make_step_state, reject_nonfinite, spd_solve


def make_step(problem):
    """Construct the SPRING update.

    Input: problem with residual assembly, sampling, and momentum settings.
    Returns: (step, state0), where
        step(params, state) -> (params_new, state_new, loss, info).
    params = (y_params, p_params); loss is the current batch merit.
    state.momentum stores s before the parameter update +eta*s.
    """

    cfg = problem.cfg
    beta = float(cfg.spring_momentum)
    bound = math.sqrt(cfg.spring_step_bound)

    use_batches = cfg.batch_Omega > 0 or cfg.batch_bdry > 0
    initial_state = make_step_state((), cfg.seed, problem.n_params, spring=True)

    @jax.jit
    def step(params, state):
        # collocation batch
        if use_batches:
            key, sample_key = jax.random.split(state.key)
            X, Xb = problem.sample_batch(sample_key)
            state = state._replace(key=key)
        else:
            X, Xb = problem.X_train, problem.X_bdry

        R_w, J_R_w = problem.stacked_system(params, X, Xb)
        loss = 0.5 * jnp.vdot(R_w, R_w)

        mu = jnp.minimum(0.001 * loss, cfg.damping) if cfg.adaptive_damping else cfg.damping
        mu = levenberg_shift(J_R_w, mu, cfg.rel_floor)

        # momentum-shifted solve
        s_previous = state.momentum
        rhs_w = R_w + beta * (J_R_w @ s_previous)

        if J_R_w.shape[0] <= J_R_w.shape[1]:
            z_w = spd_solve(J_R_w @ J_R_w.T, rhs_w, mu)
            correction = J_R_w.T @ z_w
        else:
            G_GN = J_R_w.T @ J_R_w
            correction = spd_solve(G_GN, J_R_w.T @ rhs_w, mu)

        # bias correction
        s_raw = beta * s_previous - correction
        s = s_raw / jnp.sqrt(1.0 - beta ** (2 * (state.count + 1)))
        s = jnp.where(jnp.all(jnp.isfinite(s)), s, s_raw)

        # bounded parameter update
        eta = jnp.minimum(cfg.spring_lr, bound / jnp.maximum(jnp.linalg.norm(s), 1e-300))

        new_params, rejected = reject_nonfinite(
            optax.apply_updates(params, problem.unravel(eta * s)), params
        )

        next_state = state._replace(
            momentum=jnp.where(rejected, s_previous, s), count=state.count + 1
        )

        info = {
            "step_size": jnp.asarray(eta, float),
            "ls_steps": jnp.zeros(()),
            "fallback": jnp.zeros(()),
            "rejected": rejected.astype(float),
        }

        return new_params, next_state, loss, info

    return step, initial_state
