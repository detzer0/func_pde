"""Regularized linear solves and step safeguards."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


def spd_solve(G, rhs, shift, rel_floor=0.0):
    """Solve (sym(G) + mu*I) x = rhs by Cholesky factorization.

    Inputs: G (n, n), rhs (n,), shift > 0, and relative damping floor.
    Returns: x (n,), using mu = max(shift, rel_floor*mean(diag(G))).
    A nonfinite solution triggers one retry with increased damping.
    """

    G = 0.5 * (G + G.T)

    scale = jnp.mean(jnp.diag(G))
    shift = jnp.maximum(shift, rel_floor * scale)

    def solve(mu):
        L = jnp.linalg.cholesky(G + mu * jnp.eye(G.shape[0], dtype=G.dtype))
        return jax.scipy.linalg.cho_solve((L, True), rhs)

    direction = solve(shift)

    return jax.lax.cond(
        jnp.all(jnp.isfinite(direction)),
        lambda: direction,
        lambda: solve(1e4 * shift + 1e-12 * scale),
    )


def levenberg_shift(J, shift, rel_floor):
    """Return max(shift, rel_floor * ||J||_F**2 / min(J.shape))."""

    return jnp.maximum(shift, rel_floor * jnp.sum(J * J) / min(J.shape))


def safeguard_direction(increment, gradient, kappa=1e-10):
    """Return a descent increment, falling back to -gradient when needed."""

    product = jnp.vdot(gradient, increment)
    valid = (
        jnp.isfinite(product)
        & jnp.all(jnp.isfinite(increment))
        & (product < -kappa * jnp.linalg.norm(gradient) * jnp.linalg.norm(increment))
    )

    return jnp.where(valid, increment, -gradient), jnp.logical_not(valid)


def reject_nonfinite(candidate, previous):
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(candidate)]))
    accepted = jax.tree.map(lambda new, old: jnp.where(finite, new, old), candidate, previous)

    return accepted, jnp.logical_not(finite)


class StepState(NamedTuple):
    opt: object
    key: jax.Array
    momentum: jax.Array  # Increment before multiplication by the step size.
    count: jax.Array


def make_step_state(opt_state, seed, n_params, *, spring=False):
    return StepState(
        opt_state,
        jax.random.PRNGKey(int(seed) + 7919),
        jnp.zeros(n_params) if spring else jnp.zeros(()),
        jnp.zeros((), int),
    )


def linesearch_chain(max_steps):
    return optax.chain(
        optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=max_steps, decrease_factor=0.85, increase_factor=2
        )
    )


def linesearch_info(state):
    search = state[-1]

    return (
        jnp.asarray(search.learning_rate, float),
        jnp.asarray(search.info.num_linesearch_steps, float),
    )
