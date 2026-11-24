"""State and adjoint networks, Fourier features, and boundary enforcement."""

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from . import mlp


def fourier_features(B, x):
    """Map B (m, d) and x (d,) to [sin(2*pi*B@x), cos(2*pi*B@x)] (2m,)."""

    z = 2.0 * jnp.pi * (B @ x)
    return jnp.concatenate((jnp.sin(z), jnp.cos(z)))


def boundary_factor(x):
    """Return prod(4*x*(1-x)), a scalar Dirichlet factor for x in [0, 1]^d."""

    return jnp.prod(4.0 * x * (1.0 - x))


def build_ansatz(problem, key):
    """Initialize state and adjoint networks.

    Inputs: problem with cfg, dim, and soft_bc; JAX random key.
    Attaches: params0 = [y_params, p_params], scalar y_model/p_model(params, x),
        Fourier matrices B_y/B_p, and flat0/unravel for the joint parameters.
    Returns: a random key for boundary sampling.
    """

    cfg = problem.cfg

    # fixed Fourier frequencies
    if cfg.use_fourier_features:
        key, y_ff_key, p_ff_key = jax.random.split(key, 3)
        problem.B_y = cfg.fourier_sigma * jax.random.normal(
            y_ff_key, (cfg.num_fourier_features, problem.dim)
        )
        problem.B_p = cfg.fourier_sigma * jax.random.normal(
            p_ff_key, (cfg.num_fourier_features, problem.dim)
        )
        in_dim = 2 * cfg.num_fourier_features
    else:
        problem.B_y = problem.B_p = None
        in_dim = problem.dim

    # state and adjoint parameters
    _, y_key, p_key, boundary_key = jax.random.split(key, 4)
    sizes = [in_dim] + [cfg.hidden_size] * cfg.hidden_layers + [1]
    problem.params0 = [mlp.init_params(sizes, y_key), mlp.init_params(sizes, p_key)]
    core = mlp.mlp(jnp.tanh)

    def model(B):
        def evaluate(params, x):
            features = fourier_features(B, x) if B is not None else x
            value = jnp.squeeze(core(params, features))

            return value if problem.soft_bc else value * boundary_factor(x)

        return evaluate

    problem.y_model = model(problem.B_y)
    problem.p_model = model(problem.B_p)

    problem.flat0, problem.unravel = ravel_pytree(problem.params0)
    problem.n_params = int(problem.flat0.size)

    return boundary_key
