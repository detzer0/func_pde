"""PDE data, sampling, and reference values for the KKT problems."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import vmap

from .ansatz import build_ansatz
from .config import SolverConfig
from .derivatives import laplace
from .domains import Hyperrectangle
from .linearization import build_kernels


class Problem:
    """State and adjoint networks with PDE data and collocation points.

    Parameter order: [y_params, p_params]. Control: u = projection(p / alpha).
    """

    def __init__(self, cfg: SolverConfig, data_root=None):
        self.cfg = cfg
        self.dim, self.alpha = int(cfg.dim), float(cfg.alpha)
        self.lb, self.ub = cfg.lower_bound, cfg.upper_bound
        self.soft_bc = cfg.N_bdry > 0

        # collocation and validation points
        self.Omega = Hyperrectangle([(0.0, 1.0)] * self.dim)
        key, train_key, eval_key = jax.random.split(jax.random.PRNGKey(cfg.seed), 3)
        self.X_train = self.Omega.random_integration_points(train_key, cfg.N_Omega)
        self.X_eval = self.Omega.random_integration_points(eval_key, cfg.N_eval)

        boundary_key = build_ansatz(self, key)
        self.X_bdry = self.X_bdry_eval = None
        if self.soft_bc:
            self.X_bdry = self.sample_boundary(boundary_key, cfg.N_bdry)
            self.X_bdry_eval = self.sample_boundary(jax.random.fold_in(boundary_key, 1), cfg.N_bdry)

        self.weights = (
            float(cfg.weight_adjoint),
            float(cfg.weight_state),
            float(cfg.weight_bdry_y) if self.soft_bc else 0.0,
            float(cfg.weight_bdry_p) if self.soft_bc else 0.0,
        )

        self._build_data()
        self._build_reference(data_root)
        build_kernels(self)

    def project_control(self, value):
        if self.ub is not None:
            value = jnp.minimum(value, self.ub)
        if self.lb is not None:
            value = jnp.maximum(value, self.lb)

        return value

    def control_from_p(self, p):
        return self.project_control(p / self.alpha)

    def sample_boundary(self, key, n):
        """Return n uniform boundary points with shape (n, dim) from a JAX key."""

        k_in, k_face, k_side = jax.random.split(key, 3)
        X = jax.random.uniform(k_in, (n, self.dim))

        face = jax.random.randint(k_face, (n,), 0, self.dim)
        side = jax.random.bernoulli(k_side, 0.5, (n,))

        return X.at[jnp.arange(n), face].set(side.astype(X.dtype))

    def sample_batch(self, key):
        """Return interior and boundary batches; zero sizes use the fixed sets."""

        k_in, k_bd = jax.random.split(key)
        X = (
            self.Omega.random_integration_points(k_in, self.cfg.batch_Omega)
            if self.cfg.batch_Omega
            else self.X_train
        )

        Xb = None
        if self.soft_bc:
            Xb = (
                self.sample_boundary(k_bd, self.cfg.batch_bdry)
                if self.cfg.batch_bdry
                else self.X_bdry
            )

        return X, Xb

    def nonlinearity(self, y):
        return y + y**3 if self.cfg.example == "semilinear" else jnp.zeros_like(y)

    def d_nonlinearity(self, y):
        return 1.0 + 3.0 * y**2 if self.cfg.example == "semilinear" else jnp.zeros_like(y)

    def dd_nonlinearity(self, y):
        return 6.0 * y if self.cfg.example == "semilinear" else jnp.zeros_like(y)

    def _build_data(self):
        self.g = vmap(lambda x: jnp.zeros((1,)))

        if self.cfg.example == "manufactured":
            k = self.cfg.k_frequency

            def y_star(x):
                return jnp.prod(jnp.sin(k * jnp.pi * x), keepdims=True)

            p_star = y_star
            eigenvalue = self.dim * (jnp.pi * k) ** 2

            self.y_star = y_star
            self.u_star = lambda x: self.control_from_p(p_star(x))

            # manufactured forcing and desired state
            self.f = vmap(lambda x: eigenvalue * y_star(x) - self.u_star(x))
            self.y_data = vmap(lambda x: y_star(x) + eigenvalue * p_star(x))

        elif self.cfg.example == "semilinear":

            def y_star(x):
                return jnp.sum(jnp.exp(x * (1.0 - x)) * jnp.sin(jnp.pi * jnp.roll(x, -1)))[None]

            def p_star(x):
                return -jnp.prod(x * (1.0 + jnp.cos(jnp.pi * x)))[None]

            self.y_star = y_star
            self.u_star = lambda x: self.control_from_p(p_star(x))

            lap_y = laplace(lambda x: y_star(x)[0])
            lap_p = laplace(lambda x: p_star(x)[0])

            self.g = vmap(y_star)
            self.f = vmap(lambda x: -lap_y(x)[None] + self.nonlinearity(y_star(x)) - self.u_star(x))
            self.y_data = vmap(
                lambda x: y_star(x) - lap_p(x)[None] + self.d_nonlinearity(y_star(x)) * p_star(x)
            )

        else:
            self.y_data = vmap(
                lambda x: (
                    jnp.prod(jnp.sin(2.0 * jnp.pi * x), keepdims=True) * jnp.exp(2.0 * x[0]) / 6.0
                )
            )
            self.f = vmap(lambda x: jnp.zeros((1,)))

    def _build_reference(self, data_root):
        if self.cfg.example in {"manufactured", "semilinear"}:
            self.y_mesh = self.u_mesh = self.X_eval
            self.y_ref = vmap(self.y_star)(self.y_mesh).reshape(-1)
            self.u_ref = vmap(self.u_star)(self.u_mesh).reshape(-1)
        else:
            # finite-element reference data
            root = (
                Path(data_root)
                if data_root is not None
                else Path(__file__).resolve().parents[1] / "data"
            )
            base = root / "example_2"
            tag = f"{self.alpha:.0e}"
            if not np.isclose(float(tag), self.alpha, rtol=1e-12, atol=0):
                raise ValueError(
                    f"No bundled FEM reference is identified for alpha={self.alpha:g}."
                )

            paths = [
                base / "dof_coords_state.npy",
                base / "dof_coords_control.npy",
                base / f"y_ref_alpha_{tag}.npy",
                base / f"u_ref_alpha_{tag}.npy",
            ]

            missing = [str(path) for path in paths if not path.is_file()]
            if missing:
                raise FileNotFoundError("Missing Example 2 reference data:\n" + "\n".join(missing))

            y_mesh, u_mesh, y_ref, u_ref = [np.load(path, allow_pickle=False) for path in paths]
            self.y_mesh, self.u_mesh = jnp.asarray(y_mesh), jnp.asarray(u_mesh)
            self.y_ref, self.u_ref = jnp.asarray(y_ref).reshape(-1), jnp.asarray(u_ref).reshape(-1)

            if self.y_mesh.shape != (len(self.y_ref), 2) or self.u_mesh.shape != (
                len(self.u_ref),
                2,
            ):
                raise ValueError("Reference coordinates and field values have incompatible shapes.")
