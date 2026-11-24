"""Numerical consistency and result-storage tests."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from func_pde import train, train_schur, train_spring, train_state
from func_pde.config import SolverConfig
from func_pde.linalg import safeguard_direction
from func_pde.problems import Problem
from func_pde.results import RunResult


def small_semilinear(**changes):
    config = SolverConfig(
        example="semilinear",
        dim=2,
        alpha=0.2,
        seed=3,
        hidden_size=2,
        hidden_layers=1,
        N_Omega=4,
        N_eval=7,
        N_bdry=3,
        weight_adjoint=7.0,
        weight_state=2.0,
        weight_bdry_y=3.0,
        weight_bdry_p=5.0,
        damping=0.07,
        rel_floor=0.0,
        iterations=2,
    )
    return replace(config, **changes)


def residual_function(problem):
    """Stack residual values for independent differentiation."""

    def evaluate(flat):
        params = problem.unravel(flat)
        R_1, R_2 = problem.residuals(params, problem.X_train)
        R_b_y, R_b_p = problem.boundary_residuals(params, problem.X_bdry)
        return jnp.concatenate(
            (
                jnp.sqrt(problem.cfg.weight_adjoint / len(R_1)) * R_1,
                jnp.sqrt(problem.cfg.weight_state / len(R_2)) * R_2,
                jnp.sqrt(problem.cfg.weight_bdry_y / len(R_b_y)) * R_b_y,
                jnp.sqrt(problem.cfg.weight_bdry_p / len(R_b_p)) * R_b_p,
            )
        )

    return evaluate


def augmented_increment(J_R_w, R_w, mu, center=None):
    n = J_R_w.shape[1]
    center = np.zeros(n) if center is None else center
    matrix = np.vstack((J_R_w, np.sqrt(mu) * np.eye(n)))
    rhs = np.concatenate((-R_w, np.sqrt(mu) * center))
    increment, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    return increment


class NumericalIdentities(unittest.TestCase):
    def test_weighted_jacobian_and_merit(self):
        """Check all four weighted blocks against AD of residual values."""
        p = Problem(small_semilinear())
        value_map = residual_function(p)
        R_w, J_R_w = p.stacked_system(p.params0, p.X_train, p.X_bdry)
        np.testing.assert_allclose(R_w, value_map(p.flat0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(J_R_w, jax.jacfwd(value_map)(p.flat0), rtol=1e-11, atol=1e-11)
        objective = lambda flat: p.loss_weighted(p.unravel(flat), p.X_train, p.X_bdry)
        np.testing.assert_allclose(0.5 * jnp.vdot(R_w, R_w), objective(p.flat0), rtol=1e-12)
        np.testing.assert_allclose(
            J_R_w.T @ R_w, jax.grad(objective)(p.flat0), rtol=1e-11, atol=1e-11
        )

    def test_gauss_newton_increment_matches_augmented_least_squares(self):
        for solver, kernel in (
            ("cholesky-normal", False),
            ("cholesky-normal", True),
            ("svd-on-J", False),
        ):
            with self.subTest(solver=solver, kernel=kernel):
                cfg = small_semilinear(linear_solver=solver, use_kernel=kernel)
                p = Problem(cfg)
                value_map = residual_function(p)
                R_w = np.asarray(value_map(p.flat0))
                J_R_w = np.asarray(jax.jacfwd(value_map)(p.flat0))
                expected = augmented_increment(J_R_w, R_w, cfg.damping)
                step, state = train.make_step(p)
                updated, _, _, info = step(p.params0, state)
                self.assertEqual(float(info["fallback"]), 0.0)
                self.assertEqual(float(info["rejected"]), 0.0)
                eta = float(info["step_size"])
                self.assertGreater(eta, 0.0)
                delta_xi = (ravel_pytree(updated)[0] - p.flat0) / eta
                np.testing.assert_allclose(delta_xi, expected, rtol=2e-10, atol=2e-10)

    def test_schur_state_update_satisfies_second_row_normal_equation(self):
        """The accepted direction must solve the LS recovery, including damping."""
        cfg = SolverConfig(
            example="manufactured",
            dim=2,
            seed=2,
            alpha=1.0,
            hidden_size=3,
            hidden_layers=1,
            N_Omega=8,
            N_eval=11,
            damping=1e-3,
            rel_floor=0.0,
            iterations=2,
        )
        p = Problem(cfg)
        step, state = train_schur.make_step(p)
        updated, _, _, info = step(p.params0, state)
        self.assertEqual(float(info["fallback"]), 0.0)
        self.assertEqual(float(info["rejected"]), 0.0)
        eta = float(info["step_size"])
        self.assertGreater(eta, 0.0)
        delta_xi = np.asarray((ravel_pytree(updated)[0] - p.flat0) / eta)
        _, J_Ly, J_p, J_Lp, J_u, R_1, R_2 = [
            np.asarray(a) for a in p.assemble(p.params0, p.X_train)
        ]
        delta_theta, delta_psi = delta_xi[: J_Ly.shape[1]], delta_xi[J_Ly.shape[1] :]
        state_residual = (
            J_Ly.T @ (R_2 + J_Ly @ delta_theta - J_u @ delta_psi)
            + len(R_2) * cfg.damping * delta_theta
        )
        schur_residual = (
            J_Lp.T @ (J_Lp @ delta_psi + R_1)
            + J_p.T @ (J_u @ delta_psi - R_2)
            + len(R_1) * cfg.damping * delta_psi
        )
        np.testing.assert_allclose(state_residual, 0.0, atol=2e-9)
        np.testing.assert_allclose(schur_residual, 0.0, atol=2e-9)

    def test_spring_zero_momentum_is_regularized_gauss_newton(self):
        """Compare SPRING with an independent augmented least-squares solve."""
        cfg = small_semilinear(spring_momentum=0.0, spring_step_bound=1e12)
        p = Problem(cfg)
        value_map = residual_function(p)
        R_w = np.asarray(value_map(p.flat0))
        J_R_w = np.asarray(jax.jacfwd(value_map)(p.flat0))
        expected = augmented_increment(J_R_w, R_w, cfg.damping)
        step, state = train_spring.make_step(p)
        updated, next_state, _, info = step(p.params0, state)
        self.assertEqual(float(info["rejected"]), 0.0)
        self.assertAlmostEqual(float(info["step_size"]), 1.0)
        np.testing.assert_allclose(next_state.momentum, expected, rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(
            ravel_pytree(updated)[0], p.flat0 + expected, rtol=2e-10, atol=2e-10
        )

    def test_spring_retains_additive_momentum_before_step_scaling(self):
        for n_points in (4, 8):
            with self.subTest(interior_points=n_points):
                cfg = small_semilinear(
                    N_Omega=n_points, spring_momentum=0.7, spring_step_bound=1e-4
                )
                p = Problem(cfg)
                value_map = residual_function(p)
                step, state = train_spring.make_step(p)
                params = p.params0
                s_previous = np.zeros(p.n_params)
                for k in range(2):
                    flat = ravel_pytree(params)[0]
                    R_w = np.asarray(value_map(flat))
                    J_R_w = np.asarray(jax.jacfwd(value_map)(flat))
                    s_raw = augmented_increment(
                        J_R_w, R_w, cfg.damping, center=cfg.spring_momentum * s_previous
                    )
                    s = s_raw / np.sqrt(1.0 - cfg.spring_momentum ** (2 * (k + 1)))
                    eta = min(cfg.spring_lr, np.sqrt(cfg.spring_step_bound) / np.linalg.norm(s))
                    self.assertLess(eta, 1.0)
                    updated, state, _, info = step(params, state)
                    self.assertEqual(float(info["rejected"]), 0.0)
                    self.assertAlmostEqual(float(info["step_size"]), eta)
                    np.testing.assert_allclose(state.momentum, s, rtol=3e-10, atol=3e-10)
                    np.testing.assert_allclose(
                        ravel_pytree(updated)[0], flat + eta * s, rtol=3e-10, atol=3e-10
                    )
                    params, s_previous = updated, s

    def test_state_gradient_and_increment_with_padded_batches(self):
        cfg = train_state.StateConfig(num_ff=2, hidden_size=2, y_b=0.1, damping=0.03)
        kernels = train_state.make_kernels(cfg)
        theta, B = train_state.initialize_run(cfg, 0)
        theta = theta.at[-1].set(3.0)
        points = jnp.array(((0.13, 0.21), (0.37, 0.41), (0.62, 0.73), (0.79, 0.35), (0.91, 0.88)))
        point_batches, mask_batches = train_state.pack_points(points, 3)
        gamma = 11.0
        y_d = 10.0 * (jnp.sin(2.0 * jnp.pi * points[:, 0]) + points[:, 1])
        evaluate = lambda theta: jax.vmap(kernels.fields, (None, None, 0))(theta, B, points)
        y = evaluate(theta)[:, 0]
        self.assertTrue(bool(jnp.any(y > cfg.y_b) & jnp.any(y < cfg.y_b)))

        def residual(theta):
            values = evaluate(theta)
            y, u = values[:, 0], values[:, 1]
            return jnp.concatenate(
                (y - y_d, jnp.sqrt(cfg.alpha) * u, jnp.sqrt(gamma) * jnp.maximum(y - cfg.y_b, 0.0))
            ) / jnp.sqrt(len(points))

        objective = lambda theta: 0.5 * jnp.sum(residual(theta) ** 2)
        J_objective = jax.jacfwd(residual)(theta)
        G_gamma, g_gamma, parts = kernels.assemble(theta, B, gamma, point_batches, mask_batches)
        np.testing.assert_allclose(G_gamma, J_objective.T @ J_objective, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(g_gamma, jax.grad(objective)(theta), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(jnp.sum(parts), objective(theta), rtol=1e-12)
        updated, info = kernels.step(theta, B, gamma, point_batches, mask_batches)
        delta_theta = updated - theta
        expected = augmented_increment(
            np.asarray(J_objective), np.asarray(residual(theta)), cfg.damping
        )
        np.testing.assert_allclose(delta_theta, expected, rtol=2e-10, atol=2e-10)
        self.assertEqual(int(info["cholesky_retries"]), 0)
        self.assertLess(float(info["linear_solve_residual"]), 1e-10)

    def test_safeguard_checks_descent_of_additive_increment(self):
        gradient = jnp.array((1.0, -2.0))
        descent = -0.5 * gradient
        accepted, fallback = safeguard_direction(descent, gradient)
        self.assertFalse(bool(fallback))
        np.testing.assert_array_equal(accepted, descent)
        for increment in (gradient, jnp.zeros(2), jnp.array((jnp.nan, 0.0))):
            accepted, fallback = safeguard_direction(increment, gradient)
            self.assertTrue(bool(fallback))
            np.testing.assert_array_equal(accepted, -gradient)

    def test_result_round_trip_without_pickle(self):
        """Histories and fields remain reusable without reconstructing a model."""
        result = RunResult(
            config={"seed": 0, "example": "manufactured"},
            history={"iteration": np.array([0, 1]), "state_error": np.array([1.0, 0.5])},
            fields={"state_prediction": np.arange(9.0).reshape(3, 3)},
            params_flat=np.array([0.1, 0.2]),
            model_state={"B_y": np.array([[1.0, 2.0]])},
            metadata={"method": "gn"},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = result.save(Path(directory) / "result.npz")
            with np.load(path, allow_pickle=False) as data:
                self.assertTrue(all(not data[k].dtype.hasobject for k in data.files))
            loaded = RunResult.load(path)
        self.assertEqual(loaded.config, result.config)
        self.assertEqual(loaded.metadata, result.metadata)
        np.testing.assert_array_equal(loaded.params_flat, result.params_flat)
        for group in ("history", "fields", "model_state"):
            self.assertEqual(set(getattr(loaded, group)), set(getattr(result, group)))
            for name, value in getattr(result, group).items():
                np.testing.assert_array_equal(getattr(loaded, group)[name], value)


if __name__ == "__main__":
    unittest.main()
