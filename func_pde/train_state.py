"""Reduced Newton method for a Moreau--Yosida state penalty."""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp
import numpy as np
from jax.flatten_util import ravel_pytree

from .evaluation import build_solution_fields
from .progress import Progress, emit
from .results import RunResult


@dataclass(frozen=True)
class StateConfig:
    """State problem, network, and Newton parameters."""

    seed: int = 0
    alpha: float = 0.1
    y_b: float = 0.01

    gamma_start: float = 1e2
    gamma_end: float = 1e8
    max_iters: int = 2500
    gamma_ramp_iters: int | None = 2000
    damping: float = 1e-5

    n_grid: int = 500
    num_ff: int = 16
    ff_sigma: float = 1.0
    hidden_size: int = 32

    early_stop: bool = False
    active_tol: float = 1e-3
    viol_tol: float = 1e-5
    patience: int = 5
    check_every: int = 50

    batch_size: int = 4096
    eval_batch_size: int = 8192
    n_log_points: int = 220
    cholesky_retries: int = 6

    def __post_init__(self):
        for name in ("alpha", "gamma_start", "gamma_end", "damping", "ff_sigma", "y_b"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

        for name in (
            "max_iters",
            "num_ff",
            "hidden_size",
            "patience",
            "check_every",
            "batch_size",
            "eval_batch_size",
            "n_log_points",
            "n_grid",
        ):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

        if self.gamma_ramp_iters is not None and (
            not isinstance(self.gamma_ramp_iters, int)
            or not 1 <= self.gamma_ramp_iters <= self.max_iters
        ):
            raise ValueError("gamma_ramp_iters must lie in [1, max_iters], or be None")
        if self.n_grid < 3 or self.gamma_end < self.gamma_start:
            raise ValueError("Require n_grid >= 3 and gamma_end >= gamma_start")

        if (
            not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**32
            or not isinstance(self.cholesky_retries, int)
            or self.cholesky_retries < 0
        ):
            raise ValueError("Require a nonnegative 32-bit seed and nonnegative retry count")
        if not all(np.isfinite(v) and v >= 0 for v in (self.active_tol, self.viol_tol)):
            raise ValueError("Stopping tolerances must be finite and nonnegative")


def _load_reference(path: Path, cfg: StateConfig) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"State reference not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"dof_coords", "y", "u"}
        if not required.issubset(data.files):
            raise ValueError(f"State reference requires {sorted(required)}")

        reference = {
            "points": np.asarray(data["dof_coords"], dtype=np.float64),
            "y": np.asarray(data["y"], dtype=np.float64).reshape(-1),
            "u": np.asarray(data["u"], dtype=np.float64).reshape(-1),
        }
        metadata = {
            name: float(np.asarray(data[name]).item())
            for name in ("alpha", "y_b", "gamma")
            if name in data.files
        }

    points = reference["points"]
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 3
        or any(len(reference[name]) != len(points) for name in ("y", "u"))
    ):
        raise ValueError("Reference coordinates and fields must have matching (n, 2)/(n,) shapes")
    if not all(np.isfinite(value).all() for value in reference.values()):
        raise ValueError("Reference contains nonfinite values")
    if np.min(points) < -1e-10 or np.max(points) > 1.0 + 1e-10:
        raise ValueError("Reference coordinates must lie in [0, 1]^2")

    for name in ("y", "u"):
        if np.linalg.norm(reference[name]) == 0:
            raise ValueError(f"Reference {name} has zero norm")

    for name, expected in (("alpha", 0.1), ("y_b", 0.01)):
        reference_value = metadata.get(name, expected)
        if not np.isclose(reference_value, getattr(cfg, name), rtol=1e-12, atol=0):
            raise ValueError(f"Reference {name}={reference_value} differs from configuration")

    reference["gamma"] = metadata.get("gamma", 1e8)
    if not np.isclose(reference["gamma"], cfg.gamma_end, rtol=1e-12, atol=0):
        warnings.warn(
            "Errors use the fixed gamma=1e8 FE reference, whereas the configured "
            "continuation target differs.",
            stacklevel=2,
        )

    return reference


def make_training_grid(cfg: StateConfig) -> np.ndarray:
    x = jnp.linspace(0.0, 1.0, cfg.n_grid, dtype=jnp.float64)[1:-1]
    xx, yy = jnp.meshgrid(x, x, indexing="ij")

    return np.asarray(jnp.stack((xx.ravel(), yy.ravel()), axis=1))


def pack_points(points, batch_size):
    """Split points (N, 2) into fixed-size chunks with binary padding masks."""

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("Expected a nonempty (n, 2) point array")

    n = len(points)
    padded_n = ((n + batch_size - 1) // batch_size) * batch_size
    padded = np.pad(points, ((0, padded_n - n), (0, 0)), mode="edge")
    mask = (np.arange(padded_n) < n).astype(np.float64)

    return (
        jnp.asarray(padded.reshape(-1, batch_size, 2)),
        jnp.asarray(mask.reshape(-1, batch_size)),
    )


def initialize_run(cfg: StateConfig, seed: int):
    """Return flat network parameters theta (P,) and frequencies B (num_ff, 2)."""

    _, y_key, ff_key = jax.random.split(jax.random.PRNGKey(int(seed)), 3)
    sizes = (2 * cfg.num_ff, cfg.hidden_size, 1)
    keys = jax.random.split(y_key, len(sizes) - 1)

    params = [
        (
            jax.random.normal(k, (m, n), dtype=jnp.float64) * jnp.sqrt(2.0 / m),
            jnp.zeros((n,), dtype=jnp.float64),
        )
        for k, m, n in zip(keys, sizes[:-1], sizes[1:])
    ]
    theta, _ = ravel_pytree(params)
    B = cfg.ff_sigma * jax.random.normal(ff_key, (cfg.num_ff, 2), dtype=jnp.float64)

    return theta, B


def make_kernels(cfg: StateConfig):
    """Construct state evaluation, Galerkin assembly, and Newton update kernels.

    Input: StateConfig specifying the network and reduced objective.
    Returns: kernels for fields, assembly, updates, and error evaluation;
        n_parameters is the length P of the parameter vector.
    """

    f, h = 2 * cfg.num_ff, cfg.hidden_size
    n_parameters = f * h + 2 * h + 1

    def unpack(theta):
        W = theta[: f * h].reshape(f, h)
        b = theta[f * h : f * h + h]
        v = theta[f * h + h : f * h + 2 * h]
        c = theta[-1]

        return W, b, v, c

    def fields(theta, B, x):
        """Evaluate the state and control using analytical spatial derivatives.

        Inputs: theta (P,), Fourier frequencies B (num_ff, 2), point x (2,).
        Returns: [y(x), -Delta y(x)] with shape (2,).
        """

        W, b, v, c = unpack(theta)

        # Fourier features and spatial derivatives
        frequencies = 2.0 * jnp.pi * B
        z = frequencies @ x
        sn, cs = jnp.sin(z), jnp.cos(z)
        phi = jnp.concatenate((sn, cs))

        grad_phi = jnp.concatenate((cs[:, None] * frequencies, -sn[:, None] * frequencies), axis=0)
        k2 = jnp.sum(frequencies**2, axis=1)
        lap_phi = -jnp.concatenate((k2, k2)) * phi

        # hidden-layer derivatives
        a = phi @ W + b
        t = jnp.tanh(a)
        dt = 1.0 - t**2

        grad_a = W.T @ grad_phi
        lap_a = lap_phi @ W

        s = t @ v + c
        grad_s = grad_a.T @ (v * dt)
        lap_s = jnp.sum(v * (dt * lap_a - 2.0 * t * dt * jnp.sum(grad_a**2, axis=1)))

        # hard Dirichlet factor
        d0, d1 = x[0] * (1.0 - x[0]), x[1] * (1.0 - x[1])
        d = d0 * d1
        grad_d = jnp.array(((1.0 - 2.0 * x[0]) * d1, d0 * (1.0 - 2.0 * x[1])))
        lap_d = -2.0 * (d0 + d1)

        return jnp.stack((d * s, -(d * lap_s + 2.0 * grad_d @ grad_s + lap_d * s)))

    def fields_with_aux(theta, B, x):
        values = fields(theta, B, x)
        return values, values

    point_jacobian = jax.jacrev(fields_with_aux, argnums=0, has_aux=True)
    batch_jacobian = jax.vmap(point_jacobian, in_axes=(None, None, 0))
    batch_fields = jax.vmap(fields, in_axes=(None, None, 0))

    @jax.jit
    def field_batches(theta, B, point_batches):
        """Map fields over point batches (C, b, 2); return values (C, b, 2)."""

        return jax.lax.map(lambda points: batch_fields(theta, B, points), point_batches)

    @jax.jit
    def assemble(theta, B, gamma, point_batches, mask_batches):
        """Assemble the reduced Newton matrix and gradient over the full grid.

        Inputs: theta (P,), frequencies B (num_ff, 2), penalty gamma,
            point_batches (C, b, 2), and binary mask_batches (C, b).
        Returns: G_gamma (P, P), g_gamma (P,), and three energy terms (3,),
            all normalized by the number of unmasked points.

        G_gamma = [J_My.T J_My + alpha*J_Delta_y.T J_Delta_y] / N,
        where J_My = sqrt(1 + gamma*chi)*J_y, J_y = D_theta y,
        J_Delta_y = D_theta(Delta y), and chi = 1_{y > y_b}.
        The energy terms are tracking, control cost, and state penalty.
        """

        zero = (
            jnp.zeros((n_parameters, n_parameters), dtype=theta.dtype),
            jnp.zeros((n_parameters,), dtype=theta.dtype),
            jnp.zeros((3,), dtype=theta.dtype),
        )

        def add_chunk(carry, chunk):
            G_gamma, g_gamma, parts = carry
            points, mask = chunk

            jac, values = batch_jacobian(theta, B, points)
            J_y, J_Delta_y = jac[:, 0, :], -jac[:, 1, :]

            y, u = values[:, 0], values[:, 1]
            Delta_y = -u

            yd = 10.0 * (jnp.sin(2.0 * jnp.pi * points[:, 0]) + points[:, 1])
            tracking = y - yd

            # state penalty and weighted tangent
            violation = jnp.maximum(y - cfg.y_b, 0.0)
            active = (y > cfg.y_b).astype(y.dtype)

            J_My = J_y * (jnp.sqrt(1.0 + gamma * active) * mask)[:, None]
            J_Delta_y_masked = J_Delta_y * mask[:, None]

            # reduced system assembly
            G_gamma = G_gamma + J_My.T @ J_My + cfg.alpha * (J_Delta_y_masked.T @ J_Delta_y_masked)

            g_gamma = g_gamma + J_y.T @ (mask * (tracking + gamma * violation))
            g_gamma = g_gamma + cfg.alpha * J_Delta_y.T @ (mask * Delta_y)

            parts = parts + 0.5 * jnp.stack(
                (
                    jnp.sum(mask * tracking**2),
                    cfg.alpha * jnp.sum(mask * u**2),
                    gamma * jnp.sum(mask * violation**2),
                )
            )

            return (G_gamma, g_gamma, parts), None

        (G_gamma, g_gamma, parts), _ = jax.lax.scan(add_chunk, zero, (point_batches, mask_batches))

        n = jnp.sum(mask_batches)
        G_gamma = 0.5 * (G_gamma + G_gamma.T) / n

        return G_gamma, g_gamma / n, parts / n

    @jax.jit
    def step(theta, B, gamma, point_batches, mask_batches):
        """Solve (G_gamma + mu I) delta_theta = -g_gamma; return theta + delta_theta.

        Inputs: parameters, frequencies, penalty, and masked points as in assemble.
        Returns: updated theta (P,) and solve diagnostics.
        """

        G_gamma, g_gamma, parts = assemble(theta, B, gamma, point_batches, mask_batches)
        eye = jnp.eye(n_parameters, dtype=theta.dtype)

        def solve(shift):
            L = jnp.linalg.cholesky(G_gamma + shift * eye)
            return jsp.cho_solve((L, True), -g_gamma)

        # damped Newton increment
        shift = jnp.asarray(cfg.damping, dtype=theta.dtype)
        delta_theta = solve(shift)

        def retry_condition(state):
            _, delta_theta, count = state
            return (~jnp.all(jnp.isfinite(delta_theta))) & (count < cfg.cholesky_retries)

        def retry(state):
            sh, _, count = state
            sh = 10.0 * sh
            return sh, solve(sh), count + 1

        shift, delta_theta, retries = jax.lax.while_loop(
            retry_condition, retry, (shift, delta_theta, jnp.array(0, dtype=jnp.int32))
        )

        residual = jnp.linalg.norm((G_gamma + shift * eye) @ delta_theta + g_gamma) / (
            jnp.maximum(jnp.linalg.norm(g_gamma), jnp.finfo(theta.dtype).tiny)
        )

        info = {
            "loss_before": jnp.sum(parts),
            "gradient_norm": jnp.linalg.norm(g_gamma),
            "damping_used": shift,
            "cholesky_retries": retries,
            "linear_solve_residual": residual,
        }

        return theta + delta_theta, info

    @jax.jit
    def diagnostics(theta, B, gamma, point_batches, mask_batches):
        values = field_batches(theta, B, point_batches).reshape(-1, 2)
        points = point_batches.reshape(-1, 2)
        mask = mask_batches.reshape(-1)
        n = jnp.sum(mask)

        y, u = values[:, 0], values[:, 1]
        yd = 10.0 * (jnp.sin(2.0 * jnp.pi * points[:, 0]) + points[:, 1])

        violation = jnp.maximum(y - cfg.y_b, 0.0)
        active = (y > cfg.y_b) & (mask > 0)

        tracking = 0.5 * jnp.sum(mask * (y - yd) ** 2) / n
        control = 0.5 * cfg.alpha * jnp.sum(mask * u**2) / n
        penalty = 0.5 * gamma * jnp.sum(mask * violation**2) / n

        stats = {
            "loss": tracking + control + penalty,
            "active_size": jnp.sum(active),
            "max_violation": jnp.max(mask * violation),
        }

        return stats, active

    @jax.jit
    def reference_errors(theta, B, point_batches, y_ref, u_ref):
        """Return relative nodal RMS errors [e_y, e_u] against y_ref and u_ref."""

        values = field_batches(theta, B, point_batches).reshape(-1, 2)[: y_ref.size]

        y_error = jnp.sqrt(jnp.mean((values[:, 0] - y_ref) ** 2)) / jnp.sqrt(jnp.mean(y_ref**2))
        u_error = jnp.sqrt(jnp.mean((values[:, 1] - u_ref) ** 2)) / jnp.sqrt(jnp.mean(u_ref**2))

        return jnp.stack((y_error, u_error))

    return SimpleNamespace(
        n_parameters=n_parameters,
        fields=fields,
        assemble=assemble,
        step=step,
        field_batches=field_batches,
        diagnostics=diagnostics,
        reference_errors=reference_errors,
    )


def gamma_at_update(k: int, cfg: StateConfig) -> float:
    """Return the penalty at update k >= 1: geometric ramp, then gamma_end."""

    if not 1 <= k <= cfg.max_iters:
        raise ValueError("Update index is outside the configured budget")

    ramp = cfg.gamma_ramp_iters or cfg.max_iters
    if ramp == 1 or k >= ramp:
        return cfg.gamma_end

    return cfg.gamma_start * (cfg.gamma_end / cfg.gamma_start) ** ((k - 1) / (ramp - 1))


def _log_schedule(cfg: StateConfig) -> set[int]:
    n = cfg.max_iters
    points = {0, 1, n, *range(0, min(n, 40) + 1)}
    points.update(np.geomspace(1, max(n, 2), cfg.n_log_points // 2).astype(int))
    points.update(np.linspace(0, n, cfg.n_log_points // 2).astype(int))

    return {int(k) for k in points if 0 <= k <= n}


def run(cfg: StateConfig, *, data_root=None, n_plot: int = 160, verbose: bool = False) -> RunResult:
    """Return parameters, convergence history, and plotting fields for one solve."""

    data_root = (
        Path(data_root) if data_root is not None else Path(__file__).resolve().parents[1] / "data"
    )
    reference_path = data_root / "example_3" / "solutions_gamma1e+08.npz"
    reference = _load_reference(reference_path, cfg)

    kernels = make_kernels(cfg)
    theta, B = initialize_run(cfg, cfg.seed)

    points = make_training_grid(cfg)
    pb, mb = pack_points(points, cfg.batch_size)

    ref_batches, _ = pack_points(reference["points"], cfg.eval_batch_size)
    ry, ru = jnp.asarray(reference["y"]), jnp.asarray(reference["u"])
    gamma = cfg.gamma_start

    # compile before timing the iteration
    if verbose:
        emit("Newton: compiling the step, diagnostics and error kernels (this may take a while) ...")

    setup_start = time.perf_counter()
    step_exec = kernels.step.lower(theta, B, jnp.asarray(gamma), pb, mb).compile()
    diagnostics_exec = kernels.diagnostics.lower(theta, B, jnp.asarray(gamma), pb, mb).compile()
    errors_exec = kernels.reference_errors.lower(theta, B, ref_batches, ry, ru).compile()
    setup_seconds = time.perf_counter() - setup_start

    if verbose:
        emit(f"Newton: compiled in {setup_seconds:.1f}s on {jax.devices()[0]}")

    history = {
        name: []
        for name in (
            "iteration",
            "optimizer_time",
            "state_error",
            "control_error",
            "gamma",
            "training_objective",
            "max_violation",
            "active_size",
            "damping_used",
        )
    }

    elapsed = 0.0
    damping_used = cfg.damping
    retries_total = 0
    previous_active = None
    stable_count = 0
    completed = 0
    status = "budget_complete"

    def evaluate(k):
        stats, active = diagnostics_exec(theta, B, jnp.asarray(gamma), pb, mb)
        errors = errors_exec(theta, B, ref_batches, ry, ru)
        stats, active, errors = jax.device_get((stats, active, errors))

        if not np.isfinite(list(stats.values())).all() or not np.isfinite(errors).all():
            raise FloatingPointError(f"Nonfinite state diagnostics after update {k}")

        record = {
            "iteration": k,
            "optimizer_time": elapsed,
            "state_error": float(errors[0]),
            "control_error": float(errors[1]),
            "gamma": gamma,
            "training_objective": float(stats["loss"]),
            "max_violation": float(stats["max_violation"]),
            "active_size": int(stats["active_size"]),
            "damping_used": damping_used,
        }

        replace_last = bool(history["iteration"] and history["iteration"][-1] == k)
        for name in history:
            if replace_last:
                history[name][-1] = record[name]
            else:
                history[name].append(record[name])

        return stats, np.asarray(active[: len(points)], dtype=bool)

    schedule = _log_schedule(cfg)
    evaluate(0)

    progress = Progress(cfg.max_iters, label="Newton", enabled=verbose)

    for k in range(1, cfg.max_iters + 1):
        # penalty continuation and Newton update
        gamma = gamma_at_update(k, cfg)

        start = time.perf_counter()
        next_theta, info = step_exec(theta, B, jnp.asarray(gamma), pb, mb)
        jax.block_until_ready((next_theta, info))
        elapsed += time.perf_counter() - start

        info = jax.device_get(info)
        if (
            not np.isfinite(np.asarray(next_theta)).all()
            or not np.isfinite(list(info.values())).all()
        ):
            raise FloatingPointError(f"State Newton step failed at update {k}, gamma={gamma:g}")

        theta, completed = next_theta, k
        progress.advance()
        damping_used = float(info["damping_used"])
        retries = int(info["cholesky_retries"])
        retries_total += retries

        if retries:
            warnings.warn(
                f"State update {k}: Cholesky required damping {damping_used:g}", stacklevel=2
            )

        check_now = (k - 1) % cfg.check_every == 0 or k == cfg.max_iters
        if k in schedule or check_now:
            stats, active = evaluate(k)

        if check_now:
            progress.record(
                k,
                {
                    "gamma": f"{gamma:.2e}",
                    "state": float(history["state_error"][-1]),
                    "control": float(history["control_error"][-1]),
                    "violation": float(history["max_violation"][-1]),
                    "optimizer": f"{elapsed:.2f}s",
                },
            )

            if cfg.early_stop:
                # active-set and feasibility checks
                change = (
                    np.inf
                    if previous_active is None
                    else np.count_nonzero(active != previous_active) / max(1, int(active.sum()))
                )
                previous_active = active.copy()
                stable_count = (
                    stable_count + 1
                    if change < cfg.active_tol and float(stats["max_violation"]) < cfg.viol_tol
                    else 0
                )
                if k >= (cfg.gamma_ramp_iters or cfg.max_iters) and stable_count >= cfg.patience:
                    status = "heuristic_stop"
                    break

    progress.close()
    evaluate(completed)

    def predict(points_to_evaluate):
        batches, _ = pack_points(points_to_evaluate, cfg.eval_batch_size)
        values = kernels.field_batches(theta, B, batches).reshape(-1, 2)
        return np.asarray(values[: len(points_to_evaluate)])

    # solution fields for plotting
    solution_fields = build_solution_fields(
        predict_y=lambda x: predict(x)[:, 0],
        predict_u=lambda x: predict(x)[:, 1],
        y_points=reference["points"],
        y_ref=reference["y"],
        u_points=reference["points"],
        u_ref=reference["u"],
        n_plot=n_plot,
    )

    return RunResult(
        config=asdict(cfg),
        history={name: np.asarray(values) for name, values in history.items()},
        fields=solution_fields,
        params_flat=np.asarray(theta),
        model_state={"B": np.asarray(B)},
        metadata={
            "method": "Newton",
            "example": "example_3",
            "status": status,
            "completed_updates": completed,
            "gamma_actual": gamma,
            "reference_gamma": reference["gamma"],
            "reference_path": str(reference_path),
            "error_convention": "unweighted nodal RMS ratios at FE reference DOFs",
            "training_points": len(points),
            "parameters": kernels.n_parameters,
            "compilation_seconds": setup_seconds,
            "cholesky_retries": retries_total,
            "step_size": 1.0,
        },
    )
