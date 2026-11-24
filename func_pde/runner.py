"""Training loop and diagnostics for the KKT solvers."""

import time
from dataclasses import asdict

import jax
import numpy as np
from jax.flatten_util import ravel_pytree

from .evaluation import KKTEvaluator
from .problems import Problem
from .results import RunResult


def log_schedule(n_iter, n_points=220):
    if n_iter < 1:
        raise ValueError("iterations must be positive")

    count = min(max(int(n_points), 2), n_iter + 1)

    return np.unique(
        np.r_[
            0,
            n_iter,
            np.geomspace(1, n_iter, count // 2).astype(int),
            np.linspace(1, n_iter, count - count // 2).astype(int),
        ]
    )


def run(cfg, method="gn", *, data_root=None, n_plot=160, cross_section=None, verbose=False):
    """Solve a KKT problem and evaluate the resulting state and control.

    Inputs: cfg (SolverConfig), method ('gn', 'schur', or 'spring'), and
    optional reference-data path, plot resolution, and fixed slice coordinates.
    Returns: RunResult with final parameters, error history, and solution grids.
    """

    if method == "gn":
        from .train import make_step

        method, label = "gn", "Gauss–Newton"
    elif method == "schur":
        from .train_schur import make_step

        method, label = "schur", "Newton–Schur"
    elif method == "spring":
        from .train_spring import make_step

        label = "SPRING"
    else:
        raise ValueError("method must be 'gn', 'schur', or 'spring'")

    problem = Problem(cfg, data_root=data_root)
    step, state0 = make_step(problem)
    evaluation = KKTEvaluator(problem)

    # compile before timing; discard the trial update
    start = time.perf_counter()
    jax.block_until_ready(step(problem.params0, state0))
    compile_time = time.perf_counter() - start

    params, state = problem.params0, state0
    schedule = set(log_schedule(cfg.iterations, cfg.n_log_points).tolist())
    history = {
        k: []
        for k in ("iteration", "optimizer_time", "state_error", "control_error", "validation_merit")
    }
    elapsed = 0.0

    def record(iteration):
        ey, eu = evaluation.errors(params)
        merit = evaluation.merit(params)

        if not np.isfinite([ey, eu, merit]).all():
            raise FloatingPointError(f"Nonfinite evaluation at iteration {iteration}")

        for name, value in zip(history, (iteration, elapsed, ey, eu, merit)):
            history[name].append(value)

        if verbose:
            print(
                f"{iteration:5d}  state {ey:.3e}  control {eu:.3e}  "
                f"merit {merit:.3e}  optimizer {elapsed:.2f}s"
            )

    # solver iterations
    record(0)
    for iteration in range(1, cfg.iterations + 1):
        start = time.perf_counter()
        params, state, _, _ = step(params, state)
        jax.block_until_ready((params, state))
        elapsed += time.perf_counter() - start

        if iteration in schedule:
            record(iteration)

    # solution fields and model state
    if cfg.dim > 2 and cross_section is None:
        cross_section = 0.25 if cfg.example == "manufactured" else 0.5
    fields = evaluation.fields(params, n_plot=n_plot, cross_section=cross_section)

    model_state = {}
    for name in ("B_y", "B_p"):
        value = getattr(problem, name, None)
        if value is not None:
            model_state[name] = np.asarray(value)

    return RunResult(
        config=asdict(cfg),
        history={k: np.asarray(v) for k, v in history.items()},
        fields=fields,
        params_flat=np.asarray(ravel_pytree(params)[0]),
        model_state=model_state,
        metadata={
            "method": method,
            "method_label": label,
            "example": cfg.example,
            "compile_time": compile_time,
            "optimizer_time": elapsed,
            "n_params": problem.n_params,
            "device": str(jax.devices()[0]),
            "cross_section": cross_section,
            "error_norm": "relative nodal/Monte Carlo RMS",
            "merit": "unweighted held-out residual; domain/boundary means",
        },
    )
