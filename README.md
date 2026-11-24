# Neural PDE-constrained optimization

Four single-seed examples: manufactured control constraints, a control-constrained
Poisson problem, a state-constrained problem, and a semilinear problem in five
dimensions. Python entry points and Colab notebooks use the same numerical routines.

## Installation

Python 3.12 or newer is required. Install from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For an NVIDIA GPU, install the matching JAX extra:

```bash
python -m pip install -e '.[cuda12]'
# Alternatively: python -m pip install -e '.[cuda13]'
python -c 'import jax; print(jax.devices())'
```

Driver requirements are listed in the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
The reference arrays are loaded from the checkout's `data/` directory, so retain
that directory and use the editable installation above. All solvers use float64.

### Dependencies

Versions are pinned in `pyproject.toml`.

| Package | Use |
| --- | --- |
| JAX | Networks, differentiation, sampling, JIT compilation, linear algebra |
| Optax | Backtracking and parameter updates |
| NumPy | Reference arrays, error evaluation, result storage |
| SciPy | Interpolation of finite-element fields for plotting |
| Matplotlib | Convergence and solution figures |

The tests use the standard-library `unittest` runner. Finite-element reference
solutions are included as arrays; their formats are described in [data/README.md](data/README.md).

## Examples

```bash
python -m examples.example_1_manufactured
python -m examples.example_2_control_constraints
python -m examples.example_3_state_constraints
python -m examples.example_4_semilinear
```

| Example | Default method | Configuration | Updates |
| --- | --- | --- | ---: |
| 1: manufactured solution | Gauss–Newton | `d=2`, `alpha=1`, 5000 interior points | 1000 |
| 1: five-dimensional variant | Gauss–Newton | `--dim 5`, `alpha=0.25`, 60000 interior points | 2000 |
| 2: control constraint | Newton–Schur | `alpha=1e-2`, 16 Fourier frequencies, 5000 interior points | 1000 |
| 3: state constraint | Reduced Newton | `alpha=0.1`, `y_b=0.01`, 248004 interior points | 2500 |
| 4: semilinear PDE | SPRING | `d=5`, `alpha=1e-2`, interior/boundary batches of 1024/128 | 5000 |

Each call runs one seed, defaulting to `--seed 0`. Examples 1 and 2 accept
`--method gn` or `--method schur`. Example 2 supports `--alpha` equal to
`1e-2`, `1e-3`, `1e-4`, `1e-5`, or `1e-6`.

```bash
python -m examples.example_1_manufactured --dim 5 --method schur
python -m examples.example_2_control_constraints --method gn --alpha 1e-3
```

All examples use the paper's network sizes, collocation sets, and iteration
budgets by default. `--iterations N` explicitly overrides the update budget;
for Example 3, a budget below 2000 also shortens the penalty ramp.
`--verbose` prints the recorded errors. The paper configurations are intended
for GPU execution.

```bash
python -m unittest discover -s tests -v
```

### Results

Outputs are written to `outputs/<example>/<method>_seed<seed>/`. Use
`--output-dir PATH` to choose a different directory. Rerunning a configuration
replaces its previous outputs.

| Output | Contents |
| --- | --- |
| `convergence.pdf`, `convergence.png` | State/control errors versus iteration and optimizer time; validation residual for the KKT examples |
| `solution.pdf`, `solution.png` | State/control predictions, references, and pointwise absolute errors |
| `run.npz` | Configuration, history, parameters, Fourier matrices, and plotting arrays |

Figures use paired prediction/reference scales, vector text in PDF, and 300 dpi
PNG output. Reload and redraw a saved result with:

```python
from func_pde.results import RunResult
from func_pde.plotting import save_result

result = RunResult.load("outputs/example_3/newton_seed0/run.npz")
save_result(result, "outputs/replot")
```

## Notebooks

Open the corresponding file in `notebooks/`. Set `REPOSITORY_URL` and `REVISION`
in its setup cell after uploading the repository to GitHub. In Colab, select a
GPU runtime. A local notebook uses the existing checkout. Each notebook contains
setup, configuration, one run, the two figures, and an optional save cell.

## Code structure

| Module | Responsibility |
| --- | --- |
| `examples/example_*.py` | Problem defaults and command-line entry points |
| `func_pde/problems.py`, `ansatz.py` | PDE data, control projection, sampling, and network ansatz |
| `func_pde/linearization.py` | Residual blocks and parameter Jacobian |
| `func_pde/train.py` | Damped Gauss–Newton update |
| `func_pde/train_schur.py` | Schur solve and least-squares state recovery |
| `func_pde/train_spring.py` | Batched SPRING update |
| `func_pde/train_state.py` | Reduced Newton method and state-penalty continuation |
| `func_pde/linalg.py` | Cholesky solves, damping, and step safeguards |
| `func_pde/runner.py` | KKT iteration loop and logging |
| `func_pde/evaluation.py`, `results.py` | Error evaluation, solution grids, and run storage |
| `func_pde/plotting.py` | Convergence and solution figures |
| `func_pde/mlp.py`, `derivatives.py`, `domains.py` | Network, differential, and quadrature primitives |

For Examples 1, 2, and 4, `runner.run` constructs a `Problem`, obtains the selected
`train*.make_step` update, and records diagnostics through `KKTEvaluator`.
Example 3 calls `train_state.run`, which assembles the reduced equation for a
single state network. Figure generation is called after training.

Key mathematical routines document their inputs, output shapes, and block
ordering. State and adjoint parameter blocks are ordered as `(y_params, p_params)`.
The control convention is `u = projection(p / alpha)`.

## Numerical conventions

All directions use the additive convention `xi_new = xi + eta*delta_xi`,
with `xi = (theta, psi)`. Laplacian Jacobians differentiate `Delta`, while
the linearized PDE operator is `-Delta` (or `-Delta + N'(y)` in the semilinear case).

| Code notation | Meaning |
| --- | --- |
| `J_y`, `J_p` | Parameter Jacobians of the state and adjoint |
| `J_Delta_y`, `J_Delta_p` | Parameter Jacobians of `Delta y` and `Delta p` |
| `J_Sy`, `J_Ly`, `J_Lp` | Linearized blocks with `S = 1 + N''(y)*p`, `L = -Delta + N'(y)` |
| `J_u` | Jacobian of `projection(p/alpha)`, including the factor `1/alpha` |
| `J_b_y`, `J_b_p` | Boundary state and adjoint Jacobians |
| `R_w`, `J_R_w` | `sqrt(W) R`, `sqrt(W) J_R`, including quadrature and residual weights |
| `G_GN`, `grad_L` | Gauss–Newton Gramian and merit gradient |
| `G_K`, `G_A`, `g_p`, `g_y` | Schur and state-recovery Gramians and right-hand sides |
| `J_My`, `G_gamma`, `g_gamma` | Penalty-weighted state tangent, reduced Gramian, and gradient |

- **Gauss–Newton:** `G_GN = J_R_w.T @ J_R_w`, `grad_L = J_R_w.T @ R_w`;
  solve `(G_GN + mu*I) delta_xi = -grad_L` and add the backtracked increment.
- **Newton–Schur:** solve `(G_K + mu*I) delta_psi = g_p`, then
  `(G_A + mu*I) delta_theta = g_y` by least-squares state recovery.
  The combined increment is backtracked before it is added to the parameters.
- **SPRING:** fresh batches, momentum `0.9`, damping `1e-5`, and update norm
  bounded by `0.1`. Weights `(100, 1, 100, 100)` multiply mean-squared adjoint,
  state, state-boundary, and adjoint-boundary residuals, respectively.
  The shifted right-hand side is `R_w + beta*J_R_w@s_previous`; the correction
  is subtracted from `beta*s_previous` before bias correction. The update is
  `xi_new = xi + eta*s`, and the stored momentum is `s` before step scaling.
  The residual-space solve uses `z_w = W**(-1/2) z`.
- **State constraints:** solve `(G_gamma + mu*I) delta_theta = -g_gamma`
  and set `theta_new = theta + delta_theta`. The control is `u = -Delta y`, with
  `gamma_k = 10**(2 + 6*min((k-1)/1999, 1))` for `k=1,...,2500`.
  Assembly chunks sum over the full grid at each update. `--batch-size` controls
  memory use; errors use the fixed reference at `gamma=1e8`.

Example 2 defaults to damping `1e-4` as in the manuscript; the original ablation
used `1e-5`. The state example uses the full iteration budget by default. SPRING
applies the explicitly configured weights to all four blocks.

Errors are relative RMS ratios on independent uniform samples or the supplied
FE nodes. Nodal absolute errors are computed before interpolation. In five
dimensions, solution figures use `x3=...=x5=0.25` for Example 1 and `0.5` for
Example 4; convergence errors use the full domain. KKT validation residuals
are unweighted.

Optimizer time excludes compilation, diagnostics, and figures. The KKT loop
executes a discarded warm-up step; the state loop compiles explicitly and can
include first-execution overhead in its first timed update.
