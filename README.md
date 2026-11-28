# Neural PDE-constrained optimization

This repository contains JAX implementations of Newton and Gauss–Newton methods for solving PDE-constrained optimization problems with neural networks. The methods follow an **optimize-and-project** approach, in which optimization algorithms are derived at the function-space level and subsequently Galerkin-projected onto the generalized tangent spaces of the neural network ansatz.

The proposed methods enable fast and accurate solutions of elliptic optimal control problems with control and state constraints, including high-dimensional and semilinear problems. The numerical results demonstrate substantial improvements in accuracy and computational efficiency over conventional first-order optimization methods.

<p align="center">
  <img src="figures/01_optimize_project.png" alt="Optimize-and-project methodology for neural PDE-constrained optimization" width="100%">
</p>


## Numerical results

Selected convergence results from the numerical examples in the paper are shown below. The curves represent medians over 10 random seeds, with shaded bands indicating interquartile ranges. Each seed determines the collocation points, evaluation points, and network initialisation. All results were obtained on an NVIDIA A100 GPU.

### Example 1 — Control-constrained problem in two and five dimensions

<p align="center">
  <img src="figures/Example_1_convergence_d2_alpha1.png" alt="Example 1: convergence in two dimensions" width="48%">
  <img src="figures/Example_1_convergence_d5_alpha0p25.png" alt="Example 1: convergence in five dimensions" width="48%">
</p>

**Left:** Control-constrained problem with dimension $d=2$ and cost parameter $\alpha=1$ (Example 1).  
**Right:** Control-constrained problem with $d=5$ and $\alpha=0.25$ (Example 1).

### Examples 2 and 4 — Control-constrained and semilinear elliptic problems

<p align="center">
  <img src="figures/Example_2_convergence_alpha1e-02.png" alt="Example 2: convergence for the control-constrained benchmark" width="48%">
  <img src="figures/Example_4_convergence_d5_alpha1e-02.png" alt="Example 4: SPRING convergence for three batch sizes" width="48%">
</p>

**Left:** Control-constrained elliptic problem with $d=2$ and $\alpha=10^{-2}$ (Example 2).  
**Right:** Semilinear elliptic problem with $d=5$ and $\alpha=10^{-2}$, solved using SPRING for different batch sizes $b_{\Omega}$ (Example 4).

## Execution

All four examples can be run locally or on Google Colab GPUs using the numerical settings described in the paper. All computations are performed in double precision (float64).

### Option 1 — Local execution

Python 3.12 or newer is required. Clone the repository and install the dependencies listed in [`pyproject.toml`](pyproject.toml), preferably in a virtual environment:

```bash
git clone https://github.com/detzer0/func_pde.git
cd func_pde
python -m pip install -e .
```

For NVIDIA GPU execution on Linux or WSL2, use the appropriate CUDA extra instead of the last command:

```bash
python -m pip install -e ".[cuda12]"
# Alternatively, for CUDA 13: python -m pip install -e ".[cuda13]"
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for driver requirements. GPU execution is recommended for the paper configurations.

Run the following commands from the repository root:

```bash
# Example 1: d = 2 or d = 5
python -m examples.example_1_manufactured --dim 2 --method gn --verbose
python -m examples.example_1_manufactured --dim 5 --method schur --verbose

# Example 2: control constraints
python -m examples.example_2_control_constraints --method schur --verbose

# Example 3: state constraints
python -m examples.example_3_state_constraints --verbose

# Example 4: semilinear problem
python -m examples.example_4_semilinear --verbose
```

For Examples 1 and 2, `--method gn` and `--method schur` select Gauss–Newton and Newton–Schur, respectively. Use `--seed` to change the random seed.

Training progress is printed with `--verbose`. Convergence figures, state and control comparisons with reference solutions, pointwise errors, and numerical results are saved in `outputs/`.

### Option 2 — Google Colab

Open one of the notebooks below, select a GPU under
**Runtime → Change runtime type**, and run the cells in order.
The setup cell clones the repository and imports the required
libraries directly from the Colab environment.

| Example | GitHub | Google Colab |
| --- | --- | --- |
| 1 — Manufactured control-constrained problem ($d=2,5$) | [Notebook](notebooks/example_1_manufactured.ipynb) | [Open in Colab](https://colab.research.google.com/github/detzer0/func_pde/blob/main/notebooks/example_1_manufactured.ipynb) |
| 2 — Control-constrained elliptic problem | [Notebook](notebooks/example_2_control_constraints.ipynb) | [Open in Colab](https://colab.research.google.com/github/detzer0/func_pde/blob/main/notebooks/example_2_control_constraints.ipynb) |
| 3 — State-constrained elliptic problem | [Notebook](notebooks/example_3_state_constraints.ipynb) | [Open in Colab](https://colab.research.google.com/github/detzer0/func_pde/blob/main/notebooks/example_3_state_constraints.ipynb) |
| 4 — Five-dimensional semilinear elliptic problem | [Notebook](notebooks/example_4_semilinear.ipynb) | [Open in Colab](https://colab.research.google.com/github/detzer0/func_pde/blob/main/notebooks/example_4_semilinear.ipynb) |

## Numerical methods

The state $y_\theta$ and adjoint $p_\psi$ are parametrized by neural networks. For the KKT-based methods, the control is recovered through $u_\psi=P_{U_{\mathrm{ad}}}(p_\psi/\alpha)$. The parameter vector is $\xi=(\theta,\psi)$, and updates follow the additive convention $\xi_{k+1}=\xi_k+\eta_k\delta\xi_k$.

| Method | Implementation |
| --- | --- |
| Gauss–Newton | [`train.py`](func_pde/train.py): damped Gauss–Newton step for the least-squares formulation of the optimality system. |
| Newton–Schur | [`train_schur.py`](func_pde/train_schur.py): Schur-complement solve for the adjoint increment, followed by least-squares recovery of the state increment. |
| Reduced Newton | [`train_state.py`](func_pde/train_state.py): reduced formulation for state constraints with Moreau–Yosida continuation. The control is recovered as $u=-\Delta y_\theta$. |
| SPRING | [`train_spring.py`](func_pde/train_spring.py): batched residual-space Gauss–Newton method with momentum. |

The matrix notation in the code follows the paper. The main quantities are assembled in [linearization.py](func_pde/linearization.py) and the corresponding training routines.
