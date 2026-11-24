"""Problem, network, and solver parameters."""

import math
from dataclasses import dataclass


@dataclass
class SolverConfig:
    """Configuration for the two-field KKT solvers.

    Weights multiply mean squared residuals on the domain or boundary.
    """

    example: str = "manufactured"
    alpha: float | None = None
    seed: int = 0
    dim: int | None = None
    k_frequency: int = 2

    N_Omega: int = 5000
    N_eval: int | None = None
    N_bdry: int | None = None
    hidden_size: int | None = None
    hidden_layers: int | None = None
    use_fourier_features: bool = False
    num_fourier_features: int = 16
    fourier_sigma: float = 1.0

    weight_adjoint: float | None = None
    weight_state: float = 1.0
    weight_bdry_y: float | None = None
    weight_bdry_p: float | None = None

    damping: float = 1e-5
    adaptive_damping: bool = False
    rel_floor: float = 1e-10
    linear_solver: str = "cholesky-normal"
    use_kernel: bool = False
    linesearch_steps: int = 20

    batch_Omega: int = 0
    batch_bdry: int = 0
    spring_momentum: float = 0.9
    spring_lr: float = 1.0
    spring_step_bound: float = 1e-2  # Bound on the squared step norm.

    iterations: int = 1000
    n_log_points: int = 220
    lower_bound: float | None = None
    upper_bound: float | None = None

    def __post_init__(self):
        if self.example not in {"manufactured", "control_constraints", "semilinear"}:
            raise ValueError(f"Unknown example: {self.example!r}")

        semilinear = self.example == "semilinear"

        if self.dim is None:
            self.dim = 5 if semilinear else 2
        if self.alpha is None:
            self.alpha = (
                (1.0 if self.dim == 2 else 0.25) if self.example == "manufactured" else 1e-2
            )

        if self.N_eval is None:
            self.N_eval = 10 * self.N_Omega
        if self.N_bdry is None:
            self.N_bdry = 128 if semilinear else 0

        if self.hidden_size is None:
            self.hidden_size = 32 if self.example == "control_constraints" else 128
        if self.hidden_layers is None:
            self.hidden_layers = 4 if semilinear else 1

        if self.weight_adjoint is None:
            self.weight_adjoint = 100.0 if semilinear else 1.0
        if self.weight_bdry_y is None:
            self.weight_bdry_y = 100.0 if semilinear else 1.0
        if self.weight_bdry_p is None:
            self.weight_bdry_p = 100.0 if semilinear else 1.0

        if self.lower_bound is None and self.upper_bound is None:
            if self.example == "manufactured":
                self.lower_bound, self.upper_bound = -0.25, 0.25
            elif self.example == "control_constraints":
                self.upper_bound = 0.0

        # sampling and solver parameters
        positive_ints = (
            "dim",
            "N_Omega",
            "N_eval",
            "hidden_size",
            "hidden_layers",
            "num_fourier_features",
            "k_frequency",
            "linesearch_steps",
            "n_log_points",
            "iterations",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

        for name in ("seed", "N_bdry", "batch_Omega", "batch_bdry"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")

        for name in (
            "alpha",
            "damping",
            "fourier_sigma",
            "spring_lr",
            "spring_step_bound",
            "weight_adjoint",
            "weight_state",
            "weight_bdry_y",
            "weight_bdry_p",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

        if not math.isfinite(self.rel_floor) or self.rel_floor < 0:
            raise ValueError("rel_floor must be finite and nonnegative.")
        if not 0 <= self.spring_momentum < 1:
            raise ValueError("spring_momentum must lie in [0, 1).")
        if self.linear_solver not in {"cholesky-normal", "svd-on-J"}:
            raise ValueError("linear_solver must be 'cholesky-normal' or 'svd-on-J'.")

        # admissible problem configurations
        if self.example == "control_constraints" and self.dim != 2:
            raise ValueError("The finite-element reference for Example 2 is two-dimensional.")
        if self.example == "control_constraints" and (
            self.lower_bound is not None or self.upper_bound != 0.0
        ):
            raise ValueError(
                "The bundled Example 2 reference requires lower_bound=None and upper_bound=0.0."
            )
        if semilinear and self.N_bdry == 0:
            raise ValueError("The semilinear example requires boundary residuals: N_bdry > 0.")
        if semilinear and (self.lower_bound is not None or self.upper_bound is not None):
            raise ValueError("The semilinear benchmark has no control bounds.")
        if self.lower_bound is not None and self.upper_bound is not None:
            if self.lower_bound >= self.upper_bound:
                raise ValueError("lower_bound must be smaller than upper_bound.")
