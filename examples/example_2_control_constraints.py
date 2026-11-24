"""Example 2: upper control bound with a finite-element reference."""

from dataclasses import replace

from func_pde.config import SolverConfig
from func_pde.runner import run as _run

from ._common import finish, parser


def default_config(seed=0, alpha=1e-2):
    return SolverConfig(
        example="control_constraints",
        seed=seed,
        dim=2,
        alpha=alpha,
        lower_bound=None,
        upper_bound=0.0,

        use_fourier_features=True,
        num_fourier_features=16,
        fourier_sigma=1.0,
        hidden_size=32,
        hidden_layers=1,

        N_Omega=5000,
        N_eval=50_000,
        N_bdry=0,

        iterations=1000,
        damping=1e-4,

        weight_adjoint=1.0,
        weight_state=1.0,
    )


def run(cfg=None, method="schur", **kwargs):
    return _run(default_config() if cfg is None else cfg, method=method, **kwargs)


def main(argv=None):
    cli = parser(__doc__, default_method="schur")
    cli.add_argument("--alpha", type=float, default=1e-2, choices=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6))
    args = cli.parse_args(argv)

    cfg = default_config(seed=args.seed, alpha=args.alpha)

    if args.iterations is not None:
        cfg = replace(cfg, iterations=args.iterations)

    result = run(cfg, method=args.method, n_plot=args.n_plot, verbose=args.verbose)

    return finish(result, args, f"example_2_alpha_{cfg.alpha:.0e}", args.method)


if __name__ == "__main__":
    main()
