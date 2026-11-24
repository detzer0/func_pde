"""Example 1: manufactured Poisson control problem in dimension 2 or 5."""

from dataclasses import replace

from func_pde.config import SolverConfig
from func_pde.runner import run as _run

from ._common import finish, parser


def default_config(seed=0, dim=2, alpha=None):
    if dim not in (2, 5):
        raise ValueError("The publication configurations have dimension 2 or 5")

    return SolverConfig(
        example="manufactured",
        seed=seed,
        dim=dim,
        alpha=(1.0 if dim == 2 else 0.25) if alpha is None else alpha,
        k_frequency=2,
        lower_bound=-0.25,
        upper_bound=0.25,

        hidden_size=128,
        hidden_layers=1,
        use_fourier_features=False,

        N_Omega=5000 if dim == 2 else 60_000,
        N_eval=50_000 if dim == 2 else 200_000,
        N_bdry=0,

        iterations=1000 if dim == 2 else 2000,
        damping=1e-5,

        weight_adjoint=1.0,
        weight_state=1.0,
    )


def run(cfg=None, method="gn", **kwargs):
    return _run(default_config() if cfg is None else cfg, method=method, **kwargs)


def main(argv=None):
    cli = parser(__doc__, default_method="gn")
    cli.add_argument("--dim", type=int, choices=(2, 5), default=2)
    cli.add_argument("--alpha", type=float, default=None)
    args = cli.parse_args(argv)

    cfg = default_config(seed=args.seed, dim=args.dim, alpha=args.alpha)

    if args.iterations is not None:
        cfg = replace(cfg, iterations=args.iterations)

    result = run(cfg, method=args.method, n_plot=args.n_plot, verbose=args.verbose)

    return finish(result, args, f"example_1_d{cfg.dim}_alpha_{cfg.alpha:g}", args.method)


if __name__ == "__main__":
    main()
