"""Example 4: five-dimensional semilinear control problem with SPRING."""

from dataclasses import replace

from func_pde.config import SolverConfig
from func_pde.runner import run as _run

from ._common import finish, parser


def default_config(seed=0, alpha=1e-2):
    return SolverConfig(
        example="semilinear",
        seed=seed,
        dim=5,
        alpha=alpha,

        hidden_size=128,
        hidden_layers=4,
        use_fourier_features=False,

        N_Omega=60_000,
        N_eval=200_000,
        N_bdry=5000,

        iterations=5000,
        damping=1e-5,

        weight_adjoint=100.0,
        weight_state=1.0,
        weight_bdry_y=100.0,
        weight_bdry_p=100.0,

        batch_Omega=1024,
        batch_bdry=128,
        spring_momentum=0.9,
        spring_lr=1.0,
        spring_step_bound=1e-2,
    )


def run(cfg=None, method="spring", **kwargs):
    return _run(default_config() if cfg is None else cfg, method=method, **kwargs)


def main(argv=None):
    cli = parser(__doc__, default_method="spring", methods=("spring",))
    cli.add_argument("--alpha", type=float, default=1e-2)
    args = cli.parse_args(argv)

    cfg = default_config(seed=args.seed, alpha=args.alpha)

    if args.iterations is not None:
        cfg = replace(cfg, iterations=args.iterations)

    result = run(cfg, method=args.method, n_plot=args.n_plot, verbose=args.verbose)

    return finish(result, args, f"example_4_d5_alpha_{cfg.alpha:g}", args.method)


if __name__ == "__main__":
    main()
