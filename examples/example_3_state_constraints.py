"""Example 3: reduced Newton method with a Moreau--Yosida state penalty."""

from dataclasses import replace

from func_pde.train_state import StateConfig
from func_pde.train_state import run as _run

from ._common import finish, parser, positive_int


def default_config(seed=0):
    return StateConfig(seed=seed)


def run(cfg=None, **kwargs):
    return _run(default_config() if cfg is None else cfg, **kwargs)


def main(argv=None):
    cli = parser(__doc__)
    cli.add_argument(
        "--batch-size",
        type=positive_int,
        default=None,
        help="assembly chunk size; all grid points still enter each update",
    )
    args = cli.parse_args(argv)

    cfg = default_config(seed=args.seed)

    if args.iterations is not None:
        cfg = replace(
            cfg,
            max_iters=args.iterations,
            gamma_ramp_iters=min(cfg.gamma_ramp_iters, args.iterations),
        )
    if args.batch_size is not None:
        cfg = replace(cfg, batch_size=args.batch_size)

    result = run(cfg, n_plot=args.n_plot, verbose=args.verbose)

    return finish(result, args, "example_3", "newton")


if __name__ == "__main__":
    main()
