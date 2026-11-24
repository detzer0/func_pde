"""Shared command-line options and output paths."""

import argparse
from pathlib import Path


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")

    return value


def plot_resolution(text):
    value = positive_int(text)
    if value < 3:
        raise argparse.ArgumentTypeError("must be at least 3")

    return value


def parser(description, *, default_method=None, methods=("gn", "schur")):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--seed", type=int, default=0)
    if default_method is not None:
        result.add_argument("--method", choices=methods, default=default_method)

    result.add_argument(
        "--iterations",
        type=positive_int,
        default=None,
        help="override the publication iteration budget",
    )
    result.add_argument("--output-dir", type=Path, default=None)
    result.add_argument(
        "--n-plot",
        type=plot_resolution,
        default=160,
        help="points per direction in solution figures (default: 160)",
    )
    result.add_argument(
        "--verbose", action="store_true", help="print errors at the recorded iterations"
    )

    return result


def finish(result, args, example, method):
    from func_pde.plotting import save_result

    directory = args.output_dir or Path("outputs") / example / f"{method}_seed{args.seed}"

    saved = save_result(result, directory)

    print(f"Saved {saved / 'convergence.pdf'}")
    print(f"Saved {saved / 'solution.pdf'}")

    return saved
