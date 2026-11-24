"""Convergence and state/control comparison figures."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, ticker
from matplotlib.figure import Figure

_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.5,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
}
_CONVERGENCE_STYLE = {
    **_STYLE,
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.labelpad": 7,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
}
_SOLUTION_STYLE = {
    **_STYLE,
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 15,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
}

_CURVES = (("state_error", "State", "#0072B2", "o"), ("control_error", "Control", "#D55E00", "s"))


def _history_arrays(history, keys):
    arrays = {key: np.asarray(history[key], dtype=float) for key in keys}
    shapes = {array.shape for array in arrays.values()}

    if len(shapes) != 1 or any(array.ndim != 1 for array in arrays.values()):
        raise ValueError("History entries must be one-dimensional arrays of equal length.")
    if not next(iter(arrays.values())).size:
        raise ValueError("Cannot plot an empty history.")

    return arrays


def _logarithmic_y(ax, *values):
    if any(np.any(np.isfinite(value) & (value > 0)) for value in values):
        ax.set_yscale("log", nonpositive="mask")

    ax.grid(True, which="major", color="0.85", linewidth=0.5)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_convergence(
    history: Mapping,
    *,
    title: str | None = None,
    include_merit: bool | None = None,
    merit_label: str | None = None,
    figsize: tuple[float, float] | None = None,
    log_x: bool = False,
) -> Figure:
    """Return a figure of errors versus iteration and optimizer time.

    history contains equal-length 1D arrays: iteration, optimizer_time,
    state_error, control_error, and optionally validation_merit.
    Set include_merit=False to omit the residual panel.
    Set log_x=True for symmetric-log horizontal axes, including zero.
    """

    show_merit = "validation_merit" in history if include_merit is None else include_merit
    keys = ["iteration", "optimizer_time", "state_error", "control_error"]
    if show_merit:
        keys.append("validation_merit")

    values = _history_arrays(history, keys)
    n_panels = 3 if show_merit else 2
    size = figsize or ((14.5, 3.4) if show_merit else (9.7, 3.4))

    with plt.rc_context(_CONVERGENCE_STYLE):
        fig, axes = plt.subplots(1, n_panels, figsize=size, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.15)

        for ax in axes:
            ax.set_box_aspect(0.62)
            ax.tick_params(axis="both", which="major", pad=5)

        error_axes = axes[1:] if show_merit else axes
        error_axes[1].sharey(error_axes[0])

        for ax, x_key, x_label in zip(
            error_axes, ("iteration", "optimizer_time"), ("Iteration", "Optimizer time [s]")
        ):
            for key, label, color, marker in _CURVES:
                x, y = values[x_key], values[key]
                valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0)

                ax.plot(
                    x[valid],
                    y[valid],
                    color=color,
                    marker=marker,
                    markersize=3.5,
                    markevery=max(1, int(valid.sum()) // 9),
                    label=label,
                )

            _logarithmic_y(ax, values["state_error"], values["control_error"])
            ax.set_xlabel(x_label)
            ax.set_ylabel(r"Relative $L^2$ error")
            ax.set_xlim(left=0)
            ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="0.88")

        error_axes[0].xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
        error_axes[1].xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))

        if show_merit:
            ax = axes[0]
            x, y = values["iteration"], values["validation_merit"]
            valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0)
            ax.plot(x[valid], y[valid], color="0.15")
            _logarithmic_y(ax, y)
            ax.set_xlabel("Iteration")
            ax.set_ylabel(merit_label or "Validation merit")
            ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))

        if log_x:
            # Resolve early convergence while retaining the initial iterate.
            for ax in axes:
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(left=0)

        if title:
            fig.suptitle(title, fontsize=15)

    return fig


def _field_arrays(fields, quantity):
    keys = (
        f"x_{quantity}",
        f"y_{quantity}",
        f"{quantity}_prediction",
        f"{quantity}_reference",
        f"{quantity}_error",
    )
    arrays = tuple(np.asarray(fields[key], dtype=float) for key in keys)

    if any(array.ndim != 2 or array.shape != arrays[0].shape for array in arrays):
        raise ValueError(f"The {quantity} fields must be two-dimensional arrays of equal shape.")
    if min(arrays[0].shape) < 2:
        raise ValueError("A solution plot needs at least two points in each direction.")
    if not any(np.any(np.isfinite(array)) for array in arrays[2:4]):
        raise ValueError(f"The {quantity} fields contain no finite values.")

    return arrays


def _paired_limits(prediction, reference):
    finite = np.concatenate((prediction.ravel(), reference.ravel()))
    finite = finite[np.isfinite(finite)]
    lo, hi = float(finite.min()), float(finite.max())

    if hi == lo:
        padding = max(abs(lo) * 0.05, 1e-12)
        lo, hi = lo - padding, hi + padding

    return lo, hi


def _scientific_formatter():
    formatter = ticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))

    return formatter


def _surface(ax, x, y, z, *, title, norm, elev, azim):
    surface = ax.plot_surface(
        x,
        y,
        np.ma.masked_invalid(z),
        cmap="RdYlBu",
        norm=norm,
        rcount=z.shape[0],
        ccount=z.shape[1],
        linewidth=0,
        antialiased=False,
        edgecolor="none",
        rasterized=True,
    )

    ax.set_title(title, pad=7)
    ax.set_xlabel(r"$x_1$", labelpad=3)
    ax.set_ylabel(r"$x_2$", labelpad=3)
    ax.set_zlim(norm.vmin, norm.vmax)
    ax.set_box_aspect((1, 1, 0.85))
    ax.view_init(elev=elev, azim=azim)

    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.zaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.zaxis.set_major_formatter(_scientific_formatter())
    ax.tick_params(pad=1, labelsize=10)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 1.0))

    return surface


def plot_solution(
    fields: Mapping,
    *,
    title: str | None = None,
    elev: float = 30,
    azim: float = 35,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Return a 2-by-3 prediction/reference/absolute-error figure.

    fields contains x_state, y_state, x_control, y_control and
    {state,control}_{prediction,reference,error} as matching 2D arrays.
    State and control occupy separate rows; paired surfaces share scales.
    """

    rows = [(quantity, _field_arrays(fields, quantity)) for quantity in ("state", "control")]

    with plt.rc_context(_SOLUTION_STYLE):
        fig = plt.figure(figsize=figsize or (15.6, 8.2), layout="constrained")
        grid = fig.add_gridspec(2, 3)

        for row, (quantity, arrays) in enumerate(rows):
            x, y, prediction, reference, error = arrays
            norm = colors.Normalize(*_paired_limits(prediction, reference))

            # prediction and reference share a color scale
            pred_ax = fig.add_subplot(grid[row, 0], projection="3d")
            ref_ax = fig.add_subplot(grid[row, 1], projection="3d")
            error_ax = fig.add_subplot(grid[row, 2])

            for ax, z, heading in (
                (pred_ax, prediction, "Predicted"),
                (ref_ax, reference, "Reference"),
            ):
                surface = _surface(
                    ax, x, y, z, title=f"{heading} {quantity}", norm=norm, elev=elev, azim=azim
                )

                bar = fig.colorbar(
                    surface,
                    ax=ax,
                    shrink=0.55,
                    aspect=12,
                    pad=0.055,
                    format=_scientific_formatter(),
                )
                bar.ax.tick_params(labelsize=10)
                bar.locator = ticker.MaxNLocator(nbins=5)
                bar.update_ticks()

            # pointwise absolute error
            error = np.ma.masked_invalid(np.abs(error))
            vmax = float(error.max()) if error.count() else 0.0
            vmax = vmax if vmax > 0 else np.finfo(float).eps

            contour = error_ax.contourf(
                x,
                y,
                error,
                levels=np.linspace(0.0, vmax, 81),
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
            )
            symbol = "y" if quantity == "state" else "u"
            error_ax.set_title(rf"Pointwise error $|{symbol}-{symbol}_{{\rm ref}}|$", pad=7)
            error_ax.set_xlabel(r"$x_1$")
            error_ax.set_ylabel(r"$x_2$")
            error_ax.set_aspect("equal", adjustable="box")
            error_ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
            error_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))

            bar = fig.colorbar(
                contour,
                ax=error_ax,
                shrink=0.85,
                aspect=18,
                pad=0.06,
                format=_scientific_formatter(),
            )
            bar.ax.tick_params(labelsize=10)
            bar.locator = ticker.MaxNLocator(nbins=8)
            bar.update_ticks()

        if title:
            fig.suptitle(title, fontsize=11)

    return fig


def save_figure(
    figure: Figure, stem: str | Path, *, formats: tuple[str, ...] = ("pdf", "png"), dpi: int = 300
) -> dict[str, Path]:
    """Save one figure under a common filename stem without closing it."""

    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {}

    with plt.rc_context(_STYLE):
        for extension in formats:
            extension = extension.lower().lstrip(".")
            if extension not in {"pdf", "png"}:
                raise ValueError("Supported figure formats are 'pdf' and 'png'.")

            path = stem.parent / f"{stem.name}.{extension}"
            figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
            paths[extension] = path

    return paths


def _figure_title(result, *, solution=False):
    numbers = {"manufactured": 1, "control_constraints": 2, "example_3": 3, "semilinear": 4}
    key = result.metadata.get("example", result.config.get("example"))
    number = numbers.get(key, "")
    method = result.metadata.get("method_label", result.metadata.get("method", ""))
    title = f"Example {number} · {method} · seed {result.config['seed']}"

    cross_section = result.metadata.get("cross_section")
    if solution and cross_section is not None:
        dim = result.config["dim"]
        title += rf" · $x_3=\cdots=x_{dim}={cross_section:g}$"

    return title


def save_result(result, output_dir):
    """Save run.npz and the convergence/solution figures; return the directory."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.save(output_dir / "run.npz")

    figures = {
        "convergence": plot_convergence(
            result.history, title=_figure_title(result)
        ),
        "solution": plot_solution(result.fields, title=_figure_title(result, solution=True)),
    }

    try:
        for name, figure in figures.items():
            save_figure(figure, output_dir / name)
    finally:
        for figure in figures.values():
            plt.close(figure)

    return output_dir
