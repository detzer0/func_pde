"""Live progress reporting for the solver loops.

Renders as a ``tqdm`` bar when ``tqdm`` is importable (it is preinstalled on
Google Colab) and otherwise as flushed single lines, so that progress streams
into a notebook cell or a terminal while the solver is running.

All rendering happens outside the timed region of the solvers, hence it does not
enter the reported optimizer times.
"""

try:  # optional dependency; preinstalled on Colab
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - exercised only without tqdm
    tqdm = None


def emit(text):
    """Print a line and flush, so that it appears while the cell is running."""

    print(text, flush=True)


def _format(metrics):
    parts = []
    for name, value in metrics.items():
        if isinstance(value, float):
            parts.append(f"{name} {value:.3e}" if value else f"{name} {value:.1f}")
        else:
            parts.append(f"{name} {value}")

    return "  ".join(parts)


class Progress:
    """Counter over solver iterations with optional metric records.

    Inputs: total number of iterations, a label for the bar, and a flag that
    switches the display off. Use ``advance`` once per iteration and ``record``
    whenever diagnostics have been evaluated.
    """

    def __init__(self, total, *, label="", enabled=True):
        self.total = int(total)
        self.enabled = bool(enabled)
        self.count = 0
        self._bar = None

        if not self.enabled:
            return

        if tqdm is None:
            if label:
                emit(label)
        else:
            self._bar = tqdm(
                total=self.total, desc=label or None, unit="it", dynamic_ncols=True, leave=True
            )

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

        return False

    def close(self):
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def note(self, text):
        """Write a message that stays above the bar."""

        if not self.enabled:
            return

        if self._bar is None:
            emit(text)
        else:
            self._bar.write(text)

    def advance(self, n=1):
        """Count ``n`` completed iterations."""

        self.count += n

        if self._bar is not None:
            self._bar.update(n)

    def record(self, iteration, metrics):
        """Report diagnostics measured at ``iteration``."""

        if not self.enabled:
            return

        body = _format(metrics)
        line = f"{iteration:6d}/{self.total}  {body}"

        if self._bar is None:
            emit(line)
        else:
            self._bar.set_postfix_str(body, refresh=False)
            self._bar.write(line)
