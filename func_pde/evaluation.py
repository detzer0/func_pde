"""Reference errors, validation residuals, and solution grids."""

import numpy as np
from scipy.interpolate import griddata


def chunked_predict(function, points, chunk_size=8192):
    points = np.asarray(points)
    if len(points) == 0:
        return np.empty(0)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    return np.concatenate(
        [
            np.asarray(function(points[start : start + chunk_size])).reshape(-1)
            for start in range(0, len(points), chunk_size)
        ]
    )


def relative_rms_error(prediction, reference):
    """Return ||prediction - reference||_2 / ||reference||_2 for two (N,) arrays."""

    prediction, reference = np.asarray(prediction), np.asarray(reference)
    denominator = np.linalg.norm(reference.ravel())
    if denominator == 0:
        raise ValueError("A relative error requires a nonzero reference")

    return float(np.linalg.norm((prediction - reference).ravel()) / denominator)


def _interpolate(points, values, x, y):
    """Linear interpolation with nearest values outside the convex hull."""

    points = np.asarray(points)[:, :2]
    values = np.asarray(values).reshape(-1)

    surface = griddata(points, values, (x, y), method="linear")
    missing = np.isnan(surface)
    if missing.any():
        surface[missing] = griddata(points, values, (x[missing], y[missing]), method="nearest")

    return surface


def build_solution_fields(
    *,
    predict_y,
    predict_u,
    y_points,
    y_ref,
    u_points,
    u_ref,
    n_plot=160,
    exact_y=None,
    exact_u=None,
    dim=2,
    cross_section=None,
):
    """Evaluate state/control comparisons on a two-dimensional grid.

    Inputs: predict_y/predict_u map (N, dim) coordinates to (N,) values;
    y_points/u_points and y_ref/u_ref contain reference coordinates and values.
    Optional exact_y/exact_u have the same contract as the predictors.
    For dim > 2, cross_section fixes x_3, ..., x_dim in the unit cube.
    Returns: grid coordinates, predictions, references, and absolute errors
    as (n_plot, n_plot) arrays, keyed by state/control.
    Nodal absolute errors are computed before interpolation.
    """

    if n_plot < 3:
        raise ValueError("n_plot must be at least 3")

    fields = {}
    if exact_y is not None and exact_u is not None:
        # common evaluation slice for prediction and reference
        x, y = np.meshgrid(np.linspace(0, 1, n_plot), np.linspace(0, 1, n_plot), indexing="xy")
        points = np.column_stack([x.ravel(), y.ravel()])

        if dim > 2:
            if cross_section is None:
                raise ValueError("Specify a cross_section for dim > 2")
            fixed = np.broadcast_to(np.asarray(cross_section, dtype=float), (dim - 2,))
            points = np.column_stack([points, np.broadcast_to(fixed, (len(points), dim - 2))])

        for label, predictor, reference in (
            ("state", predict_y, exact_y),
            ("control", predict_u, exact_u),
        ):
            pred = chunked_predict(predictor, points).reshape(x.shape)
            ref = chunked_predict(reference, points).reshape(x.shape)

            fields.update(
                {
                    f"x_{label}": x,
                    f"y_{label}": y,
                    f"{label}_prediction": pred,
                    f"{label}_reference": ref,
                    f"{label}_error": np.abs(pred - ref),
                }
            )
    else:
        if dim != 2:
            raise ValueError("Mesh-based references support two-dimensional plots")

        for label, predictor, points, reference in (
            ("state", predict_y, y_points, y_ref),
            ("control", predict_u, u_points, u_ref),
        ):
            points = np.asarray(points)
            reference = np.asarray(reference).reshape(-1)
            if len(points) != len(reference):
                raise ValueError(f"Mismatched {label} reference coordinates/values")

            # nodal errors before interpolation
            pred = chunked_predict(predictor, points)
            error = np.abs(pred - reference)

            x, y = np.meshgrid(
                np.linspace(points[:, 0].min(), points[:, 0].max(), n_plot),
                np.linspace(points[:, 1].min(), points[:, 1].max(), n_plot),
                indexing="xy",
            )

            fields.update(
                {
                    f"x_{label}": x,
                    f"y_{label}": y,
                    f"{label}_prediction": _interpolate(points, pred, x, y),
                    f"{label}_reference": _interpolate(points, reference, x, y),
                    f"{label}_error": _interpolate(points, error, x, y),
                }
            )

    return fields


class KKTEvaluator:
    """Field errors and residuals on fixed evaluation points."""

    def __init__(self, problem, chunk_size=8192):
        import jax

        self.problem = problem
        self.chunk_size = chunk_size

        self._y = jax.jit(jax.vmap(problem.y_model, in_axes=(None, 0)))
        self._p = jax.jit(jax.vmap(problem.p_model, in_axes=(None, 0)))

        self._exact_y = jax.jit(jax.vmap(problem.y_star)) if hasattr(problem, "y_star") else None
        self._exact_u = jax.jit(jax.vmap(problem.u_star)) if hasattr(problem, "u_star") else None

    def predictors(self, params):
        problem = self.problem

        def y(points):
            return self._y(params[0], points)

        def u(points):
            return problem.control_from_p(self._p(params[1], points))

        return y, u

    def errors(self, params):
        p = self.problem
        y, u = self.predictors(params)

        return (
            relative_rms_error(
                chunked_predict(y, p.y_mesh, self.chunk_size), np.asarray(p.y_ref).reshape(-1)
            ),
            relative_rms_error(
                chunked_predict(u, p.u_mesh, self.chunk_size), np.asarray(p.u_ref).reshape(-1)
            ),
        )

    def merit(self, params):
        """Return half the sum of unweighted block mean squares on validation points."""

        p = self.problem

        # interior residuals
        total = 0.0
        for start in range(0, len(p.X_eval), self.chunk_size):
            r1, r2 = p.residuals(params, p.X_eval[start : start + self.chunk_size])
            total += float(np.sum(np.asarray(r1) ** 2) + np.sum(np.asarray(r2) ** 2))
        value = 0.5 * total / len(p.X_eval)

        # boundary residuals
        if p.X_bdry_eval is not None:
            total = 0.0
            for start in range(0, len(p.X_bdry_eval), self.chunk_size):
                r1, r2 = p.boundary_residuals(
                    params, p.X_bdry_eval[start : start + self.chunk_size]
                )
                total += float(np.sum(np.asarray(r1) ** 2) + np.sum(np.asarray(r2) ** 2))
            value += 0.5 * total / len(p.X_bdry_eval)

        return value

    def fields(self, params, n_plot=160, cross_section=None):
        p = self.problem
        y, u = self.predictors(params)

        return build_solution_fields(
            predict_y=y,
            predict_u=u,
            y_points=p.y_mesh,
            y_ref=p.y_ref,
            u_points=p.u_mesh,
            u_ref=p.u_ref,
            n_plot=n_plot,
            exact_y=self._exact_y,
            exact_u=self._exact_u,
            dim=p.dim,
            cross_section=cross_section,
        )
