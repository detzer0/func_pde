"""Contains functionality to produce quadrature points."""

from typing import Any

import jax.numpy as jnp
from jax import random


class Hyperrectangle:
    """A product of intervals in R^d.

    The hyperrectangle is specified as a product of intervals.
    For example

    intervals = ((0., 1.), (0., 1.), (0., 1.))

    is the unit cube in R^3. The assumption is that intervals
    is convertable to an array of shape (d, 2).

    Note that no method for deterministic integration points is
    provided in this class. The Hyperrectangle is potentially a high
    dimensional object. Deterministic integration points should be
    implemented in child classes.

    Parameters
    ----------
    intervals
        An iterable of intervals, see example above.

    """

    def __init__(self, intervals):
        """Init."""
        self._intervals = jnp.array(intervals)

        l_bounds = None
        r_bounds = None

        if jnp.shape(self._intervals) == (2,):
            l_bounds = self._intervals[0]
            r_bounds = self._intervals[1]

        else:
            l_bounds = self._intervals[:, 0]
            r_bounds = self._intervals[:, 1]

        self._l_bounds = jnp.reshape(jnp.asarray(l_bounds, dtype=float), (-1))

        self._r_bounds = jnp.reshape(jnp.asarray(r_bounds, dtype=float), (-1))

        if len(self._l_bounds) != len(self._r_bounds):
            raise ValueError(
                "[In constructor of Hyperrectangle]: intervals "
                "is not convertable to an array of shape (d, 2)."
            )

        if not jnp.all(self._l_bounds < self._r_bounds):
            raise ValueError(
                "[In constructor of Hyperrectangle]: The "
                "lower bounds must be smaller than the upper bounds."
            )

        self._dimension = len(self._l_bounds)

    def measure(self) -> float:
        """Computes the measure of the domain."""
        return jnp.prod(self._r_bounds - self._l_bounds)

    def random_integration_points(self, key: Any, N: int = 50):
        """N uniformly drawn collocation points in the hyperrectangle.

        Parameters
        ----------
        key
            A random key from jax.random.PRNGKey(<int>).
        N=50: int
            Number of random points.

        """
        return random.uniform(
            key,
            shape=(N, self._dimension),
            minval=jnp.broadcast_to(
                self._l_bounds,
                shape=(N, self._dimension),
            ),
            maxval=jnp.broadcast_to(
                self._r_bounds,
                shape=(N, self._dimension),
            ),
        )

    def distance_function(
        self,
        x,
    ):
        """A smooth approximation of the distance fct to the boundary.

        Note that when using this function in implementations for
        loss functions one should explicitly vectorize it using
        for instance vmap(distance_function, (0)) to let it act on
        arrays of shape (n, d) and return (n,).

        Parameters
        ----------
        x: Float[Array, "d"]
            A single spatial point x of shape (d,) where d is the
            dimension of the Hyperrectangle.
        """
        return jnp.prod((x - self._l_bounds) * (x - self._r_bounds))
