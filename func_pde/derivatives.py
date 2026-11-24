"""Contains implementations of differential operators."""

import jax.numpy as jnp
from jax import hessian


def laplace(func, argnums=0):
    """Computes the Laplacian of func with respect to argument argnum.

    If f: (D,) to (K,)
    Then

    Df: (D,) to (K, D)
    D^2f: (D,) to (K, D, D)
    laplace(f): (D,) to (K,)

    Note that K might be empty.
    Component-wise Laplacian must be computed over the last two axis

    Parameters
    ----------
    func: Callable
        Function f(x). Can be scalar-valued (output shape ())
        or vector-valued (output shape (K,)).
    argnums: int
        The argument index to differentiate with respect to.

    Returns:
    -------
    Callable
        A function that computes the Laplacian.
        The returned function expects a SINGLE input sample.
        Use jax.vmap(laplace(f)) to handle batches.
    """
    hesse = hessian(func, argnums=argnums)

    def wrapper(*args, **kwargs):
        # Compute the Hessian tensor
        # Shape: (..., D, D) where ... is the output shape of func
        H = hesse(*args, **kwargs)

        # Trace over the last two dimensions (the spatial derivatives)
        return jnp.trace(H, axis1=-2, axis2=-1)

    return wrapper


if __name__ == "__main__":
    f = lambda x: x**2

    x = jnp.array([1.0, 1.0])
    print(f(x))
    h = hessian(f)(x)
    print(h, h.shape)
