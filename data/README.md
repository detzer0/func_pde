# Reference data

Finite-element references on the unit square. Arrays use `float64`; coordinate
and value ordering must be preserved.

## Example 2

Control bound `u <= 0`. References are available for
`alpha = 1e-2, 1e-3, 1e-4, 1e-5, 1e-6`.

| File in `example_2/` | Shape | Contents |
| --- | --- | --- |
| `dof_coords_state.npy` | `(16641, 2)` | State coordinates `(x1, x2)`, including boundary nodes |
| `y_ref_alpha_<alpha>.npy` | `(16641,)` | State values |
| `dof_coords_control.npy` | `(32768, 2)` | Interior control coordinates `(x1, x2)` |
| `u_ref_alpha_<alpha>.npy` | `(32768,)` | Control values |

## Example 3

`example_3/solutions_gamma1e+08.npz` contains the state-constraint reference for
`alpha=0.1`, `y_b=0.01`, and `gamma=1e8`. These parameters identify the supplied
benchmark; they are not stored as metadata inside the NPZ.

| Key | Shape | Contents |
| --- | --- | --- |
| `dof_coords` | `(16641, 2)` | Common coordinates `(x1, x2)` |
| `y` | `(16641,)` | State values |
| `u` | `(16641,)` | Control values |
| `p` | `(16641,)` | Adjoint values, retained in the original reference archive |

## Evaluation

For each field, the network is evaluated at its reference coordinates. The
relative error is

$$
e_f = \frac{\left(\sum_i |f(x_i)-f_{\mathrm{ref},i}|^2\right)^{1/2}}
{\left(\sum_i |f_{\mathrm{ref},i}|^2\right)^{1/2}},\qquad f\in\{y,u\}.
$$

This is an unweighted nodal RMS ratio. Pointwise absolute errors are formed
at the same coordinates before linear interpolation for the figures.
