# Poisson equation

The code solves $-\Delta u = f$ with elements of degree 1 (P1) and degree 2 (P2) on triangles. On every edge of the boundary, either $u$ is given (Dirichlet condition) or its derivative along the outward normal (Neumann condition). This page shows how the error falls for a smooth and for a singular solution, describes the error estimator, and shows where the estimate cannot be trusted.

All tables and figures are written by [validation/report.py](../validation/report.py) from the files in [results/](../results/).

## Convergence for a smooth solution

The test problem is $-\Delta u = f$ on the unit square with the exact solution $u = e^y \sin(\pi x)$. The normal derivative is prescribed on the side $x = 1$, and $u$ on the other three sides.

Elements of degree $k$ should converge with order $k + 1$ in the $L^2$ norm and with order $k$ in the $H^1$ seminorm. Both need a smooth solution. The order in $L^2$ also needs a convex domain, and an angle of at most 90 degrees where the two kinds of boundary condition meet. All of this holds here.

The errors are integrated over every triangle against the exact solution. They are not compared at the nodes, where a solution can be more accurate than elsewhere and would suggest a higher order.

![Errors of P1 and P2 against the longest edge, on logarithmic axes. In the L2 norm P1 follows a line of order 2 and P2 a line of order 3. In the H1 seminorm they follow lines of order 1 and 2.](figures/poisson_convergence.svg)

The figure shows the mesh with randomly moved interior points. The points are moved once, on the coarsest mesh, and every refinement then splits each triangle into four. Inside each coarse triangle the refined meshes are therefore regular. The tables also list a structured mesh. Orders measured only there would prove less, because all its triangles have the same shape.

In the tables, h is the longest edge of the mesh. L2 and H1 stand for the $L^2$ norm and the $H^1$ seminorm of the error.

<!-- begin poisson_convergence -->

Mesh with randomly moved interior points:

| h | P1, L2 | order | P1, H1 | order | P2, L2 | order | P2, H1 | order |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4266 | 7.030e-02 |  | 1.101e+00 |  | 4.449e-03 |  | 1.152e-01 |  |
| 0.2133 | 1.802e-02 | 1.964 | 5.570e-01 | 0.983 | 5.534e-04 | 3.007 | 2.927e-02 | 1.977 |
| 0.1066 | 4.552e-03 | 1.985 | 2.796e-01 | 0.994 | 6.871e-05 | 3.010 | 7.383e-03 | 1.987 |
| 0.0533 | 1.142e-03 | 1.995 | 1.400e-01 | 0.998 | 8.553e-06 | 3.006 | 1.855e-03 | 1.993 |
| 0.0267 | 2.859e-04 | 1.998 | 7.000e-02 | 1.000 | 1.067e-06 | 3.003 | 4.648e-04 | 1.996 |
| 0.0133 | 7.149e-05 | 2.000 | 3.501e-02 | 1.000 | 1.332e-07 | 3.002 | 1.164e-04 | 1.998 |

Structured mesh:

| h | P1, L2 | order | P1, H1 | order | P2, L2 | order | P2, H1 | order |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3536 | 7.305e-02 |  | 1.055e+00 |  | 3.876e-03 |  | 1.086e-01 |  |
| 0.1768 | 1.843e-02 | 1.987 | 5.335e-01 | 0.984 | 4.864e-04 | 2.994 | 2.738e-02 | 1.988 |
| 0.0884 | 4.618e-03 | 1.997 | 2.675e-01 | 0.996 | 6.086e-05 | 2.999 | 6.858e-03 | 1.997 |
| 0.0442 | 1.155e-03 | 1.999 | 1.338e-01 | 0.999 | 7.608e-06 | 3.000 | 1.715e-03 | 1.999 |
| 0.0221 | 2.888e-04 | 2.000 | 6.694e-02 | 1.000 | 9.511e-07 | 3.000 | 4.289e-04 | 2.000 |
| 0.0110 | 7.220e-05 | 2.000 | 3.347e-02 | 1.000 | 1.189e-07 | 3.000 | 1.072e-04 | 2.000 |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end poisson_convergence -->

## Error estimator

The estimator is the residual estimator from R. Verfürth's lecture notes [Adaptive Finite Element Methods](https://www.ruhr-uni-bochum.de/num1/files/lectures/AdaptiveFEM.pdf) (section II.1.9 for P1, section II.3.1.3 for higher degrees) with one more term. For the computed solution $u_h$, the squared indicator of a triangle $K$ is

$$\eta_K^2 = h_K^2 \Vert f + \Delta u_h \Vert_K^2 + \frac{1}{2} \sum_{E \subset \Omega} h_E \Vert [\partial_n u_h] \Vert_E^2 + \sum_{E \subset \Gamma_N} h_E \Vert g - \partial_n u_h \Vert_E^2 + \sum_{E \subset \Gamma_D} h_E \Vert \partial_s (u_D - u_h) \Vert_E^2$$

The sums go over the edges $E$ of the triangle: first those inside the domain, then those with a given flux $g$, and last those with given values $u_D$. The longest edge of the triangle is $h_K$, the length of an edge is $h_E$, and all norms are $L^2$ norms. The first term contains the residual of the equation. The second contains the jump of the normal derivative, and each of the two neighbors of an edge gets one half of it. The third contains the residual of the flux, and the last one the derivative along the edge of the error of the boundary values. The estimate for the whole domain is the square root of the sum of all squared indicators.

The notes replace $f$ and $g$ by their mean values on every triangle and edge, and add the difference to the bound. Here both are integrated as they are. The notes also assume that the solution is zero on the Dirichlet boundary. Here it can have any values there, which are interpolated at the nodes, and the last term measures the error of this interpolation ([Feischl, Page and Praetorius, 2013](https://arxiv.org/abs/1306.5100), equation 31). The paper treats P1. For P2 the upper bound follows in the same way, because the difference is again zero at both ends of every edge, so it can be continued into the triangle at that edge alone.

Together, the terms bound the $H^1$ seminorm of the error from above and below, up to constants that depend on the angles of the triangles and up to terms that measure how well the mesh resolves the source, the flux and the boundary values. The ratio of the estimate to the true error, the effectivity index, is therefore not 1. What matters is that the ratio stays within fixed bounds under refinement, because then the estimate falls as fast as the error. Two cases in which the estimate cannot be trusted are listed [below](#where-the-estimator-is-unreliable).

<!-- begin effectivity_index -->

|  | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |
|---|---:|---:|---:|---:|
| Smooth solution, moved points | 5.24 | 5.32 | 10.16 | 10.16 |
| Smooth solution, structured mesh | 5.21 | 5.24 | 10.52 | 10.42 |
| Singular solution, uniform refinement | 3.21 | 3.31 | 7.50 | 7.48 |
| Singular solution, adaptive refinement | 3.21 | 3.46 | 7.50 | 8.90 |

<!-- end effectivity_index -->

The index depends on the degree, on the solution and on the mesh, so a value measured for one problem cannot be carried over to another. For P2 on adaptive meshes it still rises slowly on the finest meshes of the study below.

The term for the boundary values is needed. The solution $u = e^{-8 \pi y} \sin(8 \pi x)$ of the Laplace equation on the unit square is zero at every node of the coarsest meshes. The computed solution is then zero too, and so are the other three terms, although the error is as large as the exact solution. An adaptive computation with a tolerance for the estimate would stop at once. These are the effectivity indices for this problem with and without the term:

<!-- begin boundary_values -->

| Squares per side | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| P1 | 3.41 | 1.90 | 3.24 | 3.61 | 3.81 |
| P1 without the term | 0.00 | 0.00 | 3.14 | 3.57 | 3.79 |
| P2 | 2.90 | 11.02 | 9.65 | 9.53 | 9.48 |
| P2 without the term | 0.00 | 11.02 | 9.63 | 9.52 | 9.47 |

<!-- end boundary_values -->

## Adaptive refinement for a singular solution

The test problem is the Laplace equation on the L-shaped domain, which is the square $(-1, 1)^2$ without its quarter $x > 0$, $y < 0$. In polar coordinates around the inner corner the exact solution is $u = r^{2/3} \sin(2 \theta / 3)$, with the angle from 0 to $3 \pi / 2$. The formula comes from section 2.2 of [NISTIR 7668](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7668.pdf), and [validation/test_corner_singularity.py](../validation/test_corner_singularity.py) checks it. The values of $u$ are given on the whole boundary.

The gradient of $u$ grows like $r^{-1/3}$ towards the corner. On uniform meshes this limits the error in the $H^1$ seminorm to the order $h^{2/3}$, which is $N^{-1/3}$ for $N$ unknowns, whatever the degree of the elements. Bisection can produce meshes that are fine enough at the corner to restore the rate for smooth solutions, which is $N^{-k/2}$ for degree $k$ ([Gaspoz and Morin, 2008](https://arxiv.org/abs/0803.3824), theorem 2.1). The adaptive loop should find such meshes without knowing the solution. For an estimator with the same four terms this is proved if the marking fraction is small enough and the boundary values are approximated by the Scott-Zhang projection ([Carstensen, Feischl, Page and Praetorius, 2013](https://arxiv.org/abs/1312.1171), section 11). Here they are interpolated at the nodes, so the rate is measured and not guaranteed.

In every round, the triangles with the largest indicators are marked until they hold half of the sum of the squared indicators (Doerfler marking). Newest-vertex bisection then splits them into four. It also splits other triangles as far as this is needed to keep the mesh conforming.

![Relative errors and effectivity indices against the number of unknowns. The errors of P1 and P2 on uniform meshes follow lines of slope -1/3. On adaptive meshes P1 follows a line of slope -1/2 and P2 a line of slope -1. The effectivity indices stay almost constant, except for P2 on adaptive meshes, where the index still rises slowly on the finest meshes.](figures/corner_singularity.svg)

The errors are relative to the $H^1$ seminorm of $u$. The measured rate is the slope of a straight line through all meshes with more than 1000 unknowns, on logarithmic scales. The last column belongs to the first mesh with an error below 2 %. Uniform refinement multiplies the number of unknowns by about four, so its values there are coarse.

<!-- begin corner_singularity -->

| Element | Refinement | Rate expected | Rate measured | Unknowns, last mesh | H1 error, last mesh | Unknowns for an H1 error of 2 % |
|---|---|---:|---:|---:|---:|---:|
| P1 | uniform | 1/3 | 0.326 | 48641 | 1.49 % | 48641 |
| P1 | adaptive | 1/2 | 0.497 | 59255 | 0.279 % | 1547 |
| P2 | uniform | 1/3 | 0.330 | 48641 | 0.987 % | 12033 |
| P2 | adaptive | 1 | 0.998 | 48139 | 0.00790 % | 247 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end corner_singularity -->

These are two of the adapted meshes, with a similar number of unknowns. P2 needs small triangles only close to the corner.

![An adapted mesh for P1 and one for P2. Both have small triangles at the inner corner. Away from it, the triangles for P2 are much larger than those for P1.](figures/corner_meshes.svg)

## Where the estimator is unreliable

The constants in the bounds depend on the angles of the triangles, and the upper bound holds for the error in the whole domain, not in a part of it. Going beyond each of these limits has consequences. The tables below list effectivity indices. An index below 1 means that the estimate is smaller than the error.

In the first case the unit square consists of 16 by 16 squares, each cut into two triangles. It is then compressed in the direction of $y$, so that one leg of every triangle is longer than the other by the given ratio. The normal derivative is prescribed on the two long sides, because on a mesh as coarse as this one the term for boundary values would hide how small the others get. For P1 and $u = x^2 - y^2$, the index falls like one over the square root of this ratio. For P2 no such solution was found among the harmonic polynomials of degree 3. If $u$ changes only in the direction in which the triangles are thin, the estimate is far too large for both degrees.

The second case is the L-shaped domain again, but error and indicators are added up only outside the square $|x| < 1/2$, $|y| < 1/2$ around the corner. For P2 on uniform meshes this index falls with every refinement. The solution is smooth there, and the indicators become small quickly. The error does not, because the corner also disturbs the computed solution far away from it, which is known as pollution. Small indicators in one part of the domain therefore do not prove that the solution is accurate there.

<!-- begin estimator_limits -->

Stretched triangles:

| Aspect ratio | 1 | 3 | 10 | 30 | 100 |
|---|---:|---:|---:|---:|---:|
| P1, $u = x^2 - y^2$ | 3.39 | 2.62 | 1.50 | 0.87 | 0.48 |
| P1, $u = y^2$ | 5.98 | 12.45 | 36.45 | 105.64 | 348.10 |
| P2, $u = x^3 - 3 x y^2$ | 9.49 | 12.77 | 13.43 | 13.44 | 13.43 |
| P2, $u = y^3$ | 11.03 | 24.66 | 78.90 | 240.39 | 812.73 |

L-shaped domain without the square at the corner, uniform meshes:

| Triangles | 24 | 96 | 384 | 1536 | 6144 |
|---|---:|---:|---:|---:|---:|
| P1 | 3.63 | 3.69 | 3.79 | 3.86 | 3.91 |
| P2 | 8.33 | 6.65 | 4.99 | 3.47 | 2.30 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end estimator_limits -->

## Other checks

- Patch test: on a mesh with moved points, P1 reproduces a linear solution and P2 a quadratic one up to round-off, with Dirichlet conditions alone and with Neumann conditions on one or three sides ([tests/test_poisson.py](../tests/test_poisson.py)).
- Assembly and estimator: the stiffness matrix, the mass matrix, the load vectors of a source and of a flux, and the error indicators agree with [scikit-fem](https://github.com/kinnala/scikit-fem) on the same mesh up to round-off. This is tested on a mesh with moved points and on a locally refined one ([validation/test_scikit_fem.py](../validation/test_scikit_fem.py)).
