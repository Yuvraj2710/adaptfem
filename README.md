# adaptfem

A finite element code written from scratch in Python. The goal is adaptive mesh refinement driven by an a posteriori error estimator, checked on Poisson, linear elasticity and thermo-elastic problems.

So far it solves the Poisson equation and linear elasticity in the plane with P1 and P2 elements on triangles, with Dirichlet and Neumann conditions. A steady temperature, which is a solution of the first, can cause thermal strain in the second. In all three cases the code estimates the error of a solution from its residuals, marks the triangles with the largest estimates, and refines them by newest-vertex bisection. [docs/limitations.md](docs/limitations.md) lists what the code does not do.

## Poisson equation

### Convergence for a smooth solution

The test problem is $-\Delta u = f$ on the unit square with the exact solution $u = e^y \sin(\pi x)$. The normal derivative is prescribed on the side $x = 1$, and $u$ on the other three sides.

Elements of degree $k$ should converge with order $k + 1$ in the $L^2$ norm and with order $k$ in the $H^1$ seminorm. Both need a smooth solution. The order in $L^2$ also needs a convex domain, and an angle of at most 90 degrees where the two kinds of boundary condition meet. All of this holds here.

The errors are integrated over every triangle against the exact solution. They are not compared at the nodes, where a solution can be more accurate than elsewhere and would suggest a higher order.

![Errors of P1 and P2 against the longest edge, on logarithmic axes. In the L2 norm P1 follows a line of order 2 and P2 a line of order 3. In the H1 seminorm they follow lines of order 1 and 2.](docs/figures/poisson_convergence.svg)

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

### Error estimator

The estimator is the residual estimator from section II.1.9 of R. Verfürth's lecture notes [Adaptive Finite Element Methods](https://www.ruhr-uni-bochum.de/num1/files/lectures/AdaptiveFEM.pdf). For every triangle it adds up the residual of the equation inside, the jumps of the normal derivative across the edges, and the residual of the flux on the boundary.

The notes assume that the solution is zero on the Dirichlet boundary. Here it can have any values there, which are interpolated at the nodes, and a fourth term measures the error of this interpolation. It is the length of each edge times the squared $L^2$ norm of the derivative of the difference along the edge ([Feischl, Page and Praetorius, 2013](https://arxiv.org/abs/1306.5100), equation 31). The paper treats P1. For P2 the upper bound follows in the same way, because the difference is again zero at both ends of every edge, so it can be continued into the triangle at that edge alone.

Together, the terms bound the $H^1$ seminorm of the error from above and below, up to constants that depend on the angles of the triangles and up to terms that measure how well the mesh resolves the source, the flux and the boundary values. The ratio of the estimate to the true error, the effectivity index, is therefore not 1. What matters is that the ratio stays within fixed bounds under refinement, because then the estimate falls as fast as the error. Two cases in which the estimate cannot be trusted are listed [below](#where-the-estimator-is-unreliable).

<!-- begin effectivity_index -->

| | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |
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

### Adaptive refinement for a singular solution

The test problem is the Laplace equation on the L-shaped domain, which is the square $(-1, 1)^2$ without its quarter $x > 0$, $y < 0$. In polar coordinates around the inner corner the exact solution is $u = r^{2/3} \sin(2 \theta / 3)$, with the angle from 0 to $3 \pi / 2$. The formula comes from section 2.2 of [NISTIR 7668](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7668.pdf), and [validation/test_corner_singularity.py](validation/test_corner_singularity.py) checks it. The values of $u$ are given on the whole boundary.

The gradient of $u$ grows like $r^{-1/3}$ towards the corner. On uniform meshes this limits the error in the $H^1$ seminorm to the order $h^{2/3}$, which is $N^{-1/3}$ for $N$ unknowns, whatever the degree of the elements. Bisection can produce meshes that are fine enough at the corner to restore the rate for smooth solutions, which is $N^{-k/2}$ for degree $k$ ([Gaspoz and Morin, 2008](https://arxiv.org/abs/0803.3824), theorem 2.1). The adaptive loop should find such meshes without knowing the solution. For an estimator with the same four terms this is proved if the marking fraction is small enough and the boundary values are approximated by the Scott-Zhang projection ([Carstensen, Feischl, Page and Praetorius, 2013](https://arxiv.org/abs/1312.1171), section 11). Here they are interpolated at the nodes, so the rate is measured and not guaranteed.

In every round, the triangles with the largest indicators are marked until they hold half of the sum of the squared indicators (Doerfler marking). Newest-vertex bisection then splits them into four. It also splits other triangles as far as this is needed to keep the mesh conforming.

![Relative errors and effectivity indices against the number of unknowns. The errors of P1 and P2 on uniform meshes follow lines of slope -1/3. On adaptive meshes P1 follows a line of slope -1/2 and P2 a line of slope -1. The effectivity indices stay almost constant, except for P2 on adaptive meshes, where the index still rises slowly on the finest meshes.](docs/figures/corner_singularity.svg)

The errors are relative to the $H^1$ seminorm of $u$. The measured rate is the slope of a straight line through all meshes with more than 1000 unknowns, on logarithmic scales. The last column belongs to the first mesh with an error below 2 %. Uniform refinement multiplies the number of unknowns by about four, so its values there are coarse.

<!-- begin corner_singularity -->

| Element | Refinement | Rate expected | Rate measured | Unknowns, last mesh | H1 error, last mesh | Unknowns for an H1 error of 2 % |
|---|---|---:|---:|---:|---:|---:|
| P1 | uniform | 1/3 | 0.326 | 48641 | 1.49 % | 48641 |
| P1 | adaptive | 1/2 | 0.497 | 59255 | 0.279 % | 1547 |
| P2 | uniform | 1/3 | 0.330 | 48641 | 0.987 % | 12033 |
| P2 | adaptive | 1 | 0.998 | 48139 | 0.0079 % | 247 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end corner_singularity -->

These are two of the adapted meshes, with a similar number of unknowns. P2 needs small triangles only close to the corner.

![An adapted mesh for P1 and one for P2. Both have small triangles at the inner corner. Away from it, the triangles for P2 are much larger than those for P1.](docs/figures/corner_meshes.svg)

### Where the estimator is unreliable

The constants in the bounds depend on the angles of the triangles, and the upper bound holds for the error in the whole domain, not in a part of it. Going beyond each of these limits has consequences. The tables below list effectivity indices. An index below 1 means that the estimate is smaller than the error.

In the first case the unit square is compressed in the direction of $y$, so that one leg of its right-angled triangles is longer than the other by the given ratio. The normal derivative is prescribed on the two long sides, because on a mesh as coarse as this one the term for boundary values would hide how small the others get. For P1 and $u = x^2 - y^2$, the index falls like one over the square root of this ratio. For P2 no such solution was found among the harmonic polynomials of degree 3. If $u$ changes only in the direction in which the triangles are thin, the estimate is far too large for both degrees.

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

### Other checks

- Patch test: on a mesh with moved points, P1 reproduces a linear solution and P2 a quadratic one up to round-off, with Dirichlet conditions alone and with Neumann conditions on one or three sides ([tests/test_poisson.py](tests/test_poisson.py)).
- Assembly and estimator: the stiffness matrix, the mass matrix, the load vectors of a source and of a flux, and the error indicators agree with [scikit-fem](https://github.com/kinnala/scikit-fem) on the same mesh up to round-off. This is tested on a mesh with moved points and on a locally refined one ([validation/test_scikit_fem.py](validation/test_scikit_fem.py)).

## Linear elasticity

The displacement $u$ of an elastic body solves $-\nabla \cdot \sigma = f$ with the stress $\sigma = \lambda (\nabla \cdot u) I + \mu (\nabla u + \nabla u^T)$. In plane strain, $\lambda$ and $\mu$ are the Lamé parameters of the material. In plane stress, $\lambda$ is replaced by $2 \lambda \mu / (\lambda + 2 \mu)$. On every boundary edge either the displacement or the traction is given, separately for the directions x and y. A line of symmetry along one of the axes therefore needs no special treatment.

### Convergence for a smooth displacement

The test problem is the unit square with the exact displacement $u = e^y (\sin(\pi x), \cos(\pi x))$ and the material $E = 1$, $\nu = 0.3$. The traction is prescribed on the side $y = 1$, and the displacement on the other three. The errors are measured in the $L^2$ norm of the displacement and in the energy norm, whose square is the integral of stress times strain.

Elements of degree $k$ should again converge with the orders $k + 1$ and $k$. For the $L^2$ norm, the usual proof does not cover this problem. It needs smooth solutions of a second elastic problem with the same kinds of boundary conditions, and these are in general singular where a side with a given traction meets one with a given displacement at a right angle (equation (S59) of [this paper](https://arxiv.org/abs/2611.38257) gives the exponent). The measured orders show no loss.

<!-- begin elasticity_convergence -->

Plane strain, mesh with randomly moved interior points:

| h | P1, L2 | order | P1, energy | order | P2, L2 | order | P2, energy | order |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4266 | 1.219e-01 |  | 1.409e+00 |  | 6.136e-03 |  | 1.474e-01 |  |
| 0.2133 | 3.444e-02 | 1.823 | 7.209e-01 | 0.967 | 7.770e-04 | 2.981 | 3.795e-02 | 1.958 |
| 0.1066 | 9.114e-03 | 1.918 | 3.633e-01 | 0.988 | 9.681e-05 | 3.005 | 9.658e-03 | 1.974 |
| 0.0533 | 2.326e-03 | 1.970 | 1.821e-01 | 0.996 | 1.203e-05 | 3.008 | 2.440e-03 | 1.985 |
| 0.0267 | 5.851e-04 | 1.991 | 9.112e-02 | 0.999 | 1.499e-06 | 3.005 | 6.132e-04 | 1.992 |

The orders between the last two meshes, for all four combinations:

| | P1, L2 | P1, energy | P2, L2 | P2, energy |
|---|---:|---:|---:|---:|
| Plane strain, structured mesh | 1.995 | 0.999 | 2.997 | 1.996 |
| Plane strain, perturbed mesh | 1.991 | 0.999 | 3.005 | 1.992 |
| Plane stress, structured mesh | 1.995 | 0.999 | 2.997 | 1.996 |
| Plane stress, perturbed mesh | 1.993 | 0.999 | 3.003 | 1.993 |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end elasticity_convergence -->

### Cantilever beam and shear locking

A thin beam of length $L$ and depth $D$ is held at $x = 0$ and bent by a force $P$ at $x = L$, with $E = 1$, $\nu = 0.3$ and plane stress. Beam theory gives the deflection $P L^3 / (3 E I)$ of the loaded end, where $I = D^3 / 12$. The exact solution for a plane elastic body is that of Timoshenko and Goodier, Theory of Elasticity, as printed in equations (40) and (41) of [this paper](https://arxiv.org/abs/1308.0802). Its deflection is larger by the factor $1 + (4 + 5 \nu) D^2 / (8 L^2)$, so beam theory holds for slender beams. The displacement of this solution is prescribed at $x = 0$. If it were zero there, this solution would not hold, and the stress would be unbounded at the two corners.

The table lists the deflection of the loaded end divided by the exact one. The meshes consist of rectangles that are cut into two triangles each. Their number stays the same while the beam gets longer.

<!-- begin cantilever -->

| L / D | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Beam theory | 0.8533 | 0.9588 | 0.9894 | 0.9973 | 0.9993 | 0.9998 |
| P2, 16 by 2 rectangles | 0.9996 | 0.9999 | 0.9999 | 0.9998 | 0.9996 | 0.9993 |
| P1, 16 by 2 rectangles | 0.6913 | 0.6269 | 0.5437 | 0.3697 | 0.1629 | 0.0503 |
| P1, 16 by 2 rectangles, estimated | 0.6281 | 0.6074 | 0.5369 | 0.3666 | 0.1616 | 0.0499 |
| P1, 16 by 4 rectangles | 0.8820 | 0.8303 | 0.7026 | 0.4384 | 0.1752 | 0.0515 |
| P1, 32 by 2 rectangles | 0.6960 | 0.6466 | 0.6130 | 0.5391 | 0.3678 | 0.1621 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end cantilever -->

P1 is too stiff, and the more so the longer its triangles are compared with the depth of the beam. This is known as shear locking. It is a property of the element and not an error in the code. The strain of P1 is constant on every triangle. If the corners of the triangles move as they should in a bent beam, each triangle therefore gets a shear strain that does not exist in the beam. Bending then needs

$$s = 1 + \frac{3}{2 (1 + \nu)} \frac{a^2}{D^2} + \left( \frac{3}{1 - \nu^2} - 1 \right) \frac{b^2}{D^2}$$

times the exact energy, where $a$ and $b$ are the sides of the rectangles along the beam and over its depth. The row "estimated" is $1 / s$, and it agrees with the computed deflection of slender beams. The term with $a^2$ is the energy of the false shear strain. It does not contain $b$, so more triangles over the depth do not remove the locking. Only shorter triangles do.

P2 contains all quadratic displacements, among them pure bending, and does not lock.

If the mesh is refined, both elements converge. This table is for $L / D = 8$ and rectangles that are squares. The energy error is the energy norm of the error divided by that of the exact solution, and should fall with order 1 for P1 and with order 2 for P2.

<!-- begin refined_beam -->

| Squares over the depth | P1, unknowns | deflection too small by | energy error | order | P2, unknowns | deflection too small by | energy error | order |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 96 | 46 % | 67.9 % |  | 320 | 0.013 % | 1.6 % |  |
| 4 | 320 | 18 % | 42 % | 0.694 | 1152 | 0.001 % | 0.423 % | 1.920 |
| 8 | 1152 | 5.1 % | 22.5 % | 0.898 | 4352 | 7.3e-05 % | 0.109 % | 1.962 |
| 16 | 4352 | 1.3 % | 11.5 % | 0.972 | 16896 | 5.2e-06 % | 0.0275 % | 1.982 |

<!-- end refined_beam -->

### Plate with a circular hole

A plate with a hole of radius 1 is under the tension 1 along x, with $E = 1$, $\nu = 0.3$ and plane stress. For a plate without end the stress was found by G. Kirsch. It is taken here from equation (19) in D. Roylance, [Closed-Form Solutions](https://web.mit.edu/course/3/3.11/www/modules/airy.pdf). One quarter of a square around the hole is computed, with conditions of symmetry on the lines $x = 0$ and $y = 0$ and with the exact traction on the outer sides $x = 4$ and $y = 4$. The solution is then the same as in the infinite plate. The tension is concentrated at the top of the hole, at the point $(0, 1)$, where the exact stress along x is 3. At the side of the hole, at $(1, 0)$, the stress along y is -1.

In the mesh the hole is a polygon with its corners on the circle. Refinement puts new points in the middle of its edges, and these are then moved out onto the circle.

<!-- begin plate_with_hole -->

| Edges at the hole | P1, energy error | order | stress at the top | stress at the side | P2, energy error | order | stress at the top | stress at the side |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 16 % |  | 2.484 | -0.280 | 4.71 % |  | 3.063 | -0.735 |
| 8 | 9.78 % | 0.708 | 2.852 | -0.542 | 1.49 % | 1.661 | 3.027 | -0.927 |
| 16 | 5.37 % | 0.865 | 2.971 | -0.780 | 0.415 % | 1.843 | 3.008 | -0.983 |
| 32 | 2.78 % | 0.951 | 2.996 | -0.907 | 0.109 % | 1.933 | 3.002 | -0.996 |
| 64 | 1.4 % | 0.984 | 3.000 | -0.961 | 0.0278 % | 1.970 | 3.001 | -0.999 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end plate_with_hole -->

In the energy norm the orders approach 1 and 2, so the straight edges do not cost P2 its order here. The stress at a point is the mean over the triangles that meet there. It approaches the exact values. That P1 comes so close to 3 at the top is partly luck, because its error changes sign there. At the side its error is much larger, and falls by about half with every refinement, as expected for a stress that is constant on every triangle.

The points have to be moved onto the circle. In the next table the polygon of the second mesh is kept, and only the triangles get smaller:

<!-- begin polygon -->

| Edges at the hole | P2, energy error | estimated error | stress at the top | stress at the side |
|---:|---:|---:|---:|---:|
| 8 | 1.49 % | 13.3 % | 3.027 | -0.927 |
| 16 | 0.651 % | 5.37 % | 3.220 | -1.006 |
| 32 | 0.648 % | 2.77 % | 3.488 | -1.082 |
| 64 | 0.693 % | 1.48 % | 3.771 | -1.169 |

<!-- end polygon -->

The results now approach the solution for the polygon. The energy error stops falling, and the stress at the top grows without bound, because every corner of the polygon is a re-entrant corner of the plate. The estimated error is discussed [below](#error-estimator-for-elasticity).

### Nearly incompressible materials

In plane strain, $\lambda$ grows without bound as Poisson's ratio $\nu$ approaches 1/2, and elements that compute only the displacement are known to break down (section II.3.4 of the lecture notes cited [above](#error-estimator)). The test problem is the unit square with the displacement $u = (\sin^2(\pi x) \sin(2 \pi y), -\sin(2 \pi x) \sin^2(\pi y))$, which is zero on the boundary. Its divergence is zero, so the exact stress does not depend on $\lambda$ and stays bounded.

The table lists the energy norm of the error and the $L^2$ norm of the error of the stress, both divided by the same norm of the exact solution. The last row for each element is the error of the stress at the centers of the triangles. The mesh has 32 squares per side with randomly moved points, and the orders are measured against the mesh before it.

<!-- begin incompressible -->

| Poisson's ratio | 0.3 | 0.49 | 0.499 | 0.4999 | 0.49999 |
|---|---:|---:|---:|---:|---:|
| P1, energy norm | 0.118 | 0.332 | 0.678 | 0.933 | 0.992 |
| P1, energy norm, order | 0.96 | 0.71 | 0.35 | 0.07 | 0.01 |
| P1, stress | 0.153 | 2.05 | 10.2 | 23.2 | 27.6 |
| P1, stress at the centers | 0.142 | 2.05 | 10.2 | 23.2 | 27.6 |
| P2, energy norm | 0.00477 | 0.0143 | 0.0322 | 0.0502 | 0.0581 |
| P2, energy norm, order | 1.96 | 1.80 | 1.49 | 1.20 | 1.08 |
| P2, stress | 0.00635 | 0.0912 | 0.538 | 1.69 | 3.09 |
| P2, stress at the centers | 0.00213 | 0.00558 | 0.0203 | 0.0448 | 0.0596 |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end incompressible -->

P1 locks. A large $\lambda$ forces the divergence of the computed displacement towards zero on every triangle. A mesh of $n$ by $n$ squares has $2 n^2$ triangles, but only $2 (n - 1)^2$ unknowns for P1 if the displacement is zero on the boundary. There are fewer unknowns than conditions, and hardly any displacement but zero is left. P2 has enough unknowns to converge, but the measured order falls from 2 to about 1.

The stress is worse than the energy norm suggests. For a large $\lambda$ the energy norm gives little weight to an error in the mean of the two normal stresses, which is $\lambda$ times a small error in the divergence. Close to $\nu = 1/2$ the error of the stress is therefore larger than the exact stress itself, for both elements.

For P2 this error is an oscillation inside the triangles, and the mean over a triangle is hardly affected. The stress is linear there and takes its mean at the center. At the centers of the triangles the stress of P2 can therefore still be used, also close to $\nu = 1/2$. For P1 this does not help, because its stress is the same everywhere in a triangle.

Elements made for this case, with the pressure or the stress as additional unknowns, are not implemented. In plane stress, the parameter that takes the place of $\lambda$ stays bounded, and the same problem shows none of these effects ([validation/test_incompressible.py](validation/test_incompressible.py)).

### Error estimator for elasticity

The estimator for elasticity is the residual estimator from section II.3.3.3 of the same lecture notes. It has the same terms as the one for the Poisson equation, with a row of the stress in place of the gradient and the sum over both rows. A recovery estimator, which compares the stress with a smoothed one, would be the other choice. The residual estimator was chosen for three reasons:

- The notes write it out for elasticity, with conditions of both kinds. Averaging is derived in section II.2.3 for the Poisson equation with P1 and with given boundary values. For elasticity the notes only say that it can be extended.
- It treats P1 and P2 in the same way.
- Most of its code is that of the Poisson estimator, which has been checked already.

The price is a factor between the estimate and the true error that is not known in advance. The tables below show it.

The notes bound the $H^1$ norm of the error. Here the estimate is made for the energy norm. The residual terms are divided by $2 \mu$, because the energy norm of a displacement is at least $\sqrt{2 \mu}$ times the $L^2$ norm of its strain, whatever $\lambda$ is. With the argument of the notes, the upper bound then holds with a constant that does not depend on the material. The terms for the boundary values are multiplied by $2 (\lambda + \mu)$, because the squared energy norm is at most this number times the squared norm of the strain. For the same reason the estimate can exceed the error by a factor that grows like $\sqrt{(\lambda + \mu) / \mu}$.

The effectivity index stays bounded, for uniform refinement as well as in the adaptive computations of the next two sections. It still rises slowly for the plate with a hole under uniform refinement, and for P2 on adapted meshes.

<!-- begin elastic_index -->

| | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |
|---|---:|---:|---:|---:|
| Smooth displacement, plane strain | 7.29 | 7.38 | 13.94 | 13.91 |
| Smooth displacement, plane stress | 6.36 | 6.47 | 12.29 | 12.27 |
| Plate with a hole, uniform refinement | 3.16 | 4.72 | 8.55 | 9.58 |
| Plate with a hole, adaptive refinement | 3.16 | 3.09 | 8.55 | 7.95 |
| Singular stress, uniform refinement | 2.65 | 2.76 | 5.94 | 5.88 |
| Singular stress, adaptive refinement | 2.65 | 3.07 | 5.94 | 7.63 |

<!-- end elastic_index -->

There are two cases in which the estimate is of little use:

- Nearly incompressible materials. In the problem of the section above, the estimate is never too small, but close to $\nu = 1/2$ it is far too large. These are the indices on the finest mesh:

<!-- begin incompressible_index -->

| Poisson's ratio | 0.3 | 0.49 | 0.499 | 0.4999 | 0.49999 |
|---|---:|---:|---:|---:|---:|
| P1 | 5.29 | 18.91 | 44.14 | 70.92 | 78.86 |
| P2 | 8.21 | 34.99 | 99.10 | 222.31 | 401.36 |

<!-- end incompressible_index -->

- Curved boundaries. The estimator measures the error of the solution on the polygon and does not know that the hole should be round. In the table for the polygon that stays the same, the estimated error keeps falling while the true one does not.

Strongly stretched triangles are a problem here too, as they are for the [Poisson equation](#where-the-estimator-is-unreliable).

### Adaptive refinement for a singular stress

The domain is the L-shaped one again, in plane strain with $E = 1$ and $\nu = 0.3$. There is no force, the two sides at the inner corner are free of traction, and the displacement is given on the other sides. The exact solution is that of section 7.1 in [Lederer and Stenberg, 2022](https://arxiv.org/abs/2206.14610), and [validation/test_elastic_corner.py](validation/test_elastic_corner.py) checks it. At the distance $r$ from the corner the displacement grows like $r^a$ and the stress like $r^{a - 1}$, where $a \approx 0.544$ is the smallest positive solution of $\sin(3 \pi a / 2) = a$.

On uniform meshes this limits the error in the energy norm to the order $h^a$, which is $N^{-a/2}$ for $N$ unknowns, whatever the degree of the elements. The singularity is stronger than the one in the Poisson problem, where the exponent is 2/3. The adaptive loop is the same, with the marking fraction 0.5 and the estimator for elasticity.

![Relative errors and effectivity indices against the number of unknowns. The errors of P1 and P2 on uniform meshes follow lines of slope -0.272. On adaptive meshes P1 follows a line of slope -1/2, and P2 comes close to a line of slope -1. The effectivity indices stay almost constant, except for P2 on adaptive meshes, where the index still rises slowly.](docs/figures/elastic_corner.svg)

<!-- begin elastic_corner -->

| Element | Refinement | Rate expected | Rate measured | Unknowns, last mesh | Energy error, last mesh | Unknowns for an energy error of 5 % |
|---|---|---:|---:|---:|---:|---:|
| P1 | uniform | 0.272 | 0.268 | 97792 | 4.08 % | 97792 |
| P1 | adaptive | 1/2 | 0.507 | 66206 | 0.912 % | 3642 |
| P2 | uniform | 0.272 | 0.270 | 97792 | 2.99 % | 24320 |
| P2 | adaptive | 1 | 0.945 | 47220 | 0.0649 % | 748 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end elastic_corner -->

P1 reaches its rate. The rate of P2 is measured below 1, and this depends on the marking fraction. For the Poisson equation the best rate is proved only if the fraction is small enough, and here it is measured. These are the rates for three fractions. The last line leaves out the coarser meshes:

<!-- begin marking -->

| Marking fraction | 0.3 | 0.5 | 0.7 |
|---|---:|---:|---:|
| P1, more than 1000 unknowns | 0.502 | 0.507 | 0.490 |
| P2, more than 1000 unknowns | 0.997 | 0.945 | 0.917 |
| P2, more than 10000 unknowns | 1.001 | 0.972 | 0.977 |

<!-- end marking -->

With the fraction 0.3 P2 has the expected rate. With larger fractions it comes closer to it on the finer meshes, but has not reached it at the end of the computation.

### Adaptive refinement for the plate with a hole

After every bisection the new points on the edge of the hole are moved onto the circle, as they were under uniform refinement. The solution is smooth, so uniform refinement already has the best rate, and there is less to gain. The table compares the first meshes with more than 8000 unknowns. The rate is measured in the same way as above.

<!-- begin adaptive_hole -->

| Refinement | rate | unknowns | energy error | stress at the top | stress at the side |
|---:|---:|---:|---:|---:|---:|
| P1, uniform | 0.498 | 8320 | 1.4 % | 3.000 | -0.961 |
| P1, adaptive | 0.499 | 8509 | 1.08 % | 2.959 | -0.981 |
| P2, uniform | 0.984 | 8320 | 0.109 % | 3.002 | -0.996 |
| P2, adaptive | 1.011 | 9634 | 0.0709 % | 2.998 | -0.998 |

<!-- end adaptive_hole -->

The rates are about the same, and the energy error is smaller on the adapted meshes. The stress at a point does not always profit from them. At the top of the hole, P1 is further from 3 on the adapted mesh than on the uniform one. The indicators belong to the energy norm, and do not know which stress is of interest.

These are two of the adapted meshes, with a similar number of unknowns:

![An adapted mesh of a quarter of the plate for P1 and one for P2. In both, the smallest triangles are at the edge of the hole, mostly in its upper half. The triangles for P2 are much larger than those for P1.](docs/figures/hole_meshes.svg)

### Other checks

- Material: in both cases, the stress agrees with Hooke's law in three dimensions ([tests/test_elasticity.py](tests/test_elasticity.py)).
- Patch test: on a mesh with moved points, P1 reproduces a linear displacement and P2 a quadratic one up to round-off. This is tested in plane strain and in plane stress, with displacements alone, with tractions on one or three sides, and with symmetry conditions.
- Assembly and estimator: the stiffness matrix and the error indicators agree with scikit-fem up to round-off, on the same two meshes as for the Poisson equation ([validation/test_scikit_fem.py](validation/test_scikit_fem.py)).

## Thermo-elasticity

The temperature $T$ solves the steady heat equation. For a constant conductivity this is the Poisson equation, with the heat source and the heat flux divided by the conductivity. The temperature is measured from the one at which the body is free of stress. It tends to expand the body by the strain $\alpha T$ in every direction, and only the rest of the strain causes stress:

$$\sigma = \lambda (\nabla \cdot u) I + \mu (\nabla u + \nabla u^T) - \beta T I$$

Here $\beta$ is $E \alpha / (1 - 2 \nu)$ in plane strain and $E \alpha / (1 - \nu)$ in plane stress. Both follow from Hooke's law with thermal strain in three dimensions, as in equation (1) of T. A. Jaeger's [lecture note M-11](https://ocw.mit.edu/courses/22-314j-structural-mechanics-in-nuclear-power-technology-fall-2006/ffb92ffc873b4b062dc382590d6fb7d3_m11.pdf) for the MIT course 22.314J.

The coupling goes one way. The temperature is computed first, and the displacement has no effect on it. Both use elements of the same degree on the same mesh.

In every triangle the strain therefore has one degree less than the temperature. The displacement can only respond to the part of the temperature that has this lower degree too, which is its mean for P1 and its best linear approximation for P2. Only this part enters the stress. The rest would appear as a false stress, which in plane strain grows without bound as $\nu$ approaches 1/2. The manuals of [COMSOL](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_modeling.05.027.html) and [Abaqus](https://ceae-server.colorado.edu/v2016/books/usb/pt07ch34s06aus130.html) also describe thermal strains of this lower degree.

### Convergence for a smooth temperature and displacement

The test problem combines the smooth solutions of the first two parts. On the unit square the temperature is $T = e^y \sin(\pi x)$ and the displacement is $u = e^y (\sin(\pi x), \cos(\pi x))$, with $E = 1$, $\nu = 0.3$ and $\alpha = 1$. The heat source, the force and the values on the boundary follow from them. The traction on the side $y = 1$ belongs to the whole stress, so it contains the temperature too. The temperature is computed first, and the displacement then uses this computed temperature and not the exact one.

The stress depends on the temperature itself and not on its gradient. In the $L^2$ norm, the part of the temperature that enters the stress converges with order $k$, like the strain. The stress should therefore converge with order $k$ too, and the displacement with order $k + 1$ in the $L^2$ norm. The error of the stress is measured in the energy norm.

<!-- begin thermoelastic_convergence -->

Plane strain, mesh with randomly moved interior points:

| h | P1, L2 | order | P1, energy | order | P2, L2 | order | P2, energy | order |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.4266 | 1.170e-01 |  | 1.570e+00 |  | 6.126e-03 |  | 1.580e-01 |  |
| 0.2133 | 3.235e-02 | 1.855 | 7.960e-01 | 0.980 | 7.761e-04 | 2.981 | 4.059e-02 | 1.961 |
| 0.1066 | 8.476e-03 | 1.932 | 4.000e-01 | 0.993 | 9.678e-05 | 3.004 | 1.031e-02 | 1.977 |
| 0.0533 | 2.155e-03 | 1.975 | 2.003e-01 | 0.998 | 1.203e-05 | 3.008 | 2.602e-03 | 1.987 |
| 0.0267 | 5.417e-04 | 1.992 | 1.002e-01 | 0.999 | 1.499e-06 | 3.005 | 6.535e-04 | 1.993 |

The orders between the last two meshes, for all four combinations:

| | P1, L2 | P1, energy | P2, L2 | P2, energy |
|---|---:|---:|---:|---:|
| Plane strain, structured mesh | 1.996 | 1.000 | 2.997 | 1.997 |
| Plane strain, perturbed mesh | 1.992 | 0.999 | 3.005 | 1.993 |
| Plane stress, structured mesh | 1.996 | 1.000 | 2.997 | 1.996 |
| Plane stress, perturbed mesh | 1.994 | 0.999 | 3.003 | 1.993 |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end thermoelastic_convergence -->

The errors of the stress are a little larger than those [without a temperature](#convergence-for-a-smooth-displacement). This is the price for using only a part of the temperature in the stress. It does not change the orders.

### False stress of P1 in free expansion

Under a linear temperature, a body has no stress if nothing hinders its expansion. Its displacement is then quadratic, so P2 contains it, but P1 does not. Every triangle of P1 has a single strain, and would be free of stress if it expanded according to its mean temperature. But two neighbors with different mean temperatures would then stretch their common edge by different amounts. The displacement is continuous, so they cannot, and the difference appears as stress.

The test is the unit square with the temperature $T = x$. The exact displacement is given on the side $x = 0$ to hold the body, and the other three sides are free. The table lists the root mean square of the stress on the mesh with randomly moved points, as a percentage of $E \alpha \Delta T$. This is the stress in a bar that is heated by $\Delta T$ and cannot expand. Here $\Delta T = 1$ is the difference between the highest and the lowest temperature.

<!-- begin free_expansion -->

| h | P1, plane strain | order | P1, plane stress | order | P2, plane strain |
|---:|---:|---:|---:|---:|---:|
| 0.4266 | 14.4 % |  | 10.5 % |  | 3e-13 % |
| 0.2133 | 7.66 % | 0.911 | 5.52 % | 0.931 | 3e-12 % |
| 0.1066 | 3.93 % | 0.963 | 2.81 % | 0.973 | 7e-12 % |
| 0.0533 | 1.98 % | 0.988 | 1.42 % | 0.991 | 2e-11 % |
| 0.0267 | 0.994 % | 0.996 | 0.709 % | 0.997 | 2e-10 % |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end free_expansion -->

The false stress of P1 falls with order 1, like the error of its stress for the smooth solutions above. The stress of P2 is round-off.

### Hollow cylinder with a warm inside

A hollow cylinder has the temperature 1 at its inner radius 1 and the temperature 0 at its outer radius 2. Both surfaces are free of traction. A long cylinder that cannot stretch along its axis is in plane strain. Its exact stress and displacement are equations (28), (29) and (33) of the lecture note cited [above](#thermo-elasticity). A thin disk of the same shape is in plane stress. Its solution is taken from section 5 of [this chapter on thermoelasticity](https://archive.nptel.ac.in/content/storage2/courses/105108072/mod03/hyperlink-4.pdf) from an NPTEL course, and so is the temperature, which falls with the logarithm of the radius. The material has $E = 1$, $\nu = 0.3$ and $\alpha = 1$.

One quarter of the ring is computed, with conditions of symmetry on the lines $x = 0$ and $y = 0$. In the meshes, each surface is a polygon with its corners on the circle. The warm inside is hindered from expanding, so the hoop stress is negative there, and positive outside. The exact hoop stress is the same everywhere on a surface. The table lists the computed value that is farthest from it, for the long cylinder:

<!-- begin hollow_cylinder -->

| Edges at each surface | P1, energy error | order | hoop stress inside | hoop stress outside | P2, energy error | order | hoop stress inside | hoop stress outside |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 58.8 % |  | -0.4435 | 0.2906 | 10.6 % |  | -0.8164 | 0.6025 |
| 8 | 31.1 % | 0.918 | -0.6529 | 0.4259 | 2.73 % | 1.955 | -0.8601 | 0.5658 |
| 16 | 15.9 % | 0.967 | -0.7653 | 0.4915 | 0.695 % | 1.971 | -0.8708 | 0.5571 |
| 32 | 8.02 % | 0.989 | -0.8215 | 0.5221 | 0.176 % | 1.984 | -0.8734 | 0.5550 |
| 64 | 4.02 % | 0.996 | -0.8486 | 0.5379 | 0.0442 % | 1.992 | -0.8740 | 0.5545 |
| exact |  |  | -0.8743 | 0.5543 |  |  | -0.8743 | 0.5543 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end hollow_cylinder -->

In the energy norm the orders approach 1 and 2, and the largest error of the hoop stress falls in the same way. The same holds for the thin disk. These are its results on the finest mesh:

<!-- begin disk -->

|  | energy error | order | hoop stress inside | hoop stress outside |
|---:|---:|---:|---:|---:|
| P1 | 3.74 % | 0.997 | -0.5930 | 0.3765 |
| P2 | 0.0416 % | 1.994 | -0.6118 | 0.3881 |
| exact |  |  | -0.6120 | 0.3880 |

<!-- end disk -->

The displacement and the temperature of P1 have their usual orders too. Those of P2 do not. In the $H^1$ seminorm the order of the temperature is 1.5 instead of 2, and in the $L^2$ norm both have order 2 instead of 3.

The reason is that the edges are straight. Their ends lie on the circle, but their middle misses it by a distance that is proportional to the square of their length. P2 has a node there, and is given the temperature of the circle at a point that is not on it. The edges are also free of traction, while the exact solution has a small traction along them. In the next table, the conditions along the straight edges are taken from the exact solution instead. It lists the orders of P2 between the last two meshes, in plane strain.

<!-- begin cylinder_orders -->

| At both surfaces | temperature, L2 | temperature, H1 | displacement, L2 | stress, energy |
|---|---:|---:|---:|---:|
| Constant temperature, no traction | 2.005 | 1.505 | 2.002 | 1.992 |
| Exact temperature, no traction | 2.999 | 2.000 | 2.001 | 1.994 |
| Exact temperature and traction | 2.999 | 2.000 | 3.004 | 1.990 |

<!-- end cylinder_orders -->

With the exact temperature, the temperature gets its full orders back, and with the exact traction the displacement does. The stress has order 2 in all three cases. It depends on the temperature itself and not on its gradient, so order 2 in the $L^2$ norm is enough.

### Thermal stress of nearly incompressible materials

In plane strain, $\beta$ grows without bound as Poisson's ratio $\nu$ approaches 1/2, but the exact stress of the heated cylinder stays bounded. The next table is made like the one for [elasticity without a temperature](#nearly-incompressible-materials). It belongs to the long cylinder on the finest mesh. The hoop stress is again the one at the inner surface that is farthest from the exact value, and is divided by it.

<!-- begin thermal_incompressible -->

| Poisson's ratio | 0.3 | 0.49 | 0.499 | 0.4999 | 0.49999 |
|---|---:|---:|---:|---:|---:|
| P1, energy norm | 0.0402 | 0.127 | 0.347 | 0.655 | 0.774 |
| P1, energy norm, order | 1.00 | 0.93 | 0.66 | 0.20 | 0.03 |
| P1, stress | 0.0440 | 0.606 | 4.82 | 18.1 | 26.1 |
| P1, stress at the centers | 0.0348 | 0.605 | 4.83 | 18.1 | 26.1 |
| P1, hoop stress | 0.9707 | 1.139 | 2.407 | 6.488 | 8.580 |
| P1, hoop stress, whole temperature | 1.018 | 1.783 | 8.803 | 70.33 | 646.9 |
| P2, energy norm | 0.000442 | 0.00122 | 0.00322 | 0.00657 | 0.00827 |
| P2, energy norm, order | 1.99 | 1.92 | 1.71 | 1.27 | 1.04 |
| P2, stress | 0.000463 | 0.00563 | 0.0452 | 0.207 | 0.341 |
| P2, stress at the centers | 0.000249 | 0.000286 | 0.000839 | 0.00299 | 0.00472 |
| P2, hoop stress | 0.9998 | 0.9997 | 1.001 | 1.001 | 1.002 |
| P2, hoop stress, whole temperature | 1.000 | 1.003 | 1.024 | 1.237 | 3.366 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end thermal_incompressible -->

The rows "whole temperature" show the hoop stress if the temperature itself entered the stress, and not only its part with the degree of the strain. The displacement is the same in both cases. At $\nu = 0.3$ there is little difference, and for P1 this value is even the better one. Close to 1/2, the rest of the temperature causes a false stress that is larger than the exact stress, for P2 as well. This is why the code leaves it out.

Apart from this, both elements behave as they do without a temperature. P1 locks, and its stress is not usable. The stress of P2 oscillates inside the triangles, but it is accurate at their centers. It is also accurate at the surface, where the value at a point is the mean over the triangles around it.

### Error estimator for the thermal stress

The error of the thermal stress has two sources. The displacement is not exact for the temperature that it was computed with, and this temperature is not exact either. A recovery estimator for thermal stresses was published by [Katragadda and Grosse (1996)](https://doi.org/10.1016/0045-7949%2895%2900303-7). No residual estimator was found for the steady problem, so the one used here is put together from the two estimators above, and its upper bound is derived below.

Let $T_h$, $u_h$ and $\sigma_h$ be the computed temperature, displacement and stress, and $\Pi T_h$ the part of $T_h$ that enters $\sigma_h$. With the elastic stress $C \varepsilon$ of a strain $\varepsilon$, the error of the stress is

$$\sigma - \sigma_h = C \varepsilon(u - u_h) - \beta (T - \Pi T_h) I$$

Let $S$ be the energy norm of this error, $P$ that of its second term, and $R$ the estimate for elasticity with $\sigma_h$ as the stress. Three steps lead to a bound for $S$:

1. In the discrete equations the temperature is multiplied by the divergence of the basis functions, which has the degree of the strain. So $T_h$ can be replaced by $\Pi T_h$ there, and $\sigma_h$ satisfies these equations exactly. The argument of the lecture notes for elasticity then applies to $\sigma_h$. It bounds the integral of $\sigma - \sigma_h$ times the strain of $u - u_h$ by $c R (S + P + R)$ with a constant $c$. The energy norm of $C \varepsilon(u - u_h)$ is at most $S + P$, and the second $R$ comes from the error of the boundary values.
2. $S^2$ consists of this integral and a part for the second term, which is at most $S P$. So $S^2 \le c R (S + P + R) + S P$, and $S$ is at most a constant times $R + P$.
3. $P$ is $\beta / \sqrt{\lambda + \mu}$ times the $L^2$ norm of $T - \Pi T_h$. This norm is at most that of $T_h - \Pi T_h$, which is known, plus that of $T - T_h$. By Friedrichs' inequality (section I.2.6 of the notes), the last one is at most a constant times the size of the domain times the $H^1$ seminorm, if the boundary values are exact. Otherwise their error is added. The estimator for the seminorm contains both.

The squared indicator of a triangle is therefore the sum of

- the squared indicator for elasticity, with $\sigma_h$ as the stress,
- $\beta^2 / (\lambda + \mu)$ times the squared $L^2$ norm of $T_h - \Pi T_h$ on the triangle,
- $\beta^2 / (\lambda + \mu)$ times the area of the domain, times the squared indicator of the temperature.

The constant in this upper bound depends on the angles of the triangles, on the domain and on the sides with given values, but not on the material. There is no lower bound by the error of the stress alone. The stress depends on the temperature itself, but the estimate also contains the error of its gradient, which can be much larger.

The table lists the estimate for the [smooth problem](#convergence-for-a-smooth-temperature-and-displacement) on the meshes with moved points, divided by two errors. The first is $S$, the error of the stress. The second is the square root of $S^2$ plus the squared $H^1$ seminorm of $T - T_h$, with the same weight as in the estimate.

<!-- begin thermal_index -->

| | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |
|---|---:|---:|---:|---:|
| Smooth problem, plane strain, stress | 11.94 | 12.11 | 23.50 | 23.10 |
| Smooth problem, plane strain, stress and temperature | 5.83 | 5.93 | 11.13 | 11.15 |
| Smooth problem, plane stress, stress | 9.53 | 9.64 | 18.64 | 18.32 |
| Smooth problem, plane stress, stress and temperature | 5.69 | 5.79 | 10.92 | 10.94 |
| Heated corner, uniform meshes, stress | 6.44 | 12.35 | 16.12 | 30.15 |
| Heated corner, uniform meshes, stress and temperature | 2.47 | 2.26 | 5.01 | 4.74 |
| Heated corner, adaptive meshes, stress | 6.44 | 7.34 | 16.12 | 20.74 |
| Heated corner, adaptive meshes, stress and temperature | 2.47 | 2.79 | 5.01 | 6.00 |

<!-- end thermal_index -->

For a smooth solution all errors fall with the same order, so both ratios stay the same. The heated corner is the problem of the next section. On uniform meshes the error of its temperature falls more slowly than that of its stress. The estimate follows the temperature, so the ratio for the stress alone keeps growing there.

There are two more cases in which the estimate says little about the stress:

- P2 on curved boundaries. For the [hollow cylinder](#hollow-cylinder-with-a-warm-inside), the constant temperature on straight edges costs P2 half an order for the gradient of the temperature, but nothing for the stress. The ratio of the estimate to the error of the stress therefore grows with every refinement. If the temperature along the edges is that of the exact solution, it rises only slowly, and if the traction is too, it stays about the same. These are the ratios in plane strain:

<!-- begin cylinder_index -->

| Edges inside | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| P1, constant temperature, no traction | 8.17 | 8.67 | 8.92 | 9.05 | 9.12 |
| P2, constant temperature, no traction | 52.34 | 69.68 | 94.81 | 131.15 | 183.30 |
| P2, exact temperature, no traction | 21.83 | 21.24 | 21.31 | 21.69 | 22.53 |
| P2, exact temperature and traction | 27.22 | 25.87 | 25.43 | 25.23 | 25.14 |

<!-- end cylinder_index -->

- Nearly incompressible materials. The factor $\beta^2 / (\lambda + \mu)$ grows without bound as $\nu$ approaches 1/2, and the terms for elasticity are [far too large](#error-estimator-for-elasticity) there on their own. The estimate is never too small, but these are its ratios for the same cylinder on the finest mesh:

<!-- begin thermal_incompressible_index -->

| Poisson's ratio | 0.3 | 0.49 | 0.499 | 0.4999 | 0.49999 |
|---|---:|---:|---:|---:|---:|
| P1 | 9.12 | 21.73 | 56.93 | 112.50 | 144.46 |
| P2 | 183.30 | 257.07 | 325.07 | 541.97 | 1222.30 |

<!-- end thermal_incompressible_index -->

### Adaptive refinement for a heated body

The L-shaped body with the [singular stress](#adaptive-refinement-for-a-singular-stress) is now heated, with $\alpha = 1$. Of the two sides at the inner corner, the one along $y = 0$ has the temperature zero, and no heat flows through the one along $x = 0$. There is no heat source, and the temperature given on the other sides is that of the exact solution $T = r^{1/3} \sin(\theta / 3)$. It causes no stress, because its thermal strain is the strain of a displacement, which the body takes if it can expand freely. Adding this displacement to the one of the elastic problem leaves the exact stress as it was. [validation/test_heated_corner.py](validation/test_heated_corner.py) checks the solution.

Two different singularities now meet at the corner. The stress grows like $r^{a - 1}$ with $a \approx 0.544$, and the gradient of the temperature like $r^{-2/3}$. On uniform meshes, this limits the rates to $N^{-a/2}$ for the stress in the energy norm and to $N^{-1/6}$ for the temperature in the $H^1$ seminorm. The adaptive loop uses the estimator of the last section and the marking fraction 0.5. It should restore the rates for smooth solutions for both errors.

![Relative errors of the stress and of the temperature against the number of unknowns. On uniform meshes the errors of the stress follow a line of slope -0.272, and those of the temperature a line of slope -1/6. On adaptive meshes both errors follow a line of slope -1/2 for P1 and a line of slope -1 for P2.](docs/figures/heated_corner.svg)

The unknowns are those of the displacement and of the temperature together.

<!-- begin heated_corner -->

| Refinement | rate of the stress, expected | measured | rate of the temperature, expected | measured | unknowns, last mesh | error of the stress | error of the temperature |
|---:|---:|---:|---:|---:|---:|---:|---:|
| P1, uniform | 0.272 | 0.269 | 1/6 | 0.169 | 146560 | 4.11 % | 15.6 % |
| P1, adaptive | 1/2 | 0.494 | 1/2 | 0.492 | 54960 | 1.19 % | 2.05 % |
| P1, adaptive, stress only |  | 0.500 |  | 0.397 | 44895 | 1.32 % | 4.4 % |
| P2, uniform | 0.272 | 0.272 | 1/6 | 0.168 | 146560 | 3.01 % | 13.4 % |
| P2, adaptive | 1 | 1.021 | 1 | 1.027 | 42475 | 0.104 % | 0.245 % |
| P2, adaptive, stress only |  | 0.955 |  | 0.638 | 49781 | 0.0938 % | 1.22 % |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end heated_corner -->

With both elements, adaptive refinement reaches the expected rates for both errors. Those of P2 are measured slightly above 1, because the fit includes coarser meshes on which the errors still fall faster, as the figure shows.

In the rows "stress only", the estimate leaves out the error of the temperature. The temperature then loses its rate. The error of the stress is about as large as before with a similar number of unknowns, so for the stress alone this part of the estimate is not needed in this problem.

Without it, however, the estimate is no upper bound. This shows in the same problem without the elastic part. The body then expands freely, and the exact stress is zero. The table lists the estimate divided by the error of the stress on uniform meshes, for three factors of the squared indicators of the temperature. Each of them is multiplied by $\beta^2 / (\lambda + \mu)$.

<!-- begin free_expansion_index -->

| Triangles | 24 | 96 | 384 | 1536 | 6144 | 24576 |
|---|---:|---:|---:|---:|---:|---:|
| P1, area of the domain | 20.13 | 27.04 | 36.89 | 49.95 | 66.74 | 87.91 |
| P1, squared longest edge | 8.61 | 6.10 | 4.46 | 3.31 | 2.49 | 1.90 |
| P1, zero | 2.83 | 2.66 | 2.41 | 2.12 | 1.82 | 1.54 |
| P2, area of the domain | 85.73 | 114.01 | 146.84 | 186.67 | 236.04 | 297.82 |
| P2, squared longest edge | 35.10 | 23.35 | 15.04 | 9.56 | 6.04 | 3.81 |
| P2, zero | 2.87 | 1.88 | 1.21 | 0.77 | 0.49 | 0.31 |

<!-- end free_expansion_index -->

If the error of the temperature is left out (factor zero), the ratio falls with every refinement, and for P2 the estimate is soon smaller than the error. The squared longest edge of the triangle is the usual factor for estimates in the $L^2$ norm, which are known for convex domains ([Wihler, 2007](https://global-sci.com/ijnam/article/view/9811)). This domain is not convex, and the ratio falls with this factor too. With the area of the domain the estimate is an upper bound, but a poor one in this case. It follows the gradient of the temperature, whose error falls more slowly than that of the stress.

### Other checks

- Material: in both cases, the stress agrees with Hooke's law with thermal strain in three dimensions ([tests/test_thermoelasticity.py](tests/test_thermoelasticity.py)).
- Patch test: on a mesh with moved points, P1 reproduces a linear displacement at a linear temperature, and P2 a quadratic one at a quadratic temperature, up to round-off. In every triangle, the stress is then the best approximation of the exact one by polynomials with the degree of the strain.
- Free expansion: a body whose supports do not hinder its expansion stays free of stress, for P1 at a constant temperature and for P2 at a linear one.
- Comparison with scikit-fem: it assembles and solves a complete problem by itself, with a heat source, a heat flux, a force and a traction, in plane strain and in plane stress. Its thermal stress is that of the thermal strain in its own version of Hooke's law, which has three dimensions in plane strain. It also makes its own projection of the temperature. Temperature, displacement and stress agree up to round-off, on the same two meshes as for the Poisson equation ([validation/test_scikit_fem.py](validation/test_scikit_fem.py)).
- Estimator: the error indicators of the thermal stress agree with scikit-fem up to round-off as well. They do not change with the unit of length, as they would with a wrong power of the size of a triangle or of the domain ([tests/test_estimator.py](tests/test_estimator.py)).

## Install and test

Python 3.11 or later is required. The core depends only on NumPy and SciPy.

```sh
git clone https://github.com/Yuvraj2710/adaptfem.git
cd adaptfem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest
```

Two optional extras, `plot` (Matplotlib) and `validation` (scikit-fem), are never imported by the core. With them, the results above can be reproduced:

```sh
python -m pip install -e ".[test,plot,validation]"
python validation/poisson_convergence.py
python validation/corner_singularity.py
python validation/estimator_limits.py
python validation/elasticity_convergence.py
python validation/cantilever.py
python validation/plate_with_hole.py
python validation/incompressible.py
python validation/elastic_corner.py
python validation/thermoelastic_convergence.py
python validation/free_expansion.py
python validation/hollow_cylinder.py
python validation/thermal_incompressible.py
python validation/heated_corner.py
python validation/report.py
python -m pytest validation
```

All scripts but the last one repeat a study and store its numbers in [results/](results/). The last one writes the tables and the figures from these files. The tests repeat the studies and compare them with the stored files, check the measured orders and rates, and check that the tables and the figures belong to the stored files. They also run in CI.

## Layout

- `src/adaptfem/`: the core
- `tests/`: tests that need only the core
- `validation/`: comparisons with exact solutions and with other codes
- `results/`: files written by the scripts in `validation/`
- `docs/`: what the code does not do, and the figures

## License

MIT
