# Linear elasticity

The displacement $u$ of an elastic body solves $-\nabla \cdot \sigma = f$ with the stress $\sigma = \lambda (\nabla \cdot u) I + \mu (\nabla u + \nabla u^T)$. In plane strain, $\lambda$ and $\mu$ are the Lamé parameters of the material. In plane stress, $\lambda$ is replaced by $2 \lambda \mu / (\lambda + 2 \mu)$. On every boundary edge either the displacement or the traction is given, separately for the directions x and y. A line of symmetry along one of the axes therefore needs no special treatment. The elements have the degree 1 (P1) or 2 (P2).

This page compares computed displacements and stresses with exact solutions, among them a cantilever beam and a plate with a hole. It shows where the elements lock, and how the error estimator and adaptive refinement work in elasticity. All tables and figures are written by [validation/report.py](../validation/report.py) from the files in [results/](../results/).

## Convergence for a smooth displacement

The test problem is the unit square with the exact displacement $u = e^y (\sin(\pi x), \cos(\pi x))$ and the material $E = 1$, $\nu = 0.3$. The traction is prescribed on the side $y = 1$, and the displacement on the other three. The errors are measured in the $L^2$ norm of the displacement and in the energy norm, whose square is the integral of stress times strain.

As for the [Poisson equation](poisson.md#convergence-for-a-smooth-solution), elements of degree $k$ should converge with the orders $k + 1$ and $k$. For the $L^2$ norm, the usual proof does not cover this problem. It needs smooth solutions of a second elastic problem with the same kinds of boundary conditions, and these are in general singular where a side with a given traction meets one with a given displacement at a right angle (the exponent was found by M. L. Williams and is printed in equation (S59) of [Dutta and Sarkar, 2026](https://arxiv.org/abs/2611.38257)). The measured orders show no loss.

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

|  | P1, L2 | P1, energy | P2, L2 | P2, energy |
|---|---:|---:|---:|---:|
| Plane strain, structured mesh | 1.995 | 0.999 | 2.997 | 1.996 |
| Plane strain, perturbed mesh | 1.991 | 0.999 | 3.005 | 1.992 |
| Plane stress, structured mesh | 1.995 | 0.999 | 2.997 | 1.996 |
| Plane stress, perturbed mesh | 1.993 | 0.999 | 3.003 | 1.993 |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end elasticity_convergence -->

## Cantilever beam and shear locking

A thin beam of length $L$ and depth $D$ is held at $x = 0$ and bent by a force $P$ at $x = L$, with $E = 1$, $\nu = 0.3$ and plane stress. Beam theory gives the deflection $P L^3 / (3 E I)$ of the loaded end, where $I = D^3 / 12$. The exact solution for a plane elastic body is that of Timoshenko and Goodier, Theory of Elasticity, as printed in equations (40) and (41) of [Nguyen et al., 2013](https://arxiv.org/abs/1308.0802). Its deflection is larger by the factor $1 + (4 + 5 \nu) D^2 / (8 L^2)$, so beam theory holds for slender beams. The displacement of this solution is prescribed at $x = 0$. If it were zero there, this solution would not hold, and the stress would be unbounded at the two corners.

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
| 2 | 96 | 46 % | 67.9 % |  | 320 | 0.013 % | 1.60 % |  |
| 4 | 320 | 18 % | 42.0 % | 0.694 | 1152 | 0.001 % | 0.423 % | 1.920 |
| 8 | 1152 | 5.1 % | 22.5 % | 0.898 | 4352 | 7.3e-05 % | 0.109 % | 1.962 |
| 16 | 4352 | 1.3 % | 11.5 % | 0.972 | 16896 | 5.2e-06 % | 0.0275 % | 1.982 |

<!-- end refined_beam -->

## Plate with a circular hole

A plate with a hole of radius 1 is under the tension 1 along x, with $E = 1$, $\nu = 0.3$ and plane stress. For a plate without end the stress was found by G. Kirsch. It is taken here from equation (19) in D. Roylance, [Closed-Form Solutions](https://web.mit.edu/course/3/3.11/www/modules/airy.pdf). One quarter of a square around the hole is computed, with conditions of symmetry on the lines $x = 0$ and $y = 0$ and with the exact traction on the outer sides $x = 4$ and $y = 4$. The solution is then the same as in the infinite plate. The tension is concentrated at the top of the hole, at the point $(0, 1)$, where the exact stress along x is 3. At the side of the hole, at $(1, 0)$, the stress along y is -1.

In the mesh the hole is a polygon with its corners on the circle. Refinement puts new points in the middle of its edges, and these are then moved out onto the circle.

<!-- begin plate_with_hole -->

| Edges at the hole | P1, energy error | order | stress at the top | stress at the side | P2, energy error | order | stress at the top | stress at the side |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 16.0 % |  | 2.484 | -0.280 | 4.71 % |  | 3.063 | -0.735 |
| 8 | 9.78 % | 0.708 | 2.852 | -0.542 | 1.49 % | 1.661 | 3.027 | -0.927 |
| 16 | 5.37 % | 0.865 | 2.971 | -0.780 | 0.415 % | 1.843 | 3.008 | -0.983 |
| 32 | 2.78 % | 0.951 | 2.996 | -0.907 | 0.109 % | 1.933 | 3.002 | -0.996 |
| 64 | 1.40 % | 0.984 | 3.000 | -0.961 | 0.0278 % | 1.970 | 3.001 | -0.999 |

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

## Nearly incompressible materials

In plane strain, $\lambda$ grows without bound as Poisson's ratio $\nu$ approaches 1/2, and elements that compute only the displacement are known to break down (section II.3.4 of R. Verfürth's lecture notes [Adaptive Finite Element Methods](https://www.ruhr-uni-bochum.de/num1/files/lectures/AdaptiveFEM.pdf)). The test problem is the unit square with the displacement $u = (\sin^2(\pi x) \sin(2 \pi y), -\sin(2 \pi x) \sin^2(\pi y))$, which is zero on the boundary. Its divergence is zero, so the exact stress does not depend on $\lambda$ and stays bounded.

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

Elements made for this case, with the pressure or the stress as additional unknowns, are not implemented. In plane stress, the parameter that takes the place of $\lambda$ stays bounded, and the same problem shows none of these effects ([validation/test_incompressible.py](../validation/test_incompressible.py)).

## Error estimator for elasticity

The estimator for elasticity is the residual estimator from section II.3.3.3 of the same lecture notes. It has the same terms as the one for the [Poisson equation](poisson.md#error-estimator), once for each row of the stress. A recovery estimator, which compares the stress with a smoothed one, would be the other choice. The residual estimator was chosen for three reasons:

- The notes write it out for elasticity, with conditions of both kinds. Averaging is derived in section II.2.3 for the Poisson equation with P1 and with given boundary values. For elasticity the notes only say that it can be extended.
- It treats P1 and P2 in the same way.
- Most of its code is that of the Poisson estimator, which has been checked already.

The price is a factor between the estimate and the true error that is not known in advance. The tables below show it.

The notes bound the $H^1$ norm of the error. Here the estimate is made for the energy norm, and the squared indicator of a triangle $K$ is

$$\eta_K^2 = \frac{1}{2 \mu} R_K^2 + 2 (\lambda + \mu) D_K^2$$

Here $R_K^2$ is the sum of the first three terms of the formula for the Poisson equation, with a row of the stress in place of the gradient, and with the force and the traction in place of the source and the flux. The last term of that formula, for a component of the displacement, is $D_K^2$. Both are added up over the two directions, and each direction has its own edges with a given traction or displacement.

The residual terms are divided by $2 \mu$, because the energy norm of a displacement is at least $\sqrt{2 \mu}$ times the $L^2$ norm of its strain, whatever $\lambda$ is. With the argument of the notes, the upper bound then holds with a constant that does not depend on the material. The terms for the boundary values are multiplied by $2 (\lambda + \mu)$, because the squared energy norm is at most this number times the squared norm of the strain. For the same reason the estimate can exceed the error by a factor that grows like $\sqrt{(\lambda + \mu) / \mu}$.

For a given material, and as long as the angles of the triangles do not get too small, these bounds keep the effectivity index within a fixed range. The table shows it for uniform refinement and for the adaptive computations of the next two sections. It still rises slowly for the plate with a hole under uniform refinement, and for P2 on adapted meshes.

<!-- begin elastic_index -->

|  | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |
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

Strongly stretched triangles are a problem here too, as they are for the [Poisson equation](poisson.md#where-the-estimator-is-unreliable).

## Adaptive refinement for a singular stress

The domain is the L-shaped one of the [Poisson problem](poisson.md#adaptive-refinement-for-a-singular-solution), in plane strain with $E = 1$ and $\nu = 0.3$. There is no force, the two sides at the inner corner are free of traction, and the displacement is given on the other sides. The exact solution is that of section 7.1 in [Lederer and Stenberg, 2022](https://arxiv.org/abs/2206.14610), and [validation/test_elastic_corner.py](../validation/test_elastic_corner.py) checks it. At the distance $r$ from the corner the displacement grows like $r^a$ and the stress like $r^{a - 1}$, where $a \approx 0.544$ is the smallest positive solution of $\sin(3 \pi a / 2) = a$.

On uniform meshes this limits the error in the energy norm to the order $h^a$, which is $N^{-a/2}$ for $N$ unknowns, whatever the degree of the elements. The singularity is stronger than the one in the Poisson problem, where the exponent is 2/3. The adaptive loop is the same, with the marking fraction 0.5 and the estimator for elasticity.

![Relative errors and effectivity indices against the number of unknowns. The errors of P1 and P2 on uniform meshes follow lines of slope -0.272. On adaptive meshes P1 follows a line of slope -1/2, and P2 comes close to a line of slope -1. The effectivity indices stay almost constant, except for P2 on adaptive meshes, where the index still rises slowly.](figures/elastic_corner.svg)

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

## Adaptive refinement for the plate with a hole

After every bisection the new points on the edge of the hole are moved onto the circle, as they were under uniform refinement. The solution is smooth, so uniform refinement already has the best rate, and there is less to gain. The table compares the first meshes with more than 8000 unknowns. The rate is measured in the same way as above.

<!-- begin adaptive_hole -->

| Refinement | rate | unknowns | energy error | stress at the top | stress at the side |
|---:|---:|---:|---:|---:|---:|
| P1, uniform | 0.498 | 8320 | 1.40 % | 3.000 | -0.961 |
| P1, adaptive | 0.499 | 8509 | 1.08 % | 2.959 | -0.981 |
| P2, uniform | 0.984 | 8320 | 0.109 % | 3.002 | -0.996 |
| P2, adaptive | 1.011 | 9634 | 0.0709 % | 2.998 | -0.998 |

<!-- end adaptive_hole -->

The rates are about the same, and the energy error is smaller on the adapted meshes. The stress at a point does not always profit from them. At the top of the hole, P1 is further from 3 on the adapted mesh than on the uniform one. The indicators belong to the energy norm, and do not know which stress is of interest.

These are two of the adapted meshes, with a similar number of unknowns:

![An adapted mesh of a quarter of the plate for P1 and one for P2. In both, the smallest triangles are at the edge of the hole, mostly in its upper half. The triangles for P2 are much larger than those for P1.](figures/hole_meshes.svg)

## Other checks

- Material: in both cases, the stress agrees with Hooke's law in three dimensions ([tests/test_elasticity.py](../tests/test_elasticity.py)).
- Patch test: on a mesh with moved points, P1 reproduces a linear displacement and P2 a quadratic one up to round-off. This is tested in plane strain and in plane stress, with displacements alone, with tractions on one or three sides, and with symmetry conditions.
- Assembly and estimator: the stiffness matrix and the error indicators agree with scikit-fem up to round-off, on the same two meshes as for the [Poisson equation](poisson.md#other-checks) ([validation/test_scikit_fem.py](../validation/test_scikit_fem.py)).
