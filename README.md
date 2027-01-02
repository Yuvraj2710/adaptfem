# adaptfem

A finite element code written from scratch in Python. The goal is adaptive mesh refinement driven by an a posteriori error estimator, checked on Poisson, linear elasticity and thermo-elastic problems.

So far it solves the Poisson equation and linear elasticity in the plane with P1 and P2 elements on triangles, with Dirichlet and Neumann conditions. A steady temperature, which is a solution of the first, can cause thermal strain in the second. In all three cases the code estimates the error of a solution from its residuals, marks the triangles with the largest estimates, and refines them by newest-vertex bisection. [docs/limitations.md](docs/limitations.md) lists what the code does not do.

## Poisson equation

[docs/poisson.md](docs/poisson.md) shows the orders of convergence for a smooth solution, the error estimator, adaptive refinement for a singular solution, and where the estimator is unreliable.

## Linear elasticity

[docs/elasticity.md](docs/elasticity.md) shows the orders of convergence for a smooth displacement, a cantilever beam, a plate with a circular hole, nearly incompressible materials, the error estimator, and adaptive refinement for a singular stress and for the plate.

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

The errors of the stress are a little larger than those [without a temperature](docs/elasticity.md#convergence-for-a-smooth-displacement). This is the price for using only a part of the temperature in the stress. It does not change the orders.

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

In plane strain, $\beta$ grows without bound as Poisson's ratio $\nu$ approaches 1/2, but the exact stress of the heated cylinder stays bounded. The next table is made like the one for [elasticity without a temperature](docs/elasticity.md#nearly-incompressible-materials). It belongs to the long cylinder on the finest mesh. The hoop stress is again the one at the inner surface that is farthest from the exact value, and is divided by it.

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

- Nearly incompressible materials. The factor $\beta^2 / (\lambda + \mu)$ grows without bound as $\nu$ approaches 1/2, and the terms for elasticity are [far too large](docs/elasticity.md#error-estimator-for-elasticity) there on their own. The estimate is never too small, but these are its ratios for the same cylinder on the finest mesh:

<!-- begin thermal_incompressible_index -->

| Poisson's ratio | 0.3 | 0.49 | 0.499 | 0.4999 | 0.49999 |
|---|---:|---:|---:|---:|---:|
| P1 | 9.12 | 21.73 | 56.93 | 112.50 | 144.46 |
| P2 | 183.30 | 257.07 | 325.07 | 541.97 | 1222.30 |

<!-- end thermal_incompressible_index -->

### Adaptive refinement for a heated body

The L-shaped body with the [singular stress](docs/elasticity.md#adaptive-refinement-for-a-singular-stress) is now heated, with $\alpha = 1$. Of the two sides at the inner corner, the one along $y = 0$ has the temperature zero, and no heat flows through the one along $x = 0$. There is no heat source, and the temperature given on the other sides is that of the exact solution $T = r^{1/3} \sin(\theta / 3)$. It causes no stress, because its thermal strain is the strain of a displacement, which the body takes if it can expand freely. Adding this displacement to the one of the elastic problem leaves the exact stress as it was. [validation/test_heated_corner.py](validation/test_heated_corner.py) checks the solution.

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
