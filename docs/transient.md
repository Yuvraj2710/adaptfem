# Temperature and deformation over time

With a steady temperature, [thermo-elasticity](thermoelasticity.md) is coupled one way. The temperature causes stress, but the deformation does not change the temperature. Over time the coupling goes both ways. A body that is compressed suddenly gets warmer, and one that is stretched gets colder. The heat then spreads, and this changes the stress and the deformation again.

In Biot's linear theory, the displacement $u$ and the temperature $T$ satisfy

$$-\nabla \cdot \sigma = f$$

$$\frac{\partial}{\partial t} \left( C T + T_0 \beta \nabla \cdot u \right) - \nabla \cdot (k \nabla T) = Q$$

with the stress of the steady problem:

$$\sigma = \lambda (\nabla \cdot u) I + \mu (\nabla u + \nabla u^T) - \beta T I$$

The temperature $T$ is measured from the one at which the body is free of stress, and $T_0$ is that temperature above absolute zero. $C$ is the heat capacity per volume at constant strain, $k$ the conductivity and $Q$ the heat source. The sum $C T + T_0 \beta \nabla \cdot u$ is called the heat content here. It is $T_0$ times the entropy per volume, which is equation (86) of [Pabst (2005)](https://www.irsm.cas.cz/materialy/cs_content/2005/Pabst_CS_2005_0002.pdf). Equation (81) there is the stress. The heat equation is (2.1b) of [Alfat, Kimura and Alifian M. M. (2021)](https://arxiv.org/abs/2110.08043). The sign in their equation (2.1a) does not agree with the thermal stress that they define below it. The equations above use this stress.

The theory leaves out two effects:

- Inertia. The forces are in balance at every time, so there are no waves and no vibrations.
- Large changes of the temperature. The factor $T_0$ stands for the absolute temperature, which changes with $T$.

In metals the deformation has little effect on the temperature. A sudden tensile stress of 1 GPa cools a bar of 4340 steel by about 1 K and one of 2024 aluminum by 2.8 K, according to Kelvin's formula (equation (13) and table 1 of [Burns et al. (2024)](https://doi.org/10.1080/14786435.2024.2390013)). The problems on this page have a much stronger coupling, so that its effect can be seen.

The solver is in [src/adaptfem/transient.py](../src/adaptfem/transient.py).

## Heat capacity

$C$ belongs to constant strain. Measured capacities usually belong to constant pressure. They are larger by $9 \alpha^2 K T_0$ with the bulk modulus $K$ (equation (91) of Pabst).

In plane stress, the strain normal to the plate is $(\beta T - \lambda \nabla \cdot u) / (\lambda + 2 \mu)$, with the constants of plane strain. It also belongs to the heat content. If it is eliminated, the equations keep their form. They then contain the $\beta$ of plane stress, and the capacity grows from $C$ to $C + T_0 \beta^2 / (\lambda + 2 \mu)$, again with the constants of plane strain. The function `plane_stress` makes this change, so both cases take the capacity at constant strain.

## Steps in time

Displacement and temperature use elements of the same degree, 1 (P1) or 2 (P2), on one mesh that does not change over time. Each step is one of the backward Euler method, which solves for both fields at once. The matrix depends only on the length of the step, so steps of equal length share one factorization.

Let the energy of a displacement and a temperature be

$$E(u, T) = \frac{1}{2} \int (\sigma + \beta T I) : \varepsilon(u) + \frac{1}{2} \int \frac{C}{T_0} T^2$$

Without loads and heat sources, and if all given values are zero, a step of length $\tau$ from $(u^-, T^-)$ to $(u, T)$ satisfies

$$E(u, T) + E(u - u^-, T - T^-) + \tau \int \frac{k}{T_0} \vert \nabla T \vert^2 = E(u^-, T^-)$$

The coupling does not appear, because both equations contain the same integral and it cancels. The energy can therefore only fall, whatever the length of the step. The last term on the left is what conduction takes away. The exact solution loses this too (theorem 2.4 of Alfat, Kimura and Alifian M. M.). The second term is a loss that only the method has. It makes the method stable, but the error only falls with the first power of the length of the steps.

At the first time, the loads act suddenly on the state from before. In an instant no heat can flow, so the heat content of every part of the body stays the same while displacement and temperature jump. The code computes this jump with a step of length zero. It leaves the temperature free at every point of the boundary, because a warm or cold wall needs time to have an effect too. A state in balance with its loads does not change in this step.

## Orders for a smooth solution

The error comes from the mesh and from the steps. Two solutions on the unit square show one part at a time. The traction is given on the side $y = 1$, the heat flux on the side $x = 1$, and the displacement and the temperature elsewhere. Young's modulus, the coefficient of thermal expansion, the heat capacity and the conductivity are 1, Poisson's ratio is 0.3 and $T_0 = 0.1$.

The first solution is that of the [steady problem](thermoelasticity.md) multiplied by $1 + t$. The backward Euler method reproduces what is linear in time, so its error comes from the mesh alone. It is measured at the last of three steps of different length.

The second solution is $u = e^{-t} (x^2, x y)$ and $T = e^{-t} (x^2 + x y)$. P2 reproduces quadratic functions, so the error comes from the steps alone. It is measured over the whole time $[0, 1]$ in the norm

$$\Vert (u, T) \Vert^2 = 2 \max_n E(u^n, T^n) + \int_0^1 \int \frac{k}{T_0} \vert \nabla T \vert^2$$

with the energy from above, where $n$ counts the times and $T$ is linear between them. [Ern and Meunier (2009)](https://www.numdam.org/item/10.1051/m2an:2008048.pdf) bound the error in almost the same norm (equation (2.3) there). They take the largest values of the two parts of the energy separately.

<!-- begin transient_convergence -->

Orders between the last two meshes, without an error from the steps:

|  | displacement, L2 | displacement, energy | temperature, L2 | temperature, H1 |
|---|---:|---:|---:|---:|
| P1, expected | 2 | 1 | 2 | 1 |
| P1, plane strain, structured mesh | 1.986 | 0.998 | 1.999 | 0.999 |
| P1, plane strain, perturbed mesh | 1.975 | 0.997 | 1.994 | 0.998 |
| P1, plane stress, structured mesh | 1.987 | 0.998 | 1.999 | 0.999 |
| P1, plane stress, perturbed mesh | 1.979 | 0.997 | 1.995 | 0.998 |
| P2, expected | 3 | 2 | 3 | 2 |
| P2, plane strain, structured mesh | 2.995 | 1.993 | 3.000 | 1.999 |
| P2, plane strain, perturbed mesh | 3.008 | 1.985 | 3.006 | 1.993 |
| P2, plane stress, structured mesh | 2.995 | 1.992 | 3.000 | 1.999 |
| P2, plane stress, perturbed mesh | 3.006 | 1.986 | 3.006 | 1.993 |

The same for the temperature of the first state, in plane strain:

|  | L2 | H1 |
|---|---:|---:|
| P1, structured mesh | 1.995 | 0.999 |
| P1, perturbed mesh | 1.980 | 1.003 |
| P2, structured mesh | 2.585 | 1.536 |
| P2, perturbed mesh | 2.584 | 1.539 |

Error over the whole time, without an error from the mesh:

| Steps | plane strain | order | plane stress | order |
|---:|---:|---:|---:|---:|
| 4 | 7.386e-02 |  | 8.167e-02 |  |
| 8 | 3.727e-02 | 0.987 | 4.158e-02 | 0.974 |
| 16 | 1.885e-02 | 0.983 | 2.110e-02 | 0.979 |
| 32 | 9.499e-03 | 0.989 | 1.065e-02 | 0.986 |
| 64 | 4.772e-03 | 0.993 | 5.357e-03 | 0.992 |

Seed 0, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end transient_convergence -->

The mesh gives the orders of the steady problems, for both fields and both elements. The steps give order 1.

Only the first state is less accurate for P2. There the heat content is given, so the temperature takes over the error of the divergence of $u$, which converges one order more slowly than a temperature usually does. On these meshes this costs the temperature about half an order, in both norms. One step later the order is back. P1 does not show this.

## Sudden load between rigid plates

A block with $\vert x \vert < 1$ and $\vert y \vert < 1$, in plane strain, lies between two rigid plates. From the start on, they press on it with a constant force of 2. The plates are smooth and let no heat through. The sides $x = \pm 1$ are free of traction and are kept at the temperature 0.

The sudden compression warms the whole block evenly to a temperature $T_s$. Then heat flows out through the sides. The material there cools, contracts and carries less of the load. The plates stay flat, so the center has to carry more. It is compressed further and gets still warmer before it cools at last. This is known as the Mandel-Cryer effect (section 5.2 of [Rodrigo et al. (2015)](https://arxiv.org/abs/1504.07150)). With a one-way coupling, the temperature would stay 0.

This is Mandel's problem from the theory of porous bodies that are filled with a fluid. The equations are the same, with the pressure of the fluid in place of the temperature. The exact solution is a series (section 6.2 of [Bertrand, Both and Dağlı (2026)](https://arxiv.org/abs/2603.18241)). In the notation of this page, the temperature is

$$T = 2 T_s \sum_{n = 1}^{\infty} \frac{\sin \alpha_n (\cos (\alpha_n x) - \cos \alpha_n)}{\alpha_n - \sin \alpha_n \cos \alpha_n} e^{-\alpha_n^2 c t}$$

with the constants

$$c = \frac{k}{C + T_0 \beta^2 / (\lambda + 2 \mu)}$$

$$T_s = \frac{T_0 \beta (1 - 2 \nu_s)}{2 \mu C}$$

and the positive roots $\alpha_n$ of

$$\tan \alpha_n = \frac{1 - \nu}{\nu_s - \nu} \alpha_n$$

Here $\nu_s$ is the Poisson's ratio of the block as long as no heat flows. It belongs to the same $\mu$ and to $\lambda + T_0 \beta^2 / C$ in place of $\lambda$. A test confirms with differences that the series satisfies both equations.

The code computes the quarter with $x > 0$ and $y > 0$. It has no rigid bodies, so the plate gets its exact displacement, as in the cited paper. The force that the plate needs for this shows an error of its own. Young's modulus, the coefficient of thermal expansion, the heat capacity and the conductivity are 1, and Poisson's ratio is 0.3. The coupling number $T_0 \beta^2 / (C (\lambda + 2 \mu))$ determines $T_0$. All steps of a run are equally long, up to $c t = 0.4$. From one row of the first table to the next, the mesh size is halved and the steps become four times shorter. The orders are those in the length of the steps.

![Temperature at the center over time and along the block, exact and computed](figures/sudden_load.svg)

The lines are exact, and the points belong to P2 on the finest mesh. The right panel shows the coupling number 0.5.

<!-- begin sudden_load -->

Largest errors after the start for the coupling number 0.5:

|  | steps | temperature at the center | order | force on the plate | order |
|---|---:|---:|---:|---:|---:|
| P1, 8 by 8 squares | 20 | 1.45% |  | 0.173% |  |
| P1, 16 by 16 squares | 80 | 0.388% | 0.951 | 0.0878% | 0.490 |
| P1, 32 by 32 squares | 320 | 0.103% | 0.958 | 0.0442% | 0.495 |
| P2, 4 by 4 squares | 20 | 1.47% |  | 0.204% |  |
| P2, 8 by 8 squares | 80 | 0.432% | 0.884 | 0.103% | 0.494 |
| P2, 16 by 16 squares | 320 | 0.114% | 0.961 | 0.0517% | 0.497 |

Largest temperature at the center:

| Coupling number | 0.05 | 0.5 | 5 |
|---|---:|---:|---:|
| exact, divided by $T_s$ | 1.0036 | 1.0272 | 1.0651 |
| P1, divided by $T_s$ | 1.0035 | 1.0268 | 1.0645 |
| P2, divided by $T_s$ | 1.0034 | 1.0266 | 1.0640 |
| exact, at $c t$ | 0.0340 | 0.0488 | 0.0609 |
| P1, at $c t$ | 0.0325 | 0.0488 | 0.0612 |
| P2, at $c t$ | 0.0312 | 0.0475 | 0.0600 |

No random numbers, Python 3.15.2, NumPy 2.6.0, SciPy 1.18.1, Apple M3.

<!-- end sudden_load -->

The state right after the sudden load is exact up to round-off. From then on, the error at the center falls almost in proportion to the length of the steps. P2 is not more accurate than P1 here, because its error comes almost only from the steps. On a mesh with half the mesh size it stays nearly the same. The error of the force is largest in the first step, in which the sides cool suddenly, and only falls with the square root of the length of the steps.

## Error estimator for the mesh and the steps

The error comes from the mesh and from the steps. The estimator gives an indicator to every triangle and to every step, so that each part can be made smaller where it arises. Together, they bound the error over the whole time up to a constant, in the norm of the [smooth problems](#orders-for-a-smooth-solution).

The approach is that of [Ern and Meunier (2009)](https://www.numdam.org/item/10.1051/m2an:2008048.pdf), theorem 4.1. Two things are different. The error of the steps is measured by an auxiliary problem, which is an idea from section II.4.8 of R. Verfürth's lecture notes [Adaptive Finite Element Methods](https://www.ruhr-uni-bochum.de/num1/files/lectures/AdaptiveFEM.pdf). And the temperature of a wall may jump at the start. This combination was not found in the literature, so the bound is derived here.

The computed fields, the loads, the heat sources and the given values are taken as linear between the times $t_0, \ldots, t_N$. Let $e_u$ and $e_T$ be the errors of the displacement and of the temperature. The computed fields do not satisfy the two equations exactly. Let $R_u(v)$ be what is missing in the balance of forces, multiplied by a displacement $v$ and integrated over the body. Let $R_T(q)$ be the same for the heat equation with a temperature $q$, divided by $T_0$.

1. *Energy.* The errors satisfy the two equations with the residuals as loads and heat sources. The first one is multiplied by the rate of $e_u$ and the second one by $e_T$. In the sum the coupling cancels, as in the energy balance [above](#steps-in-time):

$$E(e_u, e_T) \Big\vert_0^t + \int_0^t \int \frac{k}{T_0} \vert \nabla e_T \vert^2 = \int_0^t \left( R_u(\partial_t e_u) + R_T(e_T) \right)$$

2. *Stress.* The energy does not bound the rate of $e_u$, so the term with $R_u$ is integrated by parts over time. $R_u$ is linear in every step. What remains is at most the largest energy norm of $e_u$ times twice the sum $S$ of the sizes $s_n$, where $s_0$ belongs to $R_u$ at the first time and $s_n$ to its change in step $n$. Each of them is bounded by the estimator for [elasticity](elasticity.md#error-estimator-for-elasticity) with the changes of the fields and of the loads. The stress contains the whole temperature here, and not only a part of it as in the steady problem. Its divergence therefore contains $-\beta \nabla T$.

3. *Heat, part of the mesh.* At the end of every step, $R_T(q)$ is zero for all functions $q$ of the finite element space that are zero on the walls, which are the sides with a given temperature. The error $e_T$ is split into such a function $q_h$ and a rest. For the rest, $R_T$ leads to the usual terms in the triangles and along their edges, as for the [Poisson equation](poisson.md#error-estimator). They are needed at both ends of the step, because $R_T$ changes linearly in between.

4. *Heat, part of the steps.* For $q_h$, the residual falls linearly from a value $G_n(q_h)$ at the start of the step to zero at its end. Without a given flux it starts from

$$G_n(q) = \frac{1}{T_0} \int \left( (Q^{n - 1} - Q^n) q - k \nabla (T^{n - 1} - T^n) \cdot \nabla q \right)$$

After the first step, this is how much the rate of the heat content changes from one step to the next. It is zero for a solution that is linear in time. The size $\Vert G_n \Vert$ is the largest value of $G_n(q)$ for functions $q$ of this kind with

$$\int \frac{C}{(t_N - t_0) T_0} q^2 + \int \frac{k}{T_0} \vert \nabla q \vert^2 = 1$$

It follows from one linear system for every step, always with the same matrix. If $q$ is $e_T$, the integral of the left side over time is at most the square of the norm of the error, with the largest energy at any time and not only at the times $t_n$. The bound holds for this norm too.

5. *Walls.* If the temperature of a wall jumps at the start, the computed temperature is wrong there during the first step. In this step, $T^0$ is then replaced by $T^0 + W$, where $W$ has the missing values at the walls. This changes the error, and adds to the bound

$$\left( 1 + \frac{T_0 \beta^2}{C (\lambda + \mu)} \right) \int \frac{C}{T_0} W^2 + \frac{\tau_1}{3} \int \frac{k}{T_0} \vert \nabla W \vert^2$$

with the length $\tau_1$ of the first step. The code tries two functions. One is zero at all nodes away from the walls, and the other one is the whole change $T^1 - T^0$ in this step. The one with the smaller estimate counts.

6. *Start.* The error of the first state is bounded by $s_0$ and by the heat content $D$ that this state has gained from the state before. It should be zero, but it is only zero on average, which means after a multiplication by any function of the space and an integration.

The squared indicators of a triangle $K$ and of a step $n$ with the length $\tau_n$ are

$$\eta_K^2 = S \sum_{n = 0}^N \frac{\eta_{n, K}^2}{s_n} + \sum_{n = 1}^N \frac{\tau_n}{2} \left( \rho_{n, K}^2(t_{n - 1}) + \rho_{n, K}^2(t_n) \right) + \frac{1}{C T_0} \Vert D \Vert_K^2$$

$$\theta_n^2 = \frac{\tau_n}{3} \Vert G_n \Vert^2$$

Here $\eta_{n, K}^2$ is the indicator for elasticity whose sum over all triangles is $s_n^2$. The indicator of the heat equation is $\rho_{n, K}^2$. It consists of the first three terms for the Poisson equation, divided by $k T_0$, and of the last one, multiplied by $k / T_0$. The expression with $W$ is added to $\theta_1^2$.

The constant in the bound depends on the angles of the triangles and on the domain, but not on the material, on the strength of the coupling or on the length of the steps. Three things are left out. The first is how far loads, heat sources and given values are from being linear within a step. For smooth data this part of the error falls with the square of the length of the steps, and the others fall with its first power. The second is the error of the state before. The third is the $L^2$ norm of the difference between the given temperature and its interpolation at the nodes. Only the derivative along the edge counts, which is larger on a fine mesh.

Ern and Meunier use $\tau_n / 3$ times the integral of $k / T_0 \vert \nabla (T^n - T^{n - 1}) \vert^2$ for the steps (equation (4.10) there). Without heat sources and fluxes, $\theta_n^2$ is never larger. Their bound also holds for the error of a temperature that is constant in every step. This error is larger, and it is not zero for a solution that changes linearly.

The tables show the estimate for the two smooth problems, on the mesh with moved points and its refinements. The second table belongs to plane strain.

<!-- begin transient_index -->

The whole estimate divided by the error, if the error comes from the mesh:

|  | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |
|---|---:|---:|---:|---:|
| Growing solution, plane strain | 5.80 | 5.87 | 11.32 | 12.65 |
| Growing solution, plane stress | 5.50 | 5.59 | 10.70 | 11.05 |
| Growing solution, plane strain, without the first step | 5.82 | 5.89 | 11.22 | 11.23 |
| Growing solution, plane stress, without the first step | 5.51 | 5.61 | 10.70 | 10.70 |

Each part divided by the error, if the error comes from the steps:

| Steps | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Part of the steps | 1.02 | 1.08 | 1.10 | 1.11 | 1.11 |
| Part of the mesh of 4 by 4 squares | 1.83 | 1.91 | 1.95 | 1.97 | 1.98 |
| Part of the mesh of 8 by 8 squares | 0.92 | 0.96 | 0.98 | 0.99 | 1.00 |
| Part of the mesh of 16 by 16 squares | 0.46 | 0.48 | 0.49 | 0.50 | 0.50 |
| Part of the steps, by Ern and Meunier | 6.97 | 6.94 | 6.88 | 6.83 | 6.80 |

<!-- end transient_index -->

In the first problem, the ratios are about as large as those for the [steady problems](elasticity.md#error-estimator-for-elasticity). For P2 they rise slowly, because the less accurate temperature of the first state counts here. Without the first step they stay the same. In the second problem, the part of the steps is close to the true error. The part of the mesh is not zero, although the mesh causes no error there. Within a step the residual is not zero, and it is multiplied by the size of the triangles. The ratio falls with this size, but not with the length of the steps.

The two parts exceed the errors that they stand for by very different factors. This matters when they are compared with each other to decide whether the mesh or the steps should be refined.

## Other checks

- Patch test: on a mesh with moved points and with steps of different length, P1 reproduces a linear displacement and temperature, and P2 quadratic ones, up to round-off. Both change linearly in time. Forces, tractions, heat sources and fluxes are not zero, in plane strain and in plane stress ([tests/test_transient.py](../tests/test_transient.py)).
- Sudden load: the first state after a sudden pull agrees with Hooke's law and with the balance of the heat content in three dimensions. In plane stress this is Kelvin's formula.
- Comparison: displacement and temperature agree with [scikit-fem](https://github.com/kinnala/scikit-fem) on the same mesh up to round-off, after steps of different length under loads, heat sources and given values that change over time. scikit-fem uses the laws in three dimensions and also solves for the strain normal to the plane, which confirms the change of the capacity in plane stress ([validation/test_scikit_fem.py](../validation/test_scikit_fem.py)).
- Estimator: it is zero up to round-off for the solutions of the patch test. Three small cases are worked out by hand: a heat source that grows, a wall whose temperature jumps, and a force that changes back and forth. Both parts do not depend on the units ([tests/test_estimator.py](../tests/test_estimator.py)). For random displacements and temperatures with loads, sources and given values that change over time, they agree with scikit-fem up to round-off.
- Energy: the balance above holds up to round-off, for steps from 0.001 to 50.
- Steady state: after a very long step under constant loads, temperature and displacement are those of the [one-way coupling](thermoelasticity.md).
- Units: the results are the same in scaled units and in SI units, in which the entries of the matrix differ by many orders of magnitude.
