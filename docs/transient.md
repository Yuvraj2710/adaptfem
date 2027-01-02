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

## Other checks

- Patch test: on a mesh with moved points and with steps of different length, P1 reproduces a linear displacement and temperature, and P2 quadratic ones, up to round-off. Both change linearly in time. Forces, tractions, heat sources and fluxes are not zero, in plane strain and in plane stress ([tests/test_transient.py](../tests/test_transient.py)).
- Sudden load: the first state after a sudden pull agrees with Hooke's law and with the balance of the heat content in three dimensions. In plane stress this is Kelvin's formula.
- Energy: the balance above holds up to round-off, for steps from 0.001 to 50.
- Steady state: after a very long step under constant loads, temperature and displacement are those of the [one-way coupling](thermoelasticity.md).
- Units: the results are the same in scaled units and in SI units, in which the entries of the matrix differ by many orders of magnitude.
