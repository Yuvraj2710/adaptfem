# Limitations

What the code does not do, where its results are poor, and what has not been checked.

## Equations, materials and loads

- All problems are in the plane. There are no three-dimensional or axisymmetric bodies, and no beams, shells or plates in bending.
- Everything is linear. There are no large deformations, no plasticity or creep, and no contact.
- Only the temperature and the deformation of a heated body can change over time. Inertia is neglected, so there are no waves and no vibrations.
- The Poisson equation has the coefficient 1. An elastic body consists of a single isotropic material, whose constants do not depend on the temperature.
- In steady problems the deformation does not change the temperature. Over time it does, but only in the [linear theory](transient.md), which holds for small changes of the temperature.
- There are no Robin or periodic conditions, so neither heat transfer to a fluid at a surface nor an elastic support can be described.
- A problem is rejected if its solution is not unique because too few values are given on the boundary, even if its sources or forces are in balance.
- On every boundary edge the displacement or the traction is given, separately along x and along y. A support that slides along an inclined edge cannot be described, and a pressure on such an edge has to be given by its two components.
- Forces act on areas and along edges. A force at a single point can only be added to the load vector by hand, and the error estimator does not know it.
- In plane strain the body cannot stretch normal to the plane, and the code does not return the stress that prevents this. In a heated body it can be the largest stress. A long body that is free to stretch evenly (generalized plane strain) cannot be computed.

## Elements

- Elements are triangles with straight edges and degree 1 or 2. There are no quadrilaterals, no elements with reduced integration or extra strains, and no mixed elements.
- P1 is far too stiff in bending unless the triangles are short compared with the depth of the body (shear locking). There are [measured values](elasticity.md#cantilever-beam-and-shear-locking) for a beam. P2 does not have this problem.
- In plane strain with Poisson's ratio close to 1/2, P1 locks and its stress is not usable. P2 converges more slowly, and its stress is only usable at the centers of the triangles. There are measured values [without](elasticity.md#nearly-incompressible-materials) and [with a temperature](thermoelasticity.md#thermal-stress-of-nearly-incompressible-materials). Plane stress is not affected.
- Where the temperature varies, P1 finds a false stress even in a body that is free to expand. There are [measured values](thermoelasticity.md#false-stress-of-p1-in-free-expansion) for a square. P2 finds none if the temperature is linear.
- Temperature and displacement are computed on the same mesh and with the same degree.
- A curved boundary is replaced by straight edges. The code does not know the curve, so new points have to be moved onto it after every refinement. Otherwise the results approach the solution for a polygon, whose stress can be [unbounded at the corners](elasticity.md#plate-with-a-circular-hole).
- On a curved boundary, the straight edges cost P2 a part of its orders for the temperature and the displacement, but not for the stress. There are [measured values](thermoelasticity.md#hollow-cylinder-with-a-warm-inside) for a hollow cylinder.
- Dirichlet values are interpolated at the nodes.
- Loads are integrated by a quadrature rule that is exact for sources of degree k + 2 on elements of degree k. A source with a singularity or a jump inside a triangle is integrated less accurately. A source that is narrower than the distance between the quadrature points can be missed altogether, and the error estimator can miss it too. The same holds for Dirichlet values, which the solver sees only at the nodes and the estimator only at a few points of each edge.

## Error estimators

- The estimators bound the H1 seminorm of the error, or the energy norm in elasticity, up to a factor that is not known. They do not estimate the error itself, and they say nothing about the L2 norm, the stress at a point or any other single result.
- The factor depends on the angles of the triangles. On strongly stretched triangles the estimate can be too small for P1, and far too large for P1 and P2.
- Only the sum over the whole domain bounds the error. In a part of the domain the indicators can be much smaller than the error there, if a singularity elsewhere causes it. There are [measured values](poisson.md#where-the-estimator-is-unreliable) for this and the case before it.
- In plane strain with Poisson's ratio close to 1/2, the estimate is far too large, both [without](elasticity.md#error-estimator-for-elasticity) and [with a temperature](thermoelasticity.md#error-estimator-for-the-thermal-stress).
- The estimate for the thermal stress also contains the error of the gradient of the temperature, on which the stress does not depend. It can therefore be far larger than the error of the stress, for example for [P2 at a curved boundary](thermoelasticity.md#error-estimator-for-the-thermal-stress) or in [free expansion](thermoelasticity.md#adaptive-refinement-for-a-heated-body).
- An estimator does not see the error that comes from replacing a curved boundary by straight edges.

## Adaptive refinement

- The loop only refines. It cannot coarsen a mesh or raise the degree of its elements, and it moves points only if it is given a function that does so.
- The marking fraction is fixed by the user. With the default of 0.5, P2 can stay below its best rate for a long time. There are [measured values](elasticity.md#adaptive-refinement-for-a-singular-stress) for three fractions.
- Bisection cuts the edge opposite the first vertex of a triangle. In a mesh made by hand this should be the longest edge, otherwise the angles get smaller than necessary. The order is not checked.

## Meshes, solver and output

- A mesh comes from arrays of points and triangles, or from the functions for grids of rectangles and for the L-shaped domain. There is no reader for mesh files.
- A mesh with hanging nodes is not rejected, and its unmatched edges count as boundary.
- Linear systems are solved by a sparse direct solver, whose time and memory limit the size of the problem.
- The results are nodal values, and stresses at points of each triangle. There are no reaction forces, no smoothed or equivalent stresses, and no output files for other programs.
- Errors against an exact solution are integrated by a rule for smooth functions. One singular point can be named, and has to be a vertex of the mesh. Near any other singularity the error is integrated less accurately.

## What has not been checked

- The only other code in the comparisons is scikit-fem. Matrices, load vectors, error indicators and a complete thermo-elastic problem agree on two given meshes. Nothing was compared with FEniCSx or with a commercial code.
- The marking, the bisection and the rates of adaptive refinement are checked against theory, but no test compares them with another code.
- The upper bound for the error of the thermal stress is [derived here](thermoelasticity.md#error-estimator-for-the-thermal-stress) and was not found in the literature. How far the estimate lies above the error is only measured.
- All orders, rates and effectivity indices are measured for a few solutions and on a finite number of meshes. They agree with the theory, but do not prove it.
- Running times and the use of memory have not been measured.
