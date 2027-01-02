# Limitations

What the code does not do. This list is updated with every stage.

- The equations are Poisson's with a constant coefficient of 1, and linear elasticity in the plane for a single isotropic material, also with thermal strain. There are no Robin or periodic conditions, so heat transfer to a fluid at a surface cannot be described.
- Thermo-elasticity is steady and coupled one way. The deformation does not change the temperature, nothing depends on time, and the constants of the material do not depend on the temperature.
- Temperature and displacement are computed on the same mesh and with the same degree.
- In plane strain the code does not return the stress normal to the plane. In a heated body this can be the largest stress.
- Where the temperature varies, P1 finds a false stress even in a body that is free to expand. There are [measured values](thermoelasticity.md#false-stress-of-p1-in-free-expansion) for a square. P2 finds none if the temperature is linear.
- The estimate for the thermal stress also contains the error of the gradient of the temperature, on which the stress does not depend. It can therefore be far larger than the error of the stress, for example for [P2 at a curved boundary](thermoelasticity.md#error-estimator-for-the-thermal-stress) or in [free expansion](thermoelasticity.md#adaptive-refinement-for-a-heated-body).
- A displacement or traction can be prescribed along x and along y, but not normal to an inclined edge.
- Elements are triangles with straight edges and degree 1 or 2. A curved boundary can only be approximated by straight edges. The code does not know the curve, so new points have to be moved onto it after every refinement. Otherwise the results approach the solution for a polygon, whose stress can be [unbounded at the corners](elasticity.md#plate-with-a-circular-hole).
- On a curved boundary, the straight edges cost P2 a part of its orders for the temperature and the displacement, but not for the stress. There are [measured values](thermoelasticity.md#hollow-cylinder-with-a-warm-inside) for a hollow cylinder.
- P1 is far too stiff in bending unless the triangles are short compared with the depth of the body (shear locking). There are [measured values](elasticity.md#cantilever-beam-and-shear-locking) for a beam. There is no element with reduced integration or extra strains against it. P2 does not have this problem.
- In plane strain with Poisson's ratio close to 1/2, P1 locks and its stress is not usable. P2 converges more slowly, and its stress is only usable at the centers of the triangles. There are measured values [without](elasticity.md#nearly-incompressible-materials) and [with a temperature](thermoelasticity.md#thermal-stress-of-nearly-incompressible-materials). There are no mixed elements. Plane stress is not affected.
- Dirichlet values are interpolated at the nodes.
- Loads are integrated by a quadrature rule that is exact for sources of degree k + 2 on elements of degree k. A source with a singularity or a jump inside a triangle is integrated less accurately. A source that is narrower than the distance between the quadrature points can be missed altogether, and the error estimator can miss it too. The same holds for Dirichlet values, which the solver sees only at the nodes and the estimator only at a few points of each edge.
- Errors against an exact solution are integrated by a rule for smooth functions. One singular point can be named, and has to be a vertex of the mesh. Near any other singularity the error is integrated less accurately.
- The error estimators bound the H1 seminorm of the error, or the energy norm in elasticity, up to a factor that is not known. They do not estimate the error itself, and they say nothing about the L2 norm or about the stress at a point.
- In plane strain with Poisson's ratio close to 1/2, the estimate is far too large, both [without](elasticity.md#error-estimator-for-elasticity) and [with a temperature](thermoelasticity.md#error-estimator-for-the-thermal-stress).
- An estimator does not see the error that comes from replacing a curved boundary by straight edges.
- The factor between estimate and error depends on the angles of the triangles. On strongly stretched triangles the estimate can be too small for P1, and far too large for P1 and P2.
- Only the sum over the whole domain bounds the error. In a part of the domain the indicators can be much smaller than the error there, if a singularity elsewhere causes it. There are [measured values](poisson.md#where-the-estimator-is-unreliable) for this and the case before it.
- The adaptive loop only refines. It cannot coarsen a mesh or raise the degree of its elements, and it moves points only if it is given a function that does so.
- The marking fraction of the adaptive loop is fixed by the user. With the default of 0.5, P2 can stay below its best rate for a long time. There are [measured values](elasticity.md#adaptive-refinement-for-a-singular-stress) for three fractions.
- Bisection cuts the edge opposite the first vertex of a triangle. In a mesh made by hand this should be the longest edge, otherwise the angles get smaller than necessary. The order is not checked.
- A mesh comes from arrays of points and triangles, or from the generators for rectangles and the L-shaped domain. There is no reader for mesh files. A mesh with hanging nodes is not rejected, and its unmatched edges count as boundary.
- Linear systems are solved by a sparse direct solver, whose time and memory limit the size of the problem.
