# Limitations

What the code does not do. This list is updated with every stage.

- The only equation is Poisson's, with a constant coefficient of 1. There are no Robin or periodic conditions.
- Elements are triangles with straight edges and degree 1 or 2. A curved boundary can only be approximated by straight edges.
- Dirichlet values are interpolated at the nodes.
- Loads are integrated by a quadrature rule that is exact for sources of degree k + 2 on elements of degree k. A source with a singularity or a jump inside a triangle is integrated less accurately. A source that is narrower than the distance between the quadrature points can be missed altogether, and the error estimator can miss it too.
- Errors against an exact solution are integrated by a rule for smooth functions. One singular point can be named, and has to be a vertex of the mesh. Near any other singularity the error is integrated less accurately.
- The error estimator bounds the H1 seminorm of the error up to a factor that is not known. It is not an estimate of the error itself, and it says nothing about the L2 norm.
- The estimator does not include the error from interpolating Dirichlet values. On a mesh that does not resolve them it can be zero while the error is large.
- The factor between estimate and error depends on the angles of the triangles. On strongly stretched triangles the estimate can be too small for P1, and far too large for P1 and P2.
- Only the sum over the whole domain bounds the error. In a part of the domain the indicators can be much smaller than the error there, if a singularity elsewhere causes it. The README shows [measured values](../README.md#where-the-estimator-is-unreliable) for this and the two cases before it.
- The adaptive loop only refines. It cannot coarsen a mesh, move its points or raise the degree of its elements.
- Bisection cuts the edge opposite the first vertex of a triangle. In a mesh made by hand this should be the longest edge, otherwise the angles get smaller than necessary. The order is not checked.
- A mesh comes from arrays of points and triangles, or from the generators for the unit square and the L-shaped domain. There is no reader for mesh files. A mesh with hanging nodes is not rejected, and its unmatched edges count as boundary.
- Linear systems are solved by a sparse direct solver, whose time and memory limit the size of the problem.
