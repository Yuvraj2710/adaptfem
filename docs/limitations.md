# Limitations

What the code does not do. This list is updated with every stage.

- The only equation is Poisson's, with a constant coefficient of 1. There are no Robin or periodic conditions.
- Elements are triangles with straight edges and degree 1 or 2. A curved boundary can only be approximated by straight edges.
- Dirichlet values are interpolated at the nodes.
- Loads are integrated by a quadrature rule that is exact for sources of degree k + 2 on elements of degree k. A source with a singularity or a jump inside a triangle is integrated less accurately.
- Refinement is uniform. There is no error estimator yet.
- A mesh comes from arrays of points and triangles, or from the generator for the unit square. There is no reader for mesh files. A mesh with hanging nodes is not rejected, and its unmatched edges count as boundary.
- Linear systems are solved by a sparse direct solver, whose time and memory limit the size of the problem.
