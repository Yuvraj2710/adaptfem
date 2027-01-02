# Results

Every data file in this directory is written by a script in `validation/`, never by hand. Each one records the seed, the library versions and the hardware it was produced with. The seed is null where nothing is random.

- `poisson_convergence.json`: true and estimated errors of P1 and P2 for a smooth solution of the Poisson equation, written by `validation/poisson_convergence.py`
- `corner_singularity.json`: true and estimated errors of P1 and P2 on uniform and adaptive meshes of the L-shaped domain, written by `validation/corner_singularity.py`
- `corner_meshes.json`: two of the adapted meshes, written by the same script
- `estimator_limits.json`: true and estimated errors where the estimator is unreliable, written by `validation/estimator_limits.py`
- `elasticity_convergence.json`: true and estimated errors of P1 and P2 for a smooth displacement in plane strain and plane stress, written by `validation/elasticity_convergence.py`
- `cantilever.json`: deflections and errors of a cantilever beam, written by `validation/cantilever.py`
- `incompressible.json`: true and estimated errors of the displacement, and errors of the stress, for values of Poisson's ratio up to 0.49999, written by `validation/incompressible.py`
- `plate_with_hole.json`: true and estimated errors of a plate with a circular hole and the stresses at its edge, on uniform and adaptive meshes, written by `validation/plate_with_hole.py`
- `hole_meshes.json`: two of the adapted meshes, written by the same script
- `elastic_corner.json`: true and estimated errors of P1 and P2 for elasticity on uniform and adaptive meshes of the L-shaped domain, written by `validation/elastic_corner.py`
- `thermoelastic_convergence.json`: true and estimated errors of P1 and P2 for a smooth displacement at a smooth temperature in plane strain and plane stress, written by `validation/thermoelastic_convergence.py`
- `free_expansion.json`: the stress that P1 and P2 find in a body that expands freely, written by `validation/free_expansion.py`
- `hollow_cylinder.json`: errors of temperature, displacement and stress of a hollow cylinder and of a thin disk that are warmer inside than outside, the estimated error of the stress, and the stresses at their surfaces, written by `validation/hollow_cylinder.py`
- `thermal_incompressible.json`: true and estimated errors of the stress of the heated cylinder in plane strain for values of Poisson's ratio up to 0.49999, written by `validation/thermal_incompressible.py`
- `heated_corner.json`: true and estimated errors of stress and temperature for P1 and P2 on uniform and adaptive meshes of a heated L-shaped body, written by `validation/heated_corner.py`
- `transient_convergence.json`: errors of P1 and P2 for a smooth displacement and temperature that change over time, and their estimates, for meshes and steps of decreasing size, written by `validation/transient_convergence.py`
- `sudden_load.json`: errors of the temperature and of the force for a block that is squeezed suddenly between rigid plates, and exact and computed temperatures over time and along the block, written by `validation/sudden_load.py`
