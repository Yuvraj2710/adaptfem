# Validation

This directory compares adaptfem with exact solutions and with scikit-fem. Scripts write their output to `results/`. They may use the packages of the `plot` and `validation` extras, which the core never imports.

```sh
python -m pip install -e ".[test,plot,validation]"
python -m pytest validation
```

- `test_scikit_fem.py`: matrices, load vectors, error indicators, a complete thermo-elastic solution and coupled steps in time against scikit-fem on the same mesh
- `poisson_convergence.py`: true and estimated errors of P1 and P2 for a smooth solution on a sequence of meshes
- `corner_singularity.py`: true and estimated errors on uniform and adaptive meshes of the L-shaped domain, where the gradient of the solution is unbounded at the corner
- `estimator_limits.py`: cases in which the estimated error is too small or far too large
- `elasticity_convergence.py`: true and estimated errors of P1 and P2 for a smooth displacement in plane strain and plane stress on a sequence of meshes
- `cantilever.py`: the deflection of a cantilever beam against beam theory and the exact solution, for slender beams and under refinement
- `plate_with_hole.py`: the stress around a circular hole against the exact solution, with true and estimated errors on uniform and adaptive meshes
- `incompressible.py`: true and estimated errors of the displacement, and errors of the stress, as Poisson's ratio approaches 1/2
- `elastic_corner.py`: true and estimated errors on uniform and adaptive meshes of the L-shaped domain, where the stress is unbounded at the corner, for three marking fractions
- `thermoelastic_convergence.py`: true and estimated errors of P1 and P2 for a smooth displacement at a smooth temperature, which is computed first, in plane strain and plane stress on a sequence of meshes
- `free_expansion.py`: the false stress of P1 in a body that expands freely, and the stress of P2, which is zero
- `hollow_cylinder.py`: temperature, displacement and stress of a hollow cylinder and of a thin disk that are warmer inside than outside, against the exact solution, and the estimated error of the stress
- `thermal_incompressible.py`: the stress of the heated cylinder and its estimated error as Poisson's ratio approaches 1/2, with the whole temperature and with the part of it that the code uses
- `heated_corner.py`: true and estimated errors on uniform and adaptive meshes of a heated L-shaped body, where the stress and the gradient of the temperature are unbounded at the corner, and the same with other factors for the error of the temperature in the estimate
- `transient_convergence.py`: errors of P1 and P2 for a smooth displacement and temperature that change over time, and their estimates, on a sequence of meshes and for shorter and shorter steps
- `sudden_load.py`: the temperature of a block that is squeezed suddenly between rigid plates, and the force on the plates, against the exact solution for three strengths of the coupling
- `refinement.py`: runs with uniform or adaptive refinement, and the rate at which their errors fall
- `space_time.py`: the error of a displacement and a temperature over the whole time
- `differences.py`: derivatives by differences, with which the tests check exact solutions
- `records.py`: reads and writes results files, and rejects a file without its seed, library versions or hardware
- `report.py`: writes the tables and figures of the main README and of the pages in `docs/` from the files in `results/`
- `report_tables.py` and `report_figures.py`: make these tables and figures

The tests repeat the studies, compare them with the stored results, and check that all tables and figures are up to date. These commands repeat the studies, store their numbers in `results/`, and then write the tables and figures:

```sh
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
python validation/transient_convergence.py
python validation/sudden_load.py
python validation/report.py
```
