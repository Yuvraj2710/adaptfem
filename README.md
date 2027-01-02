# adaptfem

A finite element code written from scratch in Python. The goal is adaptive mesh refinement driven by an a posteriori error estimator, checked on Poisson, linear elasticity and thermo-elastic problems.

So far it solves the Poisson equation and linear elasticity in the plane with P1 and P2 elements on triangles, with Dirichlet and Neumann conditions. A steady temperature, which is a solution of the first, can cause thermal strain in the second. In all three cases the code estimates the error of a solution from its residuals, marks the triangles with the largest estimates, and refines them by newest-vertex bisection. [docs/limitations.md](docs/limitations.md) lists what the code does not do.

## Poisson equation

[docs/poisson.md](docs/poisson.md) shows the orders of convergence for a smooth solution, the error estimator, adaptive refinement for a singular solution, and where the estimator is unreliable.

## Linear elasticity

[docs/elasticity.md](docs/elasticity.md) shows the orders of convergence for a smooth displacement, a cantilever beam, a plate with a circular hole, nearly incompressible materials, the error estimator, and adaptive refinement for a singular stress and for the plate.

## Thermo-elasticity

[docs/thermoelasticity.md](docs/thermoelasticity.md) shows the orders of convergence for a smooth temperature and displacement, a body that expands freely, a hollow cylinder with a warm inside, nearly incompressible materials, the derivation of the error estimator, and adaptive refinement for a heated body.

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

Two optional extras, `plot` (Matplotlib) and `validation` (scikit-fem), are never imported by the core. With them, the studies can be repeated and compared with the stored results:

```sh
python -m pip install -e ".[test,plot,validation]"
python -m pytest validation
```

These tests also check the measured orders and rates, and that the tables and figures belong to the stored results. They run in CI as well. [validation/README.md](validation/README.md) lists the scripts that write the results, the tables and the figures.

## Layout

- `src/adaptfem/`: the core
- `tests/`: tests that need only the core
- `validation/`: comparisons with exact solutions and with other codes
- `results/`: files written by the scripts in `validation/`
- `docs/`: the studies with their tables and figures, and what the code does not do

## License

MIT
