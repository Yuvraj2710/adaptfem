# adaptfem

A finite element code written from scratch in Python, with adaptive mesh refinement driven by an a posteriori error estimator. It uses P1 and P2 elements on triangles, and covers the Poisson equation, linear elasticity in plane strain and plane stress, and the thermal stress caused by a steady temperature. The mesh, the assembly, the error estimator and the refinement are its own. The core depends only on NumPy and SciPy.

The results are compared with exact solutions, and the matrices and error indicators with [scikit-fem](https://github.com/kinnala/scikit-fem). All tables and figures are generated from the files in [results/](results/), and the tests repeat the studies behind them. [docs/limitations.md](docs/limitations.md) lists what the code does not do and where its results are poor.

## Results

This is a summary. Three pages describe the test problems, name the sources of the exact solutions, and show all measurements: [Poisson equation](docs/poisson.md), [linear elasticity](docs/elasticity.md) and [thermo-elasticity](docs/thermoelasticity.md).

### Orders for smooth solutions

These are the orders between the last two meshes, which have randomly moved points. The elastic problems are in plane strain. In the table, L2 stands for the $L^2$ norm of the error and energy for its energy norm, which measures the error of the stress. For the Poisson equation the energy norm is the $H^1$ seminorm.

<!-- begin smooth_summary -->

|  | P1, L2 | P1, energy | P2, L2 | P2, energy |
|---|---:|---:|---:|---:|
| Expected | 2 | 1 | 3 | 2 |
| Poisson equation | 2.000 | 1.000 | 3.002 | 1.998 |
| Elasticity | 1.991 | 0.999 | 3.005 | 1.992 |
| Thermo-elasticity | 1.992 | 0.999 | 3.005 | 1.993 |

<!-- end smooth_summary -->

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
