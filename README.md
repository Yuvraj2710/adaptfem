# adaptfem

A finite element code written from scratch in Python. The goal is adaptive mesh refinement driven by an a posteriori error estimator, checked on Poisson, linear elasticity and thermo-elastic problems.

Only the package skeleton exists so far. There is no solver, and there are no results.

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

Two optional extras, `plot` (Matplotlib) and `validation` (scikit-fem), are never imported by the core.

## Layout

- `src/adaptfem/`: the core
- `tests/`: tests that need only the core
- `validation/`: comparisons with exact solutions and with other codes
- `results/`: files written by the scripts in `validation/`
- `docs/`: what the code does not do

## License

MIT
