# Validation

This directory compares adaptfem with exact solutions and with other codes. Scripts write their output to `results/`. They may use the packages of the `validation` extra, which the core never imports.

```sh
python -m pip install -e ".[test,validation]"
python -m pytest validation
```

- `test_scikit_fem.py`: matrices and load vectors against scikit-fem on the same mesh
- `poisson_convergence.py`: errors of P1 and P2 for a smooth solution on a sequence of meshes
- `records.py`: reads and writes results files, and rejects a file without its seed, library versions or hardware
