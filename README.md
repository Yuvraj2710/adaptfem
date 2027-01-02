# adaptfem

A finite element code written from scratch in Python, with adaptive mesh refinement driven by an a posteriori error estimator. It uses P1 and P2 elements on triangles, and covers the Poisson equation, linear elasticity in plane strain and plane stress, the thermal stress caused by a steady temperature, and temperature and deformation that act on each other over time. The mesh, the assembly, the error estimator and the refinement are its own. The core depends only on NumPy and SciPy.

The results are compared with exact solutions, and the matrices and error indicators with [scikit-fem](https://github.com/kinnala/scikit-fem). All tables and figures are generated from the files in [results/](results/), and the tests repeat the studies behind them. [docs/limitations.md](docs/limitations.md) lists what the code does not do and where its results are poor.

## Results

This is a summary. Four pages describe the test problems, name the sources of the exact solutions, and show all measurements: [Poisson equation](docs/poisson.md), [linear elasticity](docs/elasticity.md), [thermo-elasticity](docs/thermoelasticity.md) and [temperature and deformation over time](docs/transient.md).

### Orders for smooth solutions

These are the orders between the last two meshes. They come from a coarse mesh with randomly moved points, whose triangles are split into four again and again. The elastic problems are in plane strain. In the table, L2 stands for the $L^2$ norm of the error and energy for its energy norm, which measures the error of the stress. For the Poisson equation the energy norm is the $H^1$ seminorm.

<!-- begin smooth_summary -->

|  | P1, L2 | P1, energy | P2, L2 | P2, energy |
|---|---:|---:|---:|---:|
| Expected | 2 | 1 | 3 | 2 |
| Poisson equation | 2.000 | 1.000 | 3.002 | 1.998 |
| Elasticity | 1.991 | 0.999 | 3.005 | 1.992 |
| Thermo-elasticity | 1.992 | 0.999 | 3.005 | 1.993 |

<!-- end smooth_summary -->

### Rates for singular solutions

In the next problems, the gradient of the solution or the stress is unbounded at the inner corner of an L-shaped domain. Uniform refinement then converges at a reduced rate, whatever the degree of the elements. Adaptive refinement, which only uses the estimated error, recovers the rate for smooth solutions. The figure shows this for the Poisson equation.

![Relative errors and effectivity indices against the number of unknowns. The errors of P1 and P2 on uniform meshes follow lines of slope -1/3. On adaptive meshes P1 follows a line of slope -1/2 and P2 a line of slope -1. The effectivity indices stay almost constant, except for P2 on adaptive meshes, where the index still rises slowly on the finest meshes.](docs/figures/corner_singularity.svg)

The table lists the measured rates in the number of unknowns for all three problems, with the expected ones in parentheses. The errors are measured in the energy norm, and that of the temperature in the $H^1$ seminorm.

<!-- begin corner_summary -->

|  | P1, uniform | P1, adaptive | P2, uniform | P2, adaptive |
|---|---:|---:|---:|---:|
| Poisson equation | 0.326 (1/3) | 0.497 (1/2) | 0.330 (1/3) | 0.998 (1) |
| Elasticity | 0.268 (0.272) | 0.507 (1/2) | 0.270 (0.272) | 0.945 (1) |
| Thermo-elasticity, stress | 0.269 (0.272) | 0.494 (1/2) | 0.272 (0.272) | 1.021 (1) |
| Thermo-elasticity, temperature | 0.169 (1/6) | 0.492 (1/2) | 0.168 (1/6) | 1.027 (1) |

<!-- end corner_summary -->

For P2 in elasticity, the rate is still below 1 with the marking fraction used here. [With a smaller fraction](docs/elasticity.md#adaptive-refinement-for-a-singular-stress) it reaches 1.

These are two of the adapted meshes for the Poisson equation, with a similar number of unknowns:

![An adapted mesh for P1 and one for P2. Both have small triangles at the inner corner. Away from it, the triangles for P2 are much larger than those for P1.](docs/figures/corner_meshes.svg)

### Stresses and deflections

The values for the plate and the cylinder belong to the finest meshes. For the cylinder, it is the value on the surface that is farthest from the exact one. The material has $\nu = 0.3$ where nothing else is said.

<!-- begin value_summary -->

| Computed value divided by the exact one | P1 | P2 |
|---|---:|---:|
| Plate with a hole, stress at the top of the hole | 1.000 | 1.000 |
| Plate with a hole, stress at the side of the hole | 0.9610 | 0.9992 |
| Heated cylinder, hoop stress at the inner surface | 0.9707 | 0.9998 |
| Heated cylinder, hoop stress at the outer surface | 0.9705 | 1.000 |
| Heated cylinder with $\nu = 0.49999$, hoop stress at the inner surface | 8.580 | 1.002 |
| Cantilever with $L / D = 64$, 16 by 2 rectangles, deflection | 0.05035 | 0.9993 |

<!-- end value_summary -->

That P1 comes so close at the top of the hole is [partly luck](docs/elasticity.md#plate-with-a-circular-hole). In the last two cases P1 locks. In plane strain it cannot follow a material that is nearly incompressible, and in bending it is too stiff if its triangles are long compared with the depth of the beam. P2 does not lock in bending. In nearly incompressible materials its stress [oscillates inside the triangles](docs/thermoelasticity.md#thermal-stress-of-nearly-incompressible-materials), which the value at the surface does not show.

### Estimated and true error

The estimate bounds the error up to a factor that is not known. The table lists the smallest and the largest ratio of the estimate to the true error over all meshes. The first four rows contain the smooth and the singular problems from above, and the plate with a hole. In thermo-elasticity the estimate also contains the error of the gradient of the temperature, on which the stress does not depend. It is therefore compared with both errors together and with that of the stress alone.

<!-- begin index_summary -->

| Estimated error divided by the true one | P1 | P2 |
|---|---:|---:|
| Poisson equation | 2.85 to 5.32 | 5.97 to 10.52 |
| Elasticity | 2.51 to 7.38 | 5.87 to 14.13 |
| Thermo-elasticity, error of stress and temperature | 2.23 to 5.93 | 4.29 to 11.49 |
| Thermo-elasticity, error of the stress alone | 5.60 to 12.35 | 13.87 to 30.15 |
| Heated cylinder, error of the stress alone | 7.69 to 9.12 | 49.36 to 183.30 |
| Elasticity with $\nu = 0.49999$ | 6.76 to 78.86 | 150.68 to 401.36 |
| Poisson equation, stretched triangles | 0.48 to 348.10 | 9.49 to 812.73 |

<!-- end index_summary -->

The last three rows show cases in which the estimate can be far too large: the stress of P2 [at a curved surface with a given temperature](docs/thermoelasticity.md#error-estimator-for-the-thermal-stress), [nearly incompressible materials](docs/elasticity.md#error-estimator-for-elasticity), and [stretched triangles](docs/poisson.md#where-the-estimator-is-unreliable). On stretched triangles, the estimate of P1 can also be smaller than the error.

Two more cases do not show in the table. The estimator does not see the error that comes from replacing a [curved boundary](docs/elasticity.md#error-estimator-for-elasticity) by straight edges. And in [a part of the domain](docs/poisson.md#where-the-estimator-is-unreliable), the estimate can fall faster than the error there.

## Example

This program solves the Poisson problem from above with P2 elements, and refines the mesh until the estimated error is small enough. The estimate is not the error itself. In this problem it is larger, by the ratio from the [last table](#estimated-and-true-error).

```python
import numpy as np

from adaptfem.adaptivity import adapt
from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import l_shape
from adaptfem.poisson import solve


def source(x, y):
    return 0


def boundary_value(x, y):
    angle = np.arctan2(y, x) % (2 * np.pi)
    return np.hypot(x, y) ** (2 / 3) * np.sin(2 / 3 * angle)


def solve_and_estimate(space):
    u = solve(space, source, boundary_value)
    return u, estimate(space, u, source, boundary_value)


for space, u, indicators in adapt(Space(l_shape(2), degree=2), solve_and_estimate):
    estimated_error = np.sqrt(indicators.sum())
    print(f"{len(space.mesh.triangles)} triangles, estimated error {estimated_error:.4f}")
    if estimated_error < 0.1:
        break
```

It prints:

<!-- begin example -->

```text
24 triangles, estimated error 1.0116
34 triangles, estimated error 0.5235
78 triangles, estimated error 0.3413
106 triangles, estimated error 0.2415
134 triangles, estimated error 0.1882
184 triangles, estimated error 0.1289
258 triangles, estimated error 0.0870
```

<!-- end example -->

The values of the solution at the points `space.nodes` are then in `u`. Elasticity and thermo-elasticity work in the same way, each with its own solver and estimator, as in [validation/elastic_corner.py](validation/elastic_corner.py) and [validation/heated_corner.py](validation/heated_corner.py).

## Install and test

Python 3.11 or later is required.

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

- `src/adaptfem/`: the core, with the error estimators in `estimator.py`, the marking and the adaptive loop in `adaptivity.py`, and the bisection in `mesh.py`
- `tests/`: tests that need only the core
- `validation/`: comparisons with exact solutions and with scikit-fem
- `results/`: files written by the scripts in `validation/`
- `docs/`: the studies with their tables and figures, and what the code does not do

## License

MIT
