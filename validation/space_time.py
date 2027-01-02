"""The error of a displacement and a temperature that change over time.

Its square has two parts. The first one is twice the largest energy of the error at any of the
times. The energy of a displacement and a temperature T is half the integral of stress : strain,
without the thermal stress, plus half that of capacity / reference * T^2. The second part is the
integral of conductivity / reference * |grad(T)|^2 over the body and over time, for the error of a
temperature that is linear between the times.

A. Ern and S. Meunier, ESAIM: M2AN 43 (2009) 353-375, equation (2.3), use almost the same norm. They
take the largest values of the two halves of the energy separately, which makes the first part at
most twice as large.
"""

import numpy as np

from adaptfem.errors import energy_error, h1_seminorm_error, l2_error
from adaptfem.quadrature import interval_rule
from adaptfem.transient import at


def errors(space, material, heat, times, computed, exact):
    """The square roots of both parts and of their sum.

    computed is what transient.solve returns. exact holds three functions of x, y and the time: the
    stress without the thermal stress, the temperature and its gradient.
    """
    capacity, conductivity, reference = heat
    energies = []
    for time, u, temperature in zip(times, *computed, strict=True):
        exact_stress, exact_temperature, _ = at(time, exact)
        elastic = energy_error(space, u, material[:2], exact_stress)
        thermal = l2_error(space, temperature, exact_temperature)
        energies.append(elastic**2 + capacity / reference * thermal**2)

    conducted, temperatures = 0.0, computed[1]
    points, weights = interval_rule(5)
    for i, step in enumerate(np.diff(times)):
        # A wall that changes its temperature suddenly makes the squared gradient grow like one
        # over the square root of the time. The square of a new variable removes this from the
        # integral.
        places, factors = (points**2, 2 * points) if i == 0 else (points, np.ones_like(points))
        for place, factor in zip(places, weights * factors, strict=True):
            *_, exact_slopes = at(times[i] + place * step, exact)
            between = (1 - place) * temperatures[i] + place * temperatures[i + 1]
            slopes = h1_seminorm_error(space, between, exact_slopes)
            conducted += step * factor * conductivity / reference * slopes**2
    largest = max(energies)
    return {
        "energy_error": np.sqrt(largest),
        "conduction_error": np.sqrt(conducted),
        "error": np.sqrt(largest + conducted),
    }
