"""Bursting bubble at a free surface with a passive gas: built on the library ``gravity_collapse``.

Sharp-interface ALE finite elements (pyoomph) for an axisymmetric bubble of radius ``R`` bursting at
a flat free surface without gravity (``Bo = 0``). The gas is absent: the free surface carries zero
pressure and no shear. Units are those of the Basilisk reference: lengths ``R``, velocities
``V_c = sqrt(sigma/(rho R))``, times ``R/V_c``, pressures ``sigma/R``; the only parameter is the
Ohnesorge number ``Oh = mu/sqrt(rho sigma R)``.

The package builds on ``gravity_collapse`` (a separate finite-element library, imported
unchanged; repository and commit are in ``pins.lock``):

- :mod:`bursting_fem.parameters`: physical parameters;
- :mod:`bursting_fem.shape`: the initial sphere-plane-fillet interface;
- :mod:`bursting_fem.resolution`: the element-size field on the free surface;
- :mod:`bursting_fem.mesh`: the mesh template;
- :mod:`bursting_fem.problem`: the pyoomph problem (a subclass of the library's problem);
- :mod:`bursting_fem.driver`: time stepping, resolution control, the cut at bubble entrapment and
  the observables (a subclass of the library's driver).
"""

import os
import sys
from pathlib import Path

# the two libraries are not installed packages: an environment variable names the ``src`` folder of
# each checkout, or the checkouts lie in ``libs/`` at the top of this repository
LIBS = Path(__file__).resolve().parents[2] / "libs"
GRAVITY_SRC = Path(os.environ.get("GRAVITY_COLLAPSE_SRC") or LIBS / "singular-jets-gravity" / "src")
GEOMETRY_SRC = Path(os.environ.get("SINGULAR_GEOMETRY_SRC")
                    or LIBS / "singular-geometry-collapse" / "src")
for _src in (GEOMETRY_SRC, GRAVITY_SRC):
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
