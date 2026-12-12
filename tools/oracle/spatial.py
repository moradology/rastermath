# /// script
# dependencies = ["numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Generate valid-interior reference planes. No library-specific edge padding."""

import sys
import warnings

import numpy as np
from scipy import ndimage


def numbers(plane):
    return " ".join(str(x) for x in plane.astype(np.float32).ravel())


def generate(out):
    y, x = np.indices((9, 11))
    ramp = 3 * x - 7 * y + 0.25
    gaps = ramp.copy()
    gaps[:4, 1:5] = np.nan
    gaps[6, 7] = np.nan
    noise = np.random.default_rng(42).integers(-40, 40, (9, 11)).astype(float)
    for plane in [ramp, gaps, noise, np.full_like(ramp, 10000.0), noise / 16 + 10000.0]:

        def emit(expr, values):
            print(
                expr,
                plane.shape[1],
                plane.shape[0],
                numbers(plane),
                numbers(values),
                sep="\t",
                file=out,
            )

        for r in [1, 2, 4]:
            win = np.lib.stride_tricks.sliding_window_view(plane, (2 * r + 1,) * 2)
            for op in ["min", "max", "mean", "std"]:
                with warnings.catch_warnings():
                    # Empty neighborhoods are expected to yield NaN.
                    warnings.simplefilter("ignore", RuntimeWarning)
                    values = getattr(np, "nan" + op)(win, axis=(-2, -1))
                emit(f"focal_{op}(b1,{r})", values)

        # SciPy can propagate NaN through a zero coefficient. Apply the
        # documented mask explicitly: center plus nonzero stencil entries.
        def derivative(axis):
            kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
            support = (kernel if axis == 1 else kernel.T) != 0
            missing = ndimage.maximum_filter(np.isnan(plane), footprint=support)
            values = ndimage.sobel(np.nan_to_num(plane), axis=axis) / 8
            values[missing | np.isnan(plane)] = np.nan
            return values

        dx = derivative(1)
        dy = derivative(0)
        for name, value in [("dx", dx), ("dy", dy), ("grad", np.hypot(dx, dy))]:
            emit(f"{name}(b1)", value[1:-1, 1:-1])


with open(sys.argv[1], "w") as out:
    generate(out)
