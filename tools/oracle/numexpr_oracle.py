#!/usr/bin/env python3
"""Generate the numexpr differential-oracle fixture for `NumexprProgram`.

    uv run --python 3.12 --with numexpr==2.14.1 --with numpy==2.5.5 \
        python tools/oracle/numexpr_oracle.py tests/fixtures/numexpr_oracle.tsv

Every (expression, input row) pair is evaluated by the pinned `numexpr.evaluate` on float64
arrays, then the documented rastermath policy is applied (`Output::eval`): a non-finite
result over all-present, non-NaN band reads goes through `numpy.nan_to_num`; with a NaN read
the pixel is nodata (NaN). Output is a TSV, one case per line:

    expr <TAB> band_count <TAB> bands (f64 bits, hex, comma) <TAB> expected (f64 bits, hex) <TAB> mode

`mode` is `strict` (rastermath must equal the expected value) or `nodata` (some band the
expression reads is NaN: rastermath treats NaN as nodata and may return NaN where numexpr
propagates the NaN through a comparison or `where`; it must otherwise equal numexpr).

Bit patterns keep NaN, +-0 and subnormals exact. The file is deterministic; CI regenerates it
and fails if it differs from the checked-in copy.
"""
import itertools
import re
import struct
import sys

import numexpr as ne
import numpy as np

EDGE = [
    float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 5e-324, -5e-324,
    2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308,
    1.0, -1.0, 0.5, 2.0, -2.0, 3.0, 7.5, -7.5, 1e-12, 1e-13, 65535.0, 2.0**31, 0.1,
]

UNARY = ["sqrt", "log", "log10", "log1p", "exp", "expm1", "abs", "sin", "cos", "tan",
         "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "floor", "ceil"]
BINARY_FN = ["arctan2", "fmod"]
INFIX = ["+", "-", "*", "/", "**", "%", "//", "<", "<=", ">", ">=", "==", "!="]
EXTRA = [
    "-b1", "b1 + b2 * b3", "(b2 - b1) / (b2 + b1)", "where(b1 > b2, b1, b2)",
    "where(b1 > 0, b2, b3)", "where(b1 > b2, 1, 0)", "b1 * 2 + 1", "(b1 + b2 + b3) / 3",
    "sqrt(b1 * b1 + b2 * b2)", "(b1 > 0) & (b2 > 0)", "(b1 > 0) | (b2 > 0)",
    "~(b1 > b2)", "abs(b1 - b2)", "b1 ** 2", "b1 ** 0.5", "b1 ** -1", "2 ** b1",
    "log(b1) / log(b2)", "where(b1 == b2, 0, b1 / b2)", "b1 // 2", "b1 % 3", "-b1 % 3",
    "b1 - b1", "b1 / b1", "b1 * 0",
    # NaN born inside the expression (inputs are not NaN): comparisons are false, where takes else
    "sqrt(b1) < b2", "sqrt(b1) == sqrt(b1)", "sqrt(b1) != sqrt(b1)", "where(sqrt(b1) > 0, 1, 2)",
    "where(log(b1) < b2, b2, b3)", "arcsin(b1) >= b2", "(b1 - b1) / (b2 - b2)",
    "b1 * 0 + b2 / 0", "where(b2 == 0, b1, b1 / b2)",
]


def exprs():
    for f in UNARY:
        yield f"{f}(b1)", 1
    for f in BINARY_FN:
        yield f"{f}(b1, b2)", 2
    for op in INFIX:
        yield f"b1 {op} b2", 2
    for e in EXTRA:
        yield e, 3


def rows(n):
    base = list(itertools.product(EDGE, repeat=2))
    out = [(a, b, 1.5) for a, b in base]
    # three-band rows: seeded draws over the edge set
    rng = np.random.default_rng(20240607)
    for _ in range(40):
        out.append(tuple(EDGE[i] for i in rng.integers(0, len(EDGE), 3)))
    # finite random rows, wide dynamic range
    for _ in range(40):
        out.append(tuple(float(x) for x in rng.standard_normal(3) * 10.0 ** rng.integers(-3, 4, 3)))
    return list(dict.fromkeys(r[:n] for r in out))  # truncate to n bands, drop duplicates


def numexpr_quirk(expr, row):
    """Rows where numexpr itself disagrees with numpy/C semantics, so it cannot be the oracle.

    * `x ** 0.5` is rewritten by numexpr to `sqrt(x)`, so `(-inf) ** 0.5` is NaN there but
      `+inf` in C `pow`; rastermath follows `pow`.
    * `%`: see `mod_quirk`.
    """
    return "** 0.5" in expr and row[0] == float("-inf")


def mod_quirk(env, expr, res):
    """Mask of rows where numexpr's `%` (`a - floor(a/b) * b`) differs from numpy's floor-mod.

    numexpr is not correctly rounded once `a/b` rounds to an integer, under/overflows, or an
    operand is infinite: `1 % 0.1 == 0`, `5e-324 % 3 == 5e-324` (numpy: 3.0), `7 % inf` is NaN,
    `1.8e308 % 3 == -inf`. rastermath follows numpy/Python floor-mod, so exactly those rows are
    excluded and every row where numexpr and numpy agree is checked.
    """
    with np.errstate(all="ignore"):
        want = np.asarray(eval(expr, {}, dict(env)), dtype=np.float64)
    both_nan = np.isnan(want) & np.isnan(res)
    return ~(both_nan | (want == res))


def bits(x):
    return struct.pack(">d", x).hex()


def typed_cases():
    """Small arrays keep both signed zeros and exercise numexpr's integer opcodes."""
    for name in ("sign", "trunc", "log2"):
        yield f"{name}(b1)", [(x,) for x in EDGE], np.float64
    yield "hypot(b1, b2)", [
        (3., 4.), (-0., 0.), (1e308, 1e308), (1e-308, 1e-308), (5e-324, 5e-324),
        (np.inf, -np.inf), (np.nan, np.inf), (np.nan, 1.), (1.7e308, 1.7e308),
    ], np.float64
    for num, dtype in [("7", np.int32), ("1099511627776", np.int64), ("7.0", np.float64)]:
        expr = f"where(b1>0, {num}, -{num}) // where(b2>0, 2, 0)"
        yield expr, list(itertools.product([1., -1.], repeat=2)), dtype
    for count in (62, 63, 64, 100):
        yield f"(1 << {count}) + b1", [(1.,), (-1024.,)], np.float64


def main(path):
    lines = []
    standard = ((expr, rows(n), None) for expr, n in exprs())
    for expr, inputs, dtype in itertools.chain(standard, typed_cases()):
        data = np.array(inputs, dtype=np.float64)
        n = data.shape[1]
        env = {f"b{i + 1}": np.ascontiguousarray(data[:, i]) for i in range(n)}
        reads = sorted({int(m) - 1 for m in re.findall(r"b(\d)", expr)})
        with np.errstate(all="ignore"):
            res = np.asarray(ne.evaluate(expr, local_dict=env))
            if dtype is not None:
                assert res.dtype == dtype, (expr, res.dtype, dtype)
            res = res.astype(np.float64)
        skip = mod_quirk(env, expr, res) if "%" in expr else np.zeros(len(res), dtype=bool)
        for row, v, sk in zip(data, res, skip):
            if sk or numexpr_quirk(expr, row):
                continue
            nodata = any(np.isnan(row[i]) for i in reads)
            if not np.isfinite(v):
                v = np.float64("nan") if nodata else np.nan_to_num(v)
            lines.append("\t".join([expr, str(n), ",".join(bits(x) for x in row), bits(float(v)),
                                    "nodata" if nodata else "strict"]))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} cases, numexpr {ne.__version__}, numpy {np.__version__}")


if __name__ == "__main__":
    main(sys.argv[1])
