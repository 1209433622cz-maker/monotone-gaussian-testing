"""One-axis shift envelopes and the lattice dual over all monotone tests."""

from fractions import Fraction as F
from itertools import combinations_with_replacement

import numpy as np

from integer_gaussian import ceil_div, folded_ticks

LEVEL = F(1, 20)
LATTICE_SUBDIVISIONS = 4096
DUAL_BITS = 32
ROW_SCALE = 2**44
MAX_I64 = np.iinfo(np.int64).max


def decimal(value, places=13, upper=False):
    scale = 10**places
    units = value.numerator * scale
    rounded = ceil_div(units, value.denominator) if upper else units // value.denominator
    return f"{rounded // scale}.{rounded % scale:0{places}d}"


def curvature(shift):
    return (shift**2 + 3) / 4 if shift else F(1, 2)


def dp_max(rows, column_count):
    state = np.zeros(column_count, dtype=np.int64)
    for signed_row in rows:
        state = signed_row + np.maximum.accumulate(state[::-1])[::-1]
    return int(state.max())


def verify_orientation():
    table = ((7, -15, 3), (-5, 12, 1), (4, -8, 11))
    rows = (np.array([sum(row[k:]) for k in range(4)], dtype=np.int64) for row in table)
    expected = max(sum(sum(row[k:]) for row, k in zip(table, reversed(cuts), strict=True))
                   for cuts in combinations_with_replacement(range(4), 3))
    assert expected == dp_max(rows, 4)


def dual_bound(ratio, shift, multiplier):
    cap = 8 * ratio
    edges = [cap * F(i, LATTICE_SUBDIVISIONS) for i in range(LATTICE_SUBDIVISIONS + 1)]
    edges.append(None)
    p, _, p_tail, _ = folded_ticks(edges, ratio**2, F(0), DUAL_BITS)
    _, c, _, c_tail = folded_ticks(edges, F(1), F(0), DUAL_BITS)
    _, d, _, d_tail = folded_ticks(edges, F(1), shift, DUAL_BITS)

    scale = 2**DUAL_BITS
    numerator, denominator = multiplier.numerator, multiplier.denominator
    p_suffix = np.array([*p_tail, 0], dtype=np.int64)
    c_suffix = np.array([scale, *c_tail], dtype=np.int64)
    d_suffix = np.array([scale, *d_tail], dtype=np.int64)
    step = scale**2 // ROW_SCALE
    mixture_step = 2 * step
    assert max(p) * scale <= MAX_I64
    assert (max(c) + max(d)) * scale + mixture_step - 1 <= MAX_I64
    upper_alt = ceil_div(ROW_SCALE * (sum(c) + sum(d)), 2 * scale) + len(edges)
    assert numerator * ROW_SCALE + denominator * upper_alt <= MAX_I64

    def rows():
        for pi, ci, di in zip((*p, 0), (0, *c), (0, *d), strict=True):
            null = (pi * p_suffix) // step
            alt = (ci * d_suffix + di * c_suffix + mixture_step - 1) // mixture_step
            yield denominator * alt - numerator * null

    optimum = dp_max(rows(), len(edges) + 1)
    assert optimum >= 0
    return LEVEL * multiplier + F(optimum, denominator * ROW_SCALE)


def folded_tail(edge, sd, shift):
    bits = 45
    _, _, lo, hi = folded_ticks([F(0), edge, None], sd**2, shift, bits)
    return F(lo[1], 2**bits), F(hi[1], 2**bits)


def union_probability(first, second):
    return 1 - (1 - first) * (1 - second)


def sidak_benchmark(ratio, shift):
    left, right = 2 * ratio, 3 * ratio
    left_tail = folded_tail(left, ratio, F(0))[0]
    right_tail = folded_tail(right, ratio, F(0))[1]
    assert union_probability(left_tail, left_tail) > LEVEL
    assert union_probability(right_tail, right_tail) < LEVEL
    for _ in range(29):
        middle = (left + right) / 2
        lo, hi = folded_tail(middle, ratio, F(0))
        if union_probability(lo, lo) > LEVEL:
            left = middle
        elif union_probability(hi, hi) < LEVEL:
            right = middle
        else:
            raise ArithmeticError("The threshold decision needs a tighter enclosure.")

    p_lo = folded_tail(right, F(1), F(0))[0]
    p_hi = folded_tail(left, F(1), F(0))[1]
    q_lo = folded_tail(right, F(1), shift)[0]
    q_hi = folded_tail(left, F(1), shift)[1]
    return {
        "threshold_lower": str(left),
        "threshold_upper": str(right),
        "power_lower": str(union_probability(p_lo, q_lo)),
        "power_upper": str(union_probability(p_hi, q_hi)),
    }
