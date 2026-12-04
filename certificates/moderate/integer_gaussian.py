"""Fixed-point Gaussian enclosures independent of Arb."""

from fractions import Fraction as F
from functools import cache
from math import isqrt
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wide_and_box"))
from integer_normal import NORMALIZER_HI, NORMALIZER_LO, sf_bounds, sqrt_bounds


UNIT = 2**144
ANCHORS = 64
DEGREE = 22
INTEGRAL_REMAINDER = UNIT // 2**106


def ceil_div(a, b):
    return -((-a) // b)


def bounds_at_scale(lower, upper, scale):
    first = lower * scale
    last = upper * scale
    return first.numerator // first.denominator, ceil_div(last.numerator, last.denominator)


@cache
def negative_exp_ticks(x):
    """Enclose exp(-x) at denominator UNIT through an alternating series."""
    assert 0 <= x <= 128
    x_lower, x_upper = bounds_at_scale(x / 128, x / 128, UNIT)
    term_lower = term_upper = lower = upper = UNIT
    for n in range(1, 49):
        term_lower = (term_lower * x_lower) // (UNIT * n)
        term_upper = ceil_div(term_upper * x_upper, UNIT * n)
        if n % 2:
            lower -= term_upper
            upper -= term_lower
        else:
            lower += term_lower
            upper += term_upper
    lower -= ceil_div(term_upper * x_upper, UNIT * 49)
    assert lower > 0
    upper = min(UNIT, upper)
    for _ in range(7):
        lower = lower * lower // UNIT
        upper = ceil_div(upper * upper, UNIT)
    return lower, upper


@cache
def anchor(index):
    q = F(index, ANCHORS)
    tail = bounds_at_scale(*sf_bounds(q), UNIT)
    lo, hi = negative_exp_ticks(q * q / 2)
    density = bounds_at_scale(F(lo, UNIT) * NORMALIZER_LO, F(hi, UNIT) * NORMALIZER_HI, UNIT)
    coefficients = [(0, 0)]
    previous, current = F(0), F(1)
    for degree in range(DEGREE + 1):
        integral = current / (degree + 1)
        coefficients.append(bounds_at_scale(integral, integral, UNIT))
        previous, current = current, -(q * current + previous) / (degree + 1)
    return tail, density, tuple(reversed(coefficients))


def nonnegative_tail_at_tick(x):
    if x >= 12 * UNIT:
        return 0, UNIT // 2**100
    index = x * ANCHORS // UNIT
    local = x - index * (UNIT // ANCHORS)
    tail, density, coefficients = anchor(index)
    if local == 0:
        return tail
    # Integrate the degree-22 expansion of exp(-q u-u**2/2) on [0, local/UNIT].
    lo = hi = 0
    for c_lo, c_hi in coefficients:
        lo = c_lo + lo * local // UNIT
        hi = c_hi + ceil_div(hi * local, UNIT)
    integral_lo = max(0, lo - INTEGRAL_REMAINDER)
    integral_hi = hi + INTEGRAL_REMAINDER
    return (
        max(0, tail[0] - ceil_div(density[1] * integral_hi, UNIT)),
        min(UNIT // 2, tail[1] - density[0] * integral_lo // UNIT),
    )


def normal_tail(lo, hi):
    if 0 <= lo:
        lower, upper = nonnegative_tail_at_tick(lo)
        # The standard normal density is bounded by 1.
        return max(0, lower - (hi - lo)), upper
    if hi <= 0:
        lower, upper = nonnegative_tail_at_tick(-hi)
        return UNIT - upper, min(UNIT, UNIT - lower + (hi - lo))
    return max(0, UNIT // 2 - hi), min(UNIT, UNIT // 2 - lo)


def folded_ticks(edges, variance, shift, bits):
    """Return outward bin and tail ticks, with finite edges as fractions."""
    inv_sd = isqrt((UNIT**2 * variance.denominator) // variance.numerator)
    shift_ticks = UNIT * shift
    assert shift_ticks.denominator == 1
    shift_ticks = int(shift_ticks)
    fine = [(UNIT, UNIT)]
    for point in edges[1:-1]:
        lo = point.numerator * inv_sd // point.denominator
        hi = ceil_div(point.numerator * (inv_sd + 1), point.denominator)
        first = normal_tail(lo - shift_ticks, hi - shift_ticks)
        second = normal_tail(lo + shift_ticks, hi + shift_ticks) if shift_ticks else first
        fine.append((max(0, first[0] + second[0]), min(UNIT, first[1] + second[1])))
    fine.append((0, 0))
    scale, step = 2**bits, UNIT >> bits
    lower_bin = tuple(max(0, (left[0] - right[1]) // step) for left, right in zip(fine, fine[1:]))
    upper_bin = tuple(min(scale, ceil_div(left[1] - right[0], step)) for left, right in zip(fine, fine[1:]))
    assert all(0 <= a <= b <= scale for a, b in zip(lower_bin, upper_bin, strict=True))
    assert sum(lower_bin) <= scale <= sum(upper_bin)
    lower_tail = tuple(lo // step for lo, _ in fine)
    upper_tail = tuple(ceil_div(hi, step) for _, hi in fine)
    return lower_bin, upper_bin, lower_tail, upper_tail
