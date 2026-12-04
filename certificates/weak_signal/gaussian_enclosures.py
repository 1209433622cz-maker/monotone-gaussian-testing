"""Integer and independent Arb enclosures for folded Gaussian factors."""

from fractions import Fraction as F
from functools import cache
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "moderate"))
from integer_gaussian import (NORMALIZER_HI, NORMALIZER_LO, UNIT, bounds_at_scale,
                              ceil_div, negative_exp_ticks, normal_tail)


@cache
def inverse_sd_floor(variance):
    return isqrt(UNIT**2 * variance.denominator // variance.numerator)


def normal_arguments(variance, shift, left, right):
    """Enclose r/sqrt(variance) +/- shift in ticks of 1/UNIT."""
    inv = inverse_sd_floor(variance)
    lo = left.numerator * inv // left.denominator
    hi = ceil_div(right.numerator * (inv+1), right.denominator)
    step = shift*UNIT
    lower, upper = step.numerator // step.denominator, ceil_div(step.numerator, step.denominator)
    return (lo-upper, hi-lower), (lo+lower, hi+upper)


def integer_folded_tail(edge, variance, shift, scale):
    if edge == 0:
        return scale, scale
    minus, plus = normal_arguments(variance, shift, edge, edge)
    first = normal_tail(*minus)
    second = normal_tail(*plus) if shift else first
    return max(0, (first[0]+second[0])*scale//UNIT), min(scale, ceil_div((first[1]+second[1])*scale, UNIT))


def integer_bins(edges, variance, shift, scale):
    tails = [integer_folded_tail(edge, variance, shift, scale) for edge in edges]
    tails.append((0, 0))
    lower = tuple(max(0, a[0]-b[1]) for a, b in zip(tails[:-1], tails[1:], strict=True))
    upper = tuple(min(scale, a[1]-b[0]) for a, b in zip(tails[:-1], tails[1:], strict=True))
    assert all(0 <= lo <= hi <= scale for lo, hi in zip(lower, upper, strict=True))
    assert sum(lower) <= scale <= sum(upper)
    return lower, upper


def decay_ticks(square):
    # exp(-128) < 2^-144, for example by log(2) < 7/10.
    if square >= 256*UNIT**2:
        return 0, 1
    return negative_exp_ticks(F(square, 2*UNIT**2))


def integer_shape(lower, upper):
    """Bounds raw exp(-z^2/2) and (z^2-1) exp(-z^2/2)."""
    a = 0 if lower <= 0 <= upper else min(lower**2, upper**2)
    b = max(lower**2, upper**2)
    da, db = decay_ticks(a), decay_ticks(b)
    extrema = [(min((c-UNIT**2)*d[0], (c-UNIT**2)*d[1]),
                max((c-UNIT**2)*d[0], (c-UNIT**2)*d[1])) for c, d in ((a, da), (b, db))]
    peak = 3*UNIT**2
    if a < peak < b:
        _, high = decay_ticks(peak)
        extrema.append((0, 2*UNIT**2*high))
    return (db[0], da[1]), (min(x[0] for x in extrema), max(x[1] for x in extrema))


def signed_product(a, b):
    return a[0]*(b[0] if a[0] >= 0 else b[1]), a[1]*(b[1] if a[1] >= 0 else b[0])


class IntegerFolded:
    def __init__(self, variance, shift, cutoff, grid, scale):
        self.variance, self.shift, self.cutoff, self.grid, self.scale = variance, shift, cutoff, grid, scale
        inv = inverse_sd_floor(variance)
        self.normalizer = (NORMALIZER_LO*F(inv, UNIT), NORMALIZER_HI*F(inv+1, UNIT))

    @cache
    def bands(self, left, right):
        span = normal_arguments(self.variance, self.shift, self.cutoff*F(left, self.grid), self.cutoff*F(right, self.grid))
        (a, d), (b, e) = (integer_shape(*z) for z in span)
        density = bounds_at_scale(self.normalizer[0]*F(a[0]+b[0], UNIT), self.normalizer[1]*F(a[1]+b[1], UNIT), self.scale)
        curvature = signed_product((d[0]+e[0], d[1]+e[1]), self.normalizer)
        second = bounds_at_scale(F(curvature[0], UNIT**3)/self.variance, F(curvature[1], UNIT**3)/self.variance, self.scale)
        return density, second

    @cache
    def tail(self, point):
        return integer_folded_tail(self.cutoff*F(point, self.grid), self.variance, self.shift, self.scale)


def ball(rational):
    from flint import arb

    return arb(rational.numerator) / rational.denominator


def floor_arb(endpoint):
    mantissa, exponent = (int(i) for i in endpoint.man_exp())
    return mantissa << exponent if exponent >= 0 else mantissa >> (-exponent)


def arb_ticks(lower, upper, scale):
    return floor_arb((lower*scale).lower()), -floor_arb(-(upper*scale).upper())


class ArbFolded:
    def __init__(self, variance, shift, cutoff, grid, scale):
        from flint import arb

        self.variance, self.shift, self.cutoff, self.grid, self.scale = ball(variance), ball(shift), cutoff, grid, scale
        self.inv = 1/self.variance.sqrt()
        self.normalizer = self.inv/(2*arb.pi()).sqrt()
        self.root_two = arb(2).sqrt()

    def shape(self, lo, hi):
        from flint import arb

        upper_square = max((lo*lo).upper(), (hi*hi).upper())
        lower_square = arb(0) if lo <= 0 <= hi else min((lo*lo).lower(), (hi*hi).lower())
        ea, eb = (-lower_square/2).exp(), (-upper_square/2).exp()
        fa, fb = (lower_square-1)*ea, (upper_square-1)*eb
        upper = max(fa.upper(), fb.upper())
        if lower_square < 3 < upper_square:
            upper = max(upper, (2*(-arb(3)/2).exp()).upper())
        return (eb.lower(), ea.upper()), (min(fa.lower(), fb.lower()), upper)

    @cache
    def bands(self, left, right):
        z = ball(self.cutoff*F(left, self.grid))*self.inv
        w = ball(self.cutoff*F(right, self.grid))*self.inv
        (a, d), (b, e) = (self.shape((z+t).lower(), (w+t).upper()) for t in (-self.shift, self.shift))
        density = arb_ticks(self.normalizer*(a[0]+b[0]), self.normalizer*(a[1]+b[1]), self.scale)
        lower = self.normalizer*(d[0]+e[0])/self.variance
        upper = self.normalizer*(d[1]+e[1])/self.variance
        curvature = arb_ticks(lower, upper, self.scale)
        return (max(0, density[0]), density[1]), curvature

    @cache
    def tail(self, point):
        if point == 0:
            return self.scale, self.scale
        z = ball(self.cutoff*F(point, self.grid))*self.inv
        tail = (((z-self.shift)/self.root_two).erfc() + ((z+self.shift)/self.root_two).erfc())/2
        lo, hi = arb_ticks(tail, tail, self.scale)
        return max(0, lo), min(self.scale, hi)
