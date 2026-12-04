"""Normal bin bounds via Machin's formula and integer alternating sums."""

from fractions import Fraction as F
from functools import lru_cache
import math

SCALE = 2**256
TAIL = F(1, 2**100)


def arctan_bounds(inverse):
    a = F(1, inverse)
    subtotal = sum((-1)**j * a**(2*j + 1) / (2*j + 1) for j in range(48))
    return subtotal, subtotal + a**97/97


def pi_bounds():
    a, b = arctan_bounds(5)
    c, d = arctan_bounds(239)
    return 16*a - 4*d, 16*b - 4*c


@lru_cache(maxsize=None)
def sqrt_bounds(x):
    if x <= 0:
        raise ValueError("Positive argument required")
    tick = math.isqrt(math.floor(x * SCALE**2))
    return F(tick, SCALE), F(tick + 1, SCALE)


def normalizer():
    lo, hi = pi_bounds()
    return 1/sqrt_bounds(2*hi)[1], 1/sqrt_bounds(2*lo)[0]


NORMALIZER_LO, NORMALIZER_HI = normalizer()
NORMALIZER_LO_TICK = math.floor(NORMALIZER_LO*SCALE)
NORMALIZER_HI_TICK = math.ceil(NORMALIZER_HI*SCALE)


def exp_integral_ticks(x):
    """Enclose the integral from 0 to x of exp(-t*t/2), for 0 < x < 12."""
    assert 0 < x < 12
    t_lo, t_hi = math.floor(x*SCALE), math.ceil(x*SCALE)
    x2_lo, x2_hi = math.floor(x*x*SCALE), math.ceil(x*x*SCALE)
    lo, hi = t_lo, t_hi
    j = 0
    while True:
        denominator = 2*(j+1)*(2*j+3)*SCALE
        t_lo = (t_lo*x2_lo*(2*j+1))//denominator
        t_hi = (t_hi*x2_hi*(2*j+1) + denominator - 1)//denominator
        j += 1
        if x2_hi <= 2*j*SCALE and t_hi <= SCALE//2**115:
            # t_hi bounds the first omitted term, and the rest alternate and decrease.
            return (lo-t_hi, hi) if j % 2 else (lo, hi+t_hi)
        if j % 2:
            lo, hi = lo-t_hi, hi-t_lo
        else:
            lo, hi = lo+t_lo, hi+t_hi


@lru_cache(maxsize=None)
def sf_bounds(x):
    if x == 0:
        return F(1, 2), F(1, 2)
    if x < 0:
        lo, hi = sf_bounds(-x)
        return 1-hi, 1-lo
    if x >= 12:
        # Mills' bound and exp(-72) < 2^-100 (log(2) < 0.7).
        return F(0), TAIL
    i_lo, i_hi = exp_integral_ticks(x)
    int_lo = max(0, i_lo)*NORMALIZER_LO_TICK//SCALE
    int_hi = (i_hi*NORMALIZER_HI_TICK + SCALE - 1)//SCALE
    return F(max(0, SCALE//2-int_hi), SCALE), F(min(SCALE//2, SCALE//2-int_lo), SCALE)


def folded_bin_ticks(edges, rho, shift, denom):
    sd_lo, sd_hi = sqrt_bounds(rho)
    survival = [(F(1), F(1))]
    for edge in edges[1:-1]:
        t_lo, t_hi = edge/sd_hi, edge/sd_lo
        lo = sf_bounds(t_hi-shift)[0] + sf_bounds(t_hi+shift)[0]
        hi = sf_bounds(t_lo-shift)[1] + sf_bounds(t_lo+shift)[1]
        survival.append((lo, hi))
    survival.append((F(0), F(0)))
    low, high = [], []
    for (left_lo, left_hi), (right_lo, right_hi) in zip(survival, survival[1:]):
        low.append(max(0, math.floor((left_lo-right_hi)*denom)))
        high.append(min(denom, math.ceil((left_hi-right_lo)*denom)))
    return low, high

