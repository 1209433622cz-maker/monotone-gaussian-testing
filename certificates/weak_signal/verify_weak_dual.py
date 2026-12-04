"""Certify the all-observation positive-part integral in the weak-signal dual."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import cache
import heapq
from itertools import count
import json
from pathlib import Path

from gaussian_enclosures import ArbFolded, IntegerFolded, ceil_div, signed_product


HERE = Path(__file__).resolve().parent
LEVEL = F(1, 20)
SHIFT = F(7, 6)
LOW, HIGH = F(1, 2), F(2)
GAUSSIAN_SCALE = 2**52
INTEGRAL_SCALE = 2**58
GRID = 2**20


def mixture(witness):
    denominator = witness["weight_denominator"]
    assert isinstance(denominator, int) and denominator > 0
    p, q = [], []
    for field, shift, target in (("null_size_masses", F(0), p), ("alternative_probabilities", SHIFT, q)):
        for a, b, weight in witness[field]:
            a, b = F(a), F(b)
            assert LOW <= a <= HIGH and LOW <= b <= HIGH
            assert isinstance(weight, int) and weight > 0
            target.append(((a, shift), (b, F(0)), weight))
        assert target
    assert sum(weight for _, _, weight in q) == denominator
    return p, q, denominator


class DualIntegral:
    def __init__(self, witness, backend, cutoff):
        p, q, self.weight_scale = mixture(witness)
        self.multiplier = F(sum(weight for _, _, weight in p), self.weight_scale)
        self.product_scale = 2*self.weight_scale*GAUSSIAN_SCALE**2
        self.cutoff = cutoff
        names = {item for a, b, _ in p+q for item in (a, b)}
        self.identifiers = sorted(names)
        self.factors = [backend(v, t, F(cutoff), GRID, GAUSSIAN_SCALE) for v, t in self.identifiers]
        index = {key: i for i, key in enumerate(self.identifiers)}
        positive = [(index[a], index[b], weight) for a, b, weight in q]
        negative = [(index[a], index[b], -weight) for a, b, weight in p]
        self.alternate, self.residual = positive, positive+negative

    @cache
    def bands(self, left, right):
        d, c = zip(*(factor.bands(left, right) for factor in self.factors), strict=True)
        return d, c

    @cache
    def slab(self, left, right):
        a = [factor.tail(left) for factor in self.factors]
        b = [factor.tail(right) for factor in self.factors]
        return tuple((max(0, u[0]-v[1]), min(GAUSSIAN_SCALE, u[1]-v[0])) for u, v in zip(a, b, strict=True))

    @staticmethod
    def contraction(x, y, mixture):
        lower = upper = 0
        for i, j, weight in mixture:
            a, b = signed_product(x[i], y[j]), signed_product(x[j], y[i])
            lo, hi = a[0]+b[0], a[1]+b[1]
            if weight >= 0:
                lower += weight*lo
                upper += weight*hi
            else:
                lower += weight*hi
                upper += weight*lo
        return lower, upper

    @cache
    def vertex(self, i, j):
        return self.contraction(self.bands(i, i)[0], self.bands(j, j)[0], self.residual)

    def cell(self, i, j, width):
        edge_i, edge_j = i+width, j+width
        xs, xc = self.bands(i, edge_i)
        ys, yc = self.bands(j, edge_j)
        m_x = max(map(abs, self.contraction(xc, ys, self.residual)))
        m_y = max(map(abs, self.contraction(yc, xs, self.residual)))
        area_num, area_den = (width*self.cutoff)**2, GRID**2
        chord_error = ceil_div((m_x+m_y)*area_num, 8*area_den)
        corners = [self.vertex(min(a,b), max(a,b)) for a in (i, edge_i) for b in (j, edge_j)]
        if max(hi for _, hi in corners) <= -chord_error:
            return 0, 0, "nonpositive"
        x, y = self.slab(i, edge_i), self.slab(j, edge_j)
        signed_lo, signed_hi = self.contraction(x, y, self.residual)
        lo = max(0, signed_lo*INTEGRAL_SCALE//self.product_scale)
        if min(a for a, _ in corners) >= chord_error:
            return lo, ceil_div(signed_hi*INTEGRAL_SCALE, self.product_scale), "nonnegative"
        # Convexity bounds the positive part of the bilinear interpolant by its vertex values.
        cap = sum(max(0, b+chord_error) for _, b in corners)
        chord = ceil_div(area_num*cap*INTEGRAL_SCALE, 4*area_den*self.product_scale)
        q_mass = self.contraction(x, y, self.alternate)[1]
        hi = min(chord, ceil_div(q_mass*INTEGRAL_SCALE, self.product_scale))
        assert lo <= hi
        return lo, hi, "sign_uncertain"

    def tail_upper(self):
        totals = [factor.tail(GRID)[1] for factor in self.factors]
        numerator = sum(2*weight*(GAUSSIAN_SCALE*(totals[i]+totals[j])-totals[i]*totals[j])
                        for i, j, weight in self.alternate)
        return ceil_div(numerator*INTEGRAL_SCALE, self.product_scale)

    def integrate(self, tolerance):
        leaves = []
        ids = count()
        lower = upper = 0
        grid_area = 0
        counts = Counter()

        def add(i, j, width, mult):
            nonlocal lower, upper, grid_area
            assert 0 <= i <= j <= GRID-width and (i == j or i+width <= j)
            assert mult == (1 if i == j else 2)
            lo, hi, status = self.cell(i, j, width)
            assert 0 <= lo <= hi
            lower += lo*mult
            upper += hi*mult
            grid_area += width**2*mult
            counts[status] += mult
            if hi > lo and width > 1 and status == "sign_uncertain":
                heapq.heappush(leaves, (-mult*(hi-lo), next(ids), (i, j, width, mult, lo, hi)))

        add(0, 0, GRID, 1)
        target = int(tolerance*INTEGRAL_SCALE)
        subdivisions = 0
        while upper-lower > target:
            if not leaves:
                raise ArithmeticError("The adaptive partition exhausted its grid before reaching the tolerance")
            _, _, (i, j, width, mult, lo, hi) = heapq.heappop(leaves)
            lower -= lo*mult
            upper -= hi*mult
            grid_area -= width**2*mult
            counts["sign_uncertain"] -= mult
            subdivisions += 1
            half = width//2
            if i == j:
                add(i, j, half, 1)
                add(i, j+half, half, 2)
                add(i+half, j+half, half, 1)
            else:
                for a in (i, i+half):
                    for b in (j, j+half):
                        add(a, b, half, 2)
        assert grid_area == GRID**2
        tail = self.tail_upper()
        assert 0 <= tail <= INTEGRAL_SCALE
        bound = self.multiplier*LEVEL + F(upper+tail, INTEGRAL_SCALE)
        return {"cutoff": self.cutoff, "maximum_partition_depth": GRID.bit_length()-1,
                "integration_tolerance": str(tolerance), "gaussian_denominator": GAUSSIAN_SCALE,
                "integral_denominator": INTEGRAL_SCALE, "subdivisions": subdivisions,
                "terminal_cells": dict(counts), "null_size_multiplier": str(self.multiplier),
                "bounded_domain_positive_part_lower": str(F(lower, INTEGRAL_SCALE)),
                "bounded_domain_positive_part_upper": str(F(upper, INTEGRAL_SCALE)),
                "unbounded_tail_upper": str(F(tail, INTEGRAL_SCALE)), "power_upper": str(bound)}


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path, default=HERE/"Weak_Dual_Witness.json")
    parser.add_argument("--record", type=Path, default=HERE/"Weak_Dual_Integral.json")
    parser.add_argument("--cutoff", type=int, default=12)
    parser.add_argument("--tolerance", type=F, default=F(1, 500_000_000))
    parser.add_argument("--arb", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    assert args.cutoff > 0 and args.tolerance > 0
    backend = IntegerFolded
    if args.arb:
        from flint import ctx

        ctx.prec = 192
        backend = ArbFolded
    record = DualIntegral(json.loads(args.witness.read_bytes()), backend, args.cutoff).integrate(args.tolerance)
    if args.write:
        args.record.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8", newline="\n")
    else:
        assert record == json.loads(args.record.read_bytes())
    for key in ("bounded_domain_positive_part_lower", "bounded_domain_positive_part_upper", "unbounded_tail_upper", "power_upper"):
        print(f"{key}: {float(F(record[key])):.15g}", flush=True)
    print(f"PASS B.4 dual ({backend.__name__}): {record['subdivisions']} adaptive subdivisions.", flush=True)


if __name__ == "__main__":
    main()
