"""Certify the all-variance size and power of a weak-signal rejection array."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np

from gaussian_enclosures import ceil_div, integer_bins


HERE = Path(__file__).resolve().parent
LEVEL, SHIFT = F(1, 20), F(7, 6)
VARIANCE_SCALE = 2**28
PROBABILITY_SCALE = 2**34
CONDITIONAL_SCALE = 2**27
MAX_I64 = np.iinfo(np.int64).max


def read_rule(witness):
    n, cutoff = witness["finite_observation_slabs"], F(witness["last_finite_observation_edge"])
    denominator = witness["weight_denominator"]
    assert isinstance(n, int) and n > 0 and cutoff > 0
    assert isinstance(denominator, int) and 0 < denominator <= MAX_I64
    edges = tuple(F(i, n)*cutoff for i in range(n+1))
    weights = np.zeros((n+1, n+1), dtype=np.int64)
    assert len(witness["row_runs"]) == n+1
    for row, runs in zip(weights, witness["row_runs"], strict=True):
        previous = 0
        for lo, hi, w in runs:
            assert all(isinstance(value, int) for value in (lo, hi, w))
            assert previous <= lo < hi <= n+1 and 0 < w <= denominator
            row[lo:hi] = w
            previous = hi
    assert np.array_equal(weights, weights.T)
    return edges, weights, denominator


def variance_nodes(relative_step_denominator):
    ticks = [VARIANCE_SCALE//2]
    right = 2*VARIANCE_SCALE
    while ticks[-1] < right:
        next_tick = min(right, ticks[-1]+ticks[-1]//relative_step_denominator)
        assert next_tick > ticks[-1]
        ticks.append(next_tick)
    return tuple(F(t, VARIANCE_SCALE) for t in ticks)


def masses(edges, nodes, shift):
    lower, upper = zip(*(integer_bins(edges, variance, shift, PROBABILITY_SCALE) for variance in nodes), strict=True)
    return np.asarray(lower, dtype=np.int64), np.asarray(upper, dtype=np.int64)


def last_contraction(first, second, upper):
    n = len(first)
    best, position = (0 if upper else MAX_I64), (0, 0)
    pick = np.argmax if upper else np.argmin
    assert int(first.max())*int(second.sum(axis=1).max()) <= MAX_I64
    for start in range(0, n, 96):
        part = first[start:start+96] @ second.T
        row, column = np.unravel_index(pick(part), part.shape)
        candidate = int(part[row, column])
        if (candidate > best if upper else candidate < best):
            best, position = candidate, (start+int(row), int(column))
    return best, position


def compute(witness, relative_step_denominator):
    edges, weights, denominator = read_rule(witness)
    nodes = variance_nodes(relative_step_denominator)
    h = max((b-a)/a for a, b in zip(nodes[:-1], nodes[1:], strict=True))
    assert 0 < h <= F(1, relative_step_denominator)
    center_lo, center_hi = masses(edges, nodes, F(0))
    signal_lo, _ = masses(edges, nodes, SHIFT)
    divisor, remainder = divmod(PROBABILITY_SCALE*denominator, CONDITIONAL_SCALE)
    assert remainder == 0 and divisor > 0
    assert int(center_hi.sum(axis=1).max())*denominator + divisor-1 <= MAX_I64

    # Enclose the conditional randomized rejection probability before the second contraction.
    projected_lo = (center_lo @ weights)//divisor
    projected_hi = (center_hi @ weights + divisor-1)//divisor
    max_size, null_index = last_contraction(projected_hi, center_hi, upper=True)
    min_power, alt_index = last_contraction(projected_lo, signal_lo, upper=False)
    alt_index = alt_index[::-1]  # report signal variance first
    scale = CONDITIONAL_SCALE*PROBABILITY_SCALE
    size_nodes, power_nodes = F(max_size, scale), F(min_power, scale)

    # Bound each log-variance second derivative of any [0,1]-valued risk.
    t2 = SHIFT**2
    assert 7-2-t2 > 0 and (7-2-t2)**2 >= (1+t2)*(4+t2)
    center_curvature, signal_curvature = F(1, 2), F(7, 8)
    size_padding = 2*center_curvature*h*h/8
    power_padding = (center_curvature+signal_curvature)*h*h/8
    size_upper = size_nodes+size_padding
    level_factor = min(F(1), LEVEL/size_upper)
    bound = level_factor*(power_nodes-power_padding)
    assert 0 < bound < 1 and level_factor*size_upper <= LEVEL
    return {"observation_bins_per_axis": len(edges), "last_finite_observation_edge": str(edges[-1]),
            "variance_nodes_per_axis": len(nodes), "variance_node_denominator": VARIANCE_SCALE,
            "relative_step_denominator": relative_step_denominator, "log_variance_step_upper": str(h),
            "probability_denominator": PROBABILITY_SCALE, "conditional_probability_denominator": CONDITIONAL_SCALE,
            "maximum_node_size_upper": str(size_nodes), "minimum_node_power_lower": str(power_nodes),
            "size_extremal_grid_point": [str(nodes[i]) for i in null_index],
            "power_extremal_grid_point_signal_first": [str(nodes[i]) for i in alt_index],
            "size_interpolation_error": str(size_padding), "power_interpolation_error": str(power_padding),
            "unscaled_size_upper": str(size_upper), "level_repair": str(level_factor), "power_lower": str(bound)}


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path, default=HERE/"Weak_Primal_Witness.json")
    parser.add_argument("--record", type=Path, default=HERE/"Weak_Primal_Risks.json")
    parser.add_argument("--relative-step-denominator", type=int, default=2048)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    assert args.relative_step_denominator > 0
    record = compute(json.loads(args.witness.read_bytes()), args.relative_step_denominator)
    if args.write:
        args.record.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8", newline="\n")
    else:
        assert record == json.loads(args.record.read_bytes())
    for name in ("maximum_node_size_upper", "minimum_node_power_lower", "unscaled_size_upper", "power_lower"):
        print(f"{name}: {float(F(record[name])):.15g}", flush=True)
    print(f"PASS B.4 primal: {record['variance_nodes_per_axis']} variance nodes per axis, signed interpolation checked.", flush=True)


if __name__ == "__main__":
    main()
