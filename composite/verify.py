"""Verify Certificate B.6 using the bundled witness and integer enclosures."""

from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np

from integer_gaussian import folded_ticks
from monotone_dual import curvature, decimal, dual_bound, sidak_benchmark, verify_orientation

ROOT = Path(__file__).resolve().parent
LEVEL = F(1, 20)
MASS_BITS = 25
PER_OCTAVE = 192
SHIFT_MESH = F(1, 8)
MAX_I64 = np.iinfo(np.int64).max


def shift_nodes(lo, hi):
    nodes = [lo]
    while nodes[-1] + SHIFT_MESH < hi:
        nodes.append(nodes[-1] + SHIFT_MESH)
    return [*nodes, hi]


def exact_witness(record):
    rule = record["rule"]
    knots = [F(x) for x in rule["knots"]]
    assert knots[0] == 0 and all(a < b for a, b in zip(knots[:-1], knots[1:], strict=True))
    assert len(knots) == 49 and knots[-1] == 24 and rule["denominator"] == 4096
    n = len(knots)
    row, col = np.triu_indices(n)
    weights = np.array(rule["weights"], dtype=np.int64)
    assert weights.size == row.size and np.all((weights >= 0) & (weights <= rule["denominator"]))
    table = np.empty((n,n), dtype=np.int64)
    table[row,col] = table[col,row] = weights
    assert np.all(table[-1,:] == rule["denominator"])
    return [*knots, None], table


def check(record):
    assert record["r"] == 4
    shift0 = F(record["d0"])
    assert shift0 == F(67, 8)
    edges, policy = exact_witness(record)
    scale = 2**MASS_BITS
    denomin = record["rule"]["denominator"] * scale**2
    sds = [F(PER_OCTAVE+i, PER_OCTAVE) for i in range(PER_OCTAVE)]
    sds.extend(F(2*(PER_OCTAVE+i), PER_OCTAVE) for i in range(PER_OCTAVE+1))
    shifts = shift_nodes(shift0, edges[-2])

    p = [folded_ticks(edges, sd**2, F(0), MASS_BITS)[:2] for sd in sds]
    p_lo = np.array([row[0] for row in p], dtype=np.int64)
    p_hi = np.array([row[1] for row in p], dtype=np.int64)
    max_raw_p_sum = int(p_hi.sum(axis=1).max())
    assert max_raw_p_sum >= scale >= int(p_lo.sum(axis=1).max())
    assert record["rule"]["denominator"] * max_raw_p_sum**2 <= MAX_I64
    null_grid = F(int((p_hi @ policy @ p_hi.T).max()), denomin)
    log_variance_mesh = F(2, PER_OCTAVE)
    size_remainder = 2*curvature(F(0))*log_variance_mesh**2/8
    size_upper = null_grid+size_remainder
    calibrate = min(F(1), LEVEL/size_upper)
    signal_cost = policy @ p_lo.T

    node_lowers = []
    for shift in shifts:
        q_lo = np.array([folded_ticks(edges, sd**2, shift, MASS_BITS)[0] for sd in sds], dtype=np.int64)
        assert int(q_lo.sum(axis=1).max()) <= scale
        node_lowers.append(F(int((q_lo @ signal_cost).min()), denomin))

    slabs = []
    for left, right, a, b in zip(shifts[:-1], shifts[1:], node_lowers[:-1], node_lowers[1:], strict=True):
        interpolation = ((curvature(F(0))+curvature(right))*log_variance_mesh**2
                         +F(71,100)*(right-left)**2)/8
        slabs.append((min(a,b)-interpolation, left, right, interpolation))
    compact, left, right, interpolation = min(slabs)
    # For d >= the last finite edge and sd >= 1, the shifted normal
    # already has at least half its mass above that edge. This row rejects.
    tail = F(1,2)
    global_lower = calibrate*min(compact,tail)
    fixed_case_upper = dual_bound(F(record["r"]), shift0, F(119, 16))
    assert global_lower > fixed_case_upper
    return {
        "r": record["r"], "d0": str(shift0), "level": str(LEVEL),
        "last_finite_observation_edge": str(edges[-2]), "sd_nodes": len(sds), "shift_nodes": len(shifts),
        "outward_normal_mass_denominator": scale, "max_log_variance_mesh": str(log_variance_mesh),
        "size_grid_upper": str(null_grid), "size_interpolation_allowance": str(size_remainder),
        "uncalibrated_size_upper": str(size_upper), "finite_sample_calibration": str(calibrate),
        "power_lower_at_each_shift_node": {str(x): str(y) for x,y in zip(shifts, node_lowers, strict=True)},
        "least_certified_shift_slab": [str(left),str(right)], "its_interpolation_allowance": str(interpolation),
        "compact_domain_power_lower_uncalibrated": str(compact), "tail_power_lower_uncalibrated": str(tail),
        "composite_power_lower": str(global_lower),
        "composite_power_lower_decimal": decimal(global_lower),
        "whole_monotone_class_power_upper": str(fixed_case_upper),
        "whole_monotone_class_power_upper_decimal": decimal(fixed_case_upper, upper=True),
        "composite_gap_lower": str(global_lower - fixed_case_upper),
        "composite_gap_lower_decimal": decimal(global_lower - fixed_case_upper),
    }


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    verify_orientation()
    witness = json.loads((ROOT / "Composite_Witness.json").read_text(encoding="utf-8"))
    certified = check(witness)
    expected = (ROOT / "Composite_Certificate.json").read_text(encoding="utf-8")
    assert json.dumps(certified, indent=2) + "\n" == expected
    assert decimal(100 * F(certified["composite_power_lower"]), places=3) == "43.039"
    assert decimal(100 * F(certified["whole_monotone_class_power_upper"]),
                   places=3, upper=True) == "37.188"
    assert decimal(100 * F(certified["composite_gap_lower"]), places=4) == "5.8519"
    benchmark = sidak_benchmark(F(4), F(67, 8))
    expected_benchmark = (ROOT / "Sidak_Benchmark.json").read_text(encoding="utf-8")
    assert json.dumps(benchmark, indent=2) + "\n" == expected_benchmark
    lo = decimal(100 * F(benchmark["power_lower"]), places=3)
    hi = decimal(100 * F(benchmark["power_upper"]), places=3, upper=True)
    assert (lo, hi) == ("28.403", "28.404")
    for field in ("composite_power_lower_decimal", "whole_monotone_class_power_upper_decimal",
                  "composite_gap_lower_decimal", "least_certified_shift_slab"):
        print(field, certified[field], flush=True)
    print(f"Sidak worst-case power: [{lo}, {hi}] percent.", flush=True)
    print("PASS Certificate B.6, all rational fields and directed displays.", flush=True)


if __name__ == "__main__":
    main()
