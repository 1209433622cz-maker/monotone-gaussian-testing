"""Recompute Certificate B.2 using integer Gaussian bounds and an independent assembly."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np

from integer_gaussian import UNIT, bounds_at_scale, ceil_div, folded_ticks, negative_exp_ticks, sqrt_bounds


ROOT = Path(__file__).resolve().parent
A, B, SHIFT, LEVEL = F(4, 5), F(5, 4), F(5, 2), F(1, 20)
MAX_I64 = int(np.iinfo(np.int64).max)


def knots(slabs):
    return tuple(F(8*i, slabs) for i in range(slabs + 1)) + (None,)


def read_record(name):
    return json.loads((ROOT / name).read_bytes())


def assert_matches(actual, expected):
    for name, value in actual.items():
        assert expected[name] == value, (name, expected[name], value)


def convolve_runs(ticks, runs, denominator, *, up):
    ticks = np.asarray(ticks, dtype=np.int64)
    subtotal = np.pad(np.cumsum(ticks, axis=1), ((0, 0), (1, 0)))
    max_mass = int(subtotal[:, -1].max())
    assert denominator * max_mass + denominator - 1 <= MAX_I64
    values = np.zeros_like(ticks)
    for index, row in enumerate(runs):
        column = values[:, index]
        for start, stop, weight in row:
            column += weight * (subtotal[:, stop] - subtotal[:, start])
        if up:
            column += denominator - 1
        column //= denominator
    assert int(values.max()) * max_mass <= MAX_I64
    return values


def check_free(record):
    witness_path = ROOT / "Moderate_Free_Witness.json"
    witness = read_record(witness_path.name)
    count, scale, weight_scale = 641, 2**31, 2**24
    runs = witness["nonzero_row_runs"]
    assert witness["finite_observation_slabs"] == count - 1
    assert F(witness["last_finite_observation_edge"]) == 8
    assert witness["rejection_weight_denominator"] == weight_scale
    assert list(map(F, witness["variance_interval"])) == [A, B]
    assert F(witness["level"]) == LEVEL and F(witness["standardized_signal"]) == SHIFT
    assert len(runs) == count
    array = np.zeros((count, count), dtype=np.int64)
    for i, row in enumerate(runs):
        endpoint = 0
        for start, stop, weight in row:
            assert all(type(x) is int for x in (start, stop, weight))
            assert endpoint <= start < stop <= count and 0 < weight <= weight_scale
            array[i, start:stop] = weight
            endpoint = stop
    assert np.array_equal(array, array.T)

    edges = knots(count - 1)
    nodes = [A + (B-A) * F(i, 320) for i in range(321)]
    centers = [folded_ticks(edges, v, F(0), 31) for v in nodes]
    shifted = [folded_ticks(edges, v, SHIFT, 31)[0] for v in nodes]
    null_lo = np.asarray([result[0] for result in centers], dtype=np.int64)
    null_hi = np.asarray([result[1] for result in centers], dtype=np.int64)
    assert max(int(null_hi.sum(axis=1).max()), max(map(sum, shifted)))**2 <= MAX_I64
    size = convolve_runs(null_hi, runs, weight_scale, up=True) @ null_hi.T
    power = convolve_runs(shifted, runs, weight_scale, up=False) @ null_lo.T
    size_at = np.unravel_index(size.argmax(), size.shape)
    power_at = np.unravel_index(power.argmin(), power.shape)
    node_size, node_power = F(int(size[size_at]), scale**2), F(int(power[power_at]), scale**2)

    # Verify a bound on half the L1 norm of the log-variance second derivative.
    room = 17 - 2 - SHIFT**2
    assert room > 0 and room**2 >= (4 + SHIFT**2) * (1 + SHIFT**2)
    log_step = (B-A) / (320*A)
    size_extra, power_extra = log_step**2 / 8, F(21, 8) * log_step**2 / 8
    size_full = node_size + size_extra
    repair = min(F(1), LEVEL / size_full)
    result = repair * (node_power - power_extra)
    assert_matches({
        "witness_sha256": sha256(witness_path.read_bytes()).hexdigest(),
        "observation_bins": count,
        "variance_nodes_per_axis": len(nodes),
        "probability_denominator": scale,
        "maximum_node_size_upper": str(node_size),
        "maximum_node_size_location": [str(nodes[i]) for i in size_at],
        "minimum_node_power_lower_either_signal_axis": str(node_power),
        "minimum_node_power_location_signal_axis_first": [str(nodes[i]) for i in power_at],
        "log_variance_step_upper": str(log_step),
        "size_interpolation_error_upper": str(size_extra),
        "power_interpolation_error_upper": str(power_extra),
        "size_upper_before_level_repair": str(size_full),
        "level_repair": str(repair),
        "size_upper": str(repair*size_full),
        "power_lower": str(result),
    }, record)
    return result


def max_staircase(rows, columns):
    state = np.zeros(columns, dtype=np.int64)
    for row in rows:
        # Column thresholds are nonincreasing as the row coordinate grows.
        state = row + np.maximum.accumulate(state[::-1])[::-1]
    return int(state.max())


def check_staircase_orientation():
    atoms = ((3, 2, 4), (2, 5, 3), (1, 2, 7))
    m = len(atoms[0]) + 1
    p, c, d = [*atoms[0], 0], [0, *atoms[1]], [0, *atoms[2]]
    cell = [[5*(c[i]*d[j] + d[i]*c[j]) - 13*p[i]*p[j] for j in range(m)] for i in range(m)]
    rows = [np.array([sum(row[j:]) for j in range(m+1)], dtype=np.int64) for row in cell]
    exhaustive = max(
        sum(sum(cell[i][j:]) for i, j in enumerate(reversed(cuts)))
        for cuts in combinations_with_replacement(range(m+1), m)
    )
    assert max_staircase(rows, m+1) == exhaustive


def check_monotone_dual(record):
    check_staircase_orientation()
    slabs, precision, rowscale, multiplier = 32768, 36, 2**48, F(489, 128)
    edges = knots(slabs)
    scale = 2**precision
    p, _, p_tail, _ = folded_ticks(edges, B, F(0), precision)
    _, c, _, c_tail = folded_ticks(edges, A, F(0), precision)
    _, d, _, d_tail = folded_ticks(edges, A, SHIFT, precision)
    p_tail = np.array([*p_tail, 0], dtype=np.int64)
    c_tail = np.array([scale, *c_tail], dtype=np.int64)
    d_tail = np.array([scale, *d_tail], dtype=np.int64)
    assert len(p_tail) == len(c_tail) == len(d_tail) == len(edges) + 1
    null_step = scale**2 // rowscale
    power_step = 2 * null_step
    assert max(p)*scale <= MAX_I64
    assert (max(c) + max(d))*scale + power_step - 1 <= MAX_I64
    q_total = ceil_div(rowscale * (sum(c) + sum(d)), 2*scale) + len(edges)
    assert multiplier.numerator*rowscale + multiplier.denominator*q_total <= MAX_I64

    def signed_rows():
        for p_i, c_i, d_i in zip((*p, 0), (0, *c), (0, *d), strict=True):
            null = (p_i * p_tail) // null_step
            alt = (c_i * d_tail + d_i * c_tail + power_step - 1) // power_step
            yield multiplier.denominator * alt - multiplier.numerator * null

    optimum = max_staircase(signed_rows(), len(edges) + 1)
    assert optimum >= 0
    remainder = F(optimum, rowscale * multiplier.denominator)
    result = LEVEL*multiplier + remainder
    assert_matches({
        "finite_observation_slabs": slabs,
        "last_finite_observation_edge": "8",
        "lattice_vertices_per_axis": len(edges),
        "size_multiplier": str(multiplier),
        "one_dimensional_probability_denominator": scale,
        "row_probability_denominator": rowscale,
        "frontier_maximum_integer": optimum,
        "dual_remainder_upper": str(remainder),
        "power_upper": str(result),
    }, record)
    return result


def check_monotone_witness(record):
    radius, scale = F(2500457, 10**6), 2**36
    edges = (F(0), radius, None)
    _, _, _, p = folded_ticks(edges, B, F(0), 36)
    _, _, c, _ = folded_ticks(edges, A, F(0), 36)
    _, _, d, _ = folded_ticks(edges, A, SHIFT, 36)
    size = 1 - F((scale-p[1])**2, scale**2)
    power = 1 - F((scale-c[1])*(scale-d[1]), scale**2)
    assert size <= LEVEL
    assert_matches({"max_test_threshold": str(radius), "size_upper": str(size), "power_lower": str(power)}, record)
    return power


def exp_distance_range(left, right, peak_lo, peak_hi, decay):
    lo = left - peak_hi
    if right is None:
        return F(0), F(negative_exp_ticks(decay * max(F(0), lo)**2)[1], UNIT)
    hi = right - peak_lo
    smallest = F(0) if lo <= 0 <= hi else min(lo**2, hi**2)
    largest = max(lo**2, hi**2)
    return F(negative_exp_ticks(decay*largest)[0], UNIT), F(negative_exp_ticks(decay*smallest)[1], UNIT)


def bound_likelihood_ratios(edges, variance, ratio_scale):
    d = (1/A-1/B)/2
    center_decay = (1/variance-1/B)/2
    assert d > 0 and center_decay > 0
    sd_lo, sd_hi = sqrt_bounds(A)
    peak_lo, peak_hi = SHIFT/(2*d*sd_hi), SHIFT/(2*d*sd_lo)
    amp_lo, amp_hi = sqrt_bounds(B/A)
    exp_lo, exp_hi = negative_exp_ticks(SHIFT**2/(4*A*d) - SHIFT**2/2)
    amp_lo, amp_hi = amp_lo*F(UNIT, 2*exp_hi), amp_hi*F(UNIT, 2*exp_lo)
    center_lo, center_hi = sqrt_bounds(B/variance)
    center, signal = [], []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        c_lo, c_hi = exp_distance_range(left, right, F(0), F(0), center_decay)
        first = exp_distance_range(left, right, peak_lo, peak_hi, d)
        second = exp_distance_range(left, right, -peak_hi, -peak_lo, d)
        center.append(bounds_at_scale(center_lo*c_lo, center_hi*c_hi, ratio_scale))
        signal.append(bounds_at_scale(amp_lo*(first[0]+second[0]), amp_hi*(first[1]+second[1]), ratio_scale))
    return np.asarray(center, dtype=np.int64).T, np.asarray(signal, dtype=np.int64).T


def check_free_dual(record):
    bg, cut, ratio_scale, scale = F(461611, 500000), F(979, 256), 2**24, 2**36
    assert A < bg < B and cut > 0
    edges = knots(2048)
    (c_lo, c_hi), (d_lo, d_hi) = bound_likelihood_ratios(edges, bg, ratio_scale)
    limit = cut * 2 * ratio_scale**2
    assert limit.denominator == 1
    limit = int(limit)
    assert limit <= MAX_I64 and 2*int(c_hi.max())*int(d_hi.max()) <= MAX_I64

    p_lo, p_hi, _, _ = folded_ticks(edges, B, F(0), 36)
    _, m, _, _ = folded_ticks(edges, bg, F(0), 36)
    _, s, _, _ = folded_ticks(edges, A, SHIFT, 36)
    p_e, m_e, s_e = [np.asarray(x, dtype=np.int64) for x in (p_lo, m, s)]
    assert 2*max(sum(p_lo), sum(m), sum(s)) <= MAX_I64

    positive_p = positive_q = unknown = mixed_count = 0
    for i in range(len(p_lo)):
        lo = c_lo[i]*d_lo[i:] + d_lo[i]*c_lo[i:]
        hi = c_hi[i]*d_hi[i:] + d_hi[i]*c_hi[i:]
        multiplicity = np.full(len(lo), 2, dtype=np.int64)
        multiplicity[0] = 1
        certain_weights = multiplicity * (lo >= limit)
        positive_p += p_lo[i] * int(p_e[i:] @ certain_weights)
        positive_q += s[i] * int(m_e[i:] @ certain_weights) + m[i] * int(s_e[i:] @ certain_weights)
        for j in np.flatnonzero((lo < limit) & (hi > limit)):
            mult = int(multiplicity[j])
            unknown += mult * p_hi[i] * p_hi[i+j] * (int(hi[j]) - limit)
            mixed_count += mult
    certain_cost = F(positive_q, 2*scale**2) - cut*F(positive_p, scale**2)
    unclear_cost = F(unknown, 2*scale**2*ratio_scale**2)
    result = cut*LEVEL + certain_cost + unclear_cost
    assert_matches({
        "signal_axis_variance": str(A),
        "background_axis_variance": str(bg),
        "size_multiplier": str(cut),
        "observation_bins": len(edges) - 1,
        "uncertain_sign_bins": mixed_count,
        "positive_cells_cost_upper": str(certain_cost),
        "sign_uncertain_cells_cost_upper": str(unclear_cost),
        "power_upper": str(result),
    }, record)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    report = read_record("Moderate_Benchmark_Certificate.json")
    assert list(map(F, report["variance_interval_each_axis"])) == [A, B]
    assert F(report["level"]) == LEVEL and F(report["standardized_signal_each_axis"]) == SHIFT
    lo = check_free(report["unrestricted_primal"])
    print("PASS B.2 unrestricted primal (integer masses and run contractions).", flush=True)
    hi_m = check_monotone_dual(report["monotone_dual"])
    print("PASS B.2 monotone dual (column thresholds).", flush=True)
    lo_m = check_monotone_witness(report["monotone_primal_check"])
    hi = check_free_dual(report["unrestricted_dual_check"])
    assert 0 < lo-hi_m <= hi-lo_m and lo <= hi and lo_m <= hi_m
    assert_matches({
        "power_gap_lower_probability": str(lo-hi_m),
        "power_gap_upper_probability": str(hi-lo_m),
        "power_gap_lower_percentage_points": str(100*(lo-hi_m)),
        "power_gap_upper_percentage_points": str(100*(hi-lo_m)),
    }, report)
    print("PASS B.2 independent integer audit: all four power bounds and both gap endpoints match.", flush=True)


if __name__ == "__main__":
    main()
