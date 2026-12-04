"""Verify the moderate benchmark using Arb enclosures and exact integers."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from flint import arb, ctx
import numpy as np


ROOT = Path(__file__).resolve().parent
ALPHA, A, B, SHIFT = F(1, 20), F(4, 5), F(5, 4), F(5, 2)
VARIANCE_SLABS = 320
RISK_SCALE = 2**31
DUAL_SLABS, DUAL_BITS, ROW_BITS = 32768, 36, 48
MULTIPLIER = F(489, 128)
FREE_BACKGROUND, FREE_MULTIPLIER = F(461611, 500000), F(979, 256)
FREE_UPPER_SLABS, RATIO_SCALE = 2048, 2**24
MAX_I64 = int(np.iinfo(np.int64).max)


def ball(rational):
    return arb(rational.numerator) / rational.denominator


def floor_dyadic(endpoint):
    mantissa, exponent = map(int, endpoint.man_exp())
    return mantissa << exponent if exponent >= 0 else mantissa >> -exponent


def probability_ticks(value, scale):
    scaled = value * scale
    lower = max(0, floor_dyadic(scaled.lower()))
    upper = min(scale, -floor_dyadic(-scaled.upper()))
    assert 0 <= lower <= upper <= scale
    return lower, upper


def observation_grid(slabs, end):
    return tuple(end * F(i, slabs) for i in range(slabs + 1)) + (None,)


def folded_enclosures(edges, variance, shift, scale, backend, *, tails=False):
    sd, root_two, mean = ball(variance).sqrt(), arb(2).sqrt(), ball(shift)
    if backend == "survival":
        values = [arb(1)]
        for edge in edges[1:-1]:
            z = ball(edge) / sd
            values.append((((z - mean) / root_two).erfc() + ((z + mean) / root_two).erfc()) / 2)
        values.append(arb(0))
        differences = (x - y for x, y in zip(values[:-1], values[1:], strict=True))
    else:
        cdf = [arb(0)]
        for edge in edges[1:-1]:
            z = ball(edge) / sd
            cdf.append((((z - mean) / root_two).erf() + ((z + mean) / root_two).erf()) / 2)
        cdf.append(arb(1))
        differences = (y - x for x, y in zip(cdf[:-1], cdf[1:], strict=True))
        if tails:
            values = [1 - value for value in cdf]
    lower, upper = zip(*(probability_ticks(x, scale) for x in differences), strict=True)
    assert sum(lower) <= scale <= sum(upper)
    tail_bounds = tuple(probability_ticks(x, scale) for x in values) if tails else ()
    return lower, upper, tail_bounds


def load_policy(path):
    original = path.read_bytes()
    policy = json.loads(original)
    assert list(map(F, policy["variance_interval"])) == [A, B]
    assert F(policy["level"]) == ALPHA and F(policy["standardized_signal"]) == SHIFT
    slabs = policy["finite_observation_slabs"]
    end = F(policy["last_finite_observation_edge"])
    scale = policy["rejection_weight_denominator"]
    assert type(slabs) is int and slabs == 640 and end == 8
    assert type(scale) is int and scale == 2**24
    edges = observation_grid(slabs, end)
    bins = slabs + 1
    rows = policy["nonzero_row_runs"]
    assert len(rows) == bins
    weights = np.zeros((bins, bins), dtype=np.int64)
    for i, row in enumerate(rows):
        previous_stop = 0
        for start, stop, weight in row:
            assert all(type(x) is int for x in (start, stop, weight))
            assert previous_stop <= start < stop <= bins and 0 < weight <= scale
            weights[i, start:stop] = weight
            previous_stop = stop
    assert np.array_equal(weights, weights.T)
    return edges, weights, scale, sha256(original).hexdigest()


def node_risks(left, right, weights, scale, *, upper):
    max_mass = max(max(map(sum, left)), max(map(sum, right)))
    assert scale * max_mass + scale - 1 <= MAX_I64
    assert max_mass**2 <= MAX_I64
    left_array = np.asarray(left, dtype=np.int64)
    right_array = np.asarray(right, dtype=np.int64)
    inner = left_array @ weights
    if upper:
        inner += scale - 1
    inner //= scale
    return inner @ right_array.T


def primal_bound(witness, backend):
    edges, weights, scale, digest = load_policy(witness)
    nodes = [A + (B - A) * F(i, VARIANCE_SLABS) for i in range(VARIANCE_SLABS + 1)]
    null = [folded_enclosures(edges, variance, F(0), RISK_SCALE, backend) for variance in nodes]
    shifted = [folded_enclosures(edges, variance, SHIFT, RISK_SCALE, backend)[0] for variance in nodes]
    null_lower = [result[0] for result in null]
    null_upper = [result[1] for result in null]

    size = node_risks(null_upper, null_upper, weights, scale, upper=True)
    power = node_risks(shifted, null_lower, weights, scale, upper=False)
    size_at = np.unravel_index(size.argmax(), size.shape)
    power_at = np.unravel_index(power.argmin(), power.shape)
    size_at_nodes = F(int(size[size_at]), RISK_SCALE**2)
    power_at_nodes = F(int(power[power_at]), RISK_SCALE**2)

    # Bounds for absolute second derivatives of the risks in log variance.
    assert (17 - 2 - SHIFT**2)**2 >= (4 + SHIFT**2) * (1 + SHIFT**2)
    assert 17 - 2 - SHIFT**2 > 0
    h = (B - A) / (A * VARIANCE_SLABS)
    size_error = h**2 / 8
    power_error = F(21, 64) * h**2
    size_full = size_at_nodes + size_error
    power_full = power_at_nodes - power_error
    repair = min(F(1), ALPHA / size_full)
    assert power_full > 0 and repair * size_full <= ALPHA
    return {
        "witness_sha256": digest,
        "observation_bins": len(edges) - 1,
        "variance_nodes_per_axis": len(nodes),
        "probability_denominator": RISK_SCALE,
        "maximum_node_size_upper": str(size_at_nodes),
        "maximum_node_size_location": [str(nodes[i]) for i in size_at],
        "minimum_node_power_lower_either_signal_axis": str(power_at_nodes),
        "minimum_node_power_location_signal_axis_first": [str(nodes[i]) for i in power_at],
        "log_variance_step_upper": str(h),
        "size_interpolation_error_upper": str(size_error),
        "power_interpolation_error_upper": str(power_error),
        "size_upper_before_level_repair": str(size_full),
        "level_repair": str(repair),
        "size_upper": str(repair * size_full),
        "power_lower": str(repair * power_full),
    }


def ceil_div(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def dual_bound(backend):
    edges = observation_grid(DUAL_SLABS, F(8))
    scale, row_scale = 2**DUAL_BITS, 2**ROW_BITS
    lo_null, _, tail_null = folded_enclosures(edges, B, F(0), scale, backend, tails=True)
    _, hi_center, tail_center = folded_enclosures(edges, A, F(0), scale, backend, tails=True)
    _, hi_shifted, tail_shifted = folded_enclosures(edges, A, SHIFT, scale, backend, tails=True)

    # Floor rounding for null vertices and ceiling rounding for alternative vertices.
    null_rows = (*lo_null, 0)
    center_rows, shifted_rows = (0, *hi_center), (0, *hi_shifted)
    # Index suffixes by length, from the empty suffix to every vertex.
    null_tails = np.array([0, *(x[0] for x in reversed(tail_null))], dtype=np.int64)
    center_tails = np.array([*(x[1] for x in reversed(tail_center)), scale], dtype=np.int64)
    shifted_tails = np.array([*(x[1] for x in reversed(tail_shifted)), scale], dtype=np.int64)
    assert len(null_tails) == len(center_tails) == len(shifted_tails) == len(edges) + 1
    assert (int(null_tails[0]), int(center_tails[0]), int(shifted_tails[0])) == (0, 0, 0)

    null_shift = 2 * DUAL_BITS - ROW_BITS
    alt_shift = null_shift + 1
    alt_round = 2**alt_shift - 1
    assert max(null_rows) * scale <= MAX_I64
    assert (max(center_rows) + max(shifted_rows)) * scale + alt_round <= MAX_I64
    q_sum = row_scale * (sum(center_rows) + sum(shifted_rows))
    q_cost_upper = ceil_div(q_sum, 2 * scale) + len(edges)
    assert MULTIPLIER.numerator * row_scale + MULTIPLIER.denominator * q_cost_upper <= MAX_I64

    frontier = np.zeros(len(edges) + 1, dtype=np.int64)
    for p, c, s in zip(null_rows, center_rows, shifted_rows, strict=True):
        p_lower = (p * null_tails) >> null_shift
        q_upper = (s * center_tails + c * shifted_tails + alt_round) >> alt_shift
        row_cost = MULTIPLIER.denominator * q_upper - MULTIPLIER.numerator * p_lower
        # Successive rows of an upper set can only have longer suffixes.
        frontier = np.maximum.accumulate(frontier + row_cost)

    optimum_ticks = int(frontier[-1])
    assert optimum_ticks >= 0
    remainder = F(optimum_ticks, MULTIPLIER.denominator * row_scale)
    return {
        "finite_observation_slabs": DUAL_SLABS,
        "last_finite_observation_edge": "8",
        "lattice_vertices_per_axis": len(edges),
        "size_multiplier": str(MULTIPLIER),
        "one_dimensional_probability_denominator": scale,
        "row_probability_denominator": row_scale,
        "frontier_maximum_integer": optimum_ticks,
        "dual_remainder_upper": str(remainder),
        "power_upper": str(MULTIPLIER * ALPHA + remainder),
    }


def monotone_feasible_bound(backend):
    threshold = F(2500457, 1000000)
    edges = (F(0), threshold, None)
    scale = 2**DUAL_BITS
    _, _, high = folded_enclosures(edges, B, F(0), scale, backend, tails=True)
    _, _, central = folded_enclosures(edges, A, F(0), scale, backend, tails=True)
    _, _, shifted = folded_enclosures(edges, A, SHIFT, scale, backend, tails=True)
    size = 1 - (1 - F(high[1][1], scale))**2
    power = 1 - (1 - F(central[1][0], scale)) * (1 - F(shifted[1][0], scale))
    assert size <= ALPHA
    return {"max_test_threshold": str(threshold), "size_upper": str(size), "power_lower": str(power)}


def ratio_enclosures(edges):
    """Enclose the two univariate likelihood ratios on every observation bin."""
    central_scale = ball(B / FREE_BACKGROUND).sqrt()
    central_decay = ball((1 / FREE_BACKGROUND - 1 / B) / 2)
    decay = ball((1 / A - 1 / B) / 2)
    frequency = ball(SHIFT) / ball(A).sqrt()
    peak = frequency / (2 * decay)
    prefactor = ball(B / A).sqrt() * (frequency**2 / (4 * decay) - ball(SHIFT**2 / 2)).exp() / 2

    def factors(x):
        return (
            central_scale * (-central_decay * x**2).exp(),
            (-decay * (x - peak)**2).exp(),
            (-decay * (x + peak)**2).exp(),
        )

    def ticks(lower_bound, upper_bound):
        lower = max(0, floor_dyadic((lower_bound * RATIO_SCALE).lower()))
        upper = -floor_dyadic(-(upper_bound * RATIO_SCALE).upper())
        assert 0 <= lower <= upper
        return lower, upper

    points = [ball(edge) for edge in edges[:-1]] + [None]
    values = [factors(point) for point in points[:-1]] + [(arb(0), arb(0), arb(0))]
    central, shifted = [], []
    for i, (left, right) in enumerate(zip(values[:-1], values[1:], strict=True)):
        central.append(ticks(right[0], left[0]))
        vertex_outside = points[i] > peak or (points[i + 1] is not None and points[i + 1] < peak)
        peak_lower = min(left[1].lower(), right[1].lower())
        peak_upper = max(left[1].upper(), right[1].upper()) if vertex_outside else arb(1)
        shifted.append(ticks(prefactor * (peak_lower + right[2]), prefactor * (peak_upper + left[2])))
    return np.asarray(central, dtype=np.int64).T, np.asarray(shifted, dtype=np.int64).T


def unrestricted_dual_bound(backend):
    """Use one feasible nuisance mixture to upper-bound all-test maximin power."""
    assert A <= FREE_BACKGROUND <= B and FREE_MULTIPLIER > 0
    edges = observation_grid(FREE_UPPER_SLABS, F(8))
    scale = 2**DUAL_BITS
    ratio_denom = 2 * RATIO_SCALE**2
    multiplier_ticks = FREE_MULTIPLIER * ratio_denom
    assert multiplier_ticks.denominator == 1
    multiplier_ticks = int(multiplier_ticks)
    (c_lo, c_hi), (s_lo, s_hi) = ratio_enclosures(edges)
    assert 2 * int(c_hi.max()) * int(s_hi.max()) <= MAX_I64 and multiplier_ticks <= MAX_I64

    p_lo, p_hi, _ = folded_enclosures(edges, B, F(0), scale, backend)
    _, central_hi, _ = folded_enclosures(edges, FREE_BACKGROUND, F(0), scale, backend)
    _, shifted_hi, _ = folded_enclosures(edges, A, SHIFT, scale, backend)
    p_lo, p_hi, central_hi, shifted_hi = map(
        lambda values: np.asarray(values, dtype=np.int64),
        (p_lo, p_hi, central_hi, shifted_hi),
    )
    assert scale + len(p_hi) <= MAX_I64
    certain_null, certain_alt, uncertain_cost, uncertain_count = 0, 0, 0, 0
    for i in range(len(p_hi)):
        lo = s_lo[i] * c_lo + c_lo[i] * s_lo
        hi = s_hi[i] * c_hi + c_hi[i] * s_hi
        certain = lo >= multiplier_ticks
        uncertain = np.flatnonzero((lo < multiplier_ticks) & (hi > multiplier_ticks))
        certain_null += int(p_lo[i]) * int(p_lo[certain].sum())
        certain_alt += int(shifted_hi[i]) * int(central_hi[certain].sum())
        certain_alt += int(central_hi[i]) * int(shifted_hi[certain].sum())
        uncertain_cost += int(p_hi[i]) * sum(
            int(p_hi[j]) * (int(hi[j]) - multiplier_ticks) for j in uncertain
        )
        uncertain_count += len(uncertain)

    certain_cost = F(certain_alt, 2 * scale**2) - FREE_MULTIPLIER * F(certain_null, scale**2)
    uncertain_bound = F(uncertain_cost, scale**2 * ratio_denom)
    upper = FREE_MULTIPLIER * ALPHA + certain_cost + uncertain_bound
    assert certain_cost >= 0 and upper <= F("0.390947")
    return {
        "signal_axis_variance": str(A),
        "background_axis_variance": str(FREE_BACKGROUND),
        "size_multiplier": str(FREE_MULTIPLIER),
        "observation_bins": len(edges) - 1,
        "uncertain_sign_bins": uncertain_count,
        "positive_cells_cost_upper": str(certain_cost),
        "sign_uncertain_cells_cost_upper": str(uncertain_bound),
        "power_upper": str(upper),
    }


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("survival", "cdf"), default="survival")
    parser.add_argument("--witness", type=Path, default=ROOT / "Moderate_Free_Witness.json")
    parser.add_argument("--write-report", type=Path)
    args = parser.parse_args()
    ctx.prec = 192 if args.backend == "survival" else 256

    primal = primal_bound(args.witness, args.backend)
    lower = F(primal["power_lower"])
    print(f"Unrestricted full-rectangle power >= {float(lower):.12f}", flush=True)
    dual = dual_bound(args.backend)
    upper = F(dual["power_upper"])
    print(f"Monotone minimax power <= {float(upper):.12f}", flush=True)
    monotone = monotone_feasible_bound(args.backend)
    unrestricted_upper = unrestricted_dual_bound(args.backend)
    assert F(monotone["power_lower"]) <= upper and lower <= F(unrestricted_upper["power_upper"])
    gap = lower - upper
    gap_upper = F(unrestricted_upper["power_upper"]) - F(monotone["power_lower"])
    assert lower >= F("0.39093") and upper <= F("0.38711") and gap >= F("0.00382")
    assert gap <= gap_upper < F("0.004")
    report = {
        "variance_interval_each_axis": [str(A), str(B)],
        "level": str(ALPHA),
        "standardized_signal_each_axis": str(SHIFT),
        "unrestricted_primal": primal,
        "monotone_dual": dual,
        "monotone_primal_check": monotone,
        "unrestricted_dual_check": unrestricted_upper,
        "power_gap_lower_probability": str(gap),
        "power_gap_lower_percentage_points": str(100 * gap),
        "power_gap_upper_probability": str(gap_upper),
        "power_gap_upper_percentage_points": str(100 * gap_upper),
    }
    if args.write_report:
        args.write_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    else:
        saved = json.loads((ROOT / "Moderate_Benchmark_Certificate.json").read_text(encoding="utf-8"))
        assert report == saved
    print(
        f"PASS ({args.backend}): gap in [{float(100 * gap):.9f}, {float(100 * gap_upper):.9f}] percentage points.",
        flush=True,
    )


if __name__ == "__main__":
    main()
