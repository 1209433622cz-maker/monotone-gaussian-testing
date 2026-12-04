"""Audit the numbered power certificates using folded distribution functions and rational arithmetic."""

from fractions import Fraction as F
from functools import cache
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path

from flint import arb, ctx

ROOT = Path(__file__).resolve().parent
CASES = {"severe": (F(1, 2), F(2), 192)}
LEVEL, SHIFT = F(1, 20), F(5, 2)
RULE_DENOMINATOR, ARC_DENOMINATOR = 2**18, 2**40


def exact_arb(value):
    return arb(value.numerator) / value.denominator


def rational_endpoint(value, upper):
    bound = value.upper() if upper else value.lower()
    mantissa, exponent = bound.man_exp()
    return F(int(mantissa)) * F(2)**int(exponent)


@cache
def bin_intervals(edges, variance, shift, bits):
    assert edges[-1] is None
    finite = tuple(map(F, edges[:-1]))
    assert finite[0] == 0 and all(a < b for a, b in zip(finite, finite[1:]))
    sd = exact_arb(variance).sqrt()
    d = exact_arb(shift)
    sqrt_two = arb(2).sqrt()
    cdf = [arb(0)]
    for edge in finite[1:]:
        z = exact_arb(edge) / sd
        cdf.append((((z-d)/sqrt_two).erf() + ((z+d)/sqrt_two).erf()) / 2)
    cdf.append(arb(1))
    masses = [right - left for left, right in zip(cdf, cdf[1:])]
    denominator = 2**bits
    lower = tuple(max(0, floor(rational_endpoint(p, False) * denominator)) for p in masses)
    upper = tuple(min(denominator, ceil(rational_endpoint(p, True) * denominator)) for p in masses)
    assert all(0 <= lo <= hi <= denominator for lo, hi in zip(lower, upper, strict=True))
    assert sum(lower) <= denominator <= sum(upper)
    return lower, upper


def grid_extreme(weights, left, right, order):
    # Contract the right axis with each policy row first.
    products = [
        [sum(weight * tick for weight, tick in zip(row, p_right, strict=True))
         for row in weights]
        for p_right in right
    ]
    extreme = order(
        sum(tick * total for tick, total in zip(p_left, product, strict=True))
        for p_left in left
        for product in products
    )
    return F(extreme, RULE_DENOMINATOR * 2**44)


def lower_witness(rule, bounds, check_order):
    a, b, slabs = bounds
    assert slabs == ceil(128 * (b - a))
    edges = tuple(rule["edges"])
    weights = rule["weights"]
    count = len(weights)
    assert count == 35 == len(edges) - 1
    assert all(len(row) == count for row in weights)
    for i in range(count):
        for j in range(count):
            weight = weights[i][j]
            assert type(weight) is int and 0 <= weight <= RULE_DENOMINATOR
            if check_order and i > 0:
                assert weights[i-1][j] <= weight
            if check_order and j > 0:
                assert weights[i][j-1] <= weight

    nodes = [a + (b-a) * F(k, slabs) for k in range(slabs+1)]
    centered = [bin_intervals(edges, rho, F(0), 22) for rho in nodes]
    shifted = [bin_intervals(edges, rho, SHIFT, 22)[0] for rho in nodes]
    centered_lower, centered_upper = zip(*centered, strict=True)
    top_size = grid_extreme(weights, centered_upper, centered_upper, max)
    bottom_powers = [
        grid_extreme(weights, shifted, centered_lower, min),
        grid_extreme(weights, centered_lower, shifted, min),
    ]

    log_step = (b-a) / slabs / a
    shifted_curvature = F(17, 4)
    room = 4 * shifted_curvature - (2 + SHIFT**2)
    assert room > 0 and room**2 > (1 + SHIFT**2) * (4 + SHIFT**2)
    size = top_size + 2 * log_step**2 / 16
    power = max(F(0), min(bottom_powers) - (1 + shifted_curvature) * log_step**2 / 16)
    scale = LEVEL / size if size > LEVEL else F(1)
    return {
        "observation_bins": count, "variance_nodes_per_axis": len(nodes),
        "log_step_upper": str(log_step), "maximum_node_size_upper": str(top_size),
        "minimum_node_power_lower_by_axis": list(map(str, bottom_powers)),
        "size_upper_before_repair": str(size), "power_lower_before_repair": str(power),
        "level_repair": str(scale), "size_upper": str(scale * size),
        "power_lower": str(scale * power),
    }


def dual_witness(witness, bounds):
    a, b, _ = bounds
    edges = tuple(witness["lattice_edges"])
    n = len(edges)
    assert n == 102 and witness["multiplier_denominator"] == ARC_DENOMINATOR
    centered_high = bin_intervals(edges, b, F(0), 44)[0]
    centered_low = bin_intervals(edges, a, F(0), 44)[1]
    shifted_low = bin_intervals(edges, a, SHIFT, 44)[1]
    size_ticks = witness["size_multiplier_ticks"]
    assert type(size_ticks) is int and size_ticks >= 0
    multiplier = F(size_ticks, ARC_DENOMINATOR)

    # Check c-A^T y as fractions, with objective and size attached to opposite cell corners.
    residual = [[F(0) for _ in edges] for _ in edges]
    for i, size_i in enumerate(centered_high):
        for j, size_j in enumerate(centered_high):
            mass = F(size_i * size_j, 2**88)
            average = F(shifted_low[i] * centered_low[j] + centered_low[i] * shifted_low[j], 2**89)
            residual[i][j] -= mass * multiplier
            residual[i+1][j+1] += average

    arcs_per_axis = n * (n - 1)
    seen = set()
    for arc, ticks in witness["nonzero_arc_multipliers"]:
        assert type(arc) is int and 0 <= arc < 2 * arcs_per_axis and arc not in seen
        assert type(ticks) is int and ticks > 0
        seen.add(arc)
        weight = F(ticks, ARC_DENOMINATOR)
        if arc < arcs_per_axis:
            i, j = divmod(arc, n)
            residual[i][j] -= weight
            residual[i+1][j] += weight
        else:
            i, j = divmod(arc - arcs_per_axis, n-1)
            residual[i][j] -= weight
            residual[i][j+1] += weight
    cost = sum(max(F(0), entry) for row in residual for entry in row)
    return {
        "corner_variables": n * n, "order_constraints": 2 * arcs_per_axis,
        "nonzero_order_multipliers": len(seen), "size_multiplier": str(multiplier),
        "positive_residual_cost": str(cost), "power_upper": str(LEVEL * multiplier + cost),
    }


def audit_box(severe, box):
    assert box["applies_independently_to_both_coordinates"] is True
    a, b, _ = CASES["severe"]
    r, d = F(1, 50000), F(1, 1000)
    assert list(map(F, box["lower_variance_endpoints"])) == [a-r, a+r]
    assert list(map(F, box["upper_variance_endpoints"])) == [b-r, b+r]
    assert list(map(F, box["standardized_single_coordinate_signals"])) == [SHIFT-d, SHIFT+d]
    assert a-r > 0 and a+r < b-r
    la, lb = r / (a-r), r / (b-r)
    c0, c1 = F(71, 200), F(18, 25)
    assert 16*c0**2 > 2 and 16*c1**2 > 2 + (SHIFT+d)**2
    assert arb.pi().lower() > exact_arb(F(25, 8))
    free_size_cost, dual_size_cost = c0 * (la + la), c0 * (lb + lb)
    power_cost = c1 * la + c0 * la + F(2, 5) * d
    free, dual = severe["free_policy"], severe["monotone_dual"]
    size = F(free["size_upper_before_repair"]) + free_size_cost
    lower = F(free["power_lower_before_repair"]) - power_cost
    upper = F(dual["power_upper"]) + F(dual["size_multiplier"]) * dual_size_cost + power_cost
    expected = {
        "log_variance_change_lower_end_or_clipping": la, "log_variance_change_upper_end": lb,
        "centered_log_variance_risk_constant": c0, "shifted_log_variance_risk_constant": c1,
        "free_size_perturbation_upper": free_size_cost, "dual_size_perturbation_upper": dual_size_cost,
        "power_perturbation_upper": power_cost, "level_repair": F(1), "size_upper": size,
        "unrestricted_power_lower": lower, "monotone_power_upper": upper, "gap_lower": lower - upper,
    }
    for key, value in expected.items():
        assert F(box[key]) == value, key
    assert size < LEVEL and lower >= F("0.0858903") and upper <= F("0.0820797")
    assert lower - upper >= F("0.0038106")
    return lower - upper


def load_record(name, digest=None):
    data = (ROOT / name).read_bytes()
    if digest is not None:
        assert sha256(data).hexdigest() == digest, name
    return json.loads(data)


def main():
    if not __debug__:
        raise RuntimeError("Run the audit with assertions enabled.")
    ctx.prec = 192
    expected = load_record("certificate.json")
    assert expected["level"] == str(LEVEL) and expected["baseline_standardized_signal"] == str(SHIFT)
    policies = load_record("policies.json", expected["policies_sha256"])
    duals = load_record("monotone_dual.json", expected["monotone_dual_sha256"])
    assert policies["policy_source_archive_sha256"] == duals["policy_source_archive_sha256"]
    assert policies["denominator"] == RULE_DENOMINATOR
    assert set(policies["cases"]) == set(duals["cases"]) == set(expected["cases"]) == set(CASES)
    assert expected["certificate_index"] == {
        "B.1": "cases.severe", "B.3": "uniform_extension",
    }
    for label, name in (("B.1", "severe"),):
        bounds = CASES[name]
        current = expected["cases"][name]
        a, b, slabs = bounds
        assert list(map(F, current["variance_interval"])) == [a, b]
        free = lower_witness(policies["cases"][name]["free"], bounds, False)
        mono = lower_witness(policies["cases"][name]["monotone"], bounds, True)
        dual = dual_witness(duals["cases"][name], bounds)
        assert free == current["free_policy"] and mono == current["monotone_policy"], name
        assert dual == current["monotone_dual"], name
        upper = F(dual["power_upper"])
        assert F(mono["power_lower"]) <= upper
        gap = F(free["power_lower"]) - upper
        assert str(gap) == current["certified_gap_lower"]
        if name == "severe":
            assert F(free["power_lower"]) >= F("0.0863333") and upper <= F("0.0816251")
            assert gap >= F("0.0047082")
        print(f"Certificate {label}: {slabs+1} variance nodes per axis and {dual['order_constraints']} order rows verified.")
    box_gap = audit_box(expected["cases"]["severe"], expected["uniform_extension"])
    print(f"Independent CDF audit (Arb, {ctx.prec} bits): PASS. Exact gap in Certificate B.3: {box_gap}")


if __name__ == "__main__":
    main()

