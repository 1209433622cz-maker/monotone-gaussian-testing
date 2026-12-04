"""Verify the exact power certificates from their rational witnesses."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from integer_normal import folded_bin_ticks, pi_bounds

ROOT = Path(__file__).resolve().parent
ALPHA, SHIFT = F(1, 20), F(5, 2)
SCALE_POLICY, SCALE_RISK, SCALE_DUAL, SCALE_WEIGHT = 2**18, 2**22, 2**44, 2**40
CASE_TABLE = {"severe": (F(1, 2), F(2))}
CERTIFICATE_INDEX = {"B.1": "cases.severe", "B.3": "uniform_extension"}


def read(filename):
    return json.loads((ROOT / filename).read_text(encoding="utf-8"))


def sha(filename):
    return hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()


def parse_edges(stored):
    assert len(stored) >= 2 and stored[-1] is None
    edges = tuple(map(F, stored[:-1]))
    assert edges[0] == 0 and all(a < b for a, b in zip(edges, edges[1:]))
    return edges + (None,)


def arb_bin_ticks(edges, rho, shift, denominator):
    from flint import arb

    def exact_ball(x):
        return arb(x.numerator) / x.denominator

    def exact_endpoint(x, upper):
        point = x.upper() if upper else x.lower()
        mantissa, exponent = point.man_exp()
        return F(int(mantissa)) * F(2)**int(exponent)

    sd = exact_ball(rho).sqrt()
    d = exact_ball(shift)
    sqrt2 = arb(2).sqrt()
    survival = [arb(1)]
    for edge in edges[1:-1]:
        z = exact_ball(edge) / sd
        survival.append((((z-d)/sqrt2).erfc() + ((z+d)/sqrt2).erfc()) / 2)
    survival.append(arb(0))
    cells = [a-b for a, b in zip(survival, survival[1:])]
    lower = [max(0, math.floor(exact_endpoint(x, False)*denominator)) for x in cells]
    upper = [min(denominator, math.ceil(exact_endpoint(x, True)*denominator)) for x in cells]
    return lower, upper


@lru_cache(maxsize=None)
def probabilities(edges, rho, shift, denominator, backend):
    primitive = folded_bin_ticks if backend == "integer" else arb_bin_ticks
    lo, hi = primitive(edges, rho, shift, denominator)
    assert len(lo) == len(hi) == len(edges)-1
    assert all(0 <= a <= b <= denominator for a,b in zip(lo,hi,strict=True))
    assert sum(lo) <= denominator <= sum(hi)
    return lo, hi


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def extreme_risk(left, weights, right, extreme):
    columns = tuple(zip(*weights, strict=True))
    rows = [[dot(row, column) for column in columns] for row in left]
    return extreme(dot(row, v) for row in rows for v in right)


def primal(item, lo, hi, backend, monotone):
    edges = parse_edges(item["edges"])
    phi = item["weights"]
    n = len(edges)-1
    assert n == 35 and len(phi) == n and all(len(r) == n for r in phi)
    assert all(type(x) is int and 0 <= x <= SCALE_POLICY for row in phi for x in row)
    if monotone:
        assert all(phi[i][j] <= phi[i+1][j] for i in range(n-1) for j in range(n))
        assert all(phi[i][j] <= phi[i][j+1] for i in range(n) for j in range(n-1))

    slabs = math.ceil(128*(hi-lo))
    h = (hi-lo)/(slabs*lo)
    nodes = [lo+(hi-lo)*F(i,slabs) for i in range(slabs+1)]
    null = [probabilities(edges,rho,F(0),SCALE_RISK,backend) for rho in nodes]
    alt = [probabilities(edges,rho,SHIFT,SCALE_RISK,backend)[0] for rho in nodes]
    null_lo, null_hi = [t[0] for t in null], [t[1] for t in null]

    denominator = SCALE_RISK**2 * SCALE_POLICY
    s0 = F(extreme_risk(null_hi,phi,null_hi,max),denominator)
    p1 = F(extreme_risk(alt,phi,null_lo,min),denominator)
    p2 = F(extreme_risk(null_lo,phi,alt,min),denominator)
    alt_curvature = F(17,4)
    t = 4*alt_curvature-2-SHIFT**2
    assert t>0 and t**2 > (1+SHIFT**2)*(4+SHIFT**2)
    size_upper = s0+h**2/8
    power_lower = max(F(0),min(p1,p2)-(alt_curvature+1)*h**2/16)
    repair = min(F(1),ALPHA/size_upper) if size_upper>0 else F(1)
    return {
        "observation_bins": n, "variance_nodes_per_axis": len(nodes), "log_step_upper": str(h),
        "maximum_node_size_upper": str(s0), "minimum_node_power_lower_by_axis": [str(p1),str(p2)],
        "size_upper_before_repair": str(size_upper), "power_lower_before_repair": str(power_lower),
        "level_repair": str(repair), "size_upper": str(size_upper*repair),
        "power_lower": str(power_lower*repair),
    }


def monotone_upper(item, lo, hi, backend):
    edges = parse_edges(item["lattice_edges"])
    n = len(edges)
    assert n == 102
    null, _ = probabilities(edges,hi,F(0),SCALE_DUAL,backend)
    _, left = probabilities(edges,lo,SHIFT,SCALE_DUAL,backend)
    _, right = probabilities(edges,lo,F(0),SCALE_DUAL,backend)
    y0 = item["size_multiplier_ticks"]
    assert item["multiplier_denominator"] == SCALE_WEIGHT and type(y0) is int and y0 >= 0
    residual = [0]*(n*n)
    for i in range(n-1):
        for j in range(n-1):
            residual[i*n+j] -= 2*null[i]*null[j]*y0
            residual[(i+1)*n+j+1] += (left[i]*right[j]+right[i]*left[j])*SCALE_WEIGHT
    arcs = [(i*n+j,(i+1)*n+j) for i in range(n-1) for j in range(n)]
    arcs += [(i*n+j,i*n+j+1) for i in range(n) for j in range(n-1)]
    seen = set()
    scale_arc = 2*SCALE_DUAL**2
    for index, weight in item["nonzero_arc_multipliers"]:
        assert type(index) is int and type(weight) is int and weight>0
        assert 0<=index<len(arcs) and index not in seen
        seen.add(index)
        i,j = arcs[index]
        residual[i] -= weight*scale_arc
        residual[j] += weight*scale_arc
    remainder = F(sum(max(0,x) for x in residual), scale_arc*SCALE_WEIGHT)
    size_multiplier=F(y0,SCALE_WEIGHT)
    return {
        "corner_variables": n*n, "order_constraints": len(arcs), "nonzero_order_multipliers": len(seen),
        "size_multiplier": str(size_multiplier), "positive_residual_cost": str(remainder),
        "power_upper": str(ALPHA*size_multiplier+remainder),
    }


def uniform_extension(free, mono):
    a, b = CASE_TABLE["severe"]
    radius_variance, radius_shift = F(1, 50000), F(1, 1000)
    log_lower = radius_variance / (a - radius_variance)
    log_upper = radius_variance / (b - radius_variance)
    centered, shifted = F(71, 200), F(18, 25)
    assert centered**2 > F(2, 16)
    assert shifted**2 > (2 + (SHIFT + radius_shift)**2) / 16
    assert pi_bounds()[0] > F(25, 8)
    size_free = 2 * centered * log_lower
    size_dual = 2 * centered * log_upper
    power_change = (centered + shifted) * log_lower + F(2, 5) * radius_shift
    size = F(free["size_upper_before_repair"]) + size_free
    assert size < ALPHA
    lower = F(free["power_lower_before_repair"]) - power_change
    upper = F(mono["power_upper"]) + F(mono["size_multiplier"]) * size_dual + power_change
    return {
        "applies_independently_to_both_coordinates": True,
        "lower_variance_endpoints": [str(a - radius_variance), str(a + radius_variance)],
        "upper_variance_endpoints": [str(b - radius_variance), str(b + radius_variance)],
        "standardized_single_coordinate_signals": [str(SHIFT - radius_shift),
                                                 str(SHIFT + radius_shift)],
        "log_variance_change_lower_end_or_clipping": str(log_lower),
        "log_variance_change_upper_end": str(log_upper),
        "centered_log_variance_risk_constant": str(centered),
        "shifted_log_variance_risk_constant": str(shifted),
        "free_size_perturbation_upper": str(size_free),
        "dual_size_perturbation_upper": str(size_dual),
        "power_perturbation_upper": str(power_change),
        "level_repair": "1", "size_upper": str(size),
        "unrestricted_power_lower": str(lower), "monotone_power_upper": str(upper),
        "gap_lower": str(lower - upper),
    }


def recompute(backend):
    if backend=="arb":
        from flint import ctx
        ctx.prec=128
    policies=read("policies.json")
    lattice=read("monotone_dual.json")
    assert policies["policy_source_archive_sha256"] == lattice["policy_source_archive_sha256"]
    assert policies["denominator"] == SCALE_POLICY
    assert set(policies["cases"]) == set(lattice["cases"]) == set(CASE_TABLE)
    cases={}
    for key,(lo,hi) in CASE_TABLE.items():
        for rule_name in ("free", "monotone"):
            policy = policies["cases"][key][rule_name]
            evidence = f"evidence/policy_{key}_{rule_name}.npz"
            assert policy["source_evidence"] == evidence
            assert sha(evidence) == policy["source_member_sha256"]
        free=primal(policies["cases"][key]["free"],lo,hi,backend,False)
        mono=primal(policies["cases"][key]["monotone"],lo,hi,backend,True)
        upper=monotone_upper(lattice["cases"][key],lo,hi,backend)
        assert F(mono["power_lower"])<=F(upper["power_upper"])
        cases[key] = {
            "variance_interval": list(map(str,(lo,hi))),
            "free_policy": free, "monotone_policy": mono, "monotone_dual": upper,
            "certified_gap_lower": str(F(free["power_lower"])-F(upper["power_upper"])),
        }
    severe = cases["severe"]
    uniform = uniform_extension(severe["free_policy"],severe["monotone_dual"])
    assert F(severe["certified_gap_lower"])*100>=F("0.47082")
    assert F(uniform["unrestricted_power_lower"]) >= F("0.0858903")
    assert F(uniform["monotone_power_upper"]) <= F("0.0820797")
    assert F(uniform["gap_lower"])*100 >= F("0.38106")
    return {
        "level": str(ALPHA), "baseline_standardized_signal": str(SHIFT),
        "policies_sha256": sha("policies.json"), "monotone_dual_sha256": sha("monotone_dual.json"),
        "cases": cases, "uniform_extension": uniform, "certificate_index": CERTIFICATE_INDEX,
    }


def main():
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend",choices=("integer","arb"),default="integer")
    parser.add_argument("--write-report",type=Path)
    args=parser.parse_args()
    expected=read("certificate.json")
    actual=recompute(args.backend)
    if actual!=expected:
        raise ValueError("Recomputed fractions differ from certificate.json.")
    if args.write_report:
        args.write_report.write_text(json.dumps(actual,indent=2)+"\n",encoding="utf-8",newline="\n")
    for label in ("B.1",):
        case = CERTIFICATE_INDEX[label].split(".")[1]
        c = actual["cases"][case]
        print(f"Certificate {label}: unrestricted lower = {float(F(c['free_policy']['power_lower'])):.12g}, "
              f"monotone upper = {float(F(c['monotone_dual']['power_upper'])):.12g}")
    print(f"Certificate B.3: uniform gap lower = {100*float(F(actual['uniform_extension']['gap_lower'])):.8f} pp")
    print(f"PASS ({args.backend}): all exact fractions match.")


if __name__=="__main__":
    main()

