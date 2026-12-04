"""Assemble the exact two-sided Certificate B.4 from its replay records."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_bytes())


def exact_record():
    closed = load("Calibrated_Weak_Signal.json")
    primal = load("Weak_Primal_Risks.json")
    dual = load("Weak_Dual_Integral.json")
    arb = load("Weak_Dual_Integral_Arb.json")
    witness = load("Weak_Dual_Witness.json")
    level = F(closed["level"])
    assert len(witness["null_size_masses"]) == 1
    assert [F(v) for v in witness["null_size_masses"][0][:2]] == [F(2), F(2)]
    multiplier = F(sum(ticks for _, _, ticks in witness["null_size_masses"]), witness["weight_denominator"])
    assert level == F(1,20) == F(closed["monotone_value"])
    for route in (dual, arb):
        body_lo = F(route["bounded_domain_positive_part_lower"])
        body_hi = F(route["bounded_domain_positive_part_upper"])
        assert 0 <= body_hi-body_lo <= F(route["integration_tolerance"])
        assert F(route["unbounded_tail_upper"]) >= 0
        assert F(route["null_size_multiplier"]) == multiplier
        assert F(route["power_upper"]) == multiplier*level+body_hi+F(route["unbounded_tail_upper"])
    lo, hi = F(primal["power_lower"]), F(dual["power_upper"])
    assert F(closed["test_worst_power_exact"]) < lo <= hi
    assert F(arb["power_upper"]) <= hi
    assert F(dual["bounded_domain_positive_part_lower"]) + multiplier*level <= F(arb["power_upper"])
    return {"parameters": closed["parameters"], "level": str(level), "monotone_value": str(level),
            "closed_form_witness": closed,
            "unrestricted_primal": primal, "unrestricted_dual_witness": witness,
            "unrestricted_dual": dual, "unrestricted_dual_arb_check": arb,
            "power_lower": str(lo), "power_upper": str(hi),
            "gap_lower": str(lo-level), "gap_upper": str(hi-level),
            "gap_interval_width": str(hi-lo)}


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    weak = exact_record()
    path = HERE.parent/"certificate.json"
    root = json.loads(path.read_bytes())
    if args.write:
        root["certificates"]["B.4"] = weak
        root["source_records"]["B.4"] = {
            "closed_form": "weak_signal/Calibrated_Weak_Signal.json",
            "primal_witness": "weak_signal/Weak_Primal_Witness.json",
            "primal_risks": "weak_signal/Weak_Primal_Risks.json",
            "dual_witness": "weak_signal/Weak_Dual_Witness.json",
            "dual_integral": "weak_signal/Weak_Dual_Integral.json",
            "dual_integral_arb_check": "weak_signal/Weak_Dual_Integral_Arb.json",
        }
        path.write_text(json.dumps(root, indent=2)+"\n", encoding="utf-8", newline="\n")
    else:
        assert root["certificates"]["B.4"] == weak


if __name__ == "__main__":
    main()
