"""Certify a six-parameter weak-signal box by localized Gaussian risk bounds."""

from argparse import ArgumentParser
from fractions import Fraction as F
import json
from pathlib import Path

from certificate_record import exact_record
from gaussian_enclosures import NORMALIZER_HI, UNIT, negative_exp_ticks
from integer_normal import sf_bounds
from verify_weak_signal import log_ratio_lower


HERE = Path(__file__).resolve().parent
RECORD = HERE/"Weak_Uniform_Box.json"


def density_upper(x):
    return NORMALIZER_HI*F(negative_exp_ticks(x*x/2)[1], UNIT)


def exact_box(base):
    a, b, d = map(F, base["parameters"][0])
    alpha = F(base["level"])
    assert (a,b,d,alpha) == (F(1,2), F(2), F(7,6), F(1,20))
    assert base["parameters"][0] == base["parameters"][1]
    relative, signal_radius = F(1,2500), F(1,500)
    lower_a, upper_a = a*(1-relative), a*(1+relative)
    lower_b, upper_b = b*(1-relative), b*(1+relative)
    lower_d, upper_d = d-signal_radius, d+signal_radius
    assert 0 < lower_a < upper_a < lower_b < upper_b and lower_d > 0
    h = relative/(1-relative)
    log_ratio_floor = log_ratio_lower(a,b)-2*h
    assert upper_a/lower_b == (a/b)*(1+2*h)
    assert upper_d**2 < log_ratio_floor

    cap = F(51,1000)
    shift_edge, center_edge = F(8,5), F(2)
    shift_pdf, shift_tail = F(111,1000), F(5479,100000)
    center_pdf, center_tail = F(54,1000), F(91,4000)
    assert density_upper(shift_edge) < shift_pdf
    assert density_upper(center_edge) < center_pdf
    assert sf_bounds(shift_edge)[0] > shift_tail
    assert sf_bounds(center_edge)[0] > center_tail
    c_d, c_0, c_1 = F(21,200), F(117,1000), F(179,1000)
    assert shift_pdf+shift_edge*(cap-shift_tail) < c_d
    assert max(cap/2, 2*center_pdf-3*center_tail+F(3,2)*cap) < c_0
    assert c_0+upper_d*c_d/2 < c_1

    point_lower = F(base["power_lower"])
    assert alpha < point_lower < cap
    null_cost, power_cost = 2*c_0*h, (c_0+c_1)*h+c_d*signal_radius
    remodeled_size = alpha+null_cost
    remodeled_power = point_lower-power_cost
    assert 0 < remodeled_power < cap and alpha < remodeled_size < cap
    level_factor = alpha/remodeled_size
    lower = level_factor*remodeled_power
    gap = lower-alpha
    assert gap > F(1,4000)

    level_low, level_high = F(1,25), F(3,50)
    level_factor_lower = min(level_low/alpha, (1-level_high)/(1-alpha))
    return {
        "reference_certificate": "B.4",
        "reference_level": str(alpha),
        "reference_unrestricted_power_lower": str(point_lower),
        "identical_parameter_ranges_on_each_axis": {
            "lower_variance_endpoint": list(map(str,(lower_a,upper_a))),
            "upper_variance_endpoint": list(map(str,(lower_b,upper_b))),
            "standardized_signal": list(map(str,(lower_d,upper_d))),
        },
        "relative_endpoint_radius": str(relative), "signal_radius": str(signal_radius),
        "log_variance_transport_bound": str(h), "monotone_plateau_at_every_interior_level": True,
        "minimum_log_variance_ratio_lower": str(log_ratio_floor),
        "maximum_squared_signal": str(upper_d**2),
        "localized_risk_cap": str(cap),
        "gaussian_enclosures": {
            "shift_score_threshold": str(shift_edge), "shift_threshold_density_upper": str(shift_pdf),
            "shift_threshold_survival_lower": str(shift_tail),
            "center_score_normal_threshold": str(center_edge), "center_threshold_density_upper": str(center_pdf),
            "center_threshold_survival_lower": str(center_tail),
        },
        "risk_derivative_bounds": {
            "centered_log_variance": str(c_0), "shifted_log_variance": str(c_1), "standardized_shift": str(c_d),
        },
        "size_transport_cost": str(null_cost), "power_transport_cost": str(power_cost),
        "transported_size_upper": str(remodeled_size), "transported_power_lower": str(remodeled_power),
        "level_factor": str(level_factor), "unrestricted_power_lower": str(lower),
        "gap_lower": str(gap), "gap_lower_percentage_points": str(100*gap),
        "level_band": list(map(str,(level_low, level_high))),
        "level_band_factor_lower": str(level_factor_lower),
        "level_band_gap_lower_percentage_points": str(100*gap*level_factor_lower),
    }


def check_arb(record):
    from flint import arb, ctx

    ctx.prec = 192

    def ball(value):
        value = F(value)
        return arb(value.numerator)/value.denominator

    bounds = record["gaussian_enclosures"]
    for threshold, density_upper, survival_lower in (
        ("shift_score_threshold", "shift_threshold_density_upper", "shift_threshold_survival_lower"),
        ("center_score_normal_threshold", "center_threshold_density_upper", "center_threshold_survival_lower"),
    ):
        z = ball(bounds[threshold])
        density = (-z*z/2).exp()/(2*arb.pi()).sqrt()
        survival = (z/arb(2).sqrt()).erfc()/2
        assert density.upper() < ball(bounds[density_upper]).lower()
        assert survival.lower() > ball(bounds[survival_lower]).upper()
    ranges = record["identical_parameter_ranges_on_each_axis"]
    ratio = ball(ranges["upper_variance_endpoint"][0])/ball(ranges["lower_variance_endpoint"][1])
    assert ratio.log().lower() > ball(record["maximum_squared_signal"]).upper()
    print("PASS B.5 independent 192-bit Arb score and log-ratio enclosures.", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--arb", action="store_true")
    args = parser.parse_args()
    base = exact_record()
    expected = exact_box(base)
    if args.write:
        RECORD.write_text(json.dumps(expected,indent=2)+"\n",encoding="utf-8",newline="\n")
        path = HERE.parent/"certificate.json"
        manifest = json.loads(path.read_bytes())
        assert manifest["certificates"]["B.4"] == base
        manifest["certificates"]["B.5"] = expected
        manifest["source_records"]["B.5"] = "weak_signal/Weak_Uniform_Box.json"
        path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8",newline="\n")
    else:
        assert expected == json.loads(RECORD.read_bytes())
    if args.arb:
        check_arb(expected)
    print(f"PASS B.5 independent endpoint and signal perturbations: gap >= {float(F(expected['gap_lower_percentage_points'])):.12f} pp.")
    print(f"PASS B.5 levels 0.04--0.06: gap >= {float(F(expected['level_band_gap_lower_percentage_points'])):.12f} pp.")


if __name__ == "__main__":
    main()
