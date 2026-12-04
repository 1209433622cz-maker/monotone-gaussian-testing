"""Build the Table 1 fragment and supplementary constants from exact records."""

from fractions import Fraction as F
from pathlib import Path
import json


ROOT = Path(__file__).resolve().parent


def outward(value, *, upper=False, digits=5):
    unit = 10**digits
    scaled = value * unit
    numerator, denominator = scaled.numerator, scaled.denominator
    tick = -((-numerator) // denominator) if upper else numerator // denominator
    assert tick >= 0
    return f"{tick // unit}.{tick % unit:0{digits}d}"


def table_rows(certificates):
    wide, moderate, weak = (certificates[i] for i in ("B.1", "B.2", "B.4"))
    return {
        "B.1": {
            "unrestricted_lower": outward(100*F(wide["free_policy"]["power_lower"])),
            "monotone_lower": outward(100*F(wide["monotone_policy"]["power_lower"])),
            "monotone_upper": outward(100*F(wide["monotone_dual"]["power_upper"]), upper=True),
            "loss_lower": outward(100*F(wide["certified_gap_lower"])),
        },
        "B.2": {
            "unrestricted_lower": outward(100*F(moderate["unrestricted_primal"]["power_lower"])),
            "unrestricted_upper": outward(100*F(moderate["unrestricted_dual_check"]["power_upper"]), upper=True),
            "monotone_lower": outward(100*F(moderate["monotone_primal_check"]["power_lower"])),
            "monotone_upper": outward(100*F(moderate["monotone_dual"]["power_upper"]), upper=True),
            "loss_lower": outward(F(moderate["power_gap_lower_percentage_points"])),
            "loss_upper": outward(F(moderate["power_gap_upper_percentage_points"]), upper=True),
        },
        "B.4": {
            "unrestricted_lower": outward(100*F(weak["power_lower"])),
            "unrestricted_upper": outward(100*F(weak["power_upper"]), upper=True),
            "monotone_exact": str(100*F(weak["monotone_value"])),
            "loss_lower": outward(100*F(weak["gap_lower"]), digits=8),
            "loss_upper": outward(100*F(weak["gap_upper"]), upper=True, digits=8),
        },
    }


def table_tex(rows):
    w, m, s = (rows[i] for i in ("B.1", "B.2", "B.4"))
    return r"""\begin{table}[t]
\centering
\caption{Maximin power and its loss under coordinatewise monotonicity at
\(\alpha=1/20\). The variance interval and standardized signal \(d\) in
each row apply to both axes. Power is in percent and loss is in
percentage points (pp). Numerical bounds are rounded outward.}
\label{tab:results}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
\shortstack[l]{Variance\\interval} & \(d\) &
\shortstack{Unrestricted\\power (\%)} &
\shortstack{Monotone\\power (\%)} &
\shortstack{Loss\\(pp)} & Certificate\\
\midrule
""" + (
        rf"\([1/2,2]\) & \(5/2\) & \(\ge {w['unrestricted_lower']}\) & "
        rf"\([{w['monotone_lower']},{w['monotone_upper']}]\) & \(\ge {w['loss_lower']}\) & B.1 \\"
        "\n"
        rf"\([4/5,5/4]\) & \(5/2\) & \([{m['unrestricted_lower']},{m['unrestricted_upper']}]\) & "
        rf"\([{m['monotone_lower']},{m['monotone_upper']}]\) & \([{m['loss_lower']},{m['loss_upper']}]\) & B.2 \\"
        "\n"
        rf"\([1/2,2]\) & \(7/6\) & \([{s['unrestricted_lower']},{s['unrestricted_upper']}]\) & "
        rf"\({s['monotone_exact']}\) & \([{s['loss_lower']},{s['loss_upper']}]\) & B.4 \\"
        "\n"
    ) + r"""\bottomrule
\end{tabular}
\end{table}
"""


def fraction_tex(value):
    x = F(value)
    if x.denominator == 1:
        return str(x.numerator)
    return rf"\frac{{{x.numerator}}}{{{x.denominator}}}"


def weak_mixture_tex(weak):
    mixture = weak["unrestricted_dual_witness"]
    rows = [rf"\({F(a)}\) & \({F(b)}\) & {weight} \\" for a, b, weight in mixture["alternative_probabilities"]]
    return ("% Generated from the exact mixture in Certificate B.4.\n"
            "\\begin{tabular}{@{}ccc@{}}\n\\toprule\n"
            "Signal variance & Background variance & Probability numerator \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def constants_tex(certificates):
    wide, moderate, box, weak, weak_box = (certificates[f"B.{i}"] for i in range(1, 6))
    free, dual = moderate["unrestricted_primal"], moderate["monotone_dual"]
    closed = weak["closed_form_witness"]
    weak_primal, weak_dual = weak["unrestricted_primal"], weak["unrestricted_dual"]
    macros = {
        "WideSize": wide["free_policy"]["size_upper"],
        "WideFree": wide["free_policy"]["power_lower"],
        "WideMonoLow": wide["monotone_policy"]["power_lower"],
        "WideMonoHigh": wide["monotone_dual"]["power_upper"],
        "WideGap": wide["certified_gap_lower"],
        "ModerateNodeSize": free["maximum_node_size_upper"],
        "ModerateNodePower": free["minimum_node_power_lower_either_signal_axis"],
        "ModerateLogStep": free["log_variance_step_upper"],
        "ModerateRepair": free["level_repair"],
        "ModerateFreeLower": free["power_lower"],
        "ModerateFreeUpper": moderate["unrestricted_dual_check"]["power_upper"],
        "ModerateMonoLower": moderate["monotone_primal_check"]["power_lower"],
        "ModerateMonoUpper": dual["power_upper"],
        "ModerateFrontier": dual["frontier_maximum_integer"],
        "ModerateRemainder": dual["dual_remainder_upper"],
        "BoxSizeMultiplier": wide["monotone_dual"]["size_multiplier"],
        "BoxDeltaFree": box["free_size_perturbation_upper"],
        "BoxDeltaDual": box["dual_size_perturbation_upper"],
        "BoxDeltaPower": box["power_perturbation_upper"],
        "BoxSize": box["size_upper"],
        "BoxLower": box["unrestricted_power_lower"],
        "BoxUpper": box["monotone_power_upper"],
        "BoxGap": box["gap_lower"],
        "WeakGap": closed["gap_lower"],
        "WeakPower": closed["test_worst_power_exact"],
        "WeakTau": closed["smoothing_variance"],
        "WeakNullProduct": closed["minimum_null_product"],
        "WeakDualMultiplier": weak_dual["null_size_multiplier"],
        "WeakDualCutoff": weak_dual["cutoff"],
        "WeakDualWeightDenominator": weak["unrestricted_dual_witness"]["weight_denominator"],
        "WeakPrimalBins": weak_primal["observation_bins_per_axis"],
        "WeakPrimalNodes": weak_primal["variance_nodes_per_axis"],
        "WeakPrimalMesh": weak_primal["log_variance_step_upper"],
        "WeakBoxLogStep": weak_box["log_variance_transport_bound"],
        "WeakBoxSizeCost": weak_box["size_transport_cost"],
        "WeakBoxPowerCost": weak_box["power_transport_cost"],
    }
    rows = table_rows(certificates)
    decimal_macros = {
        "ModerateGapLowPP": rows["B.2"]["loss_lower"],
        "ModerateGapHighPP": rows["B.2"]["loss_upper"],
        "WideGapLowPP": rows["B.1"]["loss_lower"],
        "BoxGapLowPP": outward(100 * F(box["gap_lower"])),
        "WeakGapLowPP": outward(100 * F(closed["gap_lower"]), digits=7),
        "WeakPowerCertifiedLow": outward(F(weak["power_lower"]), digits=11),
        "WeakPowerCertifiedHigh": outward(F(weak["power_upper"]), upper=True, digits=11),
        "WeakGapCertifiedLowPP": outward(100*F(weak["gap_lower"]), digits=8),
        "WeakGapCertifiedHighPP": outward(100*F(weak["gap_upper"]), upper=True, digits=8),
        "WeakBoxGapLowPP": outward(F(weak_box["gap_lower_percentage_points"]), digits=6),
        "WeakBoxBandGapLowPP": outward(F(weak_box["level_band_gap_lower_percentage_points"]), digits=6),
        "WeakTailAtTenToMinusSixteen": outward(10**16*F(weak_dual["unbounded_tail_upper"]), upper=True, digits=2),
    }
    lines = ["% Generated from the exact numbered records."]
    for name, value in macros.items():
        lines.append(rf"\newcommand{{\{name}}}{{{fraction_tex(value)}}}")
    for name, value in decimal_macros.items():
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def main():
    certificates = json.loads((ROOT / "certificate.json").read_bytes())["certificates"]
    (ROOT / "Table_1.tex").write_text(table_tex(table_rows(certificates)), encoding="utf-8", newline="\n")
    (ROOT / "Certificate_Values.tex").write_text(constants_tex(certificates), encoding="utf-8", newline="\n")
    (ROOT / "Weak_Dual_Mixture.tex").write_text(weak_mixture_tex(certificates["B.4"]), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
