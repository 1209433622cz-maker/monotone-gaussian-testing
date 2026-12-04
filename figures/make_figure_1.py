"""Plot the outward-rounded bounds reported in the article."""

from argparse import ArgumentParser
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MultipleLocator


HERE = Path(__file__).resolve().parent
VALUES_HASH = "6c79bd8a5af5f5e1e6c141fcc85f3305fe0e405579aa2a587a093df9ceda492f"
ROWS = (
    ("B.1", "Wide rectangle", "WideGapLowPP", None),
    ("B.2", "Intermediate rectangle", "ModerateGapLowPP", "ModerateGapHighPP"),
    ("B.4", "Weak-signal rectangle", "WeakGapCertifiedLowPP", "WeakGapCertifiedHighPP"),
    ("B.3", "Strong-signal box", "BoxGapLowPP", None),
    ("B.5", "Weak-signal box", "WeakBoxGapLowPP", None),
)
WIDTH_MM = 119
INTERVAL_COLOR = "#345873"
BOUND_COLOR = "#9D3C4F"


def read_certificate_bounds(values_path):
    raw = values_path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != VALUES_HASH:
        raise ValueError(f"Unexpected SHA-256 for Certificate_Values.tex: {digest}")
    values = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([0-9]+\.[0-9]+)\}", raw.decode("utf-8")))
    bounds = []
    for certificate, setting, lower_macro, upper_macro in ROWS:
        lower = values[lower_macro]
        upper = values[upper_macro] if upper_macro else None
        assert Decimal(lower) > 0 and (upper is None or Decimal(upper) > Decimal(lower))
        bounds.append({"certificate": certificate, "setting": setting, "lower_pp": lower,
                       "upper_pp": upper, "lower_macro": lower_macro, "upper_macro": upper_macro})
    return bounds


def percent_bound(exact_value, upper=False):
    units = 100_000 * Fraction(exact_value)
    rounded = -((-units.numerator) // units.denominator) if upper else units.numerator // units.denominator
    return f"{rounded // 1000}.{rounded % 1000:03d}"


def read_composite_bounds(directory):
    composite = json.loads((directory / "Composite_Certificate.json").read_text(encoding="utf-8"))
    sidak = json.loads((directory / "Sidak_Benchmark.json").read_text(encoding="utf-8"))
    return [
        dict(setting="Unrestricted rule", lower=percent_bound(composite["composite_power_lower"]),
             upper=None),
        dict(setting="Full monotone class", lower=None,
             upper=percent_bound(composite["whole_monotone_class_power_upper"], upper=True)),
        dict(setting="Šidák maximum test", lower=percent_bound(sidak["power_lower"]),
             upper=percent_bound(sidak["power_upper"], upper=True)),
    ]


def draw_limit(axis, x, y, arrow_delta):
    axis.plot(x, y, marker="o", markersize=3.9, mfc="white", mec=BOUND_COLOR,
              markeredgewidth=1, linestyle="none", zorder=4)
    axis.annotate("", (x + arrow_delta, y), (x, y), zorder=3,
                  arrowprops=dict(arrowstyle="-|>", color=BOUND_COLOR,
                                  lw=1.1, mutation_scale=8, shrinkA=1, shrinkB=0))


def draw_interval(axis, lower, upper, y, narrow_resolution):
    axis.hlines(y, lower, upper, colors=INTERVAL_COLOR, linewidth=1.5)
    if upper - lower < narrow_resolution:
        axis.plot((lower + upper) / 2, y, "o", color=INTERVAL_COLOR, markersize=3.2)
    else:
        axis.vlines([lower, upper], y - 0.13, y + 0.13, colors=INTERVAL_COLOR, linewidth=1.0)


def format_panel(axis, labels, x_label, limits, interval):
    positions = range(len(labels) - 1, -1, -1)
    axis.set_yticks(positions, labels)
    axis.set_ylim(-0.45, len(labels) - 0.55)
    axis.set_xlim(*limits)
    axis.xaxis.set_major_locator(MultipleLocator(interval))
    axis.set_xlabel(x_label, labelpad=4)
    axis.tick_params(axis="y", length=0, pad=5)
    axis.tick_params(axis="x", length=3, pad=3)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#DADDE3", linewidth=0.55)


def save_figure(bounds, composite_bounds, output):
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "certified-power-loss",
        "axes.linewidth": 0.65, "axes.labelcolor": "#202932", "text.color": "#202932",
        "xtick.color": "#202932", "ytick.color": "#202932",
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 3.78), facecolor="white")
    first = fig.add_axes((0.39, 0.52, 0.575, 0.39), facecolor="#F7FAFC")
    second = fig.add_axes((0.39, 0.145, 0.575, 0.23), facecolor="#F7FAFC")
    fig.text(0.032, 0.904, "a", fontsize=10, fontweight="bold", va="center")
    fig.text(0.032, 0.369, "b", fontsize=10, fontweight="bold", va="center")
    first.axhline(1.5, color="#AAB5BF", linewidth=0.75, linestyle=(0, (2, 2)))
    for index, row in enumerate(bounds):
        y = len(bounds) - index - 1
        low = float(row["lower_pp"])
        limit = row["upper_pp"]
        if limit is None:
            draw_limit(first, low, y, 0.035)
        else:
            draw_interval(first, low, float(limit), y, 0.001)
    format_panel(first, [f'{row["setting"]} ({row["certificate"]})' for row in bounds],
                 "Maximin power loss (percentage points)", (-0.012, 0.53), 0.1)

    for index, row in enumerate(composite_bounds):
        y = len(composite_bounds) - index - 1
        lower, upper = row["lower"], row["upper"]
        if upper is None:
            draw_limit(second, float(lower), y, 2.4)
        elif lower is None:
            draw_limit(second, float(upper), y, -2.4)
        else:
            draw_interval(second, float(lower), float(upper), y, 0.01)
    format_panel(second, [row["setting"] for row in composite_bounds],
                 "Guaranteed power (%)", (24, 49), 5)

    title = "Certified maximin power and loss"
    fig.savefig(output / "Figure_1.pdf", metadata={"Title": title, "CreationDate": None, "ModDate": None})
    fig.savefig(output / "Figure_1.svg", metadata={"Title": title, "Date": None})
    fig.savefig(output / "Figure_1.eps")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    default_values = HERE.parent / "certificates" / "Certificate_Values.tex"
    if not default_values.is_file():
        default_values = HERE.parent / "latex" / "Certificate_Values.tex"
    parser.add_argument("--values", type=Path, default=default_values)
    parser.add_argument("--composite", type=Path, default=HERE.parent / "composite")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bounds = read_certificate_bounds(args.values)
    composite_bounds = read_composite_bounds(args.composite)
    save_figure(bounds, composite_bounds, args.output)
    record = {"alpha": "1/20", "unit": "percentage points", "values_sha256": VALUES_HASH,
              "matplotlib": matplotlib.__version__, "bounds": bounds,
              "composite_power_percent": composite_bounds}
    (args.output / "Figure_1_Data.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
