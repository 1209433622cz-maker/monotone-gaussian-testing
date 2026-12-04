"""Exact certificates for a Hermite-kernel test in the Gaussian rectangle."""

from argparse import ArgumentParser
from fractions import Fraction
from itertools import count
from json import dumps, loads
from math import ceil, factorial, prod
from pathlib import Path

F = Fraction
LEVEL = F(1, 20)
EXPERIMENTS = {
    "two_coordinate_weak_signal": (("1/2", "2", "7/6"), ("1/2", "2", "7/6")),
    "unequal_intervals_with_singleton": (
        ("1", "1", "1/8"),
        ("1/2", "2", "7/6"),
        ("3/4", "3/2", "2/3"),
    ),
    "known_variances": (("1", "1", "1/2"), ("3/2", "3/2", "3/2")),
    "one_zero_signal": (("1/2", "2", "0"), ("1", "1", "3/2")),
}
EXPECTED = Path(__file__).with_name("Weak_Signal_Certificates.json")


def first_negative_order(x):
    """Use the even Hermite recurrence, normalized at zero."""
    if x <= 0:
        raise ValueError("The squared signal must be positive")
    previous, current = F(1), 1 - x
    for order in count(1):
        if current < 0:
            return order, current
        next_value = ((4 * order + 1 - x) * current - 2 * order * previous) / (2 * order + 1)
        previous, current = current, next_value


def polynomial_coefficients(order):
    """Compute the same polynomial independently from its coefficient formula."""
    return [
        F((-2)**k * factorial(order), factorial(order - k) * factorial(2*k))
        for k in range(order + 1)
    ]


def polynomial_value(coefficients, x):
    return sum((coefficient * x**k for k, coefficient in enumerate(coefficients)), F(0))


def upper_on_nonnegative_interval(coefficients, lower, upper):
    assert 0 <= lower <= upper
    return sum(
        (coefficient * (upper if coefficient >= 0 else lower)**k
         for k, coefficient in enumerate(coefficients)), F(0),
    )


def log_ratio_lower(a, b):
    """Three terms of the positive log series at (b-a)/(b+a)."""
    z = (b - a) / (b + a)
    return 2 * sum((z**(2*k + 1) / (2*k + 1) for k in range(3)), F(0))


def certify_axis(a, b, d):
    x = d*d
    order, value = first_negative_order(x)
    coefficients = polynomial_coefficients(order)
    assert polynomial_value(coefficients, x) == value < 0
    for halvings in count():
        tau = a / (2**halvings)
        x_lower = x * a / (a + tau)
        upper = upper_on_nonnegative_interval(coefficients, x_lower, x)
        if upper < 0:
            break
    assert value <= upper < 0
    scale = (tau / (b + tau))**(order + 1)
    exponential_lower = F(1, 2**ceil(x))
    return {
        "variance_interval": [str(a), str(b)],
        "standardized_signal": str(d),
        "first_negative_order": order,
        "polynomial_at_squared_signal": str(value),
        "smoothing_variance": str(tau),
        "squared_argument_interval": [str(x_lower), str(x)],
        "polynomial_upper": str(upper),
        "scale_factor_lower": str(scale),
        "exponential_factor_lower": str(exponential_lower),
        "log_variance_ratio_lower": str(log_ratio_lower(a, b)),
    }


def verify_experiment(parameters):
    axes = [tuple(map(F, axis)) for axis in parameters]
    assert axes and all(0 < a <= b and d >= 0 for a, b, d in axes)
    result = {
        "parameters": [list(axis) for axis in parameters], "level": str(LEVEL),
    }
    if any(d == 0 for _, _, d in axes):
        result["boundary"] = "An alternative on a zero-signal axis has a null law."
        result["unrestricted_value"] = str(LEVEL)
        result["monotone_value"] = str(LEVEL)
        result["gap_lower"] = "0"
        return result

    info = [certify_axis(a, b, d) for a, b, d in axes]
    lambda_ = min(LEVEL, 1 - LEVEL)
    product_lower = prod(F(axis["scale_factor_lower"]) for axis in info)
    negative_factors = [
        -F(axis["polynomial_upper"]) * F(axis["exponential_factor_lower"])
        for axis in info
    ]
    size_upper = LEVEL - lambda_ * product_lower
    gain = lambda_ * product_lower * min(negative_factors)
    assert 0 <= size_upper < LEVEL < LEVEL + gain <= 1
    plateau_axes = [
        j for j, ((_, _, d), axis) in enumerate(zip(axes, info, strict=True), 1)
        if d*d <= F(axis["log_variance_ratio_lower"])
    ]
    result.update({
        "axis_certificates": info,
        "test_size_upper": str(size_upper),
        "unrestricted_power_lower": str(LEVEL + gain),
        "gain_over_level_lower": str(gain),
        "axes_proving_monotone_value_equals_level": plateau_axes,
    })
    if plateau_axes:
        result["monotone_value"] = str(LEVEL)
        result["gap_lower"] = str(gain)
    if all(a == b for a, b, _ in axes):
        result["boundary"] = "Known variances give equal optimal values."
        result["gap_lower"] = "0"
    return result


def verify():
    results = {name: verify_experiment(parameters) for name, parameters in EXPERIMENTS.items()}
    weak = results["two_coordinate_weak_signal"]
    assert F(weak["gap_lower"]) == F(1, 75_168_900)
    assert [axis["first_negative_order"] for axis in weak["axis_certificates"]] == [1, 1]
    assert results["unequal_intervals_with_singleton"]["axis_certificates"][0]["first_negative_order"] > 1
    assert results["known_variances"]["axes_proving_monotone_value_equals_level"] == []
    return {"test": "normalized Gaussian derivative product", "experiments": results}


def main():
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--write-report", type=Path)
    args = cli.parse_args()
    result = verify()
    if result != loads(EXPECTED.read_text(encoding="utf-8")):
        raise ValueError("The recomputed values differ from the exact certificate")
    if args.write_report:
        args.write_report.write_text(dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, record in result["experiments"].items():
        orders = [axis["first_negative_order"] for axis in record.get("axis_certificates", [])]
        gap = F(record["gap_lower"])
        print(f"{name}: orders={orders}, certified gap lower={float(gap):.12g}")
    print("PASS: exact polynomial signs, probability bounds, and certificate fractions match.")


if __name__ == "__main__":
    main()

