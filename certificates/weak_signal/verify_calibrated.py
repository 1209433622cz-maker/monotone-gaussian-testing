"""Recompute the full-level Gaussian product witness for Certificate B.4."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from verify_weak_signal import log_ratio_lower


RECORD = Path(__file__).with_name("Calibrated_Weak_Signal.json")


def compute():
    a, b, d, alpha = F(1, 2), F(2), F(7, 6), F(1, 20)
    tau = a*(d*d-1)
    assert tau == F(13, 72) and log_ratio_lower(a, b) > d*d

    # The exact product of two null expectations is minimized at (b,b).
    signal_argument_at_a = d*d*a/(a+tau)
    assert signal_argument_at_a == 1 and d*d*b/(b+tau) > 1
    minimum_null_product = (tau/(tau+b))**3
    coefficient = alpha/(1-minimum_null_product)
    assert 0 < 2*coefficient <= 1

    # The signal factor vanishes at a and is nonpositive everywhere else.
    size = coefficient*(1-minimum_null_product)
    worst_power = coefficient
    gap = worst_power-alpha
    assert size == alpha and gap == F(2197, 77353920)
    return {
        "parameters": [[str(a), str(b), str(d)]]*2,
        "level": str(alpha),
        "smoothing_variance": str(tau),
        "minimum_null_product": str(minimum_null_product),
        "test_coefficient": str(coefficient),
        "test_range_upper": str(2*coefficient),
        "test_size_exact": str(size),
        "test_worst_power_exact": str(worst_power),
        "monotone_value": str(alpha),
        "gap_lower": str(gap),
    }


def main():
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    record = compute()
    if args.write:
        RECORD.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8",newline="\n")
    else:
        assert record == json.loads(RECORD.read_bytes())
    print(f"PASS B.4: attained size {record['test_size_exact']}, "
          f"attained guaranteed power {record['test_worst_power_exact']}, "
          f"gap lower {record['gap_lower']}.")


if __name__ == "__main__":
    main()
