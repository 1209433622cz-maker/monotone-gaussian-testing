"""Verify the numbered certificates and the exact-to-display transcription."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys

from display_values import constants_tex, outward, table_rows, table_tex, weak_mixture_tex
from weak_signal.certificate_record import exact_record as exact_weak_record


ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_bytes())


def check_manifest():
    lines = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    entries = set()
    for line in lines:
        checksum, name = line.split("  ", 1)
        path = ROOT / name
        assert path.is_relative_to(ROOT) and ".." not in Path(name).parts
        assert name not in entries and path.is_file()
        entries.add(name)
        assert sha256(path.read_bytes()).hexdigest() == checksum, name
    expected = {
        path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != "SHA256SUMS.txt"
    }
    assert entries == expected


def check_numbered_records():
    official = load("certificate.json")
    records = official["certificates"]
    assert tuple(records) == ("B.1", "B.2", "B.3", "B.4", "B.5")
    wide = load("wide_and_box/certificate.json")
    assert records["B.1"] == wide["cases"]["severe"]
    assert records["B.2"] == load("moderate/Moderate_Benchmark_Certificate.json")
    assert records["B.3"] == wide["uniform_extension"]
    assert records["B.4"] == exact_weak_record()
    assert records["B.5"] == load("weak_signal/Weak_Uniform_Box.json")
    rows = table_rows(records)
    assert official["table_1"]["power_percent_and_loss_pp"] == rows
    assert table_tex(rows) == (ROOT / "Table_1.tex").read_text(encoding="utf-8")
    assert constants_tex(records) == (ROOT / "Certificate_Values.tex").read_text(encoding="utf-8")
    assert weak_mixture_tex(records["B.4"]) == (ROOT / "Weak_Dual_Mixture.tex").read_text(encoding="utf-8")
    return records


def check_weak_closed_form(weak):
    denominator = 20*(157**3-13**3)
    power = F(157**3,denominator)
    assert F(weak["test_size_exact"]) == F(weak["monotone_value"]) == F(1,20)
    assert F(weak["test_worst_power_exact"]) == power
    assert F(weak["gap_lower"]) == power-F(1,20) == F(13**3,denominator)
    print("PASS B.4 independent integer evaluation.", flush=True)


def check_weak_displays(weak):
    for measure, multiplier, digits in (("power", 1, 11), ("gap", 100, 8)):
        lo, hi = (multiplier*F(weak[f"{measure}_{side}"]) for side in ("lower", "upper"))
        low_text = outward(lo, digits=digits)
        high_text = outward(hi, upper=True, digits=digits)
        unit = F(1, 10**digits)
        assert 0 <= lo-F(low_text) < unit and 0 <= F(high_text)-hi < unit
        print(f"B.4 {measure} interval {'(percentage points) ' if measure == 'gap' else ''}"
              f"[{low_text}, {high_text}].", flush=True)


def run(script, *args, standard_library=False):
    options = ["-B", "-S"] if standard_library else ["-B"]
    subprocess.run([sys.executable, *options, str(ROOT / script), *args], cwd=ROOT, check=True)


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arb", action="store_true", help="also run the independent Arb probability routes")
    args = parser.parse_args()
    check_manifest()
    records = check_numbered_records()
    run("wide_and_box/verify_certificate.py", standard_library=True)
    run("moderate/audit_moderate.py")
    run("weak_signal/verify_weak_signal.py", standard_library=True)
    run("weak_signal/verify_calibrated.py", standard_library=True)
    check_weak_closed_form(records["B.4"]["closed_form_witness"])
    run("weak_signal/verify_weak_primal.py")
    run("weak_signal/verify_weak_dual.py", standard_library=True)
    run("weak_signal/verify_weak_box.py", standard_library=True)
    if args.arb:
        run("weak_signal/verify_weak_box.py", "--arb")
        run("weak_signal/verify_weak_dual.py", "--arb", "--cutoff", "11", "--tolerance", "1/1000000000",
            "--record", str(ROOT/"weak_signal/Weak_Dual_Integral_Arb.json"))
        run("wide_and_box/verify_certificate.py", "--backend", "arb")
        run("wide_and_box/audit_certificate.py")
        run("moderate/verify_moderate_benchmark.py")
        run("moderate/verify_moderate_benchmark.py", "--backend", "cdf")
    check_weak_displays(records["B.4"])
    print("PASS Certificates B.1--B.5, exact records, Table 1, and supplementary display values.", flush=True)


if __name__ == "__main__":
    main()
