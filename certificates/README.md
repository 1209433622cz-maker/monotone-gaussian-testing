# Reproduction of Certificates B.1--B.5

The exact records in `certificate.json` follow Appendix B.
Table 1 reports B.1, B.2, and B.4. Power is in percent and loss is
in percentage points. Numerical bounds are rounded outward.

| Certificate | Result | Exact record |
| --- | --- | --- |
| B.1 | Wider interval at level \(1/20\) and signal \(5/2\). Loss at least 0.47082 percentage points. | certificates.B.1 |
| B.2 | Intermediate interval at the same level and signal. Loss from 0.38279 to 0.39846 percentage points. | certificates.B.2 |
| B.3 | Six-parameter uniform extension of B.1. Loss at least 0.38106 percentage points. | certificates.B.3 |
| B.4 | Weak signal \(7/6\), level \(1/20\). Monotone power equals level. Unrestricted power lies in \([0.05068247956,0.05068283370]\), giving a loss of \([0.06824795,0.06828337]\) percentage points after outward rounding. | certificates.B.4 |
| B.5 | Independent weak-signal perturbations of the four variance endpoints and two signal strengths. Loss at least 0.025990 percentage points at level \(1/20\) and 0.020792 percentage points throughout levels \([0.04,0.06]\). | certificates.B.5 |

## Verify

Run these commands in the extracted archive. The reference environment used Python 3.13.7 and NumPy 2.3.3.

~~~text
python -m pip install numpy==2.3.3
python -B verify_all.py
~~~

The command checks the archive hashes, every numbered record, Table 1, and the generated supplementary constants. For B.4 it checks the closed-form rule, the feasible rejection array over the entire variance rectangle, and the mixture dual over the entire observation quadrant. For B.5 it checks the Gaussian score bounds, the variance and signal transport costs, and the level adjustment. Keep Python assertions enabled.

For the additional Arb probability checks, run the following commands.

~~~text
python -m pip install python-flint==0.8.0
python -B verify_all.py --arb
~~~

The additional routes use 128-bit survival and 192-bit distribution-function enclosures for B.1 and B.3. For B.2 they use 192-bit survival and 256-bit distribution-function enclosures. For B.4 they use 192-bit Arb enclosures, observation cutoff 11, and a separate tail bound. For B.5 they independently check the Gaussian score inputs and the monotone comparison with 192-bit Arb.

## Witness files and displays

- `wide_and_box/` contains the wider-interval witnesses, original evidence arrays, and the exact box calculation. The evidence hashes are recorded in the policy data.
- `moderate/` contains the intermediate-interval witness and three probability routes. The integer route encloses Gaussian masses without Arb. It contracts the primal by row runs, computes the monotone dual by column thresholds, and sums the unrestricted dual over the upper triangle with exact multiplicities.
- `weak_signal/verify_calibrated.py` checks the exact size and worst-case power of the Gaussian-derivative witness. The exact fractions are in `weak_signal/Calibrated_Weak_Signal.json`.
- `weak_signal/verify_weak_primal.py` checks the exact rejection array in `Weak_Primal_Witness.json`, including the unbounded observation bin, directed mass contractions, variance interpolation, and level repair. The exact risks and interpolation allowances are in `Weak_Primal_Risks.json`.
- `weak_signal/verify_weak_dual.py` checks the rational hypotheses mixture in `Weak_Dual_Witness.json`, with separate exact bounds on the positive-part integral over the bounded square and its unbounded complement. The records `Weak_Dual_Integral.json` and `Weak_Dual_Integral_Arb.json` give the two enclosure routes.
- `weak_signal/verify_weak_box.py` checks the weak-signal stability bounds using the fixed B.4 rejection array. The exact ranges, risks, multipliers, and losses are in `weak_signal/Weak_Uniform_Box.json`.
- `display_values.py` regenerates `Table_1.tex`, `Certificate_Values.tex`, and `Weak_Dual_Mixture.tex` from the exact record. The latter two are included in the supplementary typesetting source.
- `moderate/search_moderate_policy.py` implements the finite-grid
  construction used for the unrestricted array in B.2. It uses
  SciPy 1.16.2.

## Weak-signal witness construction

The finite-bin construction uses SciPy 1.16.2. The mixture dual uses
192 finite slabs and the rejection array uses 256 finite slabs. Each
has one additional unbounded observation bin per axis. Verification
uses the supplied rational witness files with the recorded bounds.

~~~text
python -B weak_signal/search_weak_dual.py --bins 192 --variances 9 --exchange 9 --scan 385 --witness-dir search-192
python -B weak_signal/search_weak_dual.py --bins 256 --variances 9 --exchange 10 --scan 513 --witness-dir search-256
~~~

