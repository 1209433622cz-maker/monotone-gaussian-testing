"""Search for symmetric Gaussian mixtures using an observation-bin LP."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack
from scipy.special import ndtr


LEVEL = 0.05
SHIFT = 7/6


def pairs(variances):
    null = [(a, b) for i, a in enumerate(variances) for b in variances[i:]]
    alternative = [(a, b) for a in variances for b in variances]
    return null, alternative


def folded_masses(edges, variances, shift):
    cutoff = edges[None, :] / np.sqrt(np.asarray(variances)[:, None])
    tail = ndtr(shift - cutoff) + ndtr(-shift - cutoff)
    return dict(zip(variances, tail[:, :-1] - tail[:, 1:], strict=True))


def mixture_columns(edges, null, alt):
    i, j = np.triu_indices(len(edges) - 1)
    multiplicity = np.where(i == j, 0.5, 1.0)
    centered = folded_masses(edges, sorted({v for p in null for v in p} | {b for _, b in alt}), 0)
    shifted = folded_masses(edges, sorted({a for a, _ in alt}), SHIFT)

    def column(left, right):
        return multiplicity * (left[i]*right[j] + right[i]*left[j])

    return np.column_stack([column(centered[a], centered[b]) for a, b in null]), np.column_stack(
        [column(shifted[a], centered[b]) for a, b in alt]
    )


def solve(edges, null, alt):
    p, q = mixture_columns(edges, null, alt)
    cells = p.shape[0]
    pn, qn = len(null), len(alt)
    scale = 2**16
    inequality = hstack((csc_matrix(-scale*p), csc_matrix(scale*q), -eye(cells, format="csc")), format="csc")
    equality = csc_matrix(([1.0]*qn, ([0]*qn, np.arange(pn, pn+qn))), shape=(1, pn+qn+cells))
    objective = np.r_[np.full(pn, scale*LEVEL), np.zeros(qn), np.ones(cells)]
    result = linprog(objective, A_ub=inequality, b_ub=np.zeros(cells), A_eq=equality, b_eq=[1],
                     method="highs-ipm", options={"primal_feasibility_tolerance": 1e-9,
                                                 "dual_feasibility_tolerance": 1e-9,
                                                 "ipm_optimality_tolerance": 1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    i, j = np.triu_indices(len(edges) - 1)
    rejection = np.zeros((len(edges)-1, len(edges)-1))
    rejection[i, j] = rejection[j, i] = np.clip(-result.ineqlin.marginals, 0.0, 1.0)
    return result.fun/scale, result.x[:pn], result.x[pn:pn+qn], rejection


def report(edges, null, alt):
    objective, masses, weights, rejection = solve(edges, null, alt)
    p = [[a, b, float(w)] for (a, b), w in zip(null, masses, strict=True) if w > 1e-8]
    q = [[a, b, float(w)] for (a, b), w in zip(alt, weights, strict=True) if w > 1e-8]
    print(f"{len(edges)-1} bins/axis, {len(null)}/{len(alt)} candidates: binned objective {objective:.12f}", flush=True)
    print(f"Null masses (lambda times probability): {p}\nAlternative probabilities: {q}", flush=True)
    return {"binned_objective": float(objective), "null": p, "alternative": q}, rejection


def add_extremal_pairs(edges, rejection, null, alt, count):
    grid = np.linspace(0.5, 2, count).tolist()
    centered = np.array(list(folded_masses(edges, grid, 0).values()))
    shifted = np.array(list(folded_masses(edges, grid, SHIFT).values()))
    size = centered @ rejection @ centered.T
    power = shifted @ rejection @ centered.T
    print(f"Scan {count}x{count}: maximum size {size.max():.12f}, minimum power {power.min():.12f}", flush=True)
    old_null, old_alt = set(null), set(alt)
    for i, j in np.argwhere((size == maximum_filter(size, size=3)) & (size > LEVEL + 1e-9)):
        old_null.add(tuple(sorted((grid[i], grid[j]))))
    old_alt.update((grid[i], grid[j]) for i, j in np.argwhere((power == minimum_filter(power, size=3)) & (power < power.min()+8e-6)))
    return sorted(old_null), sorted(old_alt)


def write_witnesses(directory, solution, rejection, bins):
    denominator = 2**28
    null = [row[:2]+[int(round(row[2]*denominator))] for row in solution["null"]]
    alternate = [row[:2]+[int(round(row[2]*denominator))] for row in solution["alternative"]]
    largest = max(alternate, key=lambda row: row[2])
    largest[2] += denominator - sum(row[2] for row in alternate)
    dual = {"weight_denominator": denominator,
            "null_size_masses": [[str(F(a)), str(F(b)), n] for a, b, n in null if n],
            "alternative_probabilities": [[str(F(a)), str(F(b)), n] for a, b, n in alternate if n]}

    denominator = 2**24
    weights = np.rint(rejection*denominator).astype(np.int64)
    rows = []
    for row in weights:
        changes = np.r_[0, np.flatnonzero(np.diff(row))+1, len(row)]
        rows.append([[int(i), int(j), int(row[i])] for i, j in zip(changes[:-1], changes[1:], strict=True) if row[i]])
    primal = {"finite_observation_slabs": bins, "last_finite_observation_edge": "8",
              "weight_denominator": denominator, "row_runs": rows}
    directory.mkdir(parents=True, exist_ok=True)
    for name, witness in (("Weak_Dual_Witness.json", dual), ("Weak_Primal_Witness.json", primal)):
        (directory / name).write_text(json.dumps(witness, separators=(",", ":"))+"\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=64, help="finite, evenly spaced observation bins on [0,8]")
    parser.add_argument("--variances", type=int, default=13, help="evenly spaced variance candidates on [1/2,2]")
    parser.add_argument("--exchange", type=int, default=0, help="number of variance-grid exchange steps")
    parser.add_argument("--scan", type=int, default=257, help="variance points per axis in each exchange scan")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--witness-dir", type=Path)
    args = parser.parse_args()
    edges = np.r_[np.linspace(0, 8, args.bins+1), np.inf]
    null, alt = pairs(np.linspace(0.5, 2, args.variances).tolist())
    solution, rejection = report(edges, null, alt)
    for _ in range(args.exchange):
        next_null, next_alt = add_extremal_pairs(edges, rejection, null, alt, args.scan)
        if (next_null, next_alt) == (null, alt):
            break
        null, alt = next_null, next_alt
        solution, rejection = report(edges, null, alt)
    if args.exchange:
        add_extremal_pairs(edges, rejection, null, alt, args.scan)
    if args.output is not None:
        args.output.write_text(json.dumps(solution, indent=2)+"\n", encoding="utf-8", newline="\n")
    if args.witness_dir is not None:
        write_witnesses(args.witness_dir, solution, rejection, args.bins)


if __name__ == "__main__":
    main()
