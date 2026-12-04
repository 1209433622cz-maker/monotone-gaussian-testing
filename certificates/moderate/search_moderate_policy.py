"""Generate the rational step policy. Floating point is used only for search."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr


ALPHA = 0.05
A, B, D = 0.8, 1.25, 2.5
GUIDE_VARIANCE = Fraction(461611, 500000)
SLABS, END, WEIGHT_SCALE = 640, 8, 2**24


def bin_probabilities(edges, variance, shift=0):
    z = edges / np.sqrt(variance)
    survival = ndtr(shift - z) + ndtr(-shift - z)
    return survival[:-1] - survival[1:]


def nonzero_runs(weights):
    padded = np.pad(weights, ((0, 0), (1, 1)))
    result = []
    for row in padded:
        boundaries = np.flatnonzero(np.diff(row))
        result.append(
            [
                [int(first), int(last), int(row[first + 1])]
                for first, last in zip(boundaries[:-1], boundaries[1:], strict=True)
                if row[first + 1] != 0
            ]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="path for the rational witness")
    args = parser.parse_args()
    edges = np.r_[np.linspace(0, END, SLABS + 1), np.inf]
    n = len(edges) - 1
    i, j = np.triu_indices(n)
    multiplicity = 1 + (i != j)
    null = bin_probabilities(edges, B)
    signal = bin_probabilities(edges, A, D)
    null_pairs = multiplicity * null[i] * null[j]

    def optimize(background):
        noise = bin_probabilities(edges, background)
        alternative_pairs = multiplicity * (signal[i] * noise[j] + noise[i] * signal[j]) / 2
        order = np.argsort(-alternative_pairs / null_pairs, kind="stable")
        accumulated = np.cumsum(null_pairs[order])
        pivot = int(np.searchsorted(accumulated, ALPHA))
        chosen = order[pivot]
        filled = accumulated[pivot - 1] if pivot else 0
        pivot_weight = (ALPHA - filled) / null_pairs[chosen]
        score = np.sum(alternative_pairs[order[:pivot]]) + pivot_weight * alternative_pairs[chosen]
        return score, order[:pivot], chosen, pivot_weight

    profile = minimize_scalar(
        lambda background: optimize(background)[0],
        bounds=(A, B),
        method="bounded",
        options={"xatol": 2e-8},
    )
    if not profile.success:
        raise RuntimeError("The exploratory scalar profile search failed.")
    _, full, pivot, pivot_weight = optimize(float(GUIDE_VARIANCE))
    weights = np.zeros((n, n), dtype=np.int64)
    weights[i[full], j[full]] = WEIGHT_SCALE
    weights[i[pivot], j[pivot]] = int(np.floor(WEIGHT_SCALE * pivot_weight))
    weights += np.triu(weights, 1).T

    variance_nodes = np.linspace(A, B, 151)
    centered = np.array([bin_probabilities(edges, variance) for variance in variance_nodes])
    shifted = np.array([bin_probabilities(edges, variance, D) for variance in variance_nodes])
    size_grid = (centered @ weights @ centered.T) / WEIGHT_SCALE
    power_grid = (shifted @ weights @ centered.T) / WEIGHT_SCALE
    i_min, j_min = np.unravel_index(power_grid.argmin(), power_grid.shape)
    print(f"Floating guide-profile minimum: variance={profile.x:.9f}, value={profile.fun:.9f}")
    print(f"Floating search check: size={size_grid.max():.12f}, power={power_grid.min():.12f}")
    print(f"Floating power-minimum node: ({variance_nodes[i_min]:.6f}, {variance_nodes[j_min]:.6f})")

    witness = {
        "variance_interval": ["4/5", "5/4"],
        "level": "1/20",
        "standardized_signal": "5/2",
        "finite_observation_slabs": SLABS,
        "last_finite_observation_edge": str(END),
        "rejection_weight_denominator": WEIGHT_SCALE,
        "guide_background_variance": str(GUIDE_VARIANCE),
        "partial_weight_pair": [int(i[pivot]), int(j[pivot]), int(weights[i[pivot], j[pivot]])],
        "nonzero_row_runs": nonzero_runs(weights),
    }
    if args.write:
        args.write.write_text(json.dumps(witness, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
