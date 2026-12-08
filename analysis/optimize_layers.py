"""Select SwiftVLM pruning layers using dynamic programming."""

import argparse
import json
import math
import os
from pathlib import Path

DEFAULT_INPUT = Path(__file__).resolve().parent / "paper_layer_accuracy.json"
ORDER = ("textvqa", "vqav2", "gqa", "refcocog", "refcoco", "refcoco+")


def validate_scores(x, name):
    if not isinstance(x, (list, tuple)) or len(x) < 3:
        raise ValueError(f"{name} must contain at least three layer scores")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in x):
        raise ValueError(f"{name} must contain only finite numeric values")


def select_updates(x, m, first_idx=1):
    validate_scores(x, "Mean retention")
    T = len(x) - 1
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("m must be a positive integer giving the number of pruning layers, excluding the fixed start")
    if isinstance(first_idx, bool) or not isinstance(first_idx, int) or not 1 <= first_idx < T:
        raise ValueError(f"first_idx must satisfy 1 <= first_idx < {T}. The paper uses index 1")

    candidates = []
    max_so_far = max(x[:first_idx + 1])
    for i in range(first_idx + 1, T):
        if x[i] > max_so_far:
            candidates.append(i)
            max_so_far = x[i]
    n = len(candidates)
    if m > n:
        raise ValueError(f"Requested {m} pruning layers, but only {n} eligible record-high candidates are available")

    dp = [[-math.inf] * n for _ in range(m + 1)]
    prev = [[-1] * n for _ in range(m + 1)]

    for j in range(n):
        cj = candidates[j]
        dp[1][j] = x[first_idx] * (cj - first_idx)

    for k in range(2, m + 1):
        for j in range(n):
            cj = candidates[j]
            for i in range(j):
                if dp[k - 1][i] == -math.inf:
                    continue
                ci = candidates[i]
                val = dp[k - 1][i] + x[ci] * (cj - ci)
                if val > dp[k][j]:
                    dp[k][j] = val
                    prev[k][j] = i

    best_val = -math.inf
    best_j = -1
    for j in range(n):
        cj = candidates[j]
        total = dp[m][j] + x[cj] * (T - cj)
        if total > best_val:
            best_val = total
            best_j = j
    if best_j == -1 or not math.isfinite(best_val):
        raise ValueError("No solution with finite area satisfies the pruning budget. Check the input scores")

    chosen = []
    k, j = m, best_j
    while k > 0 and j != -1:
        chosen.append(candidates[j])
        j = prev[k][j]
        k -= 1
    if len(chosen) != m:
        raise RuntimeError("DP backtracking returned a number of pruning layers that differs from the budget")
    chosen.reverse()
    return [first_idx] + chosen


def average_retention(layer_accuracy, vanilla):
    for name, acc in layer_accuracy.items():
        validate_scores(acc, f"Dataset {name}")
        b = vanilla.get(name)
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or b <= 0:
            raise ValueError(f"Dataset {name} must have a finite, positive unpruned accuracy")
    rets = [[a / vanilla[name] for a in acc] for name, acc in layer_accuracy.items()]
    return [sum(r[i] for r in rets) / len(rets) for i in range(len(rets[0]))]


def load_inputs(args):
    with open(args.layer_accuracy, "r") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("layer_accuracy"), dict) \
            or not payload["layer_accuracy"]:
        raise ValueError('Input must contain a nonempty "layer_accuracy" mapping from dataset names to lists of per-layer accuracies')
    if not isinstance(payload.get("vanilla"), dict):
        raise ValueError('Input must contain a "vanilla" mapping from dataset names to unpruned accuracies')
    layer_acc = payload["layer_accuracy"]
    source = str(args.layer_accuracy)
    names = [n for n in ORDER if n in layer_acc] + sorted(n for n in layer_acc if n not in ORDER)
    if args.datasets:
        unknown = [d for d in args.datasets if d not in layer_acc]
        if unknown:
            raise ValueError(f"no layer accuracy for {unknown}; available: {names}")
        names = [n for n in names if n in args.datasets]
    for name in names:
        validate_scores(layer_acc[name], f"Dataset {name}")
    lengths = {len(layer_acc[n]) for n in names}
    if len(lengths) != 1:
        raise ValueError(f"Per-layer accuracy lists must all have the same length: { {n: len(layer_acc[n]) for n in names} }")
    return {n: layer_acc[n] for n in names}, {n: payload["vanilla"].get(n) for n in names}, source


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layer-accuracy", type=str, default=str(DEFAULT_INPUT),
                        help='Input JSON with "layer_accuracy" (per-layer accuracies by dataset) and "vanilla" (unpruned accuracies by dataset). '
                             'Defaults to the precomputed data used in the paper.')
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help=f"Datasets to average. Defaults to all available datasets. The paper uses {' '.join(ORDER)}")
    parser.add_argument("--m", type=int, default=3, help="Number of pruning layers, excluding the fixed start (default: 3)")
    parser.add_argument("--first-idx", type=int, default=1,
                        help="Zero-based index of the fixed start for the area calculation (default: 1, which is layer 2 in the paper)")
    parser.add_argument("--output-file", type=str, default=None, help="Optional path for the layer selection results in JSON format")
    args = parser.parse_args()

    try:
        layer_acc, vanilla, source = load_inputs(args)
        x = average_retention(layer_acc, vanilla)
        selected = select_updates(x, m=args.m, first_idx=args.first_idx)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    layers_0 = selected[1:]
    layers_1 = [i + 1 for i in layers_0]
    print("datasets:", ", ".join(layer_acc))
    print("selected layers (0-indexed):", layers_0)
    print("selected layers (1-indexed, SwiftVLM --layers):", layers_1)

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump({"source": source, "datasets": list(layer_acc), "vanilla": vanilla, "m": args.m,
                       "first_idx": args.first_idx, "averaged_retention": x,
                       "layers_0_indexed": layers_0, "layers_1_indexed": layers_1}, f, indent=2)
        print("Saved:", args.output_file)


if __name__ == "__main__":
    main()
