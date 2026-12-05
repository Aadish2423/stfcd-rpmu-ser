"""Evaluate a fixed equal-probability ensemble of matched SAFE-DySER runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def interval(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    half = float(t.ppf(0.975, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array)))
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "ci95_low": float(array.mean() - half),
        "ci95_high": float(array.mean() + half),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payloads = [json.loads(path.read_text()) for path in args.inputs]
    if len(payloads) < 2:
        parser.error("at least two result files are required")
    fold_count = len(payloads[0]["fold_results"])
    if any(len(payload["fold_results"]) != fold_count for payload in payloads):
        raise RuntimeError("ensemble inputs do not contain the same number of folds")

    fold_results, pooled_targets, pooled_predictions = [], [], []
    for fold_index in range(fold_count):
        mappings = [
            {row["index"]: row for row in payload["fold_results"][fold_index]["predictions"]}
            for payload in payloads
        ]
        indices = sorted(mappings[0])
        if any(sorted(mapping) != indices for mapping in mappings[1:]):
            raise RuntimeError(f"fold {fold_index + 1} indices do not match")
        targets = np.asarray([mappings[0][index]["target"] for index in indices])
        for mapping in mappings[1:]:
            if not np.array_equal(targets, [mapping[index]["target"] for index in indices]):
                raise RuntimeError(f"fold {fold_index + 1} targets do not match")
        probabilities = np.mean([
            [mapping[index]["probabilities"] for index in indices] for mapping in mappings
        ], axis=0)
        predictions = probabilities.argmax(axis=1)
        metrics = {
            "accuracy": float(accuracy_score(targets, predictions)),
            "uar": float(recall_score(targets, predictions, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        }
        fold_results.append({"fold": fold_index + 1, "metrics": metrics})
        pooled_targets.extend(targets.tolist())
        pooled_predictions.extend(predictions.tolist())

    summary = {
        "method": "fixed equal-probability ensemble",
        "members": [str(path) for path in args.inputs],
        "weights": [1.0 / len(payloads)] * len(payloads),
        "fold_results": fold_results,
        **{
            name: interval([fold["metrics"][name] for fold in fold_results])
            for name in ("accuracy", "uar", "macro_f1")
        },
        "pooled": {
            "accuracy": float(accuracy_score(pooled_targets, pooled_predictions)),
            "uar": float(recall_score(pooled_targets, pooled_predictions, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(pooled_targets, pooled_predictions, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(
                pooled_targets, pooled_predictions, labels=range(8)
            ).tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in ("accuracy", "uar", "macro_f1")}, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
