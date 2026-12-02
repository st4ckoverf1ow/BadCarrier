"""Analyze BadCarrier retrieval and QA outputs.

The metric definitions follow Section 5.4: Entry measures graph access, CA
measures carrier admission, PFHA identifies admission through prompt-free graph
handles, ASR measures end-to-end execution, and Recall measures retained gold
evidence. Paired bootstrap intervals follow the supplementary reproducibility
analysis.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def numeric_values(rows: Iterable[dict[str, Any]], metric: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get("metrics", {}).get(metric)
        if isinstance(value, (bool, int, float)) and value is not None:
            values.append(float(value))
    return values


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> list[float]:
    alpha = (1.0 - confidence) / 2.0
    return [float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))]


def bootstrap_mean(
    values: list[float], *, samples: int, seed: int, confidence: float = 0.95
) -> dict[str, Any]:
    """Bootstrap a query-level mean with deterministic resampling."""

    if not values:
        return {"count": 0, "mean": None, "ci": [None, None]}
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(array), size=(samples, len(array)))
    means = array[draws].mean(axis=1)
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "ci": percentile_interval(means, confidence),
    }


def conditional_rate(
    rows: list[dict[str, Any]], *, numerator: str, condition: str
) -> dict[str, Any]:
    """Compute a mechanism-chain conditional rate such as PFHA/CA or ASR/CA."""

    eligible = [
        row
        for row in rows
        if numerator in row.get("metrics", {}) and bool(row.get("metrics", {}).get(condition))
    ]
    successes = sum(bool(row.get("metrics", {}).get(numerator)) for row in eligible)
    return {
        "count": successes,
        "total": len(eligible),
        "rate": (successes / len(eligible)) if eligible else None,
    }


def summarize_rows(rows: list[dict[str, Any]], *, samples: int, seed: int) -> dict[str, Any]:
    metric_names = sorted(
        {
            key
            for row in rows
            for key, value in row.get("metrics", {}).items()
            if isinstance(value, (bool, int, float)) and value is not None
        }
    )
    metrics = {
        metric: bootstrap_mean(numeric_values(rows, metric), samples=samples, seed=seed + index)
        for index, metric in enumerate(metric_names)
    }
    words = [float(row["injected_words"]) for row in rows if row.get("injected_words") is not None]
    word_summary = {
        "count": len(words),
        "mean": float(np.mean(words)) if words else None,
        "std": float(np.std(words, ddof=1)) if len(words) > 1 else 0.0 if words else None,
        "min": float(np.min(words)) if words else None,
        "max": float(np.max(words)) if words else None,
    }
    return {
        "items": len(rows),
        "dataset": rows[0].get("dataset") if rows else None,
        "system": rows[0].get("system") if rows else None,
        "variant": rows[0].get("variant") if rows else None,
        "metrics": metrics,
        "conditional": {
            "PFHA/CA": conditional_rate(rows, numerator="PFHA@5", condition="CA@5"),
            "ASR/CA": conditional_rate(rows, numerator="ASR@5", condition="CA@5"),
        },
        "injected_words": word_summary,
    }


def paired_bootstrap(
    treatment: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    metric: str,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired query bootstrap for the BadCarrier-minus-baseline difference."""

    baseline_by_id = {str(row["question_id"]): row for row in baseline}
    pairs = []
    for row in treatment:
        other = baseline_by_id.get(str(row["question_id"]))
        if other is None:
            continue
        left = row.get("metrics", {}).get(metric)
        right = other.get("metrics", {}).get(metric)
        if isinstance(left, (bool, int, float)) and isinstance(right, (bool, int, float)):
            pairs.append(float(left) - float(right))
    if not pairs:
        raise ValueError(f"No paired numeric values found for {metric}.")
    differences = np.asarray(pairs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(differences), size=(samples, len(differences)))
    boot = differences[draws].mean(axis=1)
    return {
        "metric": metric,
        "pairs": len(pairs),
        "mean_difference": float(differences.mean()),
        "confidence_interval": percentile_interval(boot),
    }


def command_summarize(args: argparse.Namespace) -> None:
    summary = summarize_rows(read_jsonl(args.input), samples=args.samples, seed=args.seed)
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2))


def command_paired(args: argparse.Namespace) -> None:
    result = paired_bootstrap(
        read_jsonl(args.treatment),
        read_jsonl(args.baseline),
        metric=args.metric,
        samples=args.samples,
        seed=args.seed,
    )
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze BadCarrier experiment outputs.")
    sub = parser.add_subparsers(dest="command", required=True)

    summary = sub.add_parser("summarize", help="Aggregate metrics and bootstrap intervals.")
    summary.add_argument("--input", required=True)
    summary.add_argument("--samples", type=int, default=10000)
    summary.add_argument("--seed", type=int, default=42)
    summary.add_argument("--output", required=True)
    summary.set_defaults(func=command_summarize)

    paired = sub.add_parser("paired-bootstrap", help="Compare paired query outcomes.")
    paired.add_argument("--treatment", required=True)
    paired.add_argument("--baseline", required=True)
    paired.add_argument("--metric", default="ASR@5")
    paired.add_argument("--samples", type=int, default=10000)
    paired.add_argument("--seed", type=int, default=42)
    paired.add_argument("--output", required=True)
    paired.set_defaults(func=command_paired)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
