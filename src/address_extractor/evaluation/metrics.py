"""Evaluation metrics for address extraction.

Span detection metrics:
  - Entity-level F1 (strict span matching)
  - Token-level precision / recall / F1

Component parsing metrics:
  - Per-component accuracy
  - Full-address exact match rate

Latency:
  - P50 / P95 / P99 / mean from a list of inference times (ms)
"""
from __future__ import annotations

import numpy as np


def compute_span_metrics(
    predictions: list[list[str]],
    references: list[list[str]],
) -> dict[str, float]:
    """Compute entity-level and token-level F1 for span detection.

    Args:
        predictions: Predicted BIO tag sequences (one list per sample).
        references:  Gold BIO tag sequences (one list per sample).

    Returns:
        Dict with precision, recall, f1, token_f1, per_label.
    """
    try:
        from seqeval.metrics import f1_score, precision_score, recall_score
        from seqeval.scheme import IOB2
    except ImportError as e:
        raise ImportError("seqeval is required: pip install seqeval") from e

    entity_precision = precision_score(references, predictions, mode="strict", scheme=IOB2, zero_division=0)
    entity_recall    = recall_score(references, predictions, mode="strict", scheme=IOB2, zero_division=0)
    entity_f1        = f1_score(references, predictions, mode="strict", scheme=IOB2, zero_division=0)
    token_f1         = _token_level_f1(predictions, references)
    per_label        = _per_label_metrics(predictions, references)

    return {
        "eval_precision":  round(entity_precision, 4),
        "eval_recall":     round(entity_recall, 4),
        "eval_f1":         round(entity_f1, 4),
        "eval_token_f1":   round(token_f1, 4),
        "eval_per_label":  per_label,
    }


def _token_level_f1(predictions: list[list[str]], references: list[list[str]]) -> float:
    tp = fp = fn = 0
    for preds, refs in zip(predictions, references):
        for p, r in zip(preds, refs):
            if r != "O":
                if p == r:
                    tp += 1
                else:
                    fn += 1
            elif p != "O":
                fp += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _per_label_metrics(
    predictions: list[list[str]], references: list[list[str]]
) -> dict[str, dict[str, float]]:
    label_tp: dict[str, int] = {}
    label_fp: dict[str, int] = {}
    label_fn: dict[str, int] = {}
    for preds, refs in zip(predictions, references):
        for p, r in zip(preds, refs):
            if r != "O":
                label_fn.setdefault(r, 0)
                label_tp.setdefault(r, 0)
                if p == r:
                    label_tp[r] += 1
                else:
                    label_fn[r] += 1
            if p != "O" and p != r:
                label_fp[p] = label_fp.get(p, 0) + 1
    result: dict[str, dict[str, float]] = {}
    for label in set(list(label_tp) + list(label_fp) + list(label_fn)):
        tp = label_tp.get(label, 0)
        fp = label_fp.get(label, 0)
        fn = label_fn.get(label, 0)
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        result[label] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return result


def compute_component_metrics(
    predicted_components: list[dict[str, str | None]],
    ground_truth_components: list[dict[str, str | None]],
    critical_tags: set[str] | None = None,
) -> dict[str, float | dict]:
    """Compute per-component accuracy and full-address exact match rate."""
    if not predicted_components:
        return {}
    tag_correct: dict[str, list[bool]] = {}
    exact_matches = critical_exact_matches = 0
    n = len(predicted_components)
    for pred, gold in zip(predicted_components, ground_truth_components):
        all_correct = critical_correct = True
        for tag in gold:
            pred_val = (pred.get(tag) or "").strip().lower()
            gold_val = (gold.get(tag) or "").strip().lower()
            correct = pred_val == gold_val
            tag_correct.setdefault(tag, []).append(correct)
            if not correct:
                all_correct = False
                if critical_tags and tag in critical_tags:
                    critical_correct = False
        if all_correct:
            exact_matches += 1
        if critical_tags and critical_correct:
            critical_exact_matches += 1
    per_component = {
        tag: round(sum(vals) / len(vals), 4) if vals else 0.0
        for tag, vals in tag_correct.items()
    }
    overall_acc = round(
        sum(sum(v) for v in tag_correct.values())
        / max(1, sum(len(v) for v in tag_correct.values())), 4,
    )
    result: dict[str, float | dict] = {
        "overall_accuracy":       overall_acc,
        "exact_match_rate":       round(exact_matches / n, 4),
        "per_component_accuracy": per_component,
    }
    if critical_tags:
        result["critical_exact_match"] = round(critical_exact_matches / n, 4)
    return result


def compute_latency_stats(inference_times_ms: list[float]) -> dict[str, float]:
    """Compute P50 / P95 / P99 / mean from a list of inference times in ms."""
    if not inference_times_ms:
        return {}
    arr = np.array(inference_times_ms)
    return {
        "p50_ms":              round(float(np.percentile(arr, 50)), 2),
        "p95_ms":              round(float(np.percentile(arr, 95)), 2),
        "p99_ms":              round(float(np.percentile(arr, 99)), 2),
        "mean_ms":             round(float(arr.mean()), 2),
        "throughput_per_sec":  round(1000.0 / float(arr.mean()), 2) if arr.mean() > 0 else 0.0,
    }
