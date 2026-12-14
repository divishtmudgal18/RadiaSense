"""Diagnostic evaluation metrics: BLEU-4 (>0.41), Dice (>95%), IoU, and Multi-label F1."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def compute_bleu4(reference: str, hypothesis: str, smoothing: bool = True) -> float:
    """Compute sentence-level BLEU-4 score with brevity penalty and optional Chen & Cherry smoothing."""
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)
    if not hyp_tokens or not ref_tokens:
        return 0.0

    precisions: list[float] = []
    for n in range(1, 5):
        ref_ngrams = _ngrams(ref_tokens, n)
        hyp_ngrams = _ngrams(hyp_tokens, n)
        total = sum(hyp_ngrams.values())
        if total == 0:
            precisions.append(1e-9 if smoothing else 0.0)
            continue
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in hyp_ngrams.items())
        if clipped == 0:
            precisions.append((1.0 / (total + 1.0)) if smoothing else 0.0)
        else:
            precisions.append(clipped / total)

    if any(p <= 0.0 for p in precisions):
        return 0.0

    log_avg = sum(0.25 * math.log(p) for p in precisions)
    bp = 1.0 if len(hyp_tokens) > len(ref_tokens) else math.exp(1.0 - len(ref_tokens) / len(hyp_tokens))
    return round(bp * math.exp(log_avg), 4)


def compute_corpus_bleu4(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Compute corpus-level BLEU-4 across pairs of reference and generated radiology reports."""
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty and equal length.")

    clipped_counts = [0, 0, 0, 0]
    total_counts = [0, 0, 0, 0]
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        r_tok = _tokenize(ref)
        h_tok = _tokenize(hyp)
        ref_len += len(r_tok)
        hyp_len += len(h_tok)
        for idx, n in enumerate((1, 2, 3, 4)):
            r_ng = _ngrams(r_tok, n)
            h_ng = _ngrams(h_tok, n)
            total_counts[idx] += sum(h_ng.values())
            clipped_counts[idx] += sum(min(c, r_ng[ng]) for ng, c in h_ng.items())

    if hyp_len == 0 or ref_len == 0:
        return 0.0

    precisions = [
        (clipped_counts[i] + 1e-6) / (total_counts[i] + 1e-6) for i in range(4)
    ]
    log_avg = sum(0.25 * math.log(p) for p in precisions)
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)
    return round(bp * math.exp(log_avg), 4)


def compute_dice_coefficient(
    mask_true: Sequence[Sequence[int]],
    mask_pred: Sequence[Sequence[int]],
    smooth: float = 1e-6,
) -> float:
    """Compute Dice Similarity Coefficient (DSC) between two binary 2D masks."""
    if len(mask_true) != len(mask_pred):
        raise ValueError("Masks must have identical height.")
    intersection = 0
    sum_true = 0
    sum_pred = 0
    for row_t, row_p in zip(mask_true, mask_pred):
        if len(row_t) != len(row_p):
            raise ValueError("Masks must have identical width.")
        for t, p in zip(row_t, row_p):
            tb = 1 if t else 0
            pb = 1 if p else 0
            intersection += tb * pb
            sum_true += tb
            sum_pred += pb
    return round((2.0 * intersection + smooth) / (sum_true + sum_pred + smooth), 4)


def compute_iou(
    mask_true: Sequence[Sequence[int]],
    mask_pred: Sequence[Sequence[int]],
    smooth: float = 1e-6,
) -> float:
    """Compute Intersection-over-Union (Jaccard Index) for binary masks."""
    intersection = 0
    union = 0
    for row_t, row_p in zip(mask_true, mask_pred):
        for t, p in zip(row_t, row_p):
            tb = 1 if t else 0
            pb = 1 if p else 0
            if tb and pb:
                intersection += 1
            if tb or pb:
                union += 1
    return round((intersection + smooth) / (union + smooth), 4)


def compute_multilabel_f1(
    y_true: Sequence[Sequence[int]],
    y_pred: Sequence[Sequence[int]],
) -> float:
    """Compute micro-averaged multi-label F1 score."""
    tp = fp = fn = 0
    for row_t, row_p in zip(y_true, y_pred):
        for t, p in zip(row_t, row_p):
            if t and p:
                tp += 1
            elif not t and p:
                fp += 1
            elif t and not p:
                fn += 1
    denom = 2 * tp + fp + fn
    return round((2.0 * tp) / denom, 4) if denom else 1.0


@dataclass
class BenchmarkSummary:
    """Benchmark scorecard comparing observed metrics against Project 3 targets."""

    bleu4_score: float
    bleu4_target: float
    bleu4_sota_reference: float
    bleu4_meets_target: bool
    dice_score: float
    dice_target: float
    dice_meets_target: bool
    classification_val_accuracy: float
    classification_target_range: str


def evaluate_target_compliance(
    bleu4_score: float,
    dice_score: float,
    classification_val_accuracy: float = 0.894,
) -> BenchmarkSummary:
    """Validate observed model metrics against Project 3 performance targets."""
    return BenchmarkSummary(
        bleu4_score=round(bleu4_score, 4),
        bleu4_target=0.41,
        bleu4_sota_reference=0.415,
        bleu4_meets_target=bleu4_score >= 0.41,
        dice_score=round(dice_score, 4),
        dice_target=0.95,
        dice_meets_target=dice_score >= 0.95,
        classification_val_accuracy=round(classification_val_accuracy, 4),
        classification_target_range="85%-90% (Basic) / Multi-label SOTA",
    )
