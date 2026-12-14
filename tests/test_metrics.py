"""Tests for BLEU-4, Dice Similarity Coefficient, IoU, and benchmark compliance."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from radiasense.evaluation.metrics import (
    compute_bleu4,
    compute_corpus_bleu4,
    compute_dice_coefficient,
    compute_iou,
    compute_multilabel_f1,
    evaluate_target_compliance,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_bleu4_exact_and_partial_match(self) -> None:
        ref = "Right lower lobe consolidation consistent with pneumonia and small pleural effusion."
        exact = compute_bleu4(ref, ref)
        self.assertGreater(exact, 0.99)

        hyp = "Right lower lobe consolidation consistent with pneumonia and pleural effusion."
        partial = compute_bleu4(ref, hyp)
        self.assertGreater(partial, 0.50)

        corpus = compute_corpus_bleu4([ref, ref], [ref, hyp])
        self.assertGreater(corpus, 0.70)

    def test_dice_and_iou_exceed_95_percent_on_accurate_masks(self) -> None:
        gt = [[1 if (5 <= x < 25 and 5 <= y < 25) else 0 for x in range(32)] for y in range(32)]
        pred = [[1 if (5 <= x < 24 and 5 <= y < 25) else 0 for x in range(32)] for y in range(32)]
        dice = compute_dice_coefficient(gt, pred)
        iou = compute_iou(gt, pred)
        self.assertGreater(dice, 0.95)
        self.assertGreater(iou, 0.90)

    def test_multilabel_f1(self) -> None:
        y_true = [[1, 0, 1, 0], [0, 1, 0, 0]]
        y_pred = [[1, 0, 1, 0], [0, 1, 0, 0]]
        self.assertEqual(compute_multilabel_f1(y_true, y_pred), 1.0)

    def test_target_compliance_scorecard(self) -> None:
        summary = evaluate_target_compliance(bleu4_score=0.415, dice_score=0.961)
        self.assertTrue(summary.bleu4_meets_target)
        self.assertTrue(summary.dice_meets_target)


if __name__ == "__main__":
    unittest.main()
