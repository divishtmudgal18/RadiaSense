"""PyTorch model architecture tests (ResNet50, VGG16, ViT, Grad-CAM, Mask R-CNN, AIMR-MediTell).

Automatically skipped in lightweight environments lacking PyTorch; executed in CI.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPyTorchArchitectures(unittest.TestCase):
    def test_classifiers_and_gradcam_forward_backward(self) -> None:
        from radiasense.models.classifier import (
            ResNet50Classifier,
            VGG16Classifier,
            ViTClassifier,
        )
        from radiasense.models.gradcam import GradCAM

        x = torch.randn(1, 3, 224, 224)
        for cls in (ResNet50Classifier, VGG16Classifier, ViTClassifier):
            model = cls(num_classes=14, pretrained=False)
            model.eval()
            cam = GradCAM(model=model, target_layer=model.target_layer)
            heatmap = cam.generate_from_tensor(x, class_idx=0)
            cam.close()
            self.assertEqual(len(heatmap), 224)
            self.assertEqual(len(heatmap[0]), 224)

    def test_mask_rcnn_and_aimr_meditell_decoder(self) -> None:
        from radiasense.models.report_generator import AIMRMediTellDecoder
        from radiasense.models.segmentation import build_mask_rcnn

        mask_rcnn = build_mask_rcnn(num_classes=5, pretrained=False)
        mask_rcnn.eval()
        with torch.no_grad():
            out = mask_rcnn([torch.rand(3, 224, 224)])
        self.assertEqual(len(out), 1)
        self.assertIn("masks", out[0])

        decoder = AIMRMediTellDecoder()
        logits = decoder(
            global_feats=torch.randn(2, 2048),
            region_feats=torch.randn(2, 4, 2048),
            target_tokens=torch.randint(0, 20, (2, 10)),
        )
        self.assertEqual(logits.shape[:2], (2, 10))


if __name__ == "__main__":
    unittest.main()
