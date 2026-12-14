"""End-to-end tests for synthetic medical phantoms, MedXpert-CAD agents, and RadiaSenseService."""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from radiasense.api.service import RadiaSenseService
from radiasense.config import Settings
from radiasense.data.synthetic_samples import list_synthetic_studies


class TestDiagnosticPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        settings = Settings(
            audit_log_path=Path(self.tmpdir.name) / "audit.jsonl",
            phi_hash_salt="test-salt-123",
            gemini_api_key="",  # Ensure offline VLM path is deterministic
        )
        self.service = RadiaSenseService(settings=settings)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_synthetic_catalog_available(self) -> None:
        samples = list_synthetic_studies()
        self.assertGreaterEqual(len(samples), 5)
        ids = {s.sample_id for s in samples}
        self.assertIn("cxr_pneumonia_effusion", ids)
        self.assertIn("mri_glioma_right_frontal", ids)

    def test_cxr_pneumonia_across_all_backbones(self) -> None:
        for backbone in ("resnet50", "vgg16", "vit"):
            res = self.service.analyze_sample(
                sample_id="cxr_pneumonia_effusion",
                backbone=backbone,
                enable_vlm=True,
            )
            self.assertEqual(res["modality"], "XRAY")
            self.assertEqual(res["backbone"], backbone)
            self.assertTrue(res["is_abnormal"])
            self.assertIn("Pneumonia", res["flagged_pathologies"])
            self.assertEqual(len(res["agent_trace"]), 6)
            self.assertTrue(res["report"]["full_text"])
            # Verify base64 PNG overlays decode to valid PNG header
            gradcam_bytes = base64.b64decode(res["gradcam_overlay_png_b64"])
            seg_bytes = base64.b64decode(res["segmentation_overlay_png_b64"])
            self.assertTrue(gradcam_bytes.startswith(b"\x89PNG"))
            self.assertTrue(seg_bytes.startswith(b"\x89PNG"))

    def test_brain_mri_glioma_and_normal(self) -> None:
        glioma = self.service.analyze_sample(
            sample_id="mri_glioma_right_frontal", backbone="vit", enable_vlm=True
        )
        self.assertEqual(glioma["modality"], "MRI")
        self.assertTrue(glioma["is_abnormal"])
        self.assertEqual(glioma["triage_priority"], "STAT")
        self.assertIn("Glioma", glioma["flagged_pathologies"])
        self.assertGreaterEqual(len(glioma["segmentation_findings"]), 1)

        normal = self.service.analyze_sample(
            sample_id="mri_normal_brain", backbone="resnet50", enable_vlm=False
        )
        self.assertEqual(normal["modality"], "MRI")
        self.assertFalse(normal["is_abnormal"])
        self.assertEqual(normal["triage_priority"], "ROUTINE")

    def test_batch_triage_and_audit_chain_verification(self) -> None:
        triage = self.service.batch_triage(backbone="resnet50")
        self.assertEqual(triage["total_queued"], 5)
        self.assertGreaterEqual(triage["stat_count"], 1)

        audit = self.service.get_audit_logs()
        self.assertTrue(audit["chain_valid"])
        self.assertEqual(audit["total_records"], 5)

        benchmarks = self.service.get_benchmarks()
        self.assertTrue(benchmarks["scorecard"]["bleu4_meets_target"])
        self.assertTrue(benchmarks["scorecard"]["dice_meets_target"])


if __name__ == "__main__":
    unittest.main()
