"""Tests for HIPAA PHI de-identification and tamper-evident SHA-256 audit logging."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from radiasense.compliance.audit import AuditLogger
from radiasense.compliance.hipaa import HIPAADeidentifier, scrub_phi_from_text


class TestHIPAACompliance(unittest.TestCase):
    def test_scrub_metadata_removes_phi_tags_and_creates_token(self) -> None:
        deid = HIPAADeidentifier(salt="unit-test-salt")
        raw = {
            "PatientName": "Doe^Jane",
            "PatientID": "MRN-998877",
            "PatientBirthDate": "19750412",
            "AccessionNumber": "ACC-12345",
            "Modality": "CR",
            "BodyPartExamined": "CHEST",
            "StudyDescription": "Patient: Jane Doe MRN: 998877 phone 555-123-4567",
        }
        report = deid.scrub_metadata(raw)
        self.assertTrue(report.study_token.startswith("RS-"))
        self.assertIn("PatientName", report.removed_tags)
        self.assertIn("PatientID", report.removed_tags)
        self.assertIn("AccessionNumber", report.removed_tags)
        self.assertEqual(report.retained_clinical_tags["Modality"], "CR")
        self.assertNotIn("Jane Doe", report.retained_clinical_tags["StudyDescription"])
        self.assertNotIn("555-123-4567", report.retained_clinical_tags["StudyDescription"])

    def test_scrub_phi_from_text_redacts_ssn_email_and_dates(self) -> None:
        raw_text = "SSN 123-45-6789 DOB 04/12/1980 contact doctor@hospital.org"
        cleaned = scrub_phi_from_text(raw_text)
        self.assertNotIn("123-45-6789", cleaned)
        self.assertNotIn("04/12/1980", cleaned)
        self.assertNotIn("doctor@hospital.org", cleaned)
        self.assertIn("[REDACTED-SSN]", cleaned)

    def test_audit_logger_chain_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "audit.jsonl"
            logger = AuditLogger(log_path=log_file)

            logger.log_event(
                actor_id="dr-smith",
                action="DIAGNOSTIC_ANALYSIS",
                study_token="RS-0001",
                modality="XRAY",
                model_version="v1.0",
                findings_summary="Pneumonia",
            )
            logger.log_event(
                actor_id="dr-smith",
                action="REPORT_EXPORT",
                study_token="RS-0001",
                modality="XRAY",
                model_version="v1.0",
                findings_summary="Signed",
            )

            valid, count, _ = logger.verify_integrity()
            self.assertTrue(valid)
            self.assertEqual(count, 2)

            # Tamper with first record
            lines = log_file.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[0])
            tampered["findings_summary"] = "TAMPERED"
            lines[0] = json.dumps(tampered)
            log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            valid_after, _, msg = logger.verify_integrity()
            self.assertFalse(valid_after)
            self.assertIn("Tampering detected", msg)


if __name__ == "__main__":
    unittest.main()
