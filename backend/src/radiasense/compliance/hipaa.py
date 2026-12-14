"""HIPAA PHI scrubbing and pseudonymization utilities for DICOM and clinical text."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

CLINICAL_DISCLAIMER = (
    "CLINICAL DECISION SUPPORT NOTICE: RadiaSense outputs (pathology probabilities, "
    "Grad-CAM heatmaps, Mask R-CNN segmentations, and draft radiology reports) are "
    "intended solely to assist qualified healthcare professionals. Final diagnostic "
    "interpretation and clinical action require review and sign-off by a board-certified radiologist."
)

# Standard HIPAA Safe Harbor DICOM tags to remove or pseudonymize
PHI_DICOM_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "AccessionNumber",
    "StudyID",
    "DeviceSerialNumber",
)

_PHI_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\bMRN[:\s#]*[A-Z0-9-]{4,16}\b", re.IGNORECASE), "[REDACTED-MRN]"),
    (
        re.compile(r"\b(?:Patient|Name)\s*:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"),
        "Patient: [REDACTED-NAME]",
    ),
    (
        re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
        "[REDACTED-DATE]",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED-EMAIL]",
    ),
    (
        re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "[REDACTED-PHONE]",
    ),
)


def scrub_phi_from_text(text: str) -> str:
    """Redact common Safe-Harbor PHI patterns from free-text clinical notes."""
    cleaned = text
    for pattern, replacement in _PHI_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


@dataclass
class DeidentificationReport:
    """Summary of PHI fields scrubbed from a study."""

    study_token: str
    removed_tags: list[str]
    retained_clinical_tags: dict[str, Any]
    hipaa_safe_harbor_compliant: bool = True


class HIPAADeidentifier:
    """De-identifies DICOM metadata dictionaries or pydicom Datasets."""

    def __init__(self, salt: str = "radiasense-default-salt") -> None:
        self._salt = salt

    def pseudonymize(self, identifier: str) -> str:
        """Generate a deterministic, non-reversible study token."""
        digest = hashlib.sha256(f"{self._salt}:{identifier}".encode("utf-8")).hexdigest()
        return f"RS-{digest[:16].upper()}"

    def scrub_metadata(self, metadata: dict[str, Any]) -> DeidentificationReport:
        """Scrub PHI keys from a metadata dictionary and return retained clinical tags."""
        raw_id = str(
            metadata.get("StudyInstanceUID")
            or metadata.get("AccessionNumber")
            or metadata.get("PatientID")
            or "anonymous-study"
        )
        study_token = self.pseudonymize(raw_id)

        removed: list[str] = []
        retained: dict[str, Any] = {}
        phi_lower = {tag.lower() for tag in PHI_DICOM_TAGS}

        for key, value in metadata.items():
            if key.lower() in phi_lower:
                removed.append(key)
            else:
                if isinstance(value, str):
                    retained[key] = scrub_phi_from_text(value)
                else:
                    retained[key] = value

        retained["DeidentifiedStudyToken"] = study_token
        retained["PatientIdentityRemoved"] = "YES"
        return DeidentificationReport(
            study_token=study_token,
            removed_tags=sorted(removed),
            retained_clinical_tags=retained,
        )

    def scrub_pydicom_dataset(self, dataset: Any) -> DeidentificationReport:
        """Scrub PHI elements directly from a pydicom Dataset in-place."""
        raw_id = str(
            getattr(dataset, "StudyInstanceUID", None)
            or getattr(dataset, "AccessionNumber", None)
            or getattr(dataset, "PatientID", None)
            or "anonymous-study"
        )
        study_token = self.pseudonymize(raw_id)
        removed: list[str] = []

        for tag_name in PHI_DICOM_TAGS:
            if hasattr(dataset, tag_name):
                if tag_name in {"PatientID", "PatientName"}:
                    setattr(dataset, tag_name, study_token)
                else:
                    try:
                        delattr(dataset, tag_name)
                    except Exception:
                        setattr(dataset, tag_name, "ANONYMIZED")
                removed.append(tag_name)

        if hasattr(dataset, "remove_private_tags"):
            dataset.remove_private_tags()

        retained = {
            "Modality": str(getattr(dataset, "Modality", "UNKNOWN")),
            "BodyPartExamined": str(getattr(dataset, "BodyPartExamined", "UNKNOWN")),
            "Rows": int(getattr(dataset, "Rows", 0) or 0),
            "Columns": int(getattr(dataset, "Columns", 0) or 0),
            "DeidentifiedStudyToken": study_token,
            "PatientIdentityRemoved": "YES",
        }
        return DeidentificationReport(
            study_token=study_token,
            removed_tags=sorted(removed),
            retained_clinical_tags=retained,
        )
