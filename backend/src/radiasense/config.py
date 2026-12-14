"""Application configuration for RadiaSense."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    """Runtime settings loaded from environment variables."""

    env: str = field(default_factory=lambda: os.getenv("RADIASENSE_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("RADIASENSE_LOG_LEVEL", "INFO"))
    device: str = field(default_factory=lambda: os.getenv("RADIASENSE_DEVICE", "auto"))
    default_backbone: str = field(
        default_factory=lambda: os.getenv("RADIASENSE_DEFAULT_BACKBONE", "resnet50")
    )

    # Optional Google Gemini 2.5 Flash VLM
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

    # Optional model checkpoint paths
    classifier_weights: str = field(
        default_factory=lambda: os.getenv("RADIASENSE_CLASSIFIER_WEIGHTS", "")
    )
    maskrcnn_weights: str = field(
        default_factory=lambda: os.getenv("RADIASENSE_MASKRCNN_WEIGHTS", "")
    )
    report_decoder_weights: str = field(
        default_factory=lambda: os.getenv("RADIASENSE_REPORT_DECODER_WEIGHTS", "")
    )
    biowordvec_path: str = field(
        default_factory=lambda: os.getenv("RADIASENSE_BIOWORDVEC_PATH", "")
    )

    # HIPAA compliance & audit logging
    audit_log_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("RADIASENSE_AUDIT_LOG_PATH", "./logs/hipaa_audit.jsonl")
        )
    )
    phi_hash_salt: str = field(
        default_factory=lambda: os.getenv(
            "RADIASENSE_PHI_HASH_SALT", "radiasense-dev-salt-replace-in-prod"
        )
    )
    enable_phi_scrubbing: bool = field(
        default_factory=lambda: os.getenv("RADIASENSE_ENABLE_PHI_SCRUBBING", "true").lower()
        in {"1", "true", "yes"}
    )

    # AWS Deployment settings
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    s3_raw_bucket: str = field(
        default_factory=lambda: os.getenv(
            "RADIASENSE_S3_RAW_BUCKET", "radiasense-dicom-raw-quarantine"
        )
    )
    s3_clean_bucket: str = field(
        default_factory=lambda: os.getenv(
            "RADIASENSE_S3_CLEAN_BUCKET", "radiasense-dicom-deidentified"
        )
    )

    # Performance targets from specification
    target_bleu4: float = 0.41
    sota_bleu4: float = 0.415
    target_dice: float = 0.95


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings()
