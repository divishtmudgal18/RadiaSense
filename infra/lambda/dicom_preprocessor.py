"""AWS Lambda handler for HIPAA DICOM preprocessing triggered by S3 ObjectCreated events.

Workflow:
1. Triggered when a hospital imaging center uploads a raw DICOM/PNG study to S3 quarantine bucket.
2. Scrubs HIPAA Safe Harbor PHI tags and generates a salted study token.
3. Normalizes pixel array & writes de-identified artifact to clean S3 bucket.
4. Optionally notifies the GPU-enabled EC2 FastAPI inference service.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any

from radiasense.data.dicom_processor import MedicalImageProcessor

try:
    import boto3  # type: ignore
except ImportError:  # pragma: no cover
    boto3 = None  # type: ignore


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Process S3 upload events, scrub PHI, and forward normalized study to clean S3."""
    clean_bucket = os.getenv("RADIASENSE_S3_CLEAN_BUCKET", "radiasense-dicom-deidentified")
    phi_salt = os.getenv("RADIASENSE_PHI_HASH_SALT", "radiasense-lambda-salt")
    ec2_webhook = os.getenv("RADIASENSE_EC2_WEBHOOK_URL", "")

    processor = MedicalImageProcessor(
        target_size=(224, 224),
        phi_salt=phi_salt,
        enable_phi_scrubbing=True,
    )

    s3_client = boto3.client("s3") if boto3 is not None else None
    processed_records: list[dict[str, Any]] = []

    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])

        if s3_client is None:
            raise RuntimeError("boto3 is required inside AWS Lambda runtime.")

        obj = s3_client.get_object(Bucket=bucket, Key=key)
        raw_bytes: bytes = obj["Body"].read()

        study = processor.process_bytes(raw_bytes, filename=key)
        clean_key = f"deidentified/{study.modality}/{study.study_token}.json"
        payload = {
            "study_token": study.study_token,
            "modality": study.modality,
            "source_format": study.source_format,
            "width": study.width,
            "height": study.height,
            "preview_png_b64": study.preview_png_b64,
            "deidentification": {
                "removed_tags": study.deidentification.removed_tags,
                "retained_clinical_tags": study.deidentification.retained_clinical_tags,
                "hipaa_safe_harbor_compliant": study.deidentification.hipaa_safe_harbor_compliant,
            },
        }

        s3_client.put_object(
            Bucket=clean_bucket,
            Key=clean_key,
            Body=json.dumps(payload).encode("utf-8"),
            ContentType="application/json",
            ServerSideEncryption="aws:kms",
        )

        if ec2_webhook:
            req = urllib.request.Request(
                ec2_webhook,
                data=json.dumps({"bucket": clean_bucket, "key": clean_key}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass

        processed_records.append(
            {
                "source_bucket": bucket,
                "source_key": key,
                "clean_bucket": clean_bucket,
                "clean_key": clean_key,
                "study_token": study.study_token,
                "modality": study.modality,
            }
        )

    return {
        "statusCode": 200,
        "processed_count": len(processed_records),
        "records": processed_records,
    }
