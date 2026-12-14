# Security & HIPAA Compliance Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x   | Yes       |

## HIPAA & Protected Health Information (PHI) Handling

RadiaSense is designed for clinical decision support research and engineering workflows with HIPAA-aligned safeguards:

1. **Automated PHI Scrubbing**: All ingested DICOM files have standard identifying tags (Patient Name, Patient ID/MRN, Birth Date, Institution Name, Referring Physician, Accession Number, etc.) removed or cryptographically pseudonymized using a salted SHA-256 study token prior to model inference or storage.
2. **Tamper-Evident Audit Logging**: Every analysis, triage, de-identification, and report export event writes an append-only, SHA-256 hash-chained audit record without PHI.
3. **Encryption in Transit & At Rest**: Production AWS infrastructure (`infra/terraform/`) configures KMS-encrypted S3 buckets, private IAM roles, and HTTPS termination guidelines.
4. **Human-in-the-Loop**: Generated reports and Grad-CAM/Mask R-CNN visualizations are strictly decision-support aids requiring board-certified radiologist verification.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Report issues privately to the repository maintainers with reproduction details and impact assessment.
