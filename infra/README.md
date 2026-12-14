# RadiaSense AWS Infrastructure (EC2 GPU + S3 + Lambda)

This directory provisions the HIPAA-aligned AWS deployment architecture specified for RadiaSense:

1. **S3 Quarantine Bucket (`dicom_raw`)**: KMS-encrypted ingestion bucket where hospital imaging centers push raw `.dcm` studies.
2. **AWS Lambda Preprocessor (`infra/lambda/dicom_preprocessor.py`)**: Triggered by `s3:ObjectCreated:*` to strip Safe Harbor PHI tags, pseudonymize study IDs, normalize pixel intensities, and save clean payloads to `dicom_clean`.
3. **GPU-Enabled EC2 Inference Node (`g5.xlarge`)**: Hosts the containerized FastAPI backend running ResNet50/VGG16/ViT classifiers, Grad-CAM, Mask R-CNN, AIMR-MediTell report generation, and MedXpert-CAD multi-agent orchestration.

## Packaging the Lambda Function

```bash
mkdir -p infra/terraform/build
pip install -r requirements.txt -t infra/terraform/build/pkg
cp infra/lambda/dicom_preprocessor.py infra/terraform/build/pkg/
cp -r backend/src/radiasense infra/terraform/build/pkg/
cd infra/terraform/build/pkg && zip -r ../dicom_preprocessor.zip .
```

## Deploying with Terraform

```bash
cd infra/terraform
terraform init
terraform plan -var="phi_hash_salt=YOUR_32_CHAR_SECRET"
terraform apply
```
