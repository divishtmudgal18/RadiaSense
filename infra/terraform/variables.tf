variable "aws_region" {
  type        = string
  description = "AWS region for RadiaSense deployment"
  default     = "us-east-1"
}

variable "project_prefix" {
  type        = string
  description = "Resource naming prefix"
  default     = "radiasense"
}

variable "gpu_instance_type" {
  type        = string
  description = "GPU-enabled EC2 instance type for Mask R-CNN & ViT inference"
  default     = "g5.xlarge"
}

variable "gpu_ami_id" {
  type        = string
  description = "AWS Deep Learning PyTorch AMI ID"
  default     = "ami-0c7217cdde317cfec"
}

variable "allowed_cidr" {
  type        = string
  description = "CIDR allowed to reach the FastAPI inference port"
  default     = "10.0.0.0/16"
}

variable "lambda_zip_path" {
  type        = string
  description = "Path to packaged Lambda deployment zip"
  default     = "build/dicom_preprocessor.zip"
}

variable "phi_hash_salt" {
  type        = string
  description = "Secret salt for HIPAA study pseudonymization"
  sensitive   = true
  default     = "replace-with-kms-managed-secret"
}
