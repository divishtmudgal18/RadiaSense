terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# KMS Key for HIPAA-aligned at-rest DICOM encryption
resource "aws_kms_key" "radiasense_dicom" {
  description             = "KMS key for RadiaSense DICOM S3 encryption"
  deletion_window_in_days = 30
  enable_key_rotation     = true
}

# Raw DICOM Quarantine Bucket (receives raw imaging center uploads before PHI scrub)
resource "aws_s3_bucket" "dicom_raw" {
  bucket = "${var.project_prefix}-dicom-raw-quarantine"
}

resource "aws_s3_bucket_server_side_encryption_configuration" "dicom_raw_enc" {
  bucket = aws_s3_bucket.dicom_raw.id
  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.radiasense_dicom.arn
      sse_algorithm     = "aws:kms"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "dicom_raw_block" {
  bucket                  = aws_s3_bucket.dicom_raw.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# De-identified DICOM & Feature Bucket
resource "aws_s3_bucket" "dicom_clean" {
  bucket = "${var.project_prefix}-dicom-deidentified"
}

resource "aws_s3_bucket_server_side_encryption_configuration" "dicom_clean_enc" {
  bucket = aws_s3_bucket.dicom_clean.id
  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.radiasense_dicom.arn
      sse_algorithm     = "aws:kms"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "dicom_clean_block" {
  bucket                  = aws_s3_bucket.dicom_clean.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# IAM Role for Lambda DICOM Preprocessor
resource "aws_iam_role" "lambda_preprocessor_role" {
  name = "${var.project_prefix}-lambda-preprocessor-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "lambda.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy" "lambda_s3_kms_policy" {
  name = "${var.project_prefix}-lambda-s3-kms"
  role = aws_iam_role.lambda_preprocessor_role.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "${aws_s3_bucket.dicom_raw.arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["s3:PutObject"]
        Resource = "${aws_s3_bucket.dicom_clean.arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey"]
        Resource = aws_kms_key.radiasense_dicom.arn
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "*"
      }
    ]
  })
}

# AWS Lambda Function for DICOM Preprocessing & PHI Scrubbing
resource "aws_lambda_function" "dicom_preprocessor" {
  function_name = "${var.project_prefix}-dicom-preprocessor"
  role          = aws_iam_role.lambda_preprocessor_role.arn
  handler       = "dicom_preprocessor.lambda_handler"
  runtime       = "python3.11"
  timeout       = 60
  memory_size   = 1024
  filename      = var.lambda_zip_path

  environment {
    variables = {
      RADIASENSE_S3_CLEAN_BUCKET = aws_s3_bucket.dicom_clean.bucket
      RADIASENSE_PHI_HASH_SALT   = var.phi_hash_salt
    }
  }
}

resource "aws_lambda_permission" "allow_s3_trigger" {
  statement_id  = "AllowExecutionFromS3Bucket"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.dicom_preprocessor.function_name
  principal     = "s3.amazonaws.com"
  source_arn    = aws_s3_bucket.dicom_raw.arn
}

resource "aws_s3_bucket_notification" "raw_upload_trigger" {
  bucket = aws_s3_bucket.dicom_raw.id
  lambda_function {
    lambda_function_arn = aws_lambda_function.dicom_preprocessor.arn
    events              = ["s3:ObjectCreated:*"]
  }
  depends_on = [aws_lambda_permission.allow_s3_trigger]
}

# GPU-enabled EC2 Inference Node (PyTorch + FastAPI + Mask R-CNN + ViT)
resource "aws_security_group" "gpu_inference_sg" {
  name        = "${var.project_prefix}-gpu-inference-sg"
  description = "Restrict access to RadiaSense FastAPI inference service"

  ingress {
    description = "HTTPS / FastAPI behind ALB"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "gpu_inference_node" {
  ami                    = var.gpu_ami_id
  instance_type          = var.gpu_instance_type
  vpc_security_group_ids = [aws_security_group.gpu_inference_sg.id]

  root_block_device {
    volume_size = 150
    encrypted   = true
    kms_key_id  = aws_kms_key.radiasense_dicom.arn
  }

  tags = {
    Name    = "${var.project_prefix}-gpu-inference"
    Project = "RadiaSense"
  }
}
