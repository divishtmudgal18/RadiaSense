output "dicom_raw_bucket" {
  value = aws_s3_bucket.dicom_raw.bucket
}

output "dicom_clean_bucket" {
  value = aws_s3_bucket.dicom_clean.bucket
}

output "lambda_preprocessor_arn" {
  value = aws_lambda_function.dicom_preprocessor.arn
}

output "gpu_inference_instance_id" {
  value = aws_instance.gpu_inference_node.id
}
