output "artifacts_bucket_id" {
  description = "Nombre del bucket S3 de artefactos"
  value       = aws_s3_bucket.artifacts.id
}

output "artifacts_bucket_arn" {
  description = "ARN del bucket S3 de artefactos"
  value       = aws_s3_bucket.artifacts.arn
}
