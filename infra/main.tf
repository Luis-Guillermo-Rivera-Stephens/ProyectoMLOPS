terraform {
  required_version = ">= 1.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  # Descomenta y configura backend remoto (S3 + DynamoDB) para estado compartido en CI/CD
  # backend "s3" {
  #   bucket         = "tu-bucket-tf-state"
  #   key            = "proyectomloops/terraform.tfstate"
  #   region         = "us-east-1"
  #   dynamodb_table = "tu-tabla-locks"
  #   encrypt        = true
  # }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = var.project_name
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

# Sufijo para nombres globalmente únicos (p. ej. bucket S3)
resource "random_id" "suffix" {
  byte_length = 4
}

# Bucket privado para artefactos ML (datasets, modelos); ajusta según tu caso
resource "aws_s3_bucket" "artifacts" {
  bucket = "${var.project_name}-${var.environment}-artifacts-${random_id.suffix.hex}"
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}
