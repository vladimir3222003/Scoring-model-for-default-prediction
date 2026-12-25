variable "project_id" {
  description = "GCP project ID"
  type        = string

  validation {
    condition     = length(var.project_id) > 0
    error_message = "project_id must not be empty"
  }
}

variable "region" {
  description = "GCS bucket location"
  type        = string
  default     = "europe-west1"
}

variable "state_bucket_name" {
  description = "Globally unique name for the Terraform State bucket"
  type        = string

  validation {
    condition     = length(var.state_bucket_name) >= 3 && length(var.state_bucket_name) <= 63
    error_message = "state_bucket_name must contain between 3 and 63 characters"
  }
}
