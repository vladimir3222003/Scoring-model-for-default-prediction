output "state_bucket_name" {
  description = "Terraform State bucket name"
  value       = google_storage_bucket.terraform_state.name
}

output "state_bucket_url" {
  description = "Terraform State bucket URL"
  value       = google_storage_bucket.terraform_state.url
}
