output "bucket_name" {
  description = "ML artifacts bucket name"
  value       = google_storage_bucket.artifacts.name
}

output "bucket_url" {
  description = "ML artifacts bucket URL"
  value       = google_storage_bucket.artifacts.url
}
