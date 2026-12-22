output "vpc_id" {
  description = "VPC ID"
  value       = google_compute_network.this.id
}

output "vpc_name" {
  description = "VPC name"
  value       = google_compute_network.this.name
}

output "subnet_id" {
  description = "Subnet ID"
  value       = google_compute_subnetwork.this.id
}

output "subnet_name" {
  description = "Subnet name"
  value       = google_compute_subnetwork.this.name
}

output "pod_range_name" {
  description = "Secondary range name for Kubernetes Pods"
  value       = "${var.name_prefix}-pods"
}

output "service_range_name" {
  description = "Secondary range name for Kubernetes Services"
  value       = "${var.name_prefix}-services"
}
