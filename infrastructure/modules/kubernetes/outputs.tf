output "cluster_id" {
  description = "GKE cluster ID"
  value       = google_container_cluster.this.id
}

output "cluster_name" {
  description = "GKE cluster name"
  value       = google_container_cluster.this.name
}

output "cluster_endpoint" {
  description = "GKE control plane endpoint"
  value       = google_container_cluster.this.endpoint
}

output "cluster_location" {
  description = "GKE cluster region"
  value       = google_container_cluster.this.location
}

output "cpu_node_pool_name" {
  description = "CPU node pool name"
  value       = google_container_node_pool.cpu.name
}

output "gpu_node_pool_name" {
  description = "GPU node pool name, or null when disabled"
  value       = try(google_container_node_pool.gpu[0].name, null)
}

output "node_service_account_email" {
  description = "Service account used by node pools"
  value       = google_service_account.nodes.email
}
