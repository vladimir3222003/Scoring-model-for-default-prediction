output "vpc_id" {
  description = "VPC ID"
  value       = module.network.vpc_id
}

output "subnet_id" {
  description = "Subnet ID"
  value       = module.network.subnet_id
}

output "cluster_id" {
  description = "GKE cluster ID"
  value       = module.kubernetes.cluster_id
}

output "cluster_name" {
  description = "GKE cluster name"
  value       = module.kubernetes.cluster_name
}

output "cluster_endpoint" {
  description = "GKE control plane endpoint"
  value       = module.kubernetes.cluster_endpoint
}

output "cluster_location" {
  description = "GKE cluster region"
  value       = module.kubernetes.cluster_location
}

output "cpu_node_pool_name" {
  description = "CPU node pool name"
  value       = module.kubernetes.cpu_node_pool_name
}

output "gpu_node_pool_name" {
  description = "GPU node pool name, or null when disabled"
  value       = module.kubernetes.gpu_node_pool_name
}

output "node_service_account_email" {
  description = "Service account used by GKE nodes"
  value       = module.kubernetes.node_service_account_email
}

output "artifacts_bucket_name" {
  description = "ML artifacts bucket name"
  value       = module.storage.bucket_name
}

output "artifacts_bucket_url" {
  description = "ML artifacts bucket URL"
  value       = module.storage.bucket_url
}

output "monitoring_dashboard_id" {
  description = "Cloud Monitoring dashboard ID"
  value       = module.monitoring.dashboard_id
}
