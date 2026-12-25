variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "cluster_name" {
  description = "GKE cluster name used in dashboard filters"
  type        = string
}

variable "cluster_location" {
  description = "GKE cluster location used in dashboard filters"
  type        = string
}
