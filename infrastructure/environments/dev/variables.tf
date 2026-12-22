variable "project_id" {
  description = "GCP project ID"
  type        = string

  validation {
    condition     = length(var.project_id) > 0
    error_message = "project_id must not be empty"
  }
}

variable "region" {
  description = "GCP region"
  type        = string
  default     = "europe-west1"
}

variable "environment" {
  description = "Environment name used in resource names and labels"
  type        = string
  default     = "dev"
}

variable "network_cidr" {
  description = "Primary IPv4 range for GKE nodes"
  type        = string
  default     = "10.10.0.0/20"
}

variable "pod_cidr" {
  description = "Secondary IPv4 range for Kubernetes Pods"
  type        = string
  default     = "10.20.0.0/16"
}

variable "service_cidr" {
  description = "Secondary IPv4 range for Kubernetes Services"
  type        = string
  default     = "10.30.0.0/20"
}

variable "master_ipv4_cidr" {
  description = "Private /28 CIDR for the GKE control plane"
  type        = string
  default     = "172.16.0.0/28"
}

variable "master_authorized_cidr" {
  description = "Trusted CIDR allowed to access the Kubernetes API"
  type        = string
}

variable "storage_bucket_name" {
  description = "Globally unique name for the ML artifacts bucket"
  type        = string
}

variable "cpu_machine_type" {
  description = "Machine type for CPU nodes"
  type        = string
  default     = "e2-standard-2"
}

variable "cpu_min_nodes" {
  description = "Minimum total number of CPU nodes"
  type        = number
  default     = 1
}

variable "cpu_max_nodes" {
  description = "Maximum total number of CPU nodes"
  type        = number
  default     = 3
}

variable "node_disk_size_gb" {
  description = "Boot disk size in GB for each node"
  type        = number
  default     = 100
}

variable "enable_gpu_node_pool" {
  description = "Whether to create the GPU node pool"
  type        = bool
  default     = false
}

variable "gpu_machine_type" {
  description = "Machine type compatible with the selected GPU"
  type        = string
  default     = "n1-standard-4"
}

variable "gpu_accelerator_type" {
  description = "GPU accelerator type"
  type        = string
  default     = "nvidia-tesla-t4"
}

variable "gpu_accelerator_count" {
  description = "Number of GPUs attached to each GPU node"
  type        = number
  default     = 1
}

variable "gpu_min_nodes" {
  description = "Minimum total number of GPU nodes"
  type        = number
  default     = 0
}

variable "gpu_max_nodes" {
  description = "Maximum total number of GPU nodes"
  type        = number
  default     = 1
}

variable "gpu_node_locations" {
  description = "Zones in the cluster region where the selected GPU is available"
  type        = list(string)
  default     = []
}
