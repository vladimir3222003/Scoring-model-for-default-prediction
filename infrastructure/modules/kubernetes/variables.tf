variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "environment" {
  description = "Environment name"
  type        = string
}

variable "cluster_name" {
  description = "GKE cluster name"
  type        = string
}

variable "region" {
  description = "Region for the regional GKE cluster"
  type        = string
}

variable "vpc_id" {
  description = "VPC ID from the network module"
  type        = string
}

variable "subnet_id" {
  description = "Subnet ID from the network module"
  type        = string
}

variable "pod_range_name" {
  description = "Secondary range name for Pods"
  type        = string
}

variable "service_range_name" {
  description = "Secondary range name for Services"
  type        = string
}

variable "master_ipv4_cidr" {
  description = "Private /28 CIDR for the GKE control plane"
  type        = string

  validation {
    condition     = can(cidrhost(var.master_ipv4_cidr, 0)) && endswith(var.master_ipv4_cidr, "/28")
    error_message = "master_ipv4_cidr must be a valid /28 CIDR block"
  }
}

variable "master_authorized_cidr" {
  description = "Trusted CIDR allowed to access the Kubernetes API"
  type        = string

  validation {
    condition     = can(cidrhost(var.master_authorized_cidr, 0)) && var.master_authorized_cidr != "0.0.0.0/0"
    error_message = "master_authorized_cidr must be a valid trusted CIDR other than 0.0.0.0/0"
  }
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

  validation {
    condition     = var.cpu_min_nodes >= 0
    error_message = "cpu_min_nodes cannot be negative"
  }
}

variable "cpu_max_nodes" {
  description = "Maximum total number of CPU nodes"
  type        = number
  default     = 3

  validation {
    condition     = var.cpu_max_nodes >= 1
    error_message = "cpu_max_nodes must be at least 1"
  }
}

variable "node_disk_size_gb" {
  description = "Boot disk size in GB for each node"
  type        = number
  default     = 100

  validation {
    condition     = var.node_disk_size_gb >= 10
    error_message = "node_disk_size_gb must be at least 10"
  }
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

  validation {
    condition     = var.gpu_accelerator_count >= 1
    error_message = "gpu_accelerator_count must be at least 1"
  }
}

variable "gpu_min_nodes" {
  description = "Minimum total number of GPU nodes"
  type        = number
  default     = 0

  validation {
    condition     = var.gpu_min_nodes >= 0
    error_message = "gpu_min_nodes cannot be negative"
  }
}

variable "gpu_max_nodes" {
  description = "Maximum total number of GPU nodes"
  type        = number
  default     = 1

  validation {
    condition     = var.gpu_max_nodes >= 1
    error_message = "gpu_max_nodes must be at least 1"
  }
}

variable "gpu_node_locations" {
  description = "Zones in the cluster region where the selected GPU is available"
  type        = list(string)
  default     = []
}
