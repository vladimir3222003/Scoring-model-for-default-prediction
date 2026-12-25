variable "name_prefix" {
  description = "Prefix for network resource names"
  type        = string
}

variable "region" {
  description = "GCP region for the subnet, router and NAT"
  type        = string
}

variable "network_cidr" {
  description = "Primary IPv4 range for GKE nodes"
  type        = string

  validation {
    condition     = can(cidrhost(var.network_cidr, 0))
    error_message = "network_cidr must be a valid CIDR block"
  }
}

variable "pod_cidr" {
  description = "Secondary IPv4 range for Kubernetes Pods"
  type        = string

  validation {
    condition     = can(cidrhost(var.pod_cidr, 0))
    error_message = "pod_cidr must be a valid CIDR block"
  }
}

variable "service_cidr" {
  description = "Secondary IPv4 range for Kubernetes Services"
  type        = string

  validation {
    condition     = can(cidrhost(var.service_cidr, 0))
    error_message = "service_cidr must be a valid CIDR block"
  }
}
