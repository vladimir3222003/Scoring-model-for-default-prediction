locals {
  name_prefix = "pd-default-${var.environment}"
  api_services = toset([
    "compute.googleapis.com",
    "container.googleapis.com",
    "storage.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com",
    "iam.googleapis.com",
    "serviceusage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "artifactregistry.googleapis.com",
  ])
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "apis" {
  for_each = local.api_services

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

module "network" {
  source = "../../modules/network"

  name_prefix  = local.name_prefix
  region       = var.region
  network_cidr = var.network_cidr
  pod_cidr     = var.pod_cidr
  service_cidr = var.service_cidr

  depends_on = [google_project_service.apis]
}

module "kubernetes" {
  source = "../../modules/kubernetes"

  project_id             = var.project_id
  environment            = var.environment
  cluster_name           = "${local.name_prefix}-gke"
  region                 = var.region
  vpc_id                 = module.network.vpc_id
  subnet_id              = module.network.subnet_id
  pod_range_name         = module.network.pod_range_name
  service_range_name     = module.network.service_range_name
  master_ipv4_cidr       = var.master_ipv4_cidr
  master_authorized_cidr = var.master_authorized_cidr

  cpu_machine_type  = var.cpu_machine_type
  cpu_min_nodes     = var.cpu_min_nodes
  cpu_max_nodes     = var.cpu_max_nodes
  node_disk_size_gb = var.node_disk_size_gb

  enable_gpu_node_pool  = var.enable_gpu_node_pool
  gpu_machine_type      = var.gpu_machine_type
  gpu_accelerator_type  = var.gpu_accelerator_type
  gpu_accelerator_count = var.gpu_accelerator_count
  gpu_min_nodes         = var.gpu_min_nodes
  gpu_max_nodes         = var.gpu_max_nodes
  gpu_node_locations    = var.gpu_node_locations

  depends_on = [google_project_service.apis]
}

module "storage" {
  source = "../../modules/storage"

  project_id  = var.project_id
  environment = var.environment
  bucket_name = var.storage_bucket_name
  region      = var.region

  depends_on = [google_project_service.apis]
}

module "monitoring" {
  source = "../../modules/monitoring"

  project_id       = var.project_id
  cluster_name     = module.kubernetes.cluster_name
  cluster_location = module.kubernetes.cluster_location

  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository" "images" {
  project       = var.project_id
  location      = var.region
  repository_id = "${local.name_prefix}-images"
  format        = "DOCKER"
  description   = "Docker images for ${local.name_prefix} backend and frontend"

  labels = {
    environment = var.environment
  }

  depends_on = [google_project_service.apis]
}
