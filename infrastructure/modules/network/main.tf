locals {
  network_name = "${var.name_prefix}-vpc"
  subnet_name  = "${var.name_prefix}-subnet"
}

resource "google_compute_network" "this" {
  name                    = local.network_name
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "this" {
  name                     = local.subnet_name
  region                   = var.region
  network                  = google_compute_network.this.id
  ip_cidr_range            = var.network_cidr
  private_ip_google_access = true

  secondary_ip_range {
    range_name    = "${var.name_prefix}-pods"
    ip_cidr_range = var.pod_cidr
  }

  secondary_ip_range {
    range_name    = "${var.name_prefix}-services"
    ip_cidr_range = var.service_cidr
  }
}

resource "google_compute_firewall" "allow_internal" {
  name        = "${var.name_prefix}-allow-internal"
  description = "Allow internal traffic between GKE nodes, Pods and Services"
  network     = google_compute_network.this.name
  direction   = "INGRESS"

  source_ranges = [var.network_cidr, var.pod_cidr, var.service_cidr]
  target_tags   = ["gke-node"]

  allow {
    protocol = "tcp"
  }

  allow {
    protocol = "udp"
  }

  allow {
    protocol = "icmp"
  }
}

resource "google_compute_router" "this" {
  name    = "${var.name_prefix}-router"
  region  = var.region
  network = google_compute_network.this.id

  bgp {
    asn = 64514
  }
}

resource "google_compute_router_nat" "this" {
  name   = "${var.name_prefix}-nat"
  region = var.region
  router = google_compute_router.this.name

  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "LIST_OF_SUBNETWORKS"

  subnetwork {
    name                    = google_compute_subnetwork.this.id
    source_ip_ranges_to_nat = ["ALL_IP_RANGES"]
  }
}
