resource "google_monitoring_dashboard" "gke" {
  project = var.project_id

  dashboard_json = jsonencode({
    displayName = "${var.cluster_name} infrastructure"
    gridLayout = {
      columns = "2"
      widgets = [
        {
          title = "Node CPU allocatable utilization"
          xyChart = {
            dataSets = [{
              timeSeriesQuery = {
                timeSeriesFilter = {
                  filter = "metric.type=\"kubernetes.io/node/cpu/allocatable_utilization\" resource.type=\"k8s_node\" resource.labels.cluster_name=\"${var.cluster_name}\" resource.labels.location=\"${var.cluster_location}\""
                  aggregation = {
                    alignmentPeriod  = "60s"
                    perSeriesAligner = "ALIGN_MEAN"
                  }
                }
                unitOverride = "1"
              }
              plotType = "LINE"
            }]
            timeshiftDuration = "0s"
            yAxis = {
              label = "Ratio"
              scale = "LINEAR"
            }
          }
        },
        {
          title = "Node memory allocatable utilization"
          xyChart = {
            dataSets = [{
              timeSeriesQuery = {
                timeSeriesFilter = {
                  filter = "metric.type=\"kubernetes.io/node/memory/allocatable_utilization\" resource.type=\"k8s_node\" resource.labels.cluster_name=\"${var.cluster_name}\" resource.labels.location=\"${var.cluster_location}\""
                  aggregation = {
                    alignmentPeriod  = "60s"
                    perSeriesAligner = "ALIGN_MEAN"
                  }
                }
                unitOverride = "1"
              }
              plotType = "LINE"
            }]
            timeshiftDuration = "0s"
            yAxis = {
              label = "Ratio"
              scale = "LINEAR"
            }
          }
        },
        {
          title = "Ready nodes"
          xyChart = {
            dataSets = [{
              timeSeriesQuery = {
                timeSeriesFilter = {
                  filter = "metric.type=\"kubernetes.io/node/status_condition\" resource.type=\"k8s_node\" resource.labels.cluster_name=\"${var.cluster_name}\" resource.labels.location=\"${var.cluster_location}\" metric.labels.condition=\"Ready\" metric.labels.status=\"True\""
                  aggregation = {
                    alignmentPeriod    = "60s"
                    perSeriesAligner   = "ALIGN_COUNT_TRUE"
                    crossSeriesReducer = "REDUCE_SUM"
                  }
                }
                unitOverride = "1"
              }
              plotType = "LINE"
            }]
            timeshiftDuration = "0s"
            yAxis = {
              label = "Nodes"
              scale = "LINEAR"
            }
          }
        }
      ]
    }
  })
}
