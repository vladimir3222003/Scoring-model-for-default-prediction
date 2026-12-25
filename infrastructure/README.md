# Этап 2. Cloud Infrastructure as Code на Google Cloud Platform

Каталог содержит Terraform-конфигурацию для учебного dev-окружения кредитного скоринга. Конфигурация использует официальный провайдер `hashicorp/google` с ограничением `~> 6.0` и Terraform `>= 1.6.0`.

**В текущем окружении Terraform CLI не установлен. Поэтому `terraform fmt`, `terraform init` и `terraform validate` здесь не выполнялись. Реальные ресурсы GCP также не создавались.**

## Архитектура

```text
Bootstrap с локальным state
  └── GCS bucket для Terraform State (отдельный)

environments/dev
  ├── network
  │   ├── VPC и regional Subnet
  │   ├── secondary ranges для Pods и Services
  │   ├── внутреннее Firewall Rule
  │   └── Cloud Router + Cloud NAT
  ├── kubernetes
  │   ├── regional GKE Standard, release channel REGULAR
  │   ├── отдельный CPU Node Pool
  │   ├── опциональный GPU Node Pool
  │   ├── Dataplane V2 и Network Policy
  │   └── service account для узлов
  ├── storage
  │   └── GCS bucket для ML-артефактов
  └── monitoring
      └── Cloud Monitoring dashboard
```

Связь модулей: `network` передаёт VPC ID, Subnet ID и имена secondary ranges в `kubernetes`; `kubernetes` передаёт имя и регион кластера в `monitoring`. Модуль `storage` создаёт независимый bucket. `project_id` обязателен и передаётся через variables. Аутентификация провайдера предполагается через Application Default Credentials, без JSON-ключей в репозитории.

## Network и безопасность

Модуль `modules/network` создаёт:

- VPC с `auto_create_subnetworks = false`;
- Subnet с Private Google Access;
- основной CIDR для узлов и отдельные CIDR для Pods и Services;
- Cloud Router и Cloud NAT для исходящего трафика приватных узлов, включая secondary ranges;
- одно ingress-правило для TCP, UDP и ICMP только между CIDR узлов, Pods и Services.

Правила для GKE control plane, load balancers и health checks, которые GKE управляет самостоятельно, не дублируются. SSH и входящие подключения из `0.0.0.0/0` не разрешены.

GKE использует приватные узлы. Публичный endpoint control plane ограничен одним доверенным CIDR из `master_authorized_cidr`; значение `0.0.0.0/0` запрещено валидацией. Отдельный `/28` диапазон control plane задаётся через `master_ipv4_cidr`.

**VPC Firewall Rules и Kubernetes NetworkPolicy — разные уровни.** VPC Firewall фильтрует трафик на уровне сети и VM. Kubernetes NetworkPolicy управляет связью между Pods и Services внутри кластера. В кластере включён Dataplane V2, который поддерживает Kubernetes NetworkPolicy. Манифесты политик приложения относятся к следующему этапу и здесь не создаются.

## GKE и Node Pools

Модуль `modules/kubernetes` создаёт regional GKE Standard с:

- VPC-native networking и именованными secondary ranges;
- Dataplane V2 и включённой Network Policy;
- Workload Identity Federation for GKE;
- системными компонентами Cloud Logging и Cloud Monitoring;
- отдельными `google_container_node_pool` для CPU и GPU;
- временный default node pool удаляется через `remove_default_node_pool = true`, а вычислительные узлы управляются только отдельными node pools;
- release channel REGULAR.

Такой вариант соответствует документации выбранного семейства провайдера Google v6 и поддерживается также новыми версиями провайдера.

Для узлов создаётся отдельный service account с ролью `roles/container.defaultNodeServiceAccount`. Это предусмотренная GCP роль для системных задач узлов GKE, включая logging и monitoring. Роли Owner и Editor не используются. OAuth scope `cloud-platform` ограничивается фактическими IAM-правами service account.

CPU Node Pool по умолчанию:

- `e2-standard-2` — 2 vCPU и 8 ГБ RAM;
- от 1 до 3 узлов в сумме по региональному pool;
- загрузочный диск 100 ГБ `pd-balanced`;
- Container-Optimized OS, auto repair и auto upgrade;
- Secure Boot, integrity monitoring и `GKE_METADATA`.

### Включение GPU Node Pool

GPU Node Pool описан в конфигурации, но по умолчанию отключён:

```hcl
enable_gpu_node_pool = false
```

Пример параметров использует совместимую пару `n1-standard-4` и `nvidia-tesla-t4`. Это не утверждение о доступности GPU в выбранном регионе. Перед включением необходимо проверить:

- доступность accelerator type в конкретной зоне;
- совместимость GPU и machine type;
- GPU и Compute Engine quotas;
- поддержку выбранной версии GKE и драйверов;
- стоимость машины и GPU.

Для включения в `terraform.tfvars` укажите:

```hcl
enable_gpu_node_pool  = true
gpu_node_locations    = ["replace-with-a-zone-where-the-gpu-is-available"]
gpu_accelerator_type  = "nvidia-tesla-t4"
gpu_accelerator_count = 1
gpu_machine_type      = "n1-standard-4"
gpu_min_nodes         = 0
gpu_max_nodes         = 1
```

Список зон обязателен при включении pool. GKE автоматически установит default GPU driver. Taint `nvidia.com/gpu=present:NoSchedule` ограничивает размещение workload на GPU-узлах.

## Storage

Оба bucket создаются с:

- `uniform_bucket_level_access = true`;
- `public_access_prevention = "enforced"`;
- Object Versioning;
- `force_destroy = false`;
- региональным размещением и STANDARD storage class.

| Назначение | Конфигурация |
|---|---|
| Модели, ONNX, benchmark-результаты и отчёты | `modules/storage` |
| Terraform Remote State | `bootstrap/terraform-state` |

Bucket для ML-артефактов не интегрируется с DVC на этом этапе. Реальные модели и датасеты в облако не загружаются.

## Terraform Remote State

GCS backend требует уже существующий bucket. Поэтому bucket и его использование разделены:

1. `bootstrap/terraform-state` создаёт bucket и хранит собственный state локально.
2. Имя bucket записывается в `environments/dev/backend.hcl`.
3. Основное окружение инициализируется с GCS backend.
4. Если dev-state уже существовал локально, при повторном `init` выполняется `-migrate-state`.

`backend.tf` содержит только `backend "gcs" {}`. Имя bucket не зашито в Terraform-файл. `backend.hcl.example` содержит placeholder; переменные внутри backend-блока не используются. `backend.hcl` и реальные `.tfvars` исключены через `.gitignore`.

Object Versioning позволяет восстановить предыдущую версию state. Bucket для Terraform State отделён от ML-артефактов.

## Cloud Monitoring

`modules/monitoring` создаёт `google_monitoring_dashboard` через `jsonencode` с тремя виджетами:

- `kubernetes.io/node/cpu/allocatable_utilization`;
- `kubernetes.io/node/memory/allocatable_utilization`;
- `kubernetes.io/node/status_condition` с фильтрами `condition="Ready"` и `status="True"`.

Поскольку `status_condition` является Bool Gauge, для подсчёта готовых узлов используются `ALIGN_COUNT_TRUE` и `REDUCE_SUM`.

Фильтры используют `resource.type="k8s_node"`, имя кластера и его регион. `status_condition` доступен только на поддерживаемых версиях GKE (начиная с линейки 1.32.1). Данные появятся только после создания кластера и включения system metrics. Dashboard не проверялся на реальных time series.

## Локальная проверка

После установки Terraform CLI выполните из корня репозитория:

```powershell
terraform fmt -recursive -check infrastructure

terraform -chdir=infrastructure/bootstrap/terraform-state init -backend=false
terraform -chdir=infrastructure/bootstrap/terraform-state validate

terraform -chdir=infrastructure/environments/dev init -backend=false
terraform -chdir=infrastructure/environments/dev validate
```

`init -backend=false` не требует bucket и не подключается к remote state. `validate` проверяет локальную конфигурацию, но не подтверждает доступность ресурсов, IAM, quotas или успешное развёртывание.

## Будущее реальное развёртывание

Команды ниже приведены только как инструкция. В рамках этапа они не выполнялись.

Потребуются GCP project, Billing Account, разрешения для Service Usage, Compute Engine, GKE, Cloud Storage, Cloud Monitoring и IAM, а также достаточные quotas. Настройте ADC собственной командой `gcloud auth application-default login`.

Подготовьте локальные файлы:

```powershell
Copy-Item infrastructure/environments/dev/terraform.tfvars.example infrastructure/environments/dev/terraform.tfvars
Copy-Item infrastructure/environments/dev/backend.hcl.example infrastructure/environments/dev/backend.hcl
```

В `terraform.tfvars` замените project ID, глобально уникальное имя ML bucket и доверенный CIDR. Не используйте documentation IP `203.0.113.10/32` как реальный адрес администратора.

### 1. Bootstrap State bucket

```powershell
terraform -chdir=infrastructure/bootstrap/terraform-state init
terraform -chdir=infrastructure/bootstrap/terraform-state plan -var="project_id=YOUR_PROJECT_ID" -var="state_bucket_name=YOUR_UNIQUE_STATE_BUCKET"
terraform -chdir=infrastructure/bootstrap/terraform-state apply -var="project_id=YOUR_PROJECT_ID" -var="state_bucket_name=YOUR_UNIQUE_STATE_BUCKET"
```

Запишите полученное имя bucket в `backend.hcl`:

```hcl
bucket = "YOUR_UNIQUE_STATE_BUCKET"
prefix = "pd-default/dev"
```

### 2. Основное окружение

```powershell
terraform -chdir=infrastructure/environments/dev init -backend-config=backend.hcl
terraform -chdir=infrastructure/environments/dev plan -var-file=terraform.tfvars
terraform -chdir=infrastructure/environments/dev apply -var-file=terraform.tfvars
```

Если dev-ресурсы уже были созданы ранее с локальным state, подключение backend выполняется с миграцией:

```powershell
terraform -chdir=infrastructure/environments/dev init -backend-config=backend.hcl -migrate-state
```

## Ограничения

- Инфраструктура описана в Terraform, но фактическое развёртывание в GCP не выполнялось.
- GKE-кластер и CPU/GPU Node Pools не создавались.
- State bucket не создан; подключение remote backend не проверено.
- Dashboard не содержит реальных метрик до появления кластера.
- Для реального запуска нужны Billing Account, IAM permissions, доступные quotas и проверенные GPU-зоны.
- `.terraform.lock.hcl` будет сформирован после первого успешного `terraform init`; его следует сохранить в Git для контроля версии провайдера.

## Использованная документация

- [Terraform Google Provider](https://registry.terraform.io/providers/hashicorp/google/latest/docs)
- [GKE cluster resource](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/container_cluster)
- [GKE node pool resource](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/container_node_pool)
- [GCS bucket resource](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/storage_bucket)
- [Monitoring dashboard resource](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/monitoring_dashboard)
- [GKE Network Policy](https://cloud.google.com/kubernetes-engine/docs/how-to/network-policy)
- [GPU в GKE Standard](https://cloud.google.com/kubernetes-engine/docs/how-to/gpus)
- [GKE security hardening](https://cloud.google.com/kubernetes-engine/docs/how-to/hardening-your-cluster)
