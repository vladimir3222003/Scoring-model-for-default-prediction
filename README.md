# Прогнозирование дефолта по кредитным картам: ML Pipeline

End-to-end ML-проект для прогнозирования вероятности дефолта клиентов по кредитным картам. Проект охватывает полный цикл разработки ML-модели: от подготовки и валидации данных до обучения, отслеживания экспериментов, тестирования и развёртывания модели через FastAPI и Docker

**Задача:** бинарная классификация - прогнозирование вероятности дефолта клиента по кредитной карте в следующем месяце

**Датасет:** Default of Credit Card Clients Dataset

30 000 наблюдений;

23 исходных признака;

целевая переменная: default.payment.next.month;

0 — дефолт отсутствует;

1 — дефолт произошёл

**Используемые модели и результаты**

В рамках проекта были обучены и сравнены две модели классификации- логистическая регрессия и градиентный бустинг(классификатор)

Для обеих моделей использовались конвейеры обработки данных scikit-learn и подбор гиперпараметров с помощью GridSearchCV и стратифицированной кросс-валидации

**Результаты на тестовой выборке**

Метрики   Logistic Regression   Gradient Boosting

ROC-AUC        0.7518                0.7798

Precision      0.4312                0.4596

Recall         0.6164                0.6255

F1-score       0.5074                0.5298

Градиент бустинг показал лучшие результаты по всем представленным метрикам на тестовой выборке


**Подготовка и валидация данных**

Этап подготовки данных включает:

Загрузку исходного датасета; проверку типов данных, пропусков и дубликатов; проверку допустимых диапазонов значений признаков; валидацию данных с использованием great expectations; генерацию дополнительных признаков; стратифицированное разделение на обучающую и тестовую выборки

В процессе Feature Engineering были созданы дополнительные признаки:

DELAY_COUNT — количество месяцев с просрочкой платежа;

MAX_DELAY — максимальная величина просрочки;

AVG_POSITIVE_DELAY — средняя величина положительных значений просрочки;

AVG_BILL_AMT — средний размер счёта;

MAX_BILL_AMT — максимальный размер счёта;

AVG_PAY_AMT — средний размер платежа;

AGE_GROUP — возрастная группа клиента

**Обучение моделей**

Для обучения используется Scikit-learn

Основные этапы:

Предобработка данных с помощью ColumnTransformer

Заполнение пропусков через SimpleImputer

Масштабирование числовых признаков через StandardScaler

Кодирование категориальных признаков через OneHotEncoder

Подбор гиперпараметров с помощью GridSearchCV

Стратифицированная кросс-валидация

Оценка качества моделей по ROC-AUC, Precision, Recall и F1-score

Обученные модели сохраняются в директории models

**Отслеживание экспериментов — MLflow**

Для отслеживания экспериментов и результатов обучения используется MLflow

В MLflow сохраняются - Гиперпараметры моделей; метрики качества; обученные модели; артефакты, включая графики оценки качества
Для запуска интерфейса MLflow: mlflow ui

После запуска интерфейс доступен по адресу:

[http://localhost:8080](http://localhost:8080)

**Версионирование данных и ML Pipeline — DVC**

Для версионирования данных и управления этапами ML Pipeline используется DVC

Pipeline состоит из трех основных стадий:

prepare — подготовка данных и генерация признаков

train — обучение моделей и оценка качества

monitoring — расчёт метрики population stability index (PSI) для оценки стабильности распределений признаков и предсказанных вероятностей, формирование отчёта о дрейфе данных.

Запуск всего pipeline:

dvc repro

Проверка состояния pipeline:

dvc status

Отображение графа зависимостей:

dvc dag

В текущей конфигурации используется локальное хранилище DVC без настроенного облачного remote

**Тестирование и непрерывная интеграция (CI)**

Для автоматизированного тестирования используется pytest

Тесты охватывают: валидацию данных; генерацию признаков; работу API; получение предсказаний модели; обработку некорректных входных данных

Для проверки качества кода используются Black и Flake8

GitHub Actions автоматически запускает настроенные проверки при обновлении репозитория

**API — FastAPI**

Обученная модель доступна через REST API, реализованный с помощью FastAPI

Доступные эндпоинты:

Метод Эндпоинт             Назначение
GET     /             Главная страница API

GET   /health   Проверка работоспособности сервиса

POST  /predict   Получение предсказания модели
GET   /metrics   Метрики Prometheus для мониторинга

Для локального запуска API:

uvicorn pd_model.api.app:app --host 127.0.0.1 --port 8000

Интерактивная документация API:

http://127.0.0.1:8000/docs

Эндпоинт /predict возвращает предсказанный класс и оценку вероятности дефолта

**Контейнеризация — Docker**

Для сборки Docker-образа: docker build -t pd-default-api .

Для запуска контейнера: docker run -d --name pd-default-container -p 8000:8000 pd-default-api

После запуска API доступен по адресу: http://localhost:8000

**Мониторинг дрейфа данных**

Для контроля стабильности входных данных реализован мониторинг на основе метрики Population Stability Index (PSI)

Расчёт PSI реализован в src/pd_model/monitoring/psi.py.

Скрипт scripts/run_monitoring.py выполняет следующие действия: загружает обучающую и тестовую выборки; загружает обученную модель Gradient Boosting; рассчитывает PSI для распределения предсказанных вероятностей дефолта (Predicted_PD); формирует CSV-отчёт с результатами и интерпретацией уровня дрейфа

Рассчитывает PSI для выбранных признаков:

LIMIT_BAL — кредитный лимит;

AGE — возраст;

DELAY_COUNT — количество просрочек;

MAX_DELAY — максимальная просрочка;

AVG_BILL_AMT — средний размер задолженности;

AVG_PAY_AMT — средний размер платежей

По результатам сравнения обучающей и тестовой выборок все семь отслеживаемых распределений показали PSI ниже 0.1, на используемых выборках существенного распределительного сдвига не обнаружено



**Используемые технологии**

Python 3.13

pandas

NumPy

Scikit-learn

Great Expectations

MLflow

DVC

FastAPI

Docker

pytest

Black

Flake8

GitHub Actions


## Этап 1. Подготовка модели к промышленной эксплуатации

Добавлена отдельная нейронная сеть `CreditDefaultMLP` в `src/pd_model/production`. Исходные Logistic Regression, Gradient Boosting, API и DVC Pipeline не изменены.

**Модель и данные**

MLP имеет архитектуру `45 → 64 → 32 → 1` с ReLU и Dropout 0.2, выход — logit. Используются реальные `data/processed/train.csv` и `test.csv`; validation составляет 20% исходного train и выделяется со stratify. Preprocessing обучается только на внутренней train-части. Дисбаланс учитывается через `pos_weight`, лучшая эпоха выбирается по validation ROC-AUC с early stopping.

Артефакты сохраняются в `models/production/neural_network`: веса `mlp_best.pt`, `mlp_config.json`, `preprocessor.joblib`, `feature_names.json`, `training_metadata.json`, FP32 и INT8 ONNX. Порог 0.6238289475 выбран по validation F1 и используется одинаково для всех моделей.

**Установка зависимостей**

Для CPU-окружения:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements-stage1.txt
```

Для GPU с CUDA 12.8 вместо CPU-сборок PyTorch и ONNX Runtime:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y torch onnxruntime onnxruntime-gpu
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install onnx==1.24.0 onnxruntime-gpu==1.26.0 onnxscript==0.7.2
```

**Воспроизведение этапа из корня проекта**

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe .\scripts\stage1\train_nn.py --device auto
.\.venv\Scripts\python.exe .\scripts\stage1\export_onnx.py
.\.venv\Scripts\python.exe .\scripts\stage1\validate_onnx.py
.\.venv\Scripts\python.exe .\scripts\stage1\quantize_onnx.py
.\.venv\Scripts\python.exe .\scripts\stage1\benchmark.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m black --check src tests scripts
.\.venv\Scripts\python.exe -m flake8 src tests scripts --max-line-length=88 --extend-ignore=E203,W503
.\.venv\Scripts\python.exe -m dvc status
```

Экспорт использует `torch.onnx.export(dynamo=True)`, opset 18 и динамический batch. Вход — `features: ['batch_size', 45]`, выход — `logits: ['batch_size', 1]`. Dynamic INT8 quantization реализована через `quantize_dynamic` с предварительным `quant_pre_process` на временной копии.

**Фактические результаты**

Лучшая эпоха — 31 из 43. Test ROC-AUC PyTorch составил 0.774238, PR-AUC (Average Precision) — 0.554535, Precision — 0.551948, Recall — 0.512434, F1 — 0.531458, Balanced Accuracy — 0.697154. На всех 6 000 test-объектах PyTorch и ONNX FP32 имеют 100% совпадение классов; max/mean/P99 абсолютной ошибки вероятности — `1.1921e-7`, `9.0185e-9`, `5.9679e-8`.

| Метрика | ONNX FP32 | ONNX INT8 |
|---|---:|---:|
| ROC-AUC | 0.774238 | 0.773163 |
| PR-AUC | 0.554535 | 0.553440 |
| F1 | 0.531458 | 0.530884 |
| Balanced Accuracy | 0.697154 | 0.696778 |
| Размер, байт | 29 073 | 12 225 |
| Mean batch 128 на CPU, мс | 0.057557 | 0.076720 |
| Throughput batch 128 на CPU, samples/s | 2 223 863 | 1 668 405 |

INT8 уменьшил модель на 57.95%, но незначительно снизил качество и увеличил последовательную latency в этом эксперименте.

Краткая сводка benchmark после 10 прогревов и 200 повторений, 4 CPU-потока:

| Конфигурация | Mean batch 1, мс | Mean batch 128, мс | Mean batch 512, мс | Throughput batch 512, samples/s |
|---|---:|---:|---:|---:|
| PyTorch FP32 CPU | 0.100961 | 0.192266 | 0.189585 | 2 700 636 |
| ONNX FP32 CPU | 0.029560 | 0.057557 | 0.125751 | 4 071 538 |
| ONNX INT8 CPU | 0.037644 | 0.076720 | 0.178766 | 2 864 079 |
| PyTorch FP32 CUDA | 0.523091 | 0.473638 | 0.463963 | 1 103 537 |
| ONNX FP32 CUDA | 0.259376 | 0.244523 | 0.243345 | 2 104 009 |

На компьютере доступны GTX 1650 4 ГБ, PyTorch CUDA и ONNX `CUDAExecutionProvider`; обе GPU-конфигурации фактически измерены. Для этой небольшой сети рекомендован ONNX FP32 на CPU с четырьмя потоками и concurrency 1–2: GPU оказался медленнее, а при FP32 concurrency 8 throughput снижался. INT8 показал преимущество по throughput только при concurrency 8 в коротком нагрузочном тесте, поэтому для production по умолчанию выбран FP32.

Полные batch 1/8/32/128/512, median/P95, нагрузочные результаты и рекомендации находятся в `reports/stage1/benchmark_report.md`, `benchmark_results.csv` и `load_test_results.csv`. Метрики — в `model_metrics.json`, проверка ONNX — в `onnx_validation.json`.

**Ограничения:** измерения относятся только к inference модели на одном Windows-компьютере с i5-9300H и 8 ГБ RAM. Preprocessing, FastAPI и сеть не входят в latency; GPU-замер включает передачи CPU→GPU→CPU. Для серверного выбора ресурсов benchmark нужно повторить на целевом оборудовании.


## Этап 2. Cloud Infrastructure as Code на Google Cloud Platform

В каталоге `infrastructure/` подготовлена модульная Terraform-конфигурация для GCP. Используется официальный провайдер `hashicorp/google` (`~> 6.0`) и Application Default Credentials без ключей в репозитории.

**Архитектура**

- VPC с отдельным Subnet и secondary ranges для Pods и Services.
- Внутренние GCP Firewall Rules без открытого SSH и публичного ingress.
- Cloud Router и Cloud NAT для исходящего трафика приватных GKE-узлов.
- Regional GKE Standard с VPC-native networking, Dataplane V2, Network Policy и Workload Identity.
- Отдельный CPU Node Pool с autoscaling и минимальной node service account ролью.
- Опциональный GPU Node Pool, по умолчанию `enable_gpu_node_pool = false`.
- Отдельный GCS bucket с Object Versioning для моделей, ONNX и отчётов.
- Отдельный GCS bucket с Object Versioning для Terraform State.
- Cloud Monitoring dashboard с метриками CPU, памяти и состояния узлов GKE.

**Terraform-модули**

- `modules/network`: VPC, Subnet, secondary ranges, firewall и Cloud NAT.
- `modules/kubernetes`: GKE Standard, CPU/GPU Node Pools и IAM узлов.
- `modules/storage`: bucket для ML-артефактов.
- `modules/monitoring`: Cloud Monitoring dashboard.
- `bootstrap/terraform-state`: отдельная конфигурация для State bucket.
- `environments/dev`: связывает модули и включает необходимые GCP APIs.

VPC Firewall управляет доступом на уровне сети и VM, а Kubernetes NetworkPolicy — связью между Pods и Services. Правила GKE, которые управляются самим сервисом, не дублируются.

**Remote State и первоначальная настройка**

GCS backend требует существующий bucket, поэтому сначала отдельный bootstrap с локальным state создаёт State bucket. Затем его имя передаётся в `backend.hcl`, после чего dev-окружение подключается к GCS backend. Для переноса ранее локального state предусмотрен `terraform init -migrate-state`. Два bucket не смешиваются, оба имеют Object Versioning и запрет публичного доступа.

Подробные команды bootstrap и будущего развёртывания находятся в `infrastructure/README.md`. Пример `terraform.tfvars.example` содержит только placeholders. Реальные `.tfvars`, `backend.hcl`, state и `.terraform/` добавлены в `.gitignore`.

**Локальная проверка**

```powershell
terraform fmt -recursive -check infrastructure
terraform -chdir=infrastructure/bootstrap/terraform-state init -backend=false
terraform -chdir=infrastructure/bootstrap/terraform-state validate
terraform -chdir=infrastructure/environments/dev init -backend=false
terraform -chdir=infrastructure/environments/dev validate
```

В текущем окружении Terraform CLI отсутствует, поэтому эти команды не выполнялись. `.terraform.lock.hcl` будет создан после первого успешного `terraform init` и должен быть сохранён в Git.

**Ограничения**

Инфраструктура только описана средствами Terraform. Фактическое развёртывание в GCP не выполнялось, GKE-кластер и CPU/GPU Node Pools не создавались. Remote State backend подготовлен в конфигурации, но реальный bucket не создан и подключение не проверено. Для реального запуска потребуются GCP project, Billing Account, IAM permissions и доступные quotas. GPU availability, совместимость machine type и зоны необходимо проверять отдельно перед включением GPU Node Pool.


## Этап 3. Контейнеризация и оркестрация

**Структура**

- `Dockerfile` — multi-stage образ backend на базе `python:3.13-slim`, запуск от непривилегированного `appuser` (UID 10001).
- `requirements-api.txt` — runtime-зависимости без PyTorch и CUDA: FastAPI, scikit-learn, CPU-пакет `onnxruntime==1.26.0` и DVC с `dvc-gs` для GCS.
- `docker/entrypoint.sh` — опциональный `dvc pull` по флагу `DVC_PULL_ON_START`, затем запуск Uvicorn.
- `frontend/` — простой HTML/CSS/JS-интерфейс и образ на базе `nginxinc/nginx-unprivileged` (порт 8080, UID 101) с reverse proxy к backend.
- `docker-compose.yml` — сервисы `backend` и `frontend` в сети `pd-network`.
- `k8s/` — ConfigMap, безопасный пример Secret, Deployments, ClusterIP Services и GCE Ingress.

**Backend и выбор модели (`MODEL_BACKEND`)**

Маршруты FastAPI, Pydantic-схемы `ClientData` и `PredictionResponse` в `src/pd_model/api/app.py` не менялись.

- По умолчанию `MODEL_BACKEND=gradient_boosting` — работает прежняя модель `models/pd_model_gradient_boosting.joblib` через `predict_default` (порог классификатора sklearn по умолчанию).
- При `MODEL_BACKEND=onnx` используется ONNX FP32 (`mlp_fp32.onnx`) через `onnxruntime` CPU. Переиспользуются существующие `create_features`, `preprocessor.joblib` и `feature_names.json` из этапа 1 (45 признаков после преобразования), а также функции `predict_onnx`, `create_onnx_session`, `load_preprocessor` и `load_metadata` из `pd_model.production.inference`. Логика признаков не дублируется. Порог классификации берётся из `training_metadata.json` (`classification_threshold`, около `0.6238`), а не 0.5, поэтому класс ONNX может отличаться от класса GB для того же клиента — формат ответа при этом одинаковый.
- Чтобы ONNX inference не требовал PyTorch, импорты `torch` и `build_model` в `src/pd_model/production/inference.py` перенесены внутрь функций, вызываемых только для PyTorch. В backend-образ попадают только нужные для ONNX файлы (`mlp_fp32.onnx`, `preprocessor.joblib`, `feature_names.json`, `training_metadata.json`), без `mlp_best.pt`, PyTorch и CUDA.

**DVC и `dvc pull`**

- По умолчанию `DVC_PULL_ON_START=false` — контейнер сразу запускается с локальными моделями из образа и вообще не вызывает DVC.
- При `DVC_PULL_ON_START=true` entrypoint последовательно проверяет:
  1. `dvc remote list`: если remotes не настроены, в stderr выводится понятная диагностика и контейнер завершается с кодом 1. Это важно, потому что обычный `dvc pull` без remote может вернуть код 0 с сообщением `No remote provided...`.
  2. Выполняется `dvc config --local core.no_scm true`. В образе нет `.git`, а в репозиторном `.dvc/config` включён `autostage = true`: без `no_scm` DVC падает с ошибкой `is not a git repository`. Настройка пишется только в `.dvc/config.local` внутри контейнера (этот файл уже игнорируется в `.dvc/.gitignore`), репозиторный `.dvc/config` и `dvc.lock` не изменяются.
  3. Если задана переменная `DVC_REMOTE_NAME`, entrypoint проверяет наличие такого remote в списке и запускает `dvc pull -r "$DVC_REMOTE_NAME"`. Если переменная пуста, проверяется default remote (`dvc config core.remote`) и запускается `dvc pull`. Отсутствие default remote тоже выдаёт явную ошибку с подсказкой задать `DVC_REMOTE_NAME` (иначе `dvc pull` без default remote ничего не скачивает, но возвращает успех). Ошибка самого `dvc pull` не скрывается (`set -e`) и прерывает запуск контейнера.

Поддержка GCS обеспечивается пакетами `dvc` и `dvc-gs` в образе. Имя GCS bucket нигде не зашито и не выдумано: remote задаётся владельцем проекта отдельно (например, монтированием `.dvc/config` с секцией `[remote "<name>"]` и `url = gs://<bucket>/dvc`, либо предварительной настройкой remote в локальной копии `.dvc/config` перед сборкой). Credentials и JSON-ключи в образ не копируются и в `.dockerignore` явно исключены.

Ограничения DVC-интеграции:
- `dvc pull` скачивает кэшируемые артефакты из `dvc.lock` (обе joblib-модели, обработанные CSV, графики и CSV-отчёты стадий), а не только один файл модели. Метрика `reports/metrics.json` в `dvc.yaml` объявлена с `cache: false`, поэтому в DVC remote не хранится и `dvc pull` её не скачивает (на работу `/predict` это не влияет).
- ONNX-артефакты этапа 1 (`mlp_fp32.onnx`, `preprocessor.joblib` и др.) закоммичены в Git и не входят в `dvc.lock`, поэтому `dvc pull` их не обновляет — в контейнере используются версии из образа. Для их обновления из GCS потребовался бы отдельный процесс публикации артефактов этапа 1 в bucket.

**Docker Compose и связь frontend → backend**

```powershell
docker compose config
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=100
docker compose down
```

- Backend доступен с хоста на `http://localhost:8000` (`/health`, `/docs`, `/openapi.json`, `/predict`).
- Frontend доступен на `http://localhost:8080`.
- Браузер отправляет запросы на относительные пути `/predict` и `/health` того же origin, откуда загружена страница. Nginx внутри frontend-контейнера проксирует их на `BACKEND_URL=http://backend:8000`, где `backend` — DNS-имя сервиса Compose во внутренней сети `pd-network` (не `localhost` браузера и не `localhost` контейнера frontend). `BACKEND_URL` подставляется через штатный механизм envsubst Nginx (`20-envsubst-on-templates.sh`) с фильтром `NGINX_ENVSUBST_FILTER`, поэтому переменные самого Nginx (`$uri` и др.) не затрагиваются. В итоговом конфиге Nginx получается статический `proxy_pass http://backend:8000`, дополнительный `resolver` не нужен.
- Frontend стартует после `condition: service_healthy` backend (healthcheck по `/health` через стандартную библиотеку Python `urllib`, дополнительный curl в slim-образе не нужен). В `docker-compose.yml` нет `version:` (используется актуальный Compose Specification) и нет лишних сервисов.

**Kubernetes-манифесты (`k8s/`)**

- `configmap.yaml`: ConfigMap `pd-config` с не секретными настройками `MODEL_BACKEND`, `DVC_PULL_ON_START` (по умолчанию `false`) и `BACKEND_URL=http://pd-backend:8000`.
- `secret.example.yaml`: пример Secret с placeholder-значением `REPLACE_WITH_REAL_VALUE`, без реальных данных. К Deployment по умолчанию не подключается, потому что текущему API секреты не нужны. Реальный `k8s/secret.yaml` и `.env` добавлены в `.gitignore`.
- `backend-deployment.yaml`: 2 реплики, `RollingUpdate` (`maxSurge: 1`, `maxUnavailable: 0`), `containerPort: 8000`, requests `cpu: 250m` / `memory: 512Mi`, limits `cpu: 1` / `memory: 1Gi`, readiness/liveness probes на `/health:8000`, `runAsNonRoot: true` (UID 10001), `allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`, `nodeSelector: node_pool: "cpu"`. Такие запросы помещаются даже в минимальный CPU Node Pool этапа 2 (`e2-standard-2`, минимум 1 узел с 2 vCPU и 8 ГБ RAM, autoscaling до 3 узлов), а label `node_pool: "cpu"` совпадает с label пула в Terraform и не допускает запуск на GPU-узлах.
- `frontend-deployment.yaml`: 2 реплики, та же стратегия RollingUpdate, `containerPort: 8080`, requests `50m/64Mi`, limits `200m/128Mi`, probes на `/:8080`, `runAsNonRoot: true` (UID 101), `BACKEND_URL` из ConfigMap.
- `backend-service.yaml` и `frontend-service.yaml`: `ClusterIP` сервисы `pd-backend` (`8000 -> targetPort 8000`, selector `app: pd-backend`) и `pd-frontend` (`8080 -> targetPort 8080`, selector `app: pd-frontend`).
- `ingress.yaml`: Ingress `networking.k8s.io/v1` с аннотацией `kubernetes.io/ingress.class: "gce"`, без вымышленных `host`, доменов и IP:
  - `/predict`, `/health`, `/docs` (`Prefix`) и `/openapi.json` (`Exact`) → `pd-backend:8000`;
  - `/` (`Prefix`) → `pd-frontend:8080`.

Перезапись путей (rewrite) не нужна: GCE Ingress передаёт исходный путь в backend Service, а реальные маршруты FastAPI — `/predict`, `/health`, `/docs`, `/openapi.json`. Даже если запрос к этим путям попадёт на frontend, Nginx проксирует их на тот же `BACKEND_URL` (`http://pd-backend:8000` в кластере) с тем же путём. Обе схемы маршрутизации (Nginx в Compose и GCE Ingress в GKE) используют одинаковые пути. На `/` и backend, и frontend отвечают HTTP 200, что подходит для стандартных проверок живости GCP Load Balancer без дополнительных CRD `BackendConfig`.

**Будущая интеграция GCS через GKE Workload Identity (требует реального GCP, сейчас не выполняется)**

1. Получить реальное имя bucket из Terraform (`infrastructure/modules/storage` → output `bucket_url` / `google_storage_bucket.artifacts.name`). В коде и манифестах имя bucket специально не подставляется заглушкой.
2. Создать отдельный Google Service Account (GSA) для приложения и выдать ему `roles/storage.objectViewer` только на этот bucket. Сервисному аккаунту узлов из этапа 2 сейчас выдана только роль `roles/container.defaultNodeServiceAccount` (хотя `oauth_scopes` содержат `cloud-platform`, IAM-разрешения на bucket у него нет).
3. На кластере Workload Identity уже включён (`workload_identity_config` в модуле `kubernetes`). Привязать GSA к выделенному Kubernetes ServiceAccount (KSA) через IAM-binding `roles/iam.workloadIdentityUser` и аннотацию KSA `iam.gke.io/gcp-service-account: <gsa-email>`, а также указать `serviceAccountName` в `backend` Deployment. Для быстрого теста можно вместо этого выдать `roles/storage.objectViewer` сервисному аккаунту узлов (`node_service_account_email` в outputs модуля `kubernetes`), но выделенный GSA с минимальной ролью чище.
4. Передать в контейнер конфиг с `gs://<реальный-bucket>/...` remote через ConfigMap (смонтировать в `/app/.dvc/config` или использовать отдельный ConfigMap) и включить `DVC_PULL_ON_START=true` (при необходимости `DVC_REMOTE_NAME`). `dvc-gs` через `google-cloud-storage` автоматически использует Application Default Credentials от GKE Metadata Server — ключи в Secret или образе не нужны.

**Что нужно сделать перед реальным запуском в GKE (здесь не выполнялось)**

- GKE не может скачать образы из локального Docker Desktop ноутбука. Нужно опубликовать оба образа в Artifact Registry (например `<region>-docker.pkg.dev/<project>/<repo>/pd-default-backend:<tag>`), подставить эти URI в поля `image` в `k8s/backend-deployment.yaml` и `k8s/frontend-deployment.yaml` и задать осмысленный тег версии. Локально в Compose и манифестах используются одинаковые имена `pd-default-backend:latest` и `pd-default-frontend:latest` (`imagePullPolicy: IfNotPresent` — удобно для локальных кластеров вроде minikube/kind).
- После `kubectl apply` проверить статус выделения внешнего IP у GCE Ingress, правила firewall для health checks от GCP Load Balancer и фактические HTTP-ответы по IP Ingress. Ни `kubectl apply`, ни `terraform apply`, ни подключение к GKE в рамках этапа 3 не выполнялись.


## Stage 4 — CI/CD Pipeline

Раздел описывает первую (обязательную) часть этапа 4: расширенный GitHub Actions pipeline для backend (FastAPI + GB/ONNX) и frontend (HTML/CSS/JS + Nginx). Terraform-конфигурация инфраструктуры GCP подготовлена в `infrastructure/` и проверена локально (`terraform fmt`, `terraform validate`), но реальное создание ресурсов в Google Cloud (`terraform apply`), развёртывание в GKE и push образов в удалённый registry не выполнялись и **не требуются для текущего задания** — аккаунта GCP, проекта, кластера GKE, Artifact Registry и Workload Identity Federation у проекта нет, и создавать их не нужно.

Автоматически без Google Cloud при `push` и Pull Request выполняется полный CI-контур: Docker Build backend и frontend, HTTP smoke tests собранных контейнеров, автоматические тесты (`pytest`) и security scanning (Bandit, pip-audit, Trivy). Оба workflow развёртывания (`deploy-staging.yml` и `deploy-production.yml`) сохранены со всей конфигурацией, манифестами и проверками, но переведены на **только ручной запуск** (`workflow_dispatch`) на случай будущего использования после реальной настройки GCP. Фиктивные GCP variables/secrets и `continue-on-error` не используются.

### Архитектура и назначение файлов в `.github/workflows/`

- `ci.yml` — единственная автоматическая входная точка CI при `push` в `main` и `feature/stage-4-cicd`, при Pull Request в эти же ветки, а также ручного `workflow_dispatch`. Содержит одну задачу-вызов reusable `build-and-test.yml` и не содержит никаких deployment jobs. Автоматических push-триггеров в самом `build-and-test.yml` нет, поэтому проверки не дублируются на push.
- `build-and-test.yml` — переиспользуемый workflow (`workflow_call`) и ручной запуск (`workflow_dispatch`). Выполняет цепочку из трёх jobs:
  - `build` — однократная сборка обоих Docker-образов с тегом `pd-default-backend:<github.sha>` и `pd-default-frontend:<github.sha>` (неизменяемый тег коммита, не только `latest`), кэширование слоёв BuildKit через `type=gha` с разными `scope=backend` и `scope=frontend`, проверка `docker compose config -q` и лёгкий HTTP smoke test на реально запущенных контейнерах (прямой backend и frontend через прокси Nginx на `BACKEND_URL=http://ci-backend:8000`). Только после успешного smoke тест образы упаковываются через `docker save` в tar и публикуются как GitHub Actions artifacts `pd-default-backend-image` и `pd-default-frontend-image` (`upload-artifact@v4`, `compression-level: 0`, `retention-days: 7`).
  - `test` (`needs: build`) — Python 3.13, установка CPU-версии PyTorch (`torch==2.11.0` с индекса `download.pytorch.org/whl/cpu`, чтобы не скачивать многогигабайтные CUDA-библиотеки) и существующих файлов зависимостей `requirements-stage1.txt` и `requirements-ci.txt`; `black --check src tests scripts`, `flake8 src tests scripts` и полный `python -m pytest -q` (включая API-тесты, фичи, PSI, валидацию и тесты этапа 1). Длительного переобучения и скачивания новых датасетов нет — тесты используют небольшие синтетические данные из существующих тестовых фикстур.
  - `security` (`needs: test`) — Bandit, pip-audit и Trivy (подробности ниже). Перед сканированием образов скачивает **те же самые** GitHub Actions artifacts из `build` через `download-artifact@v4` и загружает их командой `docker load` — повторной сборки нет. Ни один из сканеров не настроен на безусловный успех (`exit-code: "1"` у Trivy, стандартные коды возврата у Bandit и pip-audit).
- `deploy-staging.yml` — **подготовленный, но только ручной** workflow развёртывания staging (`workflow_dispatch`, без триггера `push` и `pull_request`). Конфигурация и jobs сохранены полностью: `ci` (через `workflow_call` → `build-and-test.yml`) → `deploy` (`needs: ci`, GitHub Environment `staging`), пост-deploy мониторинг — последним шагом job `deploy`. Ручной запуск возможен из вкладки Actions после настройки GCP и заполнения Environment Secrets/Variables; при обычном push он не запускается.
- `deploy-production.yml` — **подготовленный, но только ручной** workflow развёртывания production (`workflow_dispatch` без `push` и `pull_request`). Jobs: `ci` → `deploy` (`needs: ci`, GitHub Environment `production`, сохранённая защита Required Reviewers в настройках окружения), мониторинг — последним шагом того же `deploy`. При обычном push (включая push в `main` и слияние в `main`) production deployment автоматически не запускается.
- `.github/actions/monitor-deployment/action.yml` (composite action, вне каталога workflows) — общие шаги пост-deploy проверок для staging и production без дублирования YAML. Вызывается через `uses: ./.github/actions/monitor-deployment` шагом внутри job `deploy`, а не отдельным job.

Почему мониторинг вынесен в composite action внутри job `deploy`, а не в отдельный reusable workflow:

1. У job с `uses:` не может быть ключа `environment`, поэтому внешний `monitor` (`uses:`) не видел бы Environment Secrets напрямую. Если же указать `environment` на внутреннем job reusable workflow, это повторное обращение job к `environment: production` может вызвать **второе обязательное одобрение Required Reviewers** в production без необходимости.
2. Composite action выполняется **шагами внутри того же job `deploy`**, у которого уже задан `environment` (`staging` или `production`). Поэтому environment применяется ровно один раз на весь деплой и мониторинг: Required Reviewers согласуют только один раз, а секреты `secrets.WIF_PROVIDER` и `secrets.WIF_SERVICE_ACCOUNT` напрямую разрешаются из контекста этого окружения при передаче в `inputs` composite action.
3. Секреты передаются внутри одного job напрямую из контекста `secrets` в `inputs` шага, не записываются в job `outputs` и не передаются между раннерами. Composite action первым шагом проверяет непустоту всех обязательных значений (без печати значений в лог), и только после успешной проверки вызывает `auth@v2`.

Права `GITHUB_TOKEN` по минимуму: верхнеуровнево везде `permissions: contents: read`. Разрешение `id-token: write` выдаётся только job `deploy`, которым нужна OIDC-аутентификация в Google Cloud для публикации образов и `kubectl` (мониторинг использует права и credentials этого же job). Ни один workflow не имеет триггера `pull_request` на deploy, а `ci.yml` вызывает только `build-and-test.yml` — Pull Request физически не может запустить развёртывание.

### Последовательность build → test → deploy → monitor

1. **Build (build once)**: образы собираются ровно один раз на runner с тегом SHA коммита и проходят локальный smoke test на этом же runner. В registry на этом этапе они не публикуются, чтобы неиспытанный или небезопасный код не попадал в Artifact Registry. После успешного smoke test образы сохраняются через `docker save` в два tar-архива и загружаются в GitHub Actions artifacts (`pd-default-backend-image` и `pd-default-frontend-image`, `retention-days: 7` дней — с запасом на выходные и ручное согласование production, при условии что в Settings → Actions лимит хранения артефактов репозитория не ниже 7 дней).
2. **Test**: lint (`black`, `flake8`) и все существующие тесты `pytest -q`. В `build` также выполняется реальный smoke test собранных контейнеров через `scripts/smoke_test_api.py` (`/health`, `/openapi.json`, `/predict` 200 и 422, при флаге `--frontend` — проверка HTML-формы frontend и запросов через Nginx-прокси). Скрипт написан только на стандартной библиотеке Python, поэтому работает на runner, в локальной среде и не требует дополнительных пакетов.
3. **Security**: Bandit по `src` и `pip-audit` по `requirements-api.txt`, а также Trivy FS/конфигурации и Trivy двух образов — причём образы скачиваются из artifacts `build` и загружаются через `docker load` без пересборки. Любая ошибка в `build`, `test` или `security` останавливает pipeline до `deploy`.
4. **Deploy** (обычные jobs внутри `deploy-staging.yml` и `deploy-production.yml`, с явным `environment`):
   - проверка, что все нужные Variables и Secrets заданы (в лог выводятся только имена отсутствующих настроек, значения не печатаются);
   - вход в GCP через OIDC `google-github-actions/auth@v2` (`workload_identity_provider` + `service_account`, без JSON-ключей);
   - `setup-gcloud`, получение учётных данных GKE через `get-gke-credentials` для кластера из `vars.GKE_CLUSTER_NAME` в регионе `vars.GKE_REGION` проекта `vars.GCP_PROJECT_ID`;
   - `gcloud auth configure-docker` для `${GKE_REGION}-docker.pkg.dev`, затем скачивание тех же двух GitHub Actions artifacts (`download-artifact@v4`), `docker load` загруженных образов, `docker tag` на адреса Artifact Registry и `docker push` — **без повторной сборки**. Так в registry публикуется точно тот образ, который прошёл smoke и Trivy, с неизменяемым тегом `<sha>` в репозиторий `${GKE_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${ARTIFACT_REPOSITORY}/pd-default-backend` и `.../pd-default-frontend`. Артефакты принадлежат тому же запуску workflow (включая reusable workflow), поэтому `download-artifact` без `run-id` скачивает их из текущего run;
   - применение существующих манифестов этапа 3 с явным перечислением только рабочих файлов (`configmap.yaml`, `backend-service.yaml`, `frontend-service.yaml`, `ingress.yaml` и оба Deployment). Файл `k8s/secret.example.yaml` нигде не применяется (`kubectl apply -f k8s/` не используется). Имена Deployment (`pd-backend`, `pd-frontend`), контейнеров в них (`backend`, `frontend`), Service (`pd-backend`, `pd-frontend`), портов (`8000`, `8080`) и namespace (`default` по умолчанию, переопределяется `vars.K8S_NAMESPACE`) взяты из файлов `k8s/`.
   - Перед подачей манифестов Deployment на `kubectl apply` строка `image: pd-default-backend:latest` заменяется через `sed` в потоке на SHA-образ из Artifact Registry (сами файлы `k8s/` в репозитории не меняются). После `kubectl apply` скрипт читает реальный `containers[0].image` из Deployment и проверяет, что он в точности равен ожидаемому SHA-тегу.
5. **Monitor** (шаг composite action `.github/actions/monitor-deployment` в конце того же job `deploy`):
   - вход в GCP через WIF и получение kubeconfig для GKE;
   - `kubectl rollout status` для `deployment/pd-backend` и `deployment/pd-frontend` с таймаутом 180 секунд;
   - проверка, что у обоих Deployment `spec.replicas` равно `readyReplicas`, `updatedReplicas` и `availableReplicas`, а образ в spec оканчивается на тег `:SHA` этого запуска;
   - вывод списка Deployment и подов (`app=pd-backend`, `app=pd-frontend`);
   - HTTP-проверки реальных подов через `kubectl port-forward` к ClusterIP Service `service/pd-backend:8000` и `service/pd-frontend:8080` (`scripts/smoke_test_api.py` напрямую к backend и с `--frontend` через frontend Nginx-прокси);
   - вывод статуса и внешнего IP Ingress `pd-ingress` и Markdown-сводки (образы, число Ready-реплик, результаты HTTP-проверок) в `$GITHUB_STEP_SUMMARY` (вкладка Summary запуска Actions).

`port-forward` выбран как детерминированная проверка сервисов сразу после rollout: он проверяет HTTP-ответы реальных подов за реальными ClusterIP Service, не зависит от того, сколько минут GCP создаёт внешний Load Balancer, и не требует открытия доступа к кластеру со всех IP runner'ов. Внешний IP Ingress при этом выводится в отчёт для последующей проверки доступности снаружи. В ConfigMap `pd-config` по умолчанию `MODEL_BACKEND: "gradient_boosting"` — сохраняется поведение модели по умолчанию.

### Security scanning и vulnerability checking

Инструменты и их роль:
- **Bandit `1.9.4`** (`bandit -r src`): статический анализ Python-пакета приложения. Проверка блокируется на любых находках Bandit.
- **pip-audit `2.10.1`** (`pip-audit -r requirements-api.txt`): проверка известных уязвимостей зависимостей реального backend-образа (манифест `requirements-api.txt`, а не старый общий freeze). Любая найденная уязвимость блокирует pipeline, кроме четырёх документированных исключений ниже.
- **Trivy (`trivy-action@v0.36.0`, Trivy `v0.77.0`)**:
  - FS/секреты/конфигурации: `scanners: "vuln,secret,misconfig"`, `severity: "HIGH,CRITICAL"`, `exit-code: "1"`, `ignore-unfixed: "true"`;
  - оба Docker-образа: `scanners: "vuln"`, `severity: "HIGH,CRITICAL"`, `exit-code: "1"`, `ignore-unfixed: "true"`.

Обоснования настроек и исключений (обязательно к прочтению при защите работы):

1. **Почему `ignore-unfixed: "true"` у Trivy**: базовый образ `python:3.13-slim` содержит системные пакеты Debian (например `bsdutils`, `libblkid1`, `dpkg`), для которых в базовом репозитории Debian пока нет исправленных версий. Сканер при этом блокирует все исправимые (`fixed`) уязвимости HIGH и CRITICAL. Неисправленные пакеты ОС обновляются при пересборке базового образа (`python:3.13-slim` регулярно обновляется); контейнеры запускаются не под root с удалёнными Linux capabilities (`drop: ["ALL"]`) и `allowPrivilegeEscalation: false`.
2. **Что сделано для устранения реальных исправимых уязвимостей, найденных при аудите**:
   - Во frontend-образе (`nginxinc/nginx-unprivileged:1.27-alpine`) Trivy нашёл десятки исправимых HIGH/CRITICAL пакетов Alpine (OpenSSL, brotli, curl, expat и др.). В `frontend/Dockerfile` добавлен шаг `apk upgrade --no-cache` (под root на время сборки, затем снова `USER 101`).
   - В системном `pip` базового образа `python:3.13-slim` Trivy нашёл старые vendored-версии `msgpack` и `urllib3`. В `Dockerfile` выполняется обновление `pip` до закреплённой версии `26.3.1` и в builder-venv, и в системном окружении runtime-стадии; удалён неиспользуемый каталог `ensurepip` с устаревшим встроенным wheel.
3. **Документированные исключения, которые сохранены**:
   - **`pip-audit`: 4 идентификатора `orjson` (`PYSEC-2026-4403`, `PYSEC-2026-4404`, `PYSEC-2026-4405`, `PYSEC-2026-4406`; алиасы CVE-2026-111182, CVE-2026-111186, CVE-2026-111189, CVE-2026-120506 / GHSA-8w9h-qcf8-jg86, GHSA-gxwc-9pfr-x84p, GHSA-xx49-6mph-j9xm, GHSA-x24x-6cph-g679)**. На момент проверки на PyPI последняя доступная версия — `orjson 3.13.0`, и все перечисленные advisory включают версию 3.13.0 в уязвимые (`fix_versions` пуст), поэтому исправление обновлением пина невозможно физически. По CVSS GitHub Advisory это 2 HIGH (одна `AV:L`, одна `AV:N` для коллизии хеша ключей), 1 CRITICAL (`AV:N`) и 1 MODERATE (у pip-audit в отчёте фигурирует суммарно 8 записей из-за дублирования алиасов в OSV — игнорируются ровно эти 4 ID). Ключевое обоснование риска для нашего проекта: `orjson` попадает в образ **только как транзитивная зависимость DVC** (`dvc-data` и `sqltrie` требуют `orjson`); в `src/` нет ни одного импорта `orjson`, FastAPI настроен на стандартный `json` и не использует `ORJSONResponse`. При стандартном `DVC_PULL_ON_START=false` команда `dvc` вообще не запускается, и вызовов `orjson.loads()`/`dumps()` на входных данных пользователей нет. Условие снятия исключения: как только в PyPI выйдет исправленный релиз `orjson`, обновить зависимость и удалить четыре `--ignore-vuln` из `build-and-test.yml`.
   - **`.trivyignore.yaml` (`KSV-0014` только для `k8s/backend-deployment.yaml` и `k8s/frontend-deployment.yaml`)**: Trivy проверяет, включён ли `readOnlyRootFilesystem: true`. Он не включён намеренно, потому что режим `DVC_PULL_ON_START=true` записывает скачанные файлы и `.dvc/cache` внутрь `/app`. Компенсирующие меры уже есть: непривилегированный UID (10001 и 101), `allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`, RollingUpdate с готовностью подов. Исключение указано только для этих двух файлов по `paths` — аналогичная ошибка в любом другом манифесте снова заблокирует pipeline. При желании можно позже включить `readOnlyRootFilesystem: true` с явными `emptyDir`-томами для `/app/data` и кеша — это отдельная задача укрепления K8s.
   - **`.trivyignore.yaml` (`CVE-2025-47273`, только `purls: ["pkg:pypi/setuptools@70.3.0"]` и с автоистечением `expired_at: 2027-01-31T00:00:00Z`)**: Trivy находит `setuptools 70.3.0` в записи `pip/_vendor/vendor.txt` самого пакетного менеджера `pip` (даже в свежем `pip 26.3.1` внутри его `vendor.txt` указан `setuptools==70.3.0`). В образе ни в `/opt/venv`, ни в системных пакетах модуль `setuptools` фактически не установлен (`import setuptools` падает с `ModuleNotFoundError`, проверено в контейнере) — это метаданные внутренней vendored-копии pip, которую приложение не вызывает. Исключение привязано к точному PURL версии `70.3.0` (при смене версии снова заблокирует) и автоматически истекает 31 января 2027 года.
   - **Trivy FS `skip-files: "requirements.txt"`**: этот старый UTF-16 файл `requirements.txt` не упоминается и не используется ни в одном Dockerfile, ни в одном workflow, ни в скриптах (проверено поиском по репозиторию). Образ backend собирается по `requirements-api.txt` (проверяется pip-audit и Trivy образа), CI ставит `requirements-ci.txt` и `requirements-stage1.txt`. Старый freeze содержит устаревшие фиксации (`orjson`, `semver 3.1.1`), не относящиеся к собираемым образам; файл не переписывается, чтобы не создавать бинарный UTF-16 diff без пользы.

Чтобы убедиться, что проверки не фиктивные, локально выполнялись и контрольные запуски с флагами строго как в workflow (Trivy `0.77.0`):
- `pip-audit -r requirements-api.txt` без `--ignore-vuln` завершился кодом `1` (138 пакетов, уязвимости `orjson`); с четырьмя заданными `--ignore-vuln` — кодом `0` (`8 ignored` — дублирующиеся алиасы 4 advisory);
- `bandit -r src` — `0` находок, код `0`;
- Trivy FS/secret/misconfig с флагами workflow — код `0`, а контрольный Trivy с `--exit-code 1` без `.trivyignore.yaml` — код `1` (блокирует `KSV-0014`);
- Trivy образа frontend после `apk upgrade` — `0` уязвимостей HIGH/CRITICAL с фиксом, код `0`;
- Trivy backend-образа с итоговым `.trivyignore.yaml` — `0` оставшихся уязвимостей, код `0`, а контрольный запуск с намеренно неверным PURL `setuptools@0.0.1` вместо `70.3.0` — код `1` (`CVE-2025-47273` снова заблокировал проверку).

### Что изменено в существующих файлах (и почему)

- `.github/workflows/ci.yml` — единый вход CI: делегирует проверки переиспользуемому `build-and-test.yml` при `push` в `main` и `feature/stage-4-cicd`, при Pull Request в эти ветки и по ручному `workflow_dispatch`, без запуска deployment workflows и без дублирования тестов.
- `requirements-ci.txt` — добавлен пакет `httpx`: его требует `fastapi.testclient.TestClient` в `tests/test_api.py` (в старом списке стоял `httpx2`, который не заменяет импорт `httpx` для TestClient). Старые строки сохранены.
- `Dockerfile` и `frontend/Dockerfile` — точечные обновления безопасности пакетов (п. 2 выше), без изменения команд запуска, пользователей, портов и моделей по умолчанию.
- `tests/stage1/test_neural_network.py` и `scripts/stage1/benchmark.py` — только форматирование `black` (лишние пробелы в конце строк и запятые) и комментарии `# noqa: E402` у импортов после `pytest.importorskip("torch")` (такой же приём уже используется в `tests/stage1/test_onnx_conversion.py`). Без этого штатные проверки `black --check src tests scripts` и `flake8` из существующего CI падают. Логика тестов и benchmark не менялась.

### Минимальное дополнение Terraform: Artifact Registry

В Terraform этапа 2 репозиторий Artifact Registry отсутствовал (был только GCS bucket для ML-артефактов). Добавлено в существующую архитектуру `infrastructure/environments/dev`:

- API `"artifactregistry.googleapis.com"` включено в список `local.api_services` (создаётся через уже существующий `google_project_service.apis`);
- ресурс `google_artifact_registry_repository.images` формата `DOCKER` в `var.region`, с `repository_id = "${local.name_prefix}-images"` (при `environment = "dev"` и `name_prefix = "pd-default-dev"` это `pd-default-dev-images`, для другого `environment` имя формируется по тому же правилу);
- outputs `artifact_registry_name`, `artifact_registry_location`, `artifact_registry_url` (готовый URL `<region>-docker.pkg.dev/<project>/<repo>`).

`terraform fmt -recursive -check infrastructure` и `terraform validate` в `environments/dev` пройдены локально (без `init` с сетевыми операциями и без `apply`). Сам ресурс в GCP пока не создан.

---

### Опциональная внешняя настройка для будущего ручного развёртывания (для текущего задания не требуется)

Все шаги ниже относятся только к случаю, если в будущем понадобится запустить вручную подготовленные `deploy-staging.yml` или `deploy-production.yml` через `workflow_dispatch`. Для текущего задания они не выполняются и не нужны: автоматический CI при push и Pull Request (build, smoke tests, pytest, security) работает без них и без GCP. Ниже перечислены ручные шаги, без которых реальное облачное развёртывание не заработает. Настройку Workload Identity Federation для GitHub (OIDC GitHub → Google Cloud IAM) не стоит путать с Workload Identity на самих узлах GKE (`workload_identity_config` в Terraform кластера): здесь речь о федерации именно для GitHub Actions.

#### 1. Создание Artifact Registry и инфраструктуры в GCP

Владельцу нужно применить Terraform (с настроенным remote state и реальными `terraform.tfvars` / `backend.hcl`):

```bash
terraform -chdir=infrastructure/environments/dev apply
# Проверка outputs:
terraform -chdir=infrastructure/environments/dev output cluster_name
terraform -chdir=infrastructure/environments/dev output cluster_location
terraform -chdir=infrastructure/environments/dev output artifact_registry_name
terraform -chdir=infrastructure/environments/dev output artifact_registry_url
```

#### 2. Настройка Workload Identity Federation и Service Account для CI (через `gcloud`)

Команды выполняет владелец проекта под своей авторизацией (имена pool/SA примеры, можно выбрать свои):

```bash
PROJECT_ID="<ваш-project-id>"
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
REPO="vladimir3222003/Scoring-model-for-default-prediction"
POOL="github-actions-pool"
PROVIDER="github-provider"
SA_NAME="pd-cicd-deployer"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
REGION="europe-west1"   # region репозитория/кластера
AR_REPO="$(terraform -chdir=infrastructure/environments/dev output -raw artifact_registry_name)"

gcloud iam workload-identity-pools create "$POOL" \
  --project="$PROJECT_ID" --location="global" --display-name="GitHub Actions Pool"

gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
  --project="$PROJECT_ID" --location="global" \
  --workload-identity-pool="$POOL" \
  --display-name="GitHub Actions OIDC" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition="attribute.repository == '${REPO}'" \
  --issuer-uri="https://token.actions.githubusercontent.com"

gcloud iam service-accounts create "$SA_NAME" \
  --project="$PROJECT_ID" --display-name="GitHub Actions deployer SA"

# Привязка федерации к Service Account только для этого репозитория
gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
  --project="$PROJECT_ID" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${REPO}"

# Минимальные рабочие роли: push в конкретный репозиторий Artifact Registry и работа с GKE
gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" \
  --project="$PROJECT_ID" --location="$REGION" \
  --member="serviceAccount:${SA_EMAIL}" --role="roles/artifactregistry.writer"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" --role="roles/container.developer"
```

Пояснения к ролям:
- `roles/artifactregistry.writer` выдаётся только на конкретный репозиторий (`add-iam-policy-binding` на repository), а не на весь проект.
- `roles/container.developer` (Kubernetes Engine Developer) выбрана по официальной таблице прав IAM GCP: в ней есть `container.clusters.get`, `container.pods.portForward`, права на Deployments, ConfigMaps, Services и Ingresses, достаточные для наших манифестов и `kubectl port-forward`. Для усиления изоляции между staging и production можно завести два отдельных Service Account (по одному в каждый GitHub Environment `WIF_SERVICE_ACCOUNT`) — workflow уже читают секреты из конкретного окружения.
- Если при pull образов поды получат `ImagePullBackOff` на приватном Artifact Registry, выдайте сервисному аккаунту узлов из Terraform (`terraform output -raw node_service_account_email`) роль `roles/artifactregistry.reader` на этот же репозиторий (`gcloud artifacts repositories add-iam-policy-binding ...`). Подсеть в Terraform уже имеет `private_ip_google_access = true` и Cloud NAT.

#### 3. GitHub Environments, Secrets и Variables

В настройках репозитория **Settings → Environments** создать два окружения с разными именами:

- `staging` — рекомендуется в **Deployment branches** выбрать ограничение Selected branches: `feature/stage-4-cicd`.
- `production` — включить **Required reviewers** (владелец или команда ревьюеров): job `deploy` с `environment: production` встанет на паузу до подтверждения человеком, ещё до аутентификации в GCP. В **Deployment branches** указать только `main`.

В каждое окружение (`staging` и `production`) добавить свои значения (Secrets и Variables, а не repository-level, чтобы staging и production не смешивались):

Secrets (окружения):
- `WIF_PROVIDER` — полное имя провайдера WIF, например `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github-actions-pool/providers/github-provider` (ровно строка из `gcloud iam workload-identity-pools providers describe ... --format='value(name)'`);
- `WIF_SERVICE_ACCOUNT` — email deployer Service Account (`<SA_NAME>@<PROJECT_ID>.iam.gserviceaccount.com`).

Variables (окружения):
- `GCP_PROJECT_ID` — реальный ID GCP-проекта (значение `var.project_id`);
- `GKE_REGION` — регион кластера и репозитория (`terraform output cluster_location` / `artifact_registry_location`, в примере Terraform `europe-west1`);
- `GKE_CLUSTER_NAME` — имя кластера из `terraform output cluster_name` (по Terraform это `<environment-prefix>-gke`, например `pd-default-dev-gke`);
- `ARTIFACT_REPOSITORY` — ID репозитория из `terraform output artifact_registry_name`;
- `K8S_NAMESPACE` — необязательно; если Variable не задана или пуста, используется `default` (namespace, в который применяются манифесты `k8s/` без `metadata.namespace`).

Если staging и production разворачиваются на разных кластерах GKE, достаточно указать разные `GKE_CLUSTER_NAME` (и при необходимости `GKE_REGION` и `K8S_NAMESPACE`) в соответствующих GitHub Environments — код workflow менять не нужно. Постоянных Service Account JSON-ключей и других ключей в Secrets не требуется.

#### 4. Доступ GitHub Actions к API GKE (важное ограничение сети из этапа 2)

В Terraform этапа 2 кластер создан с `enable_private_nodes = true`, `enable_private_endpoint = false` и ограничением `master_authorized_networks_config` через переменную `master_authorized_cidr` (валидация запрещает `0.0.0.0/0`). GitHub-hosted runners `ubuntu-latest` имеют динамические внешние IP, и `kubectl` из них не сможет подключиться к API GKE, пока их адреса не входят в разрешённые сети.

Владельцу нужно выбрать один из вариантов и реализовать его отдельно:
1. Запускать `deploy`-workflow на self-hosted runner внутри доверенной сети/VPC (или за Cloud NAT со статическим внешним IP, добавленным в `master_authorized_cidr`) — наиболее безопасный вариант, для него нужно задать `runs-on` на соответствующий self-hosted runner.
2. Либо явно расширить разрешённые сети control plane (например статические egress-диапазоны GitHub из `https://api.github.com/meta`) через переменную `master_authorized_cidr` и `terraform apply` владельцем — потребует осознанного решения владельца по сетевой безопасности.

Workflow код это ограничение не обходит и никаких правил firewall/authorized networks автоматически не меняет.

### Что готово в коде, а что требует внешней проверки

Готово и проверено локально:
- Структура из 4 workflow в `.github/workflows/` и composite action мониторинга: автоматический CI на push и PR (`ci.yml` → `build-and-test.yml` без GCP), ручные deployment workflows, права `GITHUB_TOKEN`, цепочки `needs`, SHA-теги образов, отсутствие применения `secret.example.yaml`.
- Reusable-вызов `build-and-test.yml`, composite action `.github/actions/monitor-deployment`, передача `inputs`/`secrets` и параметров через `env`, синтаксис и типы выражений проверены `actionlint` и статическими проверками. Архитектура build once через GitHub Actions artifacts обеспечивает загрузку и деплой одних и тех же образов без пересборки.
- Сборка обоих Docker-образов локально, запуск через Compose и HTTP smoke-тесты скриптом `scripts/smoke_test_api.py` (GB и frontend-прокси, 200 и 422).
- `pytest`, `black`, `flake8`, `Bandit` по `src` и `pip-audit` (полный и с 4 документированными исключениями), реальный прогон Trivy по образам и дереву с теми же флагами, что и в workflow.
- Terraform `fmt -check` и `validate` с добавленным Artifact Registry.

Требует внешней настройки и проверяется только при реальном запуске:
- Создание репозитория Artifact Registry в GCP (`terraform apply` владельцем).
- Создание WIF Pool/Provider и Service Account с IAM-ролями, включая principalSet для OIDC.
- Заполнение Secrets/Variables в GitHub Environments `staging` и `production` и включение Required Reviewers для `production`.
- Доступ к API GKE из runner'ов (настройка `master_authorized_cidr` или self-hosted runner) и первичное создание GKE Ingress (создание внешнего GCP Load Balancer занимает несколько минут; проверка внешнего доступа по выданному IP Ingress выполняется после первого реального deploy).
- Ручной запуск deployment workflows через `workflow_dispatch` после выполнения внешних шагов выше. Даже после слияния веток в `main` deployment автоматически не запускается, так как триггеры `push` из deployment workflow убраны. Реального развёртывания в GKE из GitHub Actions не проводилось и для текущего задания не требуется; приложение развёрнутым CI не считается.

## Этап 5. Observability: метрики, логи, дашборды и алерты

Этап добавляет локальный стек наблюдаемости для Docker Desktop (Windows), не меняя обычный запуск проекта, модели и бизнес-логику `/predict`. Подробный runbook с командами PowerShell, диагностикой инцидентов и проверкой восстановления: [docs/runbooks/observability.md](docs/runbooks/observability.md).

**Компоненты и архитектура**

- **Backend**: в `src/pd_model/api/app.py` добавлены `/metrics` на `prometheus-client==0.27.0` и структурированное JSON-логирование в stdout (UTC `timestamp`, `level`, `service`, `logger`, `message`, а также `method`, шаблонный `path`, `status_code`, `duration_ms`; для ошибок — `error_type` и `exception` без значений локальных переменных). Тело заявки, признаки клиента и query string в логи и labels метрик не пишутся. Дублирующий traceback `uvicorn.error` отбрасывается фильтром `AsgiDuplicateFilter`, поэтому один сбой запроса даёт одну JSON-запись `ERROR`. `/metrics` и штатный `/health` исключены из INFO-логов и HTTP-метрик (`/metrics`) против самошума scrape.
- **Метрики приложения**: `http_requests_total` (Counter: `method`, `path`, `status`), `http_request_duration_seconds` (Histogram: `method`, `path`), `ml_predictions_total` (Counter), `ml_inference_duration_seconds` (Histogram). Labels низкокардинальные: `path` — шаблон маршрута, для несуществующих URL фиксированное `unmatched`. Доступность измеряется стандартной Gauge `up{job="backend"}` Prometheus.
- **Сбор метрик**: Prometheus `prom/prometheus:v3.17.0-busybox` скрейпит каждые 15 с `backend`, `cadvisor`, `node-exporter` и сами сервисы мониторинга (`prometheus`, `grafana`, `loki`, `alloy`); retention 7 дней. cAdvisor `ghcr.io/google/cadvisor:0.55.1` (официальный GHCR-образ cAdvisor >= 0.53.0) работает без `privileged: true` (только read-only монтирования); node-exporter `prom/node-exporter:v1.13.1` собирает метрики **Linux VM WSL2**, а не Windows-хоста — панели дашборда помечены явно.
- **Сбор логов**: `backend (stdout JSON) -> Docker logs -> Grafana Alloy -> Loki -> Grafana` (без Promtail). Alloy `grafana/alloy:v1.23.0` читает через Docker socket только контейнер `backend` текущего Compose-проекта (`discovery.relabel` по labels проекта и сервиса `backend`), парсит JSON и ставит label `level`, оставляя только низкокардинальные labels `job`, `container`, `level`. Стандартный logging driver Docker не меняется, поэтому `docker logs` продолжает работать. Loki `grafana/loki:3.6.24` хранит логи в filesystem storage (schema v13 / TSDB, retention 168h).
- **Grafana**: `grafana/grafana:12.4.18` с автоматическим provisioning datasources `Prometheus` и `Loki`, двух дашбордов в папке `pd-default` и пяти alert rules в папке `pd-default-alerts`. Ничего вручную создавать в UI не нужно.

**Файлы этапа 5**

- `docker-compose.observability.yml` — отдельный override Compose со всеми сервисами мониторинга и named volumes (`prometheus-data`, `grafana-data`, `loki-data`, `alloy-data`), объединяется с основным `docker-compose.yml` через общую сеть `pd-network`. Порты observability на хосте опубликованы только на `127.0.0.1` (Prometheus `9090`, Grafana `3000`, Loki `3100`, cAdvisor `8081 -> 8080`, node-exporter `9100`, Alloy `12345`). Основной `docker-compose.yml` не изменён.
- `observability/prometheus/prometheus.yml` — scrape targets и интервалы (`15s`), закомментированный опциональный блок `windows-host` для будущего `windows_exporter` на порту `9182`.
- `observability/loki/loki-config.yml`, `observability/alloy/config.alloy` — конфигурации Loki и Alloy.
- `observability/grafana/provisioning/` — datasources, провайдер дашбордов и `alerting/alerts.yml` с правилами.
- `observability/grafana/dashboards/application.json` и `infrastructure.json` — дашборды `PD Default - Application` (`/d/pd-application`) и `PD Default - Infrastructure` (`/d/pd-infrastructure`).
- `tests/test_observability.py` — тесты `/metrics`, счётчиков/гистограмм, отсутствия query string в labels, фиксированного `unmatched`, JSON-формата ошибок, HTTP 500 при исключении и фильтра дублей Uvicorn.
- `requirements-api.txt`, `requirements-ci.txt` — добавлен `prometheus-client==0.27.0`. Legacy UTF-16 `requirements.txt` по-прежнему не используется и не менялся.
- `.github/workflows/ci.yml` — в список веток триггеров `push` и `pull_request` добавлена `feature/stage-5-observability` (jobs CI и security checks не менялись).
- `docs/runbooks/observability.md` — runbook с PowerShell-командами.

**Дашборды**

- `PD Default - Application`: доступность backend, всего ML predictions, доля 5xx, HTTP RPS по `status`, p95 HTTP latency, скорость 4xx/5xx, скорость ML predictions, p95/mean времени инференса и панель Loki-логов `ERROR`/`WARNING` для сопоставления ошибок с графиками.
- `PD Default - Infrastructure`: `up` по всем сервисам, состояние контейнеров по данным cAdvisor, CPU (ядра) и memory working set контейнеров, сетевой трафик контейнеров (rx/tx), а также CPU и память Linux VM WSL2 с явной маркировкой.

**Алерты (Grafana Alerting: PromQL для метрик и LogQL для логов Loki)**

Группа `pd-default-observability` оценивается раз в `30s`; пороги хранятся в `observability/grafana/provisioning/alerting/alerts.yml`.

| Правило | Запрос / условие | `for` / `noDataState` |
|---|---|---|
| Backend metrics endpoint unavailable | PromQL `up{job="backend"}` < 1 (доступность scrape `/metrics`) | `30s` / `Alerting` |
| High HTTP 5xx error ratio (> 5%) | PromQL доля `status=~"5.."` в `http_requests_total` за 5m > `0.05` | `2m` / `OK` |
| High API p95 latency (> 0.5s) | PromQL p95 `http_request_duration_seconds` за 5m > `0.5` с | `2m` / `OK` |
| High backend container memory (> 1 GiB) | PromQL `container_memory_working_set_bytes` сервиса `backend` > `1073741824` | `5m` / `OK` |
| Many ERROR entries in backend logs (> 5 in 5m) | LogQL `sum(count_over_time({job="backend",level="ERROR"}[5m]))` > `5` | `0m` / `OK` |

Правило `pd-api-unavailable` (UID сохранён) проверяет только доступность scrape endpoint `/metrics` для Prometheus (`up{job="backend"}`), а не гарантирует доступность `/health` или успешность `/predict` — их проверяют smoke-тесты и алерт `pd-http-5xx-high`.

Внешние contact points (SMTP, Slack, Telegram и др.) не настраивались и внешняя доставка уведомлений не утверждается: проверяются загрузка правил, оценка (`health = ok`) и реальные переходы состояний в Grafana. Инструкция по отдельному подключению реального contact point — в разделе 7 runbook.

**Локальный запуск (PowerShell)**

```powershell
docker compose -f docker-compose.yml config -q
docker compose -f docker-compose.yml -f docker-compose.observability.yml config -q
docker compose -f docker-compose.yml -f docker-compose.observability.yml build
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d
docker compose -f docker-compose.yml -f docker-compose.observability.yml ps
```

Адреса: backend `http://localhost:8000` (`/metrics`), frontend `http://localhost:8080`, Prometheus `http://localhost:9090`, Grafana `http://localhost:3000` (`admin`/`admin` для локального стека, переопределяется `GRAFANA_ADMIN_USER`/`GRAFANA_ADMIN_PASSWORD`), Loki API `http://localhost:3100`, cAdvisor `http://localhost:8081`, node-exporter `http://localhost:9100/metrics`, Alloy UI `http://localhost:12345`.

**Что проверено локально**

- Обычный `docker compose config -q` и объединённый `docker compose -f docker-compose.yml -f docker-compose.observability.yml config -q`, а также штатные валидаторы `promtool check config`, Loki `-verify-config` и `alloy validate`.
- Полный локальный запуск стека: все 7 targets Prometheus в `UP`, datasources в `OK`, оба дашборда и все 5 alert rules автоматически загружены с `health = ok`; PromQL всех панелей и LogQL из runbook возвращают данные.
- Логи backend доходят в Loki через Alloy с labels `level` и `job`, читаются через datasource Grafana и отфильтровываются по `INFO`/`WARNING`/`ERROR`; переживают пересоздание контейнера backend (хранятся в `loki-data` и индексируются Alloy по positions).
- Безопасные тесты срабатывания без удаления volumes: (1) остановка и запуск `backend` через `compose stop`/`start` перевели `Backend metrics endpoint unavailable` по цепочке `Normal -> Pending -> Alerting (Firing) -> Normal` с аннотациями истории; (2) временная подача неверного `MODEL_BACKEND` дала реальные 500 на `/predict`, ровно 8 JSON-строк `ERROR` в Loki и `+8` к `http_requests_total{status="500"}`, срабатывание логового алерта; после восстановления `gradient_boosting` `/predict` вернул `200`. После выхода старых ошибок из скользящего окна `5m` все правила вернулись в `Normal`.
- Terraform apply, GCP, GKE и `kubectl apply` не выполнялись.

## Этап 6. Мониторинг дрифта и управление моделями

Этап добавляет обнаружение Data Drift и Prediction Drift через **Evidently AI**, оценку качества модели и её деградации (Model Performance Decay) на реальных истинных метках и **локальное A/B-тестирование** двух обученных моделей проекта. Production-модель по умолчанию остаётся прежней, формат ответа API и метрики этапа 5 не меняются. Подробные команды для Windows PowerShell собраны в [docs/runbooks/model_monitoring.md](docs/runbooks/model_monitoring.md).

### Что такое Data, Prediction и Concept Drift (и почему их нельзя смешивать)

- **Data Drift** — изменение распределения входных признаков `P(X)` (например, выросли кредитные лимиты `LIMIT_BAL` или изменилась структура просрочек `PAY_0` в текущих заявках относительно reference).
- **Prediction Drift** — изменение распределения предсказаний модели (у нас вероятностей `default_probability`). Может следовать из Data Drift, но сам по себе не доказывает, что модель стала предсказывать хуже.
- **Concept Drift** — изменение зависимости целевой переменной от признаков `P(y|X)` (например, та же задержка платежа стала реже приводить к дефолту из-за новых условий). Без актуальных **истинных целевых меток** `y` concept drift и деградацию качества невозможно честно подтвердить или опровергнуть.
- **Model Performance Decay** — фактическое ухудшение метрик качества на размеченном текущем периоде относительно фиксированного размеченного baseline. Это наблюдаемый сигнал возможного concept drift, а не его прямое доказательство во всех сегментах (причиной могут быть также data drift, малый объём окна или порог).

Если истинных меток нет, скрипт считает только Data Drift и Prediction Drift. В отчёте качество помечается как `labels_available = false`, `performance_degradation_detected = null`, `concept_drift_assessment = "not_assessed_no_true_labels"`. В Prometheus метрики качества и флаг деградации в этом случае просто не выгружаются, а не рисуются как нули.

### Архитектура и окружения: почему Evidently в отдельном `.venv-monitoring`

- Код дрифта: `src/pd_model/monitoring/drift.py` + CLI `scripts/run_drift_monitoring.py`.
- Код качества и сравнения моделей: `src/pd_model/monitoring/quality.py` + CLI `scripts/run_quality_monitoring.py` (без Evidently, работает в основном `.venv`).
- A/B-маршрутизация, хэш варианта и JSONL inference-лог: `src/pd_model/monitoring/ab_testing.py`, точка интеграции — `src/pd_model/api/app.py`.
- Метрики Prometheus: `src/pd_model/monitoring/prometheus_metrics.py` (только читает JSON-summary, не импортирует Evidently).

**Важная особенность версий.** В `requirements-api.txt` закреплён `pandas==3.1.1`. Установленный `evidently==0.7.23` имеет в metadata `pandas[parquet]>=1.3.5` без верхней границы, поэтому `pip install --dry-run` проходит без ошибок, но реальный `import evidently` на `pandas 3.1.1` падает (`ImportError: cannot import name 'infer_dtype_from_object'` из `pandas.core.dtypes.common` — приватную функцию удалили в pandas 3.x).

Поэтому пакет Evidently **не добавляется** в `requirements-api.txt` и `requirements-ci.txt` (в `requirements-ci.txt` зафиксирован `scikit-learn==1.9.1` — та же версия, что в `requirements-api.txt`, под которую сохранены модели, чтобы CI-тесты не ставили несовместимую более новую версию), а сам Evidently с совместимым `pandas==2.3.3` и `numpy==2.5.5` вынесен в **`requirements-monitoring.txt`** и отдельное окружение **`.venv-monitoring`**. Backend Docker-образ Evidently не получает, API не импортирует его, и на запросе `/predict` тяжёлый анализ никогда не выполняется. Пакет в `requirements-monitoring.txt` дополнительно фиксирует стабильный `wrapt==2.5.2` (без этого пина pip из-за `formulaic` выбирал pre-release `2.6.0.dev1`).

Создание окружений (PowerShell, из корня проекта):

```powershell
# Основное .venv уже существует; если создаётся с нуля по настройке CI:
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-stage1.txt -r requirements-ci.txt -r requirements-api.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# Изолированное окружение для Evidently:
python -m venv .venv-monitoring
.\.venv-monitoring\Scripts\python.exe -m pip install --upgrade pip
.\.venv-monitoring\Scripts\python.exe -m pip install -r requirements-monitoring.txt
.\.venv-monitoring\Scripts\python.exe -m pip install -e . --no-deps
.\.venv-monitoring\Scripts\python.exe -m pip check
```

Флаг `--no-deps` при `pip install -e .` в `.venv-monitoring` обязателен: иначе pip может перетащить туда `pandas` 3.x. Маска `.venv-*/` уже есть и в `.gitignore`, и в `.dockerignore`.

### Как запускается Evidently Data Drift и Prediction Drift

Используется актуальный API Evidently 0.7.23 (`from evidently import Report, Dataset, DataDefinition` и `from evidently.metrics import DriftedColumnsCount, ValueDrift`; старых `evidently.report` / `evidently.metric_preset` в этой версии уже нет):

- **Reference** по умолчанию: реальные признаки `data/processed/train.csv`. Для сравнения распределений признаков это фиксированная эталонная выборка (метрики качества на train как доказательство качества нигде не используются).
- **Current** (три варианта):
  - по умолчанию `data/processed/test.csv` -> `mode = "offline_holdout_evaluation"`, `is_offline_holdout = true`: явный **offline holdout evaluation**, не production и не online мониторинг;
  - `--current-path file.csv` -> `mode = "offline_current_csv"`: свой CSV с 23 исходными входными признаками;
  - `--inference-log reports/monitoring/inference_log.jsonl --variant onnx` -> `mode = "local_inference_log"`: current берётся из локального лога API по выбранному варианту. Для этого при сборе лога нужно явно включить `INFERENCE_LOG_FEATURES_ENABLED=true` и `MONITORING_LOG_SECRET_KEY`. Скрипт проверяет, что в выбранных записях ровно одна `model_version` и что она совпадает с версией локального файла модели (при нескольких версиях в логе нужно указать одну через `--model-version`, при несовпадении с файлом на диске скрипт выходит с кодом `1`, а не смешивает две модели). Reference-вероятности считает эта же модель.
- **Схема признаков:** по умолчанию 23 исходных входных поля API (`RAW_FEATURES`), без дублирования производными признаками. Передать свой список можно через `--features "LIMIT_BAL,AGE,PAY_0"`. `default.payment.next.month` (target) и `ID` явно запрещены в списке признаков (`ValueError`) и физически не попадают в DataFrame для Evidently; оба датасета проходят через общий `DataDefinition` (категориальные `SEX`, `EDUCATION`, `MARRIAGE` указаны как категории).
- **По признаку:** Evidently сам выбирает `method` и `threshold`, а флаг `drift_detected` берётся из собственного теста Evidently (`test.id == "drift"`, `status == FAIL`). Мы не сравниваем score с порогом вручную, потому что для p-value тестов дрейф при `score < threshold`, а для расстояний (Wasserstein и т.п.) — при `score > threshold`.
- **По датасету:** `drift_share` (доля дрейфующих признаков) сравнивается с `drift_share_threshold` (`--drift-share-threshold`, по умолчанию `0.5`, то есть >=50% признаков): `data_drift_detected = (drift_share >= drift_share_threshold)`. Поэтому локальный дрейф одного признака даёт флаг у этого признака в `features`, но не обязательно у всего датасета — оба уровня видны в отчёте.
- **Prediction Drift** — отдельный `Report` с `ValueDrift(column="default_probability")` на вероятностях модели. Он не смешивается с признаками Data Drift.

Запуск (PowerShell):

```powershell
# Одиночный offline holdout запуск (по умолчанию до 5000 строк reference, seed=42):
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py

# Свой current CSV:
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --current-path путь\к\current.csv --variant gradient_boosting

# По реальному локальному inference-логу для варианта onnx:
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --inference-log reports\monitoring\inference_log.jsonl --variant onnx

# Регулярный запуск с интервалом (например, раз в час; остановка Ctrl+C):
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --repeat-seconds 3600
```

Для регулярного запуска без постоянно открытого терминала можно настроить **Task Scheduler Windows** на однократный запуск: Program/script `<проект>\.venv-monitoring\Scripts\python.exe`, аргументы `scripts\run_drift_monitoring.py`, рабочая папка (`Start in`) — корень проекта. Коды возврата однократного запуска: `0` — расчёт выполнен (независимо от факта дрейфа), `1` — ошибка данных/путей/параметров, `2` — только с флагом `--fail-on-drift` при обнаруженном дрейфе (для CI-гейтов).

Отчёты сохраняются в `reports\monitoring\` (все перечисленные файлы добавлены в `reports\monitoring\.gitignore`):

- `data_drift_report.html` и `prediction_drift_report.html` — интерактивные HTML-отчёты Evidently (`Start-Process .\reports\monitoring\data_drift_report.html`); каждый весит несколько МБ из-за встроенного `plotly.js`;
- `data_drift_evidently.json` и `prediction_drift_evidently.json` — компактный JSON Evidently (`metrics` и `tests`, без графических виджетов);
- `drift_summary.json` — итоговый summary последнего запуска для людей и Prometheus (режим, источники, размеры, метрики по каждому признаку, Prediction Drift и блок `quality_assessment` без меток);
- `drift_history.jsonl` — история запусков (по одной строке на запуск) для последующего анализа трендов.

Фактический реальный прогон на текущих локальных данных (`train.csv` до 5000 строк против `test.csv` 6000 строк, модель `gradient_boosting`) занял около 9 с: `data_drift_detected = false` (`0/23` признаков с дрейфом, `drift_share = 0.0`), `prediction_drift_detected = false` (`Wasserstein distance (normed)` score `≈ 0.0204`, средняя вероятность `0.4259` на reference и `0.4269` на current). Это ожидаемо для стратифицированного случайного train/test split одного датасета и является реальным результатом, а не подставленной цифрой. Чувствительность детектора отдельно проверена на контролируемых сдвигах во временной папке (см. тесты ниже).

### Как запускать оценку качества, Model Performance Decay и Concept Drift

Используются **истинные целевые значения** `default.payment.next.month` и штатные sklearn метрики из `quality.py`:

- `roc_auc` (по вероятностям; если в окне только один класс — честно `None`), `precision`, `recall`, `f1`, `accuracy`, `balanced_accuracy` (`zero_division=0` у precision/recall/f1).
- **Balanced Accuracy** добавлена из-за дисбаланса классов (~22.1% дефолтов, соотношение примерно 1:3.5): она не позволяет модели, почти всегда предсказывающей «нет дефолта», выглядеть хорошо по одному Accuracy.
- Пороги бинаризации — штатные пороги реального инференса каждой модели: `0.5` у GB и `0.6238289475` у ONNX MLP (порог MLP подобран на validation по F1). Поэтому ROC-AUC сравнивает ранжирование вероятностей, а остальные метрики показывают реальные бинарные решения модели.

**Корректная фиксированная база сравнения:**
- Базовые метрики считаются на размеченной **baseline выборке**, текущие — на размеченной **current выборке**, и сравниваются их дельты (`current - baseline`).
- Проверки блокируют самообман: пустые выборки, отсутствие target, идентичные строки в baseline и current (сравнение через хэши `hash_pandas_object`, ловит и перестановку строк), одинаковый путь `--reference-path` и `--current-path`.
- Метрики качества на `train` не используются. По умолчанию `test.csv` (6000 holdout-строк, не участвовавших в обучении) делится стратифицированно (`seed=42`) на две **непересекающиеся** половины по 3000 строк. Результат называется `mode = "offline_holdout_evaluation"` и явно обозначен как **offline holdout evaluation**, а не online-мониторинг. Из-за отсутствия даты у UCI-набора такие две случайные половины не являются временными окнами — для проверки реального сдвига во времени передавайте два разных файла прошлого и более позднего периода через `--reference-path` и `--current-path`.

Правило сигнала: флаг `performance_degradation_detected = true` ставится, если падение `roc_auc` или `f1` больше `--drop-threshold` (по умолчанию `0.05`, т.е. 5 процентных пунктов). При этом `concept_drift_assessment` принимает значение `"suspected_concept_drift_due_to_quality_decay"` с пояснением, что это индикатор возможного concept drift, а не исчерпывающее доказательство во всех сегментах; при отсутствии падения выше порога — `"no_quality_decay_detected_on_labeled_sample"`. Без меток всегда `not_assessed_no_true_labels`.

Команды PowerShell (запуск из основного `.venv`, там же доступен `mlflow`):

```powershell
# Offline holdout: две разные половины test.csv (3000 baseline vs 3000 current)
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py

# Два разных размеченных CSV (прошлый период и текущий период):
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --model gradient_boosting --reference-path путь\past_labeled.csv --current-path путь\future_labeled.csv --drop-threshold 0.05

# Метрики по записям inference-лога, когда пришли метки
# (важно: тот же MONITORING_LOG_SECRET_KEY, что был у API при записи лога):
$env:MONITORING_LOG_SECRET_KEY = "моя-локальная-фраза"
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --inference-log reports\monitoring\inference_log.jsonl --labels-path labels.csv
```

Для `--labels-path` CSV должен содержать столбцы `request_id` и `default.payment.next.month` (`request_id` — тот, что API вернул в заголовке `X-Request-ID`; столбец `ID` из датасета UCI не нужен). В логе самих `request_id` в открытом виде нет — там лежит `request_key` = HMAC-SHA256 от `request_id` на ключе `MONITORING_LOG_SECRET_KEY`. Скрипт так же хэширует `request_id` из CSV и сопоставляет по этим хэшам, поэтому ключ на хосте должен совпадать с ключом, который был у API. Если ключ забыт, пустой или не подходит, скрипт падает с ошибкой и кодом `1` и не трогает предыдущий `quality_summary.json`.

Дополнительно скрипт проверяет, что у каждого варианта в оцениваемых записях одна `model_version` (иначе выдаёт ошибку со списком версий; для выбора одной версии есть флаг `--model-version`). Одинаковые повторные записи одного запроса учитываются один раз, а записи одного `request_key` с разными предсказаниями вызывают ошибку. В режиме лога каждый вариант оценивается на своей подвыборке запросов, а не на одинаковых строках.

Результаты сохраняются в `reports\monitoring\quality_summary.json` (для Prometheus и просмотра) и `reports\monitoring\quality_history.jsonl` (история для последующего анализа).

Реальный прогон на текущих данных по разным половинам `test.csv` (GB): baseline ROC-AUC `0.7910` / current `0.7687` (дельта `-0.0223`), F1 `0.5383` -> `0.5215` (дельта `-0.0168`). При стандартном пороге `0.05` `performance_degradation_detected = false` — ухудшения сверх заданного порога на этом offline-срезе не заявляется.

### A/B-тестирование моделей локально

**Модели вариантов:**
- **A (`gradient_boosting`, control/production default)** — `models/pd_model_gradient_boosting.joblib`, существующий `predict_gb` (sklearn Pipeline, 30 признаков после `create_features`, порог `0.5`). Остаётся моделью по умолчанию при выключенном A/B.
- **B (`onnx`, challenger)** — реальная FP32 ONNX-версия обученного на этапе 1 MLP: `models/production/neural_network/mlp_fp32.onnx` + `preprocessor.joblib` + `feature_names.json` + `training_metadata.json`, существующий `predict_onnx_default` (те же 23 поля API -> `create_features` -> те же 30 `raw_features` -> 45 признаков препроцессора -> ONNX, порог `0.62382895` из metadata).
- Фиктивные модели для A/B не создаются. Обе модели уже совместимы по входной схеме (23 поля `ClientData` -> одни и те же 30 признаков) и обе уже включены в `Dockerfile`. В MLflow (`mlflow.db`) Model Registry пуст (`0` зарегистрированных моделей), поэтому второй реестр не создавался: версия модели определяется именем варианта и 12-символьным префиксом SHA-256 файла модели (`model_version`).

**Переменные окружения (PowerShell, задаются до старта uvicorn/compose):**

| Переменная | По умолчанию | Описание |
|---|---|---|
| `AB_TEST_ENABLED` | `false` | При `false` вызывается штатный `predict_default` (`MODEL_BACKEND`), как в этапе 5 |
| `AB_MODEL_A` | `gradient_boosting` | Вариант A (`gradient_boosting` или `onnx`) |
| `AB_MODEL_B` | `onnx` | Вариант B (должен отличаться от A) |
| `AB_VARIANT_B_SHARE` | `0.5` | Доля трафика на B от `0.0` до `1.0` (на A — `1 - share`) |
| `INFERENCE_LOG_ENABLED` | `false` | Писать JSONL inference-лог и при выключенном A/B. При `AB_TEST_ENABLED=true` лог пишется всегда |
| `INFERENCE_LOG_PATH` | `reports/monitoring/inference_log.jsonl` | Путь JSONL-лога |
| `INFERENCE_LOG_FEATURES_ENABLED` | `false` | Добавлять ли 23 исходных признака в JSONL. По умолчанию `false`: в лог пишутся только ключ запроса, вариант/версия модели, предсказание и вероятность |
| `INFERENCE_LOG_MAX_MB` | `50` | Максимальный размер файла лога в МБ. При превышении текущий файл переименовывается в `inference_log.jsonl.1` (старый `.1` перезаписывается) |
| `MONITORING_LOG_SECRET_KEY` | пусто (ключа нет) | Секрет для HMAC-SHA256 ключа запроса `request_key`. Обязателен, если включён A/B или запись лога; иначе API вернёт HTTP `500` до запуска модели |

**Как работает выбор и контракт:**
- Вариант выбирается детерминированно по `sha256(request_id)` (`choose_variant`): первые 16 hex-символов дают число из `[0, 1)` и сравниваются с `traffic_share_b`. Один и тот же `request_id` **всегда** получает один и тот же вариант при тех же настройках (повторный запрос не перескакивает между моделями).
- `request_id` берётся из заголовка `X-Request-ID` (не передан — генерируется `uuid4`; длиннее 128 символов — HTTP `422`).
- **Тело ответа не меняется:** ровно `{"prediction": ..., "default_probability": ...}` (`PredictionResponse`), схема запроса `ClientData` и OpenAPI тоже прежние. Вариант и версия передаются в HTTP-заголовках ответа: `X-Request-ID`, `X-Model-Variant`, `X-Model-Version`.
- **Что пишется в JSONL-лог.** В открытом виде исходный `request_id` в лог не пишется — только HMAC-SHA256 `request_key` на секрете из `MONITORING_LOG_SECRET_KEY`. Секрет читается только из переменной окружения: он не кладётся в словарь настроек, не передаётся через аргументы командной строки (чтобы не светиться в истории shell и списке процессов) и нигде не печатается. Если секрет не задан, API при включённом логе возвращает HTTP `500` ещё до запуска модели и не создаёт файл (при обычной работе с выключенным логом секрет вообще не нужен, поведение этапа 5 не меняется). Признаки по умолчанию в лог не пишутся; только явное `INFERENCE_LOG_FEATURES_ENABLED=true` добавляет их для локального сбора среза Data Drift. В stdout и Loki признаки по-прежнему не попадают.
- **Если выбранная модель недоступна:** HTTP `503` с `detail` про конкретный вариант, без скрытого пересчёта через другую модель (чтобы не портить A/B-статистику и не маскировать сбой). `ml_predictions_total` и `ml_predictions_by_model_total` не растут, старый middleware считает это как `http_requests_total{status="503"}` и пишет JSON `ERROR`.
- **Неверная конфигурация при включённом A/B** (доля вне `[0,1]`, одинаковые A/B, неизвестная модель) -> HTTP `500` с понятным `detail`. При `AB_TEST_ENABLED=false` опечатка в `AB_VARIANT_B_SHARE` игнорируется и production не ломается.
- Если диск/каталог для inference-лога недоступен (`OSError`), `/predict` всё равно возвращает `200` (ошибка записи лога пишется как `WARNING` без значений признаков).
- **Автоматического переключения production нет.** Откат: `$env:AB_TEST_ENABLED = "false"` и перезапуск API (или контейнера `backend`).

Включение (PowerShell):

```powershell
# Секрет нужен любому запуску с включённым логом (HMAC для request_key).
# Не коммитьте настоящие секреты; для учебного локального запуска задайте свою фразу:
$env:MONITORING_LOG_SECRET_KEY = "моя-локальная-фраза"

# Вариант 1: напрямую uvicorn на хосте
$env:AB_TEST_ENABLED = "true"
$env:AB_VARIANT_B_SHARE = "0.5"
.\.venv\Scripts\python.exe -m uvicorn pd_model.api.app:app --host 127.0.0.1 --port 8000

# Вариант 2: Docker Compose (при запущенном Docker Desktop, переменная пробрасывается из окружения)
$env:AB_TEST_ENABLED = "true"
$env:AB_VARIANT_B_SHARE = "0.5"
docker compose -f docker-compose.yml up -d --build

# Или с полным стеком observability этапа 5:
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d --build
```

В `docker-compose.yml` для `backend` добавлены безопасные env-дефолты (`AB_TEST_ENABLED:-false` и т.д.) и bind mount `./reports/monitoring:/app/reports/monitoring`, чтобы офлайн-скрипты на хосте и контейнерный API видели одни и те же summary и JSONL-файлы. Smoke-тесты `scripts/smoke_test_api.py` (`/health`, `/predict`, `422` на неверных данных, frontend) продолжают работать без изменений.

### Как сравнивать версии моделей

Два дополнительных режима скрипта `scripts/run_quality_monitoring.py` (запуск из основного `.venv`):

```powershell
# 1. Обе модели на ОДНОЙ И ТОЙ ЖЕ размеченной выборке (одни и те же строки):
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --compare-models gradient_boosting,onnx

# На своём CSV + запись в существующий MLflow (mlflow.db, эксперимент Model_Monitoring):
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --compare-models gradient_boosting,onnx --eval-path путь\labeled.csv --log-mlflow
```

Результаты сравнения на общих метриках: `reports\monitoring\ab_comparison.json` (метрики каждой модели, `decision_threshold`, дельты `b_minus_a` и `better_by_roc_auc` с пометкой, что production не переключается), `ab_comparison.csv` (таблица двух строк) и `quality_summary.json` (тоже с метриками обеих моделей). Просмотр в MLflow UI: `.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000` -> `http://127.0.0.1:5000`, эксперимент `Model_Monitoring`. Существующий MLflow Tracking переиспользуется — новый реестр моделей не создаётся.

Реальный результат на полном `test.csv` (6000 строк, совпадает с отчётами этапа 1 до 4 знака):

| Модель | ROC-AUC | Precision | Recall | F1 | Accuracy | Balanced Accuracy | Порог |
|---|---|---|---|---|---|---|---|
| Gradient Boosting (A) | 0.7798 | 0.4596 | 0.6255 | 0.5298 | 0.7545 | 0.7083 | 0.5 |
| ONNX MLP FP32 (B) | 0.7742 | 0.5519 | 0.5124 | 0.5315 | 0.8002 | 0.6972 | 0.6238 |

Модели различаются профилем ошибок: у ONNX чуть выше F1 (`+0.0016`), Precision и Accuracy за счёт высокого порога, но заметно ниже Recall (`-0.1130`) и чуть ниже ROC-AUC (`-0.0056`). Это наглядно показывает, почему нельзя автоматически переключать production по одному эксперименту: выбор зависит от цены пропущенного дефолта (Recall) против цены ложного отказа (Precision).

### Метрики Prometheus и Grafana (без изменения этапа 5)

Старые метрики (`http_requests_total`, `http_request_duration_seconds`, `ml_predictions_total`, `ml_inference_duration_seconds`), дашборды `application.json` и `infrastructure.json`, `prometheus.yml` и все 5 правил в `alerts.yml` не менялись.

Добавлены новые метрики (определены в `prometheus_metrics.py`):
- `ml_predictions_by_model_total{model_variant, model_version}` — Counter успешных предсказаний по вариантам и версиям (работает и в обычном режиме, и в A/B; по `rate(...[5m])` считается распределение трафика A/B в PromQL).
- `pd_data_drift_detected`, `pd_data_drift_share`, `pd_prediction_drift_detected` — Gauge по последнему `drift_summary.json`.
- `pd_drift_report_timestamp_seconds` — Unix-время последнего `drift_summary.json` (`0`, если отчёта ещё нет — позволяет отличить «дрейфа нет» от «отчёта ещё не запускали»).
- `pd_model_labels_available` (`0`/`1`), `pd_model_quality_metric{model_variant, metric_name, period}`, `pd_model_performance_decay_detected{model_variant}` и `pd_quality_report_timestamp_seconds`. Метрики качества и флаг деградации выставляются **только** при наличии истинных меток; при каждом scrape списки старых label-комбинаций очищаются, чтобы не оставались фантомные значения.

Backend обновляет эти gauges из JSON-summary на scrape `/metrics` (с защитой от повреждённого JSON — он не роняет `/metrics`).

Добавлен **отдельный** дашборд `observability/grafana/dashboards/model_monitoring.json` — **PD Default - Model Monitoring** (`http://localhost:3000/d/pd-model-monitoring` в папке `pd-default`). Он подхватывается существующим провайдером `dashboards.yml` автоматически. Новые alert rules не добавлялись, чтобы offline-проверки не создавали шумных алертов, имитирующих production-инциденты.

### Тестирование, CI и безопасность

- Тесты новых компонентов на маленьких fixtures (`tmp_path`, in-memory генератор с фиксированным `seed` и существующие отслеживаемые модели — скачивание датасета, DVC pull и облако **не нужны**):
  - `tests/test_drift_evidently.py` — работа Evidently на reference/current, исключение `target` и `ID` и валидация схемы, обнаружение контролируемого сдвига (по отдельным признакам и на уровне датасета при разных `drift_share`), Prediction Drift отдельно, сквозной запуск CLI скрипта (CSV и `--inference-log`). Запускаются в `.venv-monitoring`; в окружении без Evidently штатно пропускаются через `importorskip`.
  - `tests/test_quality.py` — точные значения всех 6 метрик, невалидные входы, обнаружение деградации и отсутствие ложного флага на независимой выборке, защита от сравнения с самим собой, сравнение моделей на одних строках (в т.ч. настоящих GB и ONNX), статус без меток, join лога с метками через HMAC по `MONITORING_LOG_SECRET_KEY` (без fallback на сырой ID), дедупликация повторов и проверки версий модели.
  - `tests/test_ab_testing.py` — доля трафика (0, 0.7, 1), стабильность `request_id`, ошибки конфигурации, отсутствие fallback при недоступной модели, HMAC-ключ без сырого ID, выключенные признаки по умолчанию, ротация в один файл `.1` и лимит размера.
  - `tests/test_ab_api.py` — неизменность контракта ответа и OpenAPI, A/B через API со стабильным `request_id`, `503` без fallback и без роста `ml_predictions_total`, `OSError` лога не ломает ответ, gauges в `/metrics` с учётом наличия меток, а также **сквозной тест с настоящими GB и ONNX моделями без моков**.
  - `tests/test_quality_script.py` и `tests/test_stage6_config.py` — CLI оценки качества и сравнения моделей, защита путей, сохранение файлов; проверка `ci.yml`, неизменности security-флагов и 4 `pip-audit` исключений, уникальности uid дашбордов и сохранения 5 алертов этапа 5.
- CI (`.github/workflows/`):
  - `ci.yml` — в `push` и `pull_request` ветки добавлена `feature/stage-6-model-monitoring`.
  - `build-and-test.yml` — в `cache-dependency-path` добавлен `requirements-monitoring.txt`; в job `test` после обычного `pytest` добавлен шаг, создающий изолированный `.venv-monitoring` и прогоняющий в нём `tests/test_drift_evidently.py` (поэтому в CI все эти тесты реально выполняются, а не только пропускаются). Black, Flake8, Bandit, `pip-audit -r requirements-api.txt` с прежними 4 `--ignore-vuln` и Trivy остаются в силе без ослаблений.
- Проверено локально: `black --check src tests scripts`, `flake8 src tests scripts`, `bandit==1.9.4` (`No issues identified`), `pip-audit==2.10.1 -r requirements-api.txt` с CI-флагами (`No known vulnerabilities found`), дополнительно `pip-audit -r requirements-monitoring.txt` (`No known vulnerabilities found` без дополнительных игноров), Trivy `0.77.0` fs (`0` уязвимостей/секретов/misconfig) и Trivy image scan итогового backend-образа с параметрами CI (`0` уязвимостей HIGH/CRITICAL, exit `0`).
- На живом локальном стеке Docker Compose (`docker compose -f docker-compose.yml -f docker-compose.observability.yml build` и `up -d`) проверены: все 8 контейнеров запущены без рестартов, штатный smoke-тест проходит для `:8000` и для frontend `:8080`, в backend-образе нет Evidently (`pandas==3.1.1`). Проверены оба режима A/B (при выключенном — прежний `predict_default` без секрета; при включённом без секрета — HTTP `500` без файла лога; с секретом — HMAC `request_key`, стабильный выбор варианта и оценка по `labels.csv` с дедупликацией повторов). В Prometheus все 7 targets в `UP`, при `labels_available=false` метрик качества нет, при `true` их значения совпадают с JSON. В Grafana автоматически provisioned все 3 дашборда, у `PD Default - Model Monitoring` 7 панелей, все 6 PromQL-панелей выполняются через `/api/ds/query` с данными, все 5 алертов этапа 5 в `health=ok`, логи идут в Loki без признаков и секрета в полях и labels. В CI `pip-audit` по-прежнему проверяет только `requirements-api.txt` — это прежнее ограничение, которое явно документировано, а не скрыто.

### Ограничения текущей локальной реализации и перенос в production

1. **Локальный и offline-характер.** Режим по умолчанию на `test.csv` — offline holdout evaluation (не online и не облачный production-мониторинг). В UCI датасете нет временной шкалы, поэтому две половины `test.csv` — случайные, а не временные окна. Реальный concept drift проверяется только на будущих размеченных периодах, разделённых во времени.
2. **Отложенные истинные метки.** Дефолт становится известен только через расчётный горизонт (в задаче — следующий месяц). До прихода меток мы видим только Data Drift и Prediction Drift и прямо пишем `not_assessed_no_true_labels`.
3. **JSONL-лог и gauges последнего запуска.** Ротация ограничивает размер файла (`50` МБ + один файл `.1`), а запись защищена блокировкой внутри одного процесса. Между несколькими процессами uvicorn или подами Kubernetes блокировки и общего файла нет — для них нужен внешний сервис хранения. Gauges в Prometheus показывают последний batch-файл, поэтому нужно проверять свежесть через `pd_drift_report_timestamp_seconds` и `pd_quality_report_timestamp_seconds`.
4. **Липкость по `request_id` и границы HMAC.** Стабильность выбора гарантирована для одинакового `request_id`. Для стабильности одного клиента между разными заявками в production нужен другой ключ распределения (псевдоним клиента/договора), а не `request_id`. HMAC скрывает `request_id` от человека без ключа, но человек с доступом к `MONITORING_LOG_SECRET_KEY` при коротких числовых ID может перебрать значения — поэтому секрет хранится отдельно от лога и ротируется вместе с ним.
5. **Точечные метрики без доверительных интервалов.** Скрипт сравнения не считает p-value разницы моделей и доверительные интервалы: разница `0.0016` по F1 на 6000 строк может быть статистически незначимой. Поэтому сравнение информационное, а решение о смене production принимает человек на большой размеченной выборке.
6. **Разные штатные пороги моделей.** Метрики классификации (Precision/Recall/F1) отражают и разницу архитектур, и разные штатные пороги (`0.5` против `0.6238`). Средняя предсказанная вероятность GB (`~0.426`) выше базовой доли дефолта (`~0.221`) из-за взвешивания классов при обучении — ROC-AUC это не искажает, но для точного финансового PD потребовалась бы калибровка вероятностей.
7. **Проверка безопасности dev-зависимостей.** В штатном CI `pip-audit` по-прежнему проверяет только `requirements-api.txt`, а дефолтный Trivy fs (паттерн имени `requirements.txt`, проверено по JSON-отчёту Trivy 0.77.0) не сканирует файлы `requirements-api.txt` / `requirements-ci.txt` / `requirements-monitoring.txt` — поэтому Python-зависимости в проекте и проверяются шагом `pip-audit`. Полный локальный прогон Trivy fs с CI-параметрами дал `0` уязвимостей, `0` секретов и `0` misconfig (exit 0; при локальном запуске исключались только локальные `.venv`, `.venv-monitoring` и `.pytest_cache`). Отдельно самим Trivy vuln проверены все 9 прямых пинов из `requirements-monitoring.txt` — 0 уязвимостей HIGH/CRITICAL. Мы вручную прогнали также `pip-audit -r requirements-monitoring.txt` (без новых игноров) — `No known vulnerabilities found`, хотя в штатный CI-шаг его не добавляли.
8. **Что нужно для переноса на боевую облачную платформу.** Регистрация версий в managed Model Registry (например Vertex AI Model Registry), управляемое разделение трафика на endpoint (Vertex AI Traffic Split или service mesh/gateway canary с липкостью по субъекту и ручным approval gate), централизованный prediction logging в BigQuery/объектное хранилище через Prediction Logging вместо локального JSONL, batch-поставка истинных меток по `request_id` с контролем доли размеченных и лага меток, запуск наших Python-функций по расписанию в Cloud Run Jobs / Vertex AI Pipelines в собственном контейнере мониторинга (`pandas<3`), экспорт метрик в Managed Prometheus/Cloud Monitoring с алертами на свежесть отчётов и метки. `terraform apply`, облачные деплои и публикация образов в этом этапе не выполнялись.
