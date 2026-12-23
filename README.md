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

http://127.0.0.1:5000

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
