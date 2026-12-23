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
