# Runbook: мониторинг дрифта и управление моделями (Этап 6)

Документ описывает локальный запуск мониторинга дрифта (Evidently), оценки качества по истинным меткам и локального A/B-тестирования моделей. Все команды адаптированы под Windows / PowerShell и выполняются из корня репозитория `pd-default-pipeline`.

Облачные сервисы, `terraform apply`, публикация образов в registry и автоматическое переключение production-модели здесь не используются и не выполняются.

## 1. Термины: что именно мы измеряем

В задаче скоринга (`default.payment.next.month`, бинарный дефолт: 0 — нет дефолта, 1 — дефолт) важно различать три явления и смежное понятие деградации качества:

1. **Data Drift** — изменение распределения **входных признаков** `P(X)` между reference и current выборками. Пример: средний кредитный лимит или доля просрочек `PAY_0` в новых заявках заметно отличается от обучающей выборки. Изменение входов само по себе ещё не доказывает падение качества модели.
2. **Prediction Drift** — изменение распределения **предсказаний модели** (у нас — вероятностей `default_probability`). Пример: модель стала выдавать более высокие вероятности дефолта. Это может быть следствием Data Drift, но бывает и без обнаруженного дрейфа отдельных признаков. Prediction Drift также не доказывает, что предсказания стали хуже.
3. **Concept Drift** — изменение самой зависимости целевой переменной от входных признаков `P(y|X)`. Пример: прежде задержка платежа `PAY_0 = 2` почти всегда означала дефолт, а в новых условиях клиенты с такой задержкой стали дефолтить реже. Проверить это можно только при наличии **истинных целевых меток** `y` за текущий период; в нашей реализации используется наблюдаемый признак — устойчивое снижение метрик качества относительно фиксированного размеченного baseline.
4. **Model Performance Decay (деградация качества)** — фактическое ухудшение метрик классификации модели на размеченном текущем периоде относительно размеченной базовой выборки. Деградация может быть вызвана Concept Drift, но иногда объясняется Data Drift в области, где модель плохо обобщает, сменой порога или малым размером окна.

**Правило интерпретации этапа 6:** без актуальных истинных меток `y` мы выводим только Data Drift и Prediction Drift. Статус качества и concept drift в этом случае — `not_assessed_no_true_labels` (`labels_available: false`, флаг деградации `null` в JSON и отсутствие метрик качества в Prometheus). Мы не утверждаем ни что качество упало, ни что его падения точно нет.

## 2. Почему Evidently живёт в отдельном виртуальном окружении

В проекте для backend закреплён `pandas==3.1.1` (`requirements-api.txt`). Проверка `evidently==0.7.23` показала:

- `pip install --dry-run` проходит без ошибок, потому что metadata Evidently указывает `pandas[parquet]>=1.3.5` без верхней границы.
- Фактический `import evidently` на `pandas==3.1.1` падает с ошибкой `ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'`: эта приватная функция pandas удалена в 3.x, а legacy-модули Evidently 0.7.23 всё ещё её импортируют.

Поэтому:

- `requirements-api.txt` (backend Docker образ и `pip-audit` в CI) **не менялся** — Evidently не ставится в runtime-контейнер API.
- Зависимости Evidently вынесены в отдельный файл `requirements-monitoring.txt` с закреплёнными проверенными версиями (`evidently==0.7.23`, `pandas==2.3.3`, `numpy==2.5.5` и др.).
- Для него используется отдельное локальное окружение `.venv-monitoring`. Маска `.venv-*/` уже добавлена в `.gitignore` и `.dockerignore`, поэтому каталог не попадёт ни в Git, ни в контекст Docker-сборки.
- API никогда не импортирует Evidently: backend только читает небольшие JSON-summary при scrape `/metrics`. Тяжёлый расчёт дрифта **никогда не выполняется на запросе `/predict`**.

Дополнительная мелочь: без явного пина `wrapt` pip из-за требования `wrapt>=1.17.0rc1` в `formulaic` выбирает pre-release `wrapt 2.6.0.dev1`, поэтому в `requirements-monitoring.txt` закреплён стабильный `wrapt==2.5.2`.

## 3. Подготовка окружений (PowerShell)

### 3.1. Основное окружение `.venv` (API, модели, большинство тестов)

Если окружение уже создано по прошлым этапам, оно не меняется. Для нового окружения (как в CI):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-stage1.txt -r requirements-ci.txt -r requirements-api.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

Для API достаточно пакетов из `requirements-api.txt` (для полного `pytest` нужны также `requirements-stage1.txt` с `torch` и `onnx`, как в CI).

### 3.2. Изолированное окружение `.venv-monitoring` (Evidently)

```powershell
python -m venv .venv-monitoring
.\.venv-monitoring\Scripts\python.exe -m pip install --upgrade pip
.\.venv-monitoring\Scripts\python.exe -m pip install -r requirements-monitoring.txt
.\.venv-monitoring\Scripts\python.exe -m pip install -e . --no-deps
.\.venv-monitoring\Scripts\python.exe -m pip check
```

Ожидаемый результат последней команды: `No broken requirements found.`

Флаг `--no-deps` при установке `-e .` обязателен: иначе pip увидит зависимость `pandas` в `pyproject.toml` и может попытаться обновить её до `pandas` 3.x внутри `.venv-monitoring`.

В `.venv-monitoring` доступны `joblib`, `scikit-learn==1.9.1` и `onnxruntime==1.26.0` (те же версии инференса, что в `requirements-api.txt`), поэтому скрипт может запускать реальные GB и ONNX модели для расчёта вероятностей Prediction Drift. PyTorch там не нужен.

## 4. Data Drift и Prediction Drift через Evidently

### 4.1. Reference и current

- **Reference** по умолчанию — реальные обучающие признаки `data/processed/train.csv`. Для сравнения распределений входных признаков обучающая выборка — корректная фиксированная точка отсчёта (в отличие от метрик качества на train, которые здесь не используются как доказательство качества на новых данных).
- **Current** выбирается одним из трёх способов (взаимоисключающих):
  1. Ничего не передано -> `data/processed/test.csv`, `mode = "offline_holdout_evaluation"`, `is_offline_holdout = true`. Это **offline holdout evaluation** (train против отложенного теста), а **не** production- и не online-мониторинг.
  2. `--current-path путь.csv` -> `mode = "offline_current_csv"`. CSV должен содержать 23 исходных входных признака API. Столбцы `ID` и `default.payment.next.month` в расчёт не попадают.
  3. `--inference-log reports/monitoring/inference_log.jsonl --variant gradient_boosting` -> `mode = "local_inference_log"`. Current берётся из локального JSONL-лога API. Здесь есть два важных условия:
     - Признаки в лог попадают только если API запускался с `INFERENCE_LOG_FEATURES_ENABLED=true` (по умолчанию `false`, чтобы не копировать кредитные профили на диск без явной необходимости). Если в выбранных записях нет `features`, скрипт выходит с кодом `1` и подсказывает этот флаг.
     - Вероятности current берутся из лога, а reference-вероятности считаются моделью с диска. Чтобы не сравнивать две разные модели под видом дрейфа, скрипт проверяет `model_version`: все выбранные записи должны иметь одну и ту же версию (при нескольких версиях укажите `--model-version`) и она должна совпадать с SHA-256 локального файла модели. Если файл модели с тех пор менялся, скрипт выходит с ошибкой и кодом `1`, а не выдаёт смену модели за Prediction Drift.

### 4.2. Схема признаков и исключение целевой переменной

По умолчанию анализируются 23 исходных входных признака (`RAW_FEATURES` в `src/pd_model/monitoring/drift.py`) — те же 23 поля, что принимает `ClientData` в API. Производные признаки (`DELAY_COUNT`, `AVG_BILL_AMT` и т.д.) не дублируются в списке по умолчанию, хотя поддерживаются через `--features`, если передавать в CSV уже подготовленные колонки.

Жёсткие проверки в `run_data_drift_report`:

- пустой список признаков -> `ValueError`;
- передача `default.payment.next.month` или `ID` в список признаков -> `ValueError` (целевая переменная физически исключена из DataFrame, передаваемого в Evidently);
- пустой DataFrame или отсутствие хотя бы одного запрошенного признака в reference/current -> `ValueError` со списком отсутствующих столбцов.

Категориальные признаки (`SEX`, `EDUCATION`, `MARRIAGE` по умолчанию) передаются в `DataDefinition(categorical_columns=...)` как категориальные, остальные — в `numerical_columns`. Один и тот же `DataDefinition` используется и для reference, и для current.

### 4.3. API Evidently 0.7.23, который используется в коде

Используется актуальный API 0.7.x (не старые `evidently.report` / `evidently.metric_preset`, которых в 0.7.23 уже нет):

```python
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift

dataset_ref = Dataset.from_pandas(ref_features, data_definition=definition)
dataset_cur = Dataset.from_pandas(cur_features, data_definition=definition)
metrics = [DriftedColumnsCount(columns=cols, drift_share=0.5)] + [
    ValueDrift(column=c) for c in cols
]
snapshot = Report(metrics, include_tests=True).run(dataset_cur, dataset_ref)
snapshot.save_html("data_drift_report.html")
snapshot.save_json("data_drift_evidently.json")
```

Как интерпретируются результаты:

- **По каждому признаку (`ValueDrift`):** Evidently сам выбирает тест (`method`, например `K-S p_value`, `chi-squared`, `Wasserstein distance (normed)`) и `threshold`. Направление сравнения зависит от метода: для p-value тестов дрейф при `score < threshold`, для дистанционных метрик — при `score > threshold`. Поэтому код не сравнивает число с порогом вручную, а берёт результат собственного теста Evidently (`test.id == "drift"`, `drift_detected = (status == "FAIL")`).
- **По всему набору признаков (`DriftedColumnsCount`):** `drift_share` — доля дрейфующих признаков, `drifted_columns_count` — их число. Датасет-флаг `data_drift_detected = (drift_share >= drift_share_threshold)` с порогом `--drift-share-threshold` (по умолчанию `0.5`, то есть не менее половины признаков). Это совпадает с правилом теста `DriftedColumnsCount` в самом Evidently (`share < drift_share` считается успехом).
- Отсюда следует важное отличие уровней: локальный сдвиг **одного** признака из 23 даёт `drift_detected = true` у этого признака в массиве `features`, `drift_share = 1/23 ≈ 0.043`, но при стандартном пороге `0.5` общий `data_drift_detected` остаётся `false`. Чтобы флагировать датасет при меньшей доле, укажите, например, `--drift-share-threshold 0.03`.
- **Prediction Drift** считается отдельным `Report` с `ValueDrift(column="default_probability")` на вероятностях модели — он никогда не смешивается со списком входных признаков Data Drift.

### 4.4. Запуск команд (PowerShell)

Одиночный запуск в режиме offline holdout evaluation (по умолчанию берётся детерминированная подвыборка до 5000 строк reference с `random_state=42`, current — все строки current источника):

```powershell
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py
```

Свои CSV для reference и current (офлайн-окна разных периодов):

```powershell
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --reference-path data\processed\train.csv --current-path путь\к\current.csv --variant gradient_boosting
```

Вероятности другой моделью (ONNX MLP):

```powershell
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --variant onnx
```

Мониторинг по локальному inference-логу (лог должен быть собран с `INFERENCE_LOG_FEATURES_ENABLED=true`, см. раздел 5; при нескольких версиях одного варианта добавьте `--model-version <версия>`):

```powershell
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --inference-log reports\monitoring\inference_log.jsonl --variant onnx
```

### 4.5. Регулярный запуск

Встроенный цикл с интервалом в секундах (остановка — `Ctrl+C`, обрабатывается `KeyboardInterrupt` без traceback):

```powershell
# Проверка раз в час (3600 с)
.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py --repeat-seconds 3600
```

Альтернатива без постоянно открытого процесса — **Планировщик заданий Windows (Task Scheduler)** для однократного запуска (например, каждый час). В свойствах задачи укажите:

- **Program/script:** полный путь `<проект>\.venv-monitoring\Scripts\python.exe`
- **Add arguments (optional):** `scripts\run_drift_monitoring.py`
- **Start in (optional):** полный путь к корню проекта (обязательно укажите — по нему скрипт находит относительные пути и Python находит CSV).

Коды возврата однократного запуска (`--repeat-seconds` не задан):

- `0` — расчёт выполнен успешно (даже если дрейф обнаружен: обнаружение дрейфа — это результат мониторинга, а не сбой скрипта);
- `1` — ошибка входных данных, путей или параметров (`ValueError`, `FileNotFoundError`);
- `2` — только при дополнительном флаге `--fail-on-drift`, если обнаружен `data_drift_detected` или `prediction_drift_detected`. Этот флаг нужен для CI/CD-проверок или гейтов, а не для штатного демона мониторинга.

### 4.6. Где сохраняются отчёты

По умолчанию всё пишется в `reports\monitoring\` (папка уже есть в проекте; все генерируемые файлы добавлены в `reports\monitoring\.gitignore` и не коммитятся):

| Файл | Что внутри |
|---|---|
| `data_drift_report.html` | Интерактивный отчёт Evidently по Data Drift (встраивает plotly.js, весит несколько МБ — это нормально, открывается в браузере) |
| `prediction_drift_report.html` | Интерактивный отчёт Evidently по Prediction Drift |
| `data_drift_evidently.json` | Компактный JSON Evidently (`metrics` и `tests`) по Data Drift без графических виджетов |
| `prediction_drift_evidently.json` | Компактный JSON Evidently по Prediction Drift |
| `drift_summary.json` | Общий summary последнего запуска: режим, источники, размеры выборок, `drift_share`, `data_drift_detected`, флаги по каждому признаку (`method`, `threshold`, `drift_score`, `drift_detected`), блок Prediction Drift и блок `quality_assessment` (`labels_available: false`) |
| `drift_history.jsonl` | Append-only история запусков (одна JSON-строка на запуск) для последующего анализа динамики |

Открыть HTML в браузере из PowerShell:

```powershell
Start-Process .\reports\monitoring\data_drift_report.html
```

### 4.7. Фактический результат на текущих локальных данных

При реальном запуске на локальных файлах проекта (`train.csv` reference до 5000 строк, `test.csv` current 6000 строк, модель `gradient_boosting`):

- `mode = "offline_holdout_evaluation"` (явно offline holdout, не production);
- `data_drift_detected = false`: `0` из `23` признаков с дрейфом (`drift_share = 0.0`);
- `prediction_drift_detected = false`: метод `Wasserstein distance (normed)`, `drift_score ≈ 0.0204` (средняя вероятность reference `≈ 0.4259`, current `≈ 0.4269`; средняя вероятность выше базового дефолта `≈ 0.221` из-за взвешивания классов при обучении GB);
- Concept Drift и качество: не оцениваются, так как для production-текущего периода истинных меток в этом сценарии нет.

В тестах на контролируемом сдвиге копии `test.csv` (во временной папке, синтетический сдвиг только для проверки чувствительности): сдвиг одного `LIMIT_BAL` даёт `LIMIT_BAL.drift_detected = true` при общем `drift_share = 1/23`; сдвиг 13 признаков даёт `data_drift_detected = true` и код `2` с `--fail-on-drift`. Это проверка детектора на контролируемом примере, а не утверждение о наличии дрифта в реальных production-данных.

## 5. Локальный A/B-тест моделей

### 5.1. Какие модели участвуют и почему они совместимы

| Вариант | Назначение по умолчанию | Артефакты | Предобработка и вход | Штатный порог решения |
|---|---|---|---|---|
| `gradient_boosting` (A, control) | Production default (`MODEL_BACKEND=gradient_boosting`) | `models/pd_model_gradient_boosting.joblib` | sklearn `Pipeline` (`create_features` -> 30 входных признаков; `ColumnTransformer` внутри пайплайна) | `0.5` |
| `onnx` (B, challenger) | Альтернативная модель из этапа 1 | `models/production/neural_network/mlp_fp32.onnx`, `preprocessor.joblib`, `feature_names.json`, `training_metadata.json` | Те же 23 сырых поля API -> `create_features` -> те же 30 признаков `raw_features` из `feature_names.json` -> `preprocessor.joblib` (45 признаков) -> ONNX `mlp_fp32.onnx` | `0.6238289475` (подобран по F1 на validation MLP) |

Обе модели используют один и тот же `predict_gb` / `predict_onnx_default` из `src/pd_model/models/predict.py` и один и тот же 23-полевый `ClientData` API. Все файлы обеих моделей уже копируются в backend Docker-образ в существующем `Dockerfile`, поэтому A/B работает и локально, и в контейнере без изменения `Dockerfile` и без Evidently в образе.

Третья модель `models/pd_model.joblib` (Logistic Regression) тоже лежит в репозитории, но для A/B выбрана пара production GB против ONNX MLP: это две разные по типу и смыслу версии, которые проект уже готовил к production-инференсу.

В MLflow (`mlflow.db`, эксперимент `Credit_Default_Prediction`) есть залогированные runs и sklearn-артефакты, но **Model Registry пуст** (`registered_models = 0`). Мы переиспользуем MLflow Tracking для записи результатов сравнения (`--log-mlflow`), но не строим второй полноценный model registry: версии моделей идентифицируются именем варианта и отпечатком артефакта — `model_version` = первые 12 символов SHA-256 файла модели (`get_model_version` в `ab_testing.py`). Если файл модели заменят, изменится и `model_version`.

### 5.2. Переменные окружения

| Переменная | Значение по умолчанию | Смысл |
|---|---|---|
| `AB_TEST_ENABLED` | `false` | Главный выключатель. При `false` вызывается штатный `predict_default` с `MODEL_BACKEND`, поведение идентично этапу 5 |
| `AB_MODEL_A` | `gradient_boosting` | Вариант A (control); допустимы `gradient_boosting` или `onnx` |
| `AB_MODEL_B` | `onnx` | Вариант B (challenger); должен отличаться от `AB_MODEL_A` |
| `AB_VARIANT_B_SHARE` | `0.5` | Доля трафика на вариант B (от `0.0` до `1.0`); на A достаётся `1 - share` |
| `INFERENCE_LOG_ENABLED` | `false` | Записывать inference-лог даже при выключенном A/B. При `AB_TEST_ENABLED=true` лог пишется **всегда**, независимо от этого флага |
| `INFERENCE_LOG_PATH` | `reports/monitoring/inference_log.jsonl` | Путь к JSONL-файлу лога (переопределяется для тестов или другого каталога) |
| `INFERENCE_LOG_FEATURES_ENABLED` | `false` | Добавлять в лог 23 исходных признака заявки. По умолчанию выключено: хранятся только псевдоним ключа, версия модели, предсказание и вероятность |
| `INFERENCE_LOG_MAX_MB` | `50` | Предел размера основного файла в мегабайтах. Перед записью, если лимит превысится, текущий файл становится `inference_log.jsonl.1` (прежний `.1` перезаписывается) |
| `MONITORING_LOG_SECRET_KEY` | нет (пусто) | Секретная фраза для HMAC-SHA256 `request_key`. Обязательна, если пишется лог (`AB_TEST_ENABLED=true` или `INFERENCE_LOG_ENABLED=true`); не записывается в файлы и логи |

### 5.3. Алгоритм распределения и стабильность

В `choose_variant(request_id, model_a, model_b, traffic_share_b)`:

1. Считается `sha256(request_id.encode("utf-8"))`.
2. Первые 16 hex-символов переводятся в целое и делятся на `2**64` -> число `bucket` равномерно в `[0, 1)`.
3. Если `bucket < traffic_share_b` -> вариант B, иначе -> вариант A.

Отсюда:
- один и тот же `request_id` при одних настройках **всегда** попадает в один и тот же вариант (проверено повторными запросами и тестом стабильности);
- `traffic_share_b = 0` полностью исключает B, `traffic_share_b = 1` полностью направляет в B;
- выбор не зависит от порядка запросов и текущего времени (не используется `random`).

`request_id` берётся из HTTP-заголовка запроса `X-Request-ID`:
- если заголовок не передан или пустой -> генерируется новый `uuid4` (тогда каждый запрос без явного ID распределяется независимо);
- длина заголовка ограничена 128 символами (больше -> HTTP `422`, чтобы исключить бесконтрольно длинные записи в лог).

### 5.4. Контракт API и заголовки

Контракт тела запроса и ответа `/predict` **не изменился**:

- Запрос: прежняя схема `ClientData` (`extra="forbid"`, прежние ограничения значений; некорректные данные по-прежнему дают HTTP `422`).
- Успешный ответ `200`: тело строго `{"prediction": 0 или 1, "default_probability": число от 0 до 1}` (Pydantic `PredictionResponse` не менялся, схема OpenAPI тоже).
- Информация о маршрутизации добавлена **только в HTTP-заголовки ответа** (и через хэш-ключ в локальный JSONL-лог):
  - `X-Request-ID` — идентификатор запроса, по которому выбран вариант. Сохраните его на стороне, которая позже получит истинные метки: в CSV меток передаётся именно он, а скрипт сам переведёт его в HMAC-ключ;
  - `X-Model-Variant` — какой вариант реально выполнил предсказание;
  - `X-Model-Version` — 12-символьный отпечаток файла модели.

### 5.4.1. Как защищён локальный inference-лог

В JSONL попадает одна строка на запрос, примерно такого вида (здесь показаны имена полей и типы значений):

```json
{"timestamp": "2026-12-24T12:00:00+00:00", "request_key": "<64 hex-символа HMAC-SHA256>", "model_variant": "onnx", "model_version": "0123456789ab", "ab_enabled": true, "prediction": 0, "default_probability": 0.23}
```

Что сделано для безопасности и почему так проще объяснить:

1. **Признаки выключены по умолчанию (`INFERENCE_LOG_FEATURES_ENABLED=false`).** Для оценки качества по будущим меткам признаки не нужны — хватает предсказанной вероятности/класса и ключа запроса. Поле `features` появляется только при явном включении флага, например когда студент специально собирает локальный срез для проверки Data Drift.
2. **Вместо `request_id` пишется `request_key` = HMAC-SHA256 от `request_id` на ключе `MONITORING_LOG_SECRET_KEY`.** Обычный SHA-256 не подошёл бы: короткие числовые ID перебираются набором от `1` до миллиона за доли секунды. HMAC без секрета перебрать нельзя. Ключ читается только из переменной окружения: он не передаётся через `--аргументы` (не остаётся в истории PowerShell и `Get-Process`), не кладётся в словарь `settings` (который иногда печатают при отладке), не пишется в файлы и не попадает в текст ошибок.
3. **Нет запасного варианта с сырым ID.** Если секрет пустой или не задан, а лог включён, API до вызова модели возвращает HTTP `500` с подсказкой про `MONITORING_LOG_SECRET_KEY`: инференс не запускается, файл лога не создаётся, счётчик предсказаний не растёт. Так лог не пропадает «тихо» и не пишется с сырыми ID. При выключенном A/B и выключенном логе (`INFERENCE_LOG_ENABLED=false`) секрет не нужен вообще — поведение API этапа 5 не меняется.
4. **Ротация размера (`INFERENCE_LOG_MAX_MB=50` и один файл `.1`).** Перед записью проверяется размер: если очередная строка не помещается в лимит, текущий файл переименовывается в `<имя>.1` с перезаписью старого `.1`. Всего на диске остаются максимум два файла (примерно до `2 × INFERENCE_LOG_MAX_MB`). Блокировка `threading.Lock` защищает запись и переименование от потоков одного процесса uvicorn.
5. **Старые логи с сырым `request_id` не подхватываются.** Функции анализа лога требуют колонки `request_key` и `model_version`, поэтому старый локальный файл просто не смешается с новыми записями. Перед новым локальным сбором удалите старый файл: `Remove-Item .\reports\monitoring\inference_log*.jsonl*` (все они локальные и в `.gitignore`).

### 5.5. Обработка ошибок и откат

- **Модель выбранного варианта недоступна** (файл отсутствует, ошибка загрузки/инференса внутри `run_ab_prediction`): возвращается **HTTP `503`** с `detail = "Модель варианта '<variant>' недоступна для inference"` и заголовком `X-Model-Variant`. Внутренний текст исключения (пути файлов и т.п.) клиенту не раскрывается.
- **Скрытого fallback на другую модель нет.** Если B упал, запрос не пересчитывается молча через A — иначе статистика A/B смешалась бы, а реальная недоступность модели маскировалась бы. `ml_predictions_total` и `ml_predictions_by_model_total` при таком ответе не увеличиваются, зато штатный `http_requests_total{status="503"}` растёт, а middleware пишет JSON `ERROR` в лог без признаков клиента.
- **Некорректная конфигурация при включённом A/B** (доля вне `[0, 1]`, не число, неизвестное имя модели, одинаковые A и B, отрицательный `INFERENCE_LOG_MAX_MB` при включённом логе) -> HTTP `500` с понятным `detail`. При `AB_TEST_ENABLED=false` и `INFERENCE_LOG_ENABLED=false` неверный `AB_VARIANT_B_SHARE` игнорируется и не ломает production-запросы.
- **Отсутствующий секрет при включённом логе** -> HTTP `500` до инференса (ни записи сырого ID, ни скрытого отключения лога).
- **Ошибка записи JSONL-лога на диск** (например, нет прав на каталог в контейнере) не ломает скоринг: ловится `OSError`, пишется `WARNING` без секрета и признаков, клиент получает свой прогноз `200`.
- **Автопереключения production нет** ни по одному эксперименту, ни по мониторингу дрифта.
- **Быстрый откат к обычной модели:** установить `$env:AB_TEST_ENABLED = "false"` (или убрать переменную) и перезапустить процесс API / контейнер `backend`. В Kubernetes и при старте без env-переменных значение по умолчанию `false`.

### 5.6. Как включить и проверить A/B локально (PowerShell)

Вариант 1 — запуск `uvicorn` напрямую на хосте (из корня проекта, в терминале 1):

```powershell
# Секрет задаётся до старта API, только в переменной окружения:
$env:MONITORING_LOG_SECRET_KEY = "моя-локальная-фраза"
$env:AB_TEST_ENABLED = "true"
$env:AB_MODEL_A = "gradient_boosting"
$env:AB_MODEL_B = "onnx"
$env:AB_VARIANT_B_SHARE = "0.5"
# Признаки в лог не пишутся (это дефолт). Если нужен локальный сбор для Data Drift — явно включите:
# $env:INFERENCE_LOG_FEATURES_ENABLED = "true"
.\.venv\Scripts\python.exe -m uvicorn pd_model.api.app:app --host 127.0.0.1 --port 8000
```

Вариант 2 — Docker Compose (нужен запущенный Docker Desktop; переменная окружения передаётся в контейнер из текущего PowerShell или локального `.env`, который уже в `.gitignore`):

```powershell
$env:MONITORING_LOG_SECRET_KEY = "моя-локальная-фраза"
$env:AB_TEST_ENABLED = "true"
$env:AB_VARIANT_B_SHARE = "0.5"
docker compose -f docker-compose.yml up -d --build
# Либо вместе со стеком наблюдаемости этапа 5:
# docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d --build
```

В терминале 2 (PowerShell) отправьте серию запросов и проверьте стабильность:

```powershell
$payload = @{
  LIMIT_BAL = 20000; SEX = 2; EDUCATION = 2; MARRIAGE = 1; AGE = 24
  PAY_0 = 2; PAY_2 = 2; PAY_3 = 0; PAY_4 = 0; PAY_5 = 0; PAY_6 = 0
  BILL_AMT1 = 3913; BILL_AMT2 = 3102; BILL_AMT3 = 689
  BILL_AMT4 = 0; BILL_AMT5 = 0; BILL_AMT6 = 0
  PAY_AMT1 = 0; PAY_AMT2 = 689; PAY_AMT3 = 0
  PAY_AMT4 = 0; PAY_AMT5 = 0; PAY_AMT6 = 0
} | ConvertTo-Json -Compress

# Повтор с тем же request_id — вариант и ответ должны совпадать каждый раз:
1..5 | ForEach-Object {
  Invoke-WebRequest -Uri "http://127.0.0.1:8000/predict" -Method Post `
    -ContentType "application/json" -Body $payload -Headers @{ "X-Request-ID" = "demo-fixed-1" } |
    Select-Object StatusCode, @{n="Variant";e={$_.Headers["X-Model-Variant"]}}, Content
}

# Поток из 40 разных request_id:
$rows = 1..40 | ForEach-Object {
  $id = "load-$_"
  $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/predict" -Method Post `
    -ContentType "application/json" -Body $payload -Headers @{ "X-Request-ID" = $id }
  [pscustomobject]@{ RequestId = $r.Headers["X-Request-ID"]; Variant = $r.Headers["X-Model-Variant"]; Body = $r.Content }
}
$rows | Group-Object Variant | Select-Object Name, Count
```

После этого `reports\monitoring\inference_log.jsonl` содержит записи с `request_key` (без сырого `request_id` и, по умолчанию, без признаков), а `/metrics` — увеличенный счётчик `ml_predictions_by_model_total{model_variant, model_version}`.

Чтобы остановить эксперимент: в терминале API нажмите `Ctrl+C` (или `docker compose -f docker-compose.yml stop backend`). В новом терминале переменные окружения сами не переносятся — по умолчанию A/B и запись лога выключены. Не забудьте удалить временный секрет из окружения текущего PowerShell, если он больше не нужен: `Remove-Item Env:\MONITORING_LOG_SECRET_KEY`.

## 6. Оценка качества, Concept Drift и Model Performance Decay

### 6.1. Метрики и пороги

Все метрики считаются функцией `calculate_classification_metrics` в `src/pd_model/monitoring/quality.py` по истинным меткам `y_true`:

- **ROC-AUC** — качество ранжирования по вероятностям (`y_proba`), не зависит от порога. Если в окне присутствует только один класс (`0` или только `1`), ROC-AUC возвращается как `None` (честное «не определено», а не исключение на половине метрик и не подставное значение).
- **Precision** — доля истинных дефолтов среди предсказанных дефолтом (`zero_division=0`).
- **Recall** — доля пойманных дефолтов среди всех фактических дефолтов (`zero_division=0`).
- **F1-score** — гармоническое среднее Precision и Recall (`zero_division=0`).
- **Accuracy** — общая доля верных ответов.
- **Balanced Accuracy** — среднее между Recall класса `0` и Recall класса `1`. Она важна, потому что доля дефолтов в датасете ~`22.1%` (дисбаланс ~1:3.5): модель, почти всегда говорящая «не дефолт», получит высокий Accuracy, но низкие Recall/Balanced Accuracy.

Штатные пороги бинаризации сохранены как в реальном инференсе моделей: `0.5` у Gradient Boosting и `0.6238289475` у ONNX MLP (порог MLP подбирался на validation по F1). Поэтому ROC-AUC сравнивает сами вероятности, а Precision/Recall/F1/Accuracy/Balanced Accuracy показывают поведение реального классификатора, как он работает в проде. Пороги указаны в отчёте сравнения моделей (`decision_threshold`).

### 6.2. Корректная фиксированная база сравнения

Функция `evaluate_quality_change(reference_df, current_df, model_name, ...)` считает метрики модели на размеченном `reference` (baseline период) и на размеченном `current`, дельты `current - baseline` и флаг деградации.

Правила защиты от некорректного сравнения:
1. **Метрики на `train` никогда не используются как baseline качества** модели на новых данных. База берётся только из размеченного holdout/reference набора, который вы явно передали, либо из независимой половины holdout `test.csv`.
2. **Нельзя сравнивать выборку с самой собой.** `evaluate_quality_change` сравнивает множества строк через хэши `pd.util.hash_pandas_object` (независимо от перестановки строк): если строки baseline и current совпадают, выбрасывается `ValueError`. Скрипт также запрещает одинаковые пути `--reference-path` и `--current-path` (в т.ч. ссылки на один файл через разные относительные пути, т.к. пути нормализуются через `.resolve()`).
3. По умолчанию (без `--reference-path` и `--current-path`) реальный `test.csv` (6000 размеченных строк holdout, которые не участвовали в обучении GB и в fit/validation MLP) делится `train_test_split` со `stratify` и `seed=42` на **две непересекающиеся половины по 3000 строк**: одна — baseline, другая — current. Результат маркируется `mode = "offline_holdout_evaluation"` и `is_offline_holdout = true`. Это **offline holdout evaluation**, а не online-мониторинг.
4. Поскольку у UCI датасета нет временной метки наблюдения (один месячный срез), случайное деление holdout на две половины **не создаёт временного сдвига**: это корректный базовый контроль «одинаковое распределение -> деградации быть не должно». Реальную проверку на деградацию/Concept Drift во времени нужно запускать на двух разных файлах: прошлый размеченный период в `--reference-path`, более поздний размеченный период в `--current-path`.

### 6.3. Флаг деградации и осторожный вывод о Concept Drift

- Порог деградации задаётся `--drop-threshold` (по умолчанию `0.05` = 5 процентных пунктов). Флаг `performance_degradation_detected = true` ставится, если упал `roc_auc` или `f1` больше этого порога (`delta < -drop_threshold`). Падения Precision, Recall, Accuracy и Balanced Accuracy выводятся в дельтах и помогают понять природу изменения, но сигнальный флаг привязан к `roc_auc` и `f1` (сводным метрикам устойчивым к мелким перестановкам порога), чтобы явно зафиксировать правило до запуска.
- Если деградация найдена: `concept_drift_assessment = "suspected_concept_drift_due_to_quality_decay"` и текст пояснения, что снижение качества на размеченном current относительно baseline — признак возможного Concept Drift (`P(y|X)` изменилась), но не доказательство во всех сегментах; его нужно сопоставить с Data Drift и Prediction Drift.
- Если деградации нет: `concept_drift_assessment = "no_quality_decay_detected_on_labeled_sample"` (нет наблюдаемого ухудшения на этой выборке; локальный дрейф в маленьких подгруппах этим не исключается).
- Если истинных меток нет (`unlabeled_quality_status`, вызывается и в `--inference-log` режиме без `--labels-path`, и добавляется в `drift_summary.json`): `labels_available = false`, `performance_degradation_detected = null`, `concept_drift_assessment = "not_assessed_no_true_labels"`.

### 6.4. Запуск оценки качества (PowerShell)

Этот скрипт не импортирует Evidently, поэтому работает в основном `.venv` (и с опциональным `--log-mlflow` тоже запускайте именно из `.venv`, где установлен `mlflow`).

1. Базовый offline holdout evaluation (две разные половины `test.csv`, модель GB):

```powershell
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py
```

То же для ONNX модели:

```powershell
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --model onnx
```

2. Два разных размеченных CSV (прошлый период vs текущий период; оба должны содержать `default.payment.next.month` и 23 входных признака):

```powershell
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --model gradient_boosting --reference-path путь\past_labeled.csv --current-path путь\future_labeled.csv --drop-threshold 0.05
```

3. Оценка реальных предсказаний из inference-лога по пришедшим позже меткам:

Подготовьте CSV меток (например `labels.csv`) со столбцами `request_id` и `default.payment.next.month` (`0` или `1`). В `request_id` указывайте исходное значение, которое API вернул в заголовке `X-Request-ID`. В самом логе лежат только HMAC-хэши (`request_key`), поэтому в терминале, откуда запускается скрипт на хосте, должен быть задан **тот же самый** `MONITORING_LOG_SECRET_KEY`, что был у API при записи лога. Передавать секрет через CLI-флаг специально не делаем, чтобы он не оставался в истории команд.

```powershell
$env:MONITORING_LOG_SECRET_KEY = "моя-локальная-фраза"
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --inference-log reports\monitoring\inference_log.jsonl --labels-path labels.csv
```

Особенности этого режима:
- После хэширования ключи меток не должны повторяться (иначе `ValueError`, чтобы дубликаты не искажали метрики);
- если секрет не задан -> скрипт выходит с кодом `1` (никакого сопоставления по сырым ID);
- если ни один ключ не сматчился (например, при запуске указали другой секрет) -> `ValueError` и код `1`. Старый `quality_summary.json` при любой ошибке остаётся как был — скрипт пишет его только после успешного расчёта;
- один и тот же запрос мог быть повторён клиентом несколько раз с тем же `request_id`: одинаковые повторные строки дедуплицируются и учитываются один раз. Если под одним `request_key` записаны разные предсказания или разные `model_version` — выдаётся ошибка, а не случайная строка;
- для каждого варианта в оцениваемых записях допускается только одна `model_version` (она записывается в отчёт рядом с `samples`). Если в лог попали запросы разных версий одного варианта, скрипт сообщает о смешении и коде `1` — тогда используйте фильтр `--model-version <версия>` (он работает и для оценки качества, и для режима дрифта);
- каждый вариант оценивается **на своей подвыборке запросов**, которые в него попали при A/B распределении, а не на одинаковых строках. Для сравнения двух моделей на одних и тех же строках используйте режим `--compare-models` из следующего раздела.

Если запустить только с `--inference-log` без `--labels-path`, скрипт честно вернёт `labels_available: false` и перечислит варианты, встретившиеся в логе.

4. Сохранение и анализ результатов:
- `reports\monitoring\quality_summary.json` — последний summary (читается Prometheus при scrape `/metrics`);
- `reports\monitoring\quality_history.jsonl` — история всех запусков оценки качества по одной строке на запуск.

### 6.5. Сравнение двух версий моделей на одной и той же размеченной выборке

Чтобы честно сравнить модели между собой, обе должны предсказать **одни и те же строки** одной выборки (в отличие от распределения трафика A/B на живых запросах, где у каждой своя подвыборка). Это делает `compare_models_on_dataset` и режим `--compare-models`:

```powershell
# На всём локальном holdout test.csv (6000 строк):
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --compare-models gradient_boosting,onnx

# На собственном размеченном CSV:
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --compare-models gradient_boosting,onnx --eval-path путь\labeled_eval.csv
```

Результаты сохраняются в `reports\monitoring\`:
- `ab_comparison.json` — полный отчёт: размер выборки, доля позитивов, метрики каждой модели, её порог и средняя вероятность, разности `b_minus_a` (например `onnx - gradient_boosting`) по всем 6 общим метрикам, поле `better_by_roc_auc` и явная пометка, что production автоматически не переключается;
- `ab_comparison.csv` — таблица метрик в две строки (по строке на модель) для таблиц/Excel;
- `quality_summary.json` и `quality_history.jsonl` — также обновляются в формате `by_model_variant`, чтобы те же общие метрики появились в Grafana.

Опционально можно залогировать run в существующий локальный MLflow (`mlflow.db`, отдельный эксперимент `Model_Monitoring`, не смешивая с обучающими runs `Credit_Default_Prediction`):

```powershell
.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py --compare-models gradient_boosting,onnx --log-mlflow

# Посмотреть результат в UI MLflow (по умолчанию порт 5000):
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Откройте `http://127.0.0.1:5000` -> эксперимент `Model_Monitoring`.

Фактический результат реального прогона на полном `data\processed\test.csv` (6000 строк, доля дефолта `0.2212`), совпадающий с отчётами этапа 1 до 4 знаков:

| Модель | ROC-AUC | Precision | Recall | F1 | Accuracy | Balanced Accuracy | Порог |
|---|---|---|---|---|---|---|---|
| Gradient Boosting (A) | 0.7798 | 0.4596 | 0.6255 | 0.5298 | 0.7545 | 0.7083 | 0.5 |
| ONNX MLP FP32 (B) | 0.7742 | 0.5519 | 0.5124 | 0.5315 | 0.8002 | 0.6972 | 0.6238 |

Модели различаются из-за разных порогов решения: у ONNX выше Precision, Accuracy и F1 на ~0.0016, а у GB выше ROC-AUC на ~0.0056 и заметно выше Recall (`0.6255` против `0.5124`). Для защиты это удобный пример: «победа» зависит от того, что нам важнее — ловить больше дефолтов (Recall) или реже ошибаться лишним отказом (Precision). Поэтому production по одному числу не переключается.

На двух независимых половинах `test.csv` (3000/3000) для GB baseline ROC-AUC равен `0.7910`, current — `0.7687` (дельта `-0.0223`), дельта F1 равна `-0.0168`. При пороге `0.05` деградация не фиксируется (`performance_degradation_detected = false`). Если запустить тот же срез с более строгим `--drop-threshold 0.01`, падение превысит заданный порог и флаг станет `true`: меняется только явно заданный нами порог чувствительности, сами данные те же.

## 7. Интеграция с Prometheus и Grafana (этап 5)

### 7.1. Что НЕ менялось

- Существующие метрики этапа 5 (`http_requests_total`, `http_request_duration_seconds`, `ml_predictions_total` без labels, `ml_inference_duration_seconds`) сохранили имена, labels и смысл — старые тесты `tests/test_observability.py` и панели `application.json` продолжают работать.
- `observability/prometheus/prometheus.yml` не менялся: Prometheus как скрейпил `backend:8000/metrics` каждые 15 с, так и скрейпит.
- Существующие файлы дашбордов `application.json`, `infrastructure.json` и `alerts.yml` (5 правил) не изменялись.
- Alloy и Loki конфигурация не менялась. Признаки клиента и содержимое inference-лога в stdout-логи не выводятся (в Loki попадают только те же HTTP JSON-логи, что и на этапе 5, с дополнительным опциональным полем `model_variant` внутри JSON, но не как label Loki).

### 7.2. Новые метрики backend

Определены в `src/pd_model/monitoring/prometheus_metrics.py`:

| Метрика | Тип | Labels | Источник / когда публикуется |
|---|---|---|---|
| `ml_predictions_by_model_total` | Counter | `model_variant`, `model_version` | Каждое успешное предсказание `/predict` (и при `AB_TEST_ENABLED=false` тоже, с фактически использованной моделью) |
| `pd_data_drift_detected` | Gauge | нет | `0` или `1` из последнего `drift_summary.json` |
| `pd_data_drift_share` | Gauge | нет | `drift_share` из последнего `drift_summary.json` |
| `pd_prediction_drift_detected` | Gauge | нет | `0` или `1` из последнего `drift_summary.json` |
| `pd_drift_report_timestamp_seconds` | Gauge | нет | Unix-время `generated_at_unix` последнего drift summary (`0`, если файла отчёта ещё нет) |
| `pd_model_labels_available` | Gauge | нет | `1`, если в `quality_summary.json` есть истинные метки; иначе `0` |
| `pd_model_quality_metric` | Gauge | `model_variant`, `metric_name`, `period` | Значения метрик качества из `quality_summary.json`. Публикуются **только при** `labels_available = true` |
| `pd_model_performance_decay_detected` | Gauge | `model_variant` | Флаг деградации `0`/`1` — публикуется **только при** `labels_available = true` и определённом флаге (`not None`) |
| `pd_quality_report_timestamp_seconds` | Gauge | нет | Unix-время последнего quality summary (`0`, если файла нет) |

Как это работает внутри:
- При каждом scrape `/metrics` вызывается `update_monitoring_gauges()` — читается только два маленьких JSON (`drift_summary.json` и `quality_summary.json`), никакого Evidently и никакого инференса.
- Перед обновлением метрик качества `MODEL_QUALITY.clear()` и `MODEL_PERFORMANCE_DECAY.clear()` очищают старые наборы labels. Если раньше был отчёт с метками, а новый запуск сделан без меток, старые метрики качества исчезают из экспорта и не висят фантомными числами.
- Если `drift_summary.json` отсутствует, drift-флаги равны `0`, но `pd_drift_report_timestamp_seconds = 0` явно показывает, что отчёта ещё не было (всегда проверяйте timestamp!). Если JSON повреждён (например, прочитан в микросекунду перезаписи), скрейп `/metrics` не падает, а drift-gauge сохраняет предыдущее корректное значение.

### 7.3. Связь хостовых скриптов с контейнером backend

В `docker-compose.yml` у `backend` добавлен bind mount:

```yaml
volumes:
  - ./reports/monitoring:/app/reports/monitoring
```

Благодаря этому:
- вы запускаете `.\.venv-monitoring\Scripts\python.exe scripts\run_drift_monitoring.py` или `.\.venv\Scripts\python.exe scripts\run_quality_monitoring.py` **на Windows-хосте** в своих venv (где правильные версии pandas и mlflow);
- файлы попадают в `./reports/monitoring` на хосте -> тут же видны внутри контейнера по пути `/app/reports/monitoring`;
- контейнерный backend при следующем scrape Prometheus (до 15–30 с) обновляет gauges на `/metrics`.

Если backend запущен прямо на хосте через `uvicorn`, mount не нужен — он читает ту же папку `reports/monitoring` напрямую.

Полезные PromQL запросы (в Grafana Explore или Prometheus `http://localhost:9090`):

```promql
# Доля трафика по вариантам за последние 5 минут (0..1)
sum by (model_variant) (rate(ml_predictions_by_model_total[5m])) / sum(rate(ml_predictions_by_model_total[5m]))

# Сколько часов назад обновлялся drift summary (проверка свежести батч-отчёта)
(time() - pd_drift_report_timestamp_seconds) / 3600

# Часы с момента последнего отчёта качества (когда отчёт существует)
(time() - pd_quality_report_timestamp_seconds) / 3600
```

### 7.4. Дашборд Grafana этапа 6

Файл `observability/grafana/dashboards/model_monitoring.json` добавлен в существующую папку, которую обслуживает `dashboards.yml`. При запуске стека он автоматически появляется в Grafana:

- URL: `http://localhost:3000/d/pd-model-monitoring`
- Название: **PD Default - Model Monitoring** (в папке `pd-default`).

На нём 7 простых панелей без дополнительных плагинов:
1. Data Drift (последний batch-отчёт);
2. Доля дрейфующих признаков;
3. Prediction Drift (последний batch-отчёт);
4. Скорость предсказаний по `model_variant` и `model_version` (видно распределение A/B трафика и версии файлов моделей);
5. Метрики качества `pd_model_quality_metric` (пустой график до размеченной оценки — норма, а не нулевые значения);
6. Флаг доступности истинных меток `pd_model_labels_available`;
7. Текстовая подсказка о происхождении данных и offline-природе отчётов.

Новые alert rules в `alerts.yml` не добавлялись намеренно: по умолчанию drift-summary пишется offline-скриптом (например, по `test.csv`), и алерт «дрейф есть» на заранее известном offline-эксперименте создавал бы ложное ощущение production-инцидента. Когда скрипт запускается периодически по реальному локальному inference-логу (`--repeat-seconds` + `--inference-log`), для мониторинга доступны готовые gauges и PromQL выше.

Проверка запуска стека (при запущенном Docker Desktop):

```powershell
docker compose -f docker-compose.yml config -q
docker compose -f docker-compose.yml -f docker-compose.observability.yml config -q
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d --build
Invoke-RestMethod http://127.0.0.1:8000/metrics | Select-String "pd_data_drift|pd_model_labels|ml_predictions_by_model"
```

## 8. Безопасность, зависимости и CI

Что сделано и почему:
- `evidently` **не добавлен** в `requirements-api.txt` и `requirements-ci.txt`. Следовательно:
  - backend Docker-образ не раздувается на `litestar`, `statsmodels`, `nltk`, `plotly` и др. (~23 новых пакета) и не тащит их в runtime;
  - `pip-audit -r requirements-api.txt` в job `security` получает ровно тот же вход и те же 4 точечных `--ignore-vuln` для `orjson` (`PYSEC-2026-4403`–`4406`), что и раньше. Исключения **не добавлялись** и **не ослаблялись**, `.trivyignore.yaml` не менялся;
  - Trivy image scan backend-образа не видит пакетов Evidently.
- **Что реально сканирует Trivy fs в текущем CI** (проверено локальным запуском `trivy 0.77.0` с CI-переменными `TRIVY_*` и разбором JSON-отчёта): pip-анализатор Trivy по умолчанию ищет файлы с именем `requirements.txt` и **не подхватывает** `requirements-api.txt`, `requirements-ci.txt` и `requirements-monitoring.txt` (в JSON-отчёте среди `Results` нет ни одного корневого `requirements-*.txt`). Именно поэтому в этапе 4 Python-зависимости backend проверяются отдельным шагом `pip-audit -r requirements-api.txt`, а `skip-files: requirements.txt` в Trivy относится к legacy freeze. Поэтому новый файл `requirements-monitoring.txt` не добавляет пакетов в область Trivy fs.
- Сам **Trivy fs** (`vuln,secret,misconfig`, `severity: HIGH,CRITICAL`, `ignore-unfixed: true`, `trivyignores: .trivyignore.yaml`, `exit-code: 1`) локально прогнан полностью и завершился с кодом `0`: **0 уязвимостей, 0 секретов, 0 misconfigurations** (при локальном прогоне через `--skip-dirs` исключались только `.venv`, `.venv-monitoring` и `.pytest_cache` — локальные каталоги, которых нет в чистом checkout в CI; без их исключения скан упирался в 5-минутный таймаут обхода `.venv`). Дополнительно содержимое `requirements-monitoring.txt` проверено самим Trivy vuln (копия под именем `requirements.txt` во временной папке, чтобы сработал дефолтный паттерн): Trivy распознал все 9 прямых пакетов (`evidently==0.7.23`, `pandas==2.3.3`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `onnxruntime==1.26.0`, `wrapt==2.5.2`, `pytest==9.2.0`) и нашёл **0 уязвимостей HIGH/CRITICAL** (exit code `0`).
- Все прямые зависимости в `requirements-monitoring.txt` закреплены точными версиями `==` для воспроизводимости установки.
- Проверки локально дали следующие результаты:
  - `bandit -r src` (`bandit==1.9.4`, как в CI) — `No issues identified` (exit 0).
  - `pip-audit -r requirements-api.txt` с точными CI `--ignore-vuln` — `No known vulnerabilities found` (exit 0).
  - Дополнительно вручную запущенный `pip-audit -r requirements-monitoring.txt` (проверяет и транзитивные зависимости файла) — `No known vulnerabilities found` (exit 0). В штатный CI-шаг этот вызов не добавлен, чтобы не менять объём и время security job без необходимости.
  - OSV API по всем установленным в `.venv-monitoring` пакетам (85 дистрибутивов) — 0 известных уязвимостей на момент проверки.
  - `pip check` в `.venv-monitoring` — `No broken requirements found`.
  - `trivy image` `0.77.0` с параметрами CI (`scanners=vuln`, `HIGH,CRITICAL`, `ignore-unfixed=true`, `.trivyignore.yaml`, `exit-code=1`) по итоговому `pd-default-backend:latest` — `0` уязвимостей и exit `0` (в образе нет Evidently). Без `ignore-unfixed` и без `.trivyignore.yaml` сырых HIGH/CRITICAL было `57`: `53` неисправленных пакета Debian и `3` неисправленных `orjson` (их и убирает `ignore-unfixed`) плюс `1` `setuptools 70.3.0` (`CVE-2025-47273`, закрыт прежним `.trivyignore.yaml`). Никаких новых исключений не добавлено.
  - Живой стек Docker Compose после финальной пересборки: 8 контейнеров запущены (`restarts=0`), smoke backend и frontend прошли, в Prometheus все 7 targets `UP`, в Grafana автоматически поднялись 3 дашборда (у дашборда этапа 6 — 7 панелей, 6 PromQL-панелей возвращают данные через `/api/ds/query`), 5 алертов этапа 5 в `health=ok`, Loki получает JSON-логи без признаков, `request_key` и секрета.
- Ограничение безопасности, которое нужно знать: текущий CI-шаг `pip-audit` проверяет **только** `requirements-api.txt`. Транзитивные зависимости `requirements-ci.txt` (как и существующие там `great-expectations`, `black`) и `requirements-monitoring.txt` штатным шагом `pip-audit` в CI не проверяются, а дефолтный Trivy fs не матчит имена `requirements-*.txt`. Мы не меняли это поведение и не скрываем его; для проверки этапа мы вручную прогнали `pip-audit` и по `requirements-monitoring.txt` (тоже `0` уязвимостей). Для строгой фиксации транзитивных версий мониторинга при желании можно дополнительно сохранить `pip freeze` проверенного окружения (основные прямые версии уже закреплены в `requirements-monitoring.txt`).
- В CI (`.github/workflows/build-and-test.yml`) добавлено:
  - `requirements-monitoring.txt` в `cache-dependency-path`;
  - шаг `Run Evidently tests in isolated environment` в job `test` после основного `python -m pytest -q`: создаёт `.venv-monitoring`, ставит `requirements-monitoring.txt` и `pip install -e . --no-deps` и запускает `tests/test_drift_evidently.py` в этом окружении. В основном окружении (где Evidently не установлен) эти 5 тестов штатно помечаются как skipped через `importorskip`, а в отдельном окружении реально выполняются (не пропускаются). В `security` job шаги и порядок `build -> test -> security` не менялись.
- В `.github/workflows/ci.yml` в списки веток `push` и `pull_request` добавлена `feature/stage-6-model-monitoring`.

## 9. Ограничения локальной реализации и переход на production

Честные ограничения текущего решения:

1. **Нет реального облачного production-трафика.** Проект работает локально (и в локальном Docker Desktop). Offline holdout на `test.csv` явно помечен `offline_holdout_evaluation` — это проверка конвейера и базовой стабильности распределений на реальных размеченных данных, а не онлайн-мониторинг боевых клиентов.
2. **Нет временной шкалы в датасете.** UCI Default of Credit Card Clients — срез одного месяца без даты выдачи/наблюдения дефолта. Разбиение `test.csv` пополам даёт случайные, а не временные окна. Для настоящего мониторинга во времени нужны регулярные выгрузки будущих месяцев (`--reference-path` / `--current-path` или свежий inference-лог + свежие метки).
3. **Отложенность и отсутствие меток.** Истинный дефолт `default.payment.next.month` известен только спустя месяц (а в реальном кредитовании часто с задержкой 30+ дней). Пока меток нет, качество и Concept Drift принципиально не вычислить напрямую — отсюда статус `not_assessed` вместо выдуманных цифр. Нужна внешняя система доставки истинных исходов по `request_id` (CRM/хранилище витрин).
4. **JSONL-файл остаётся локальным журналом одного процесса.** Размер ограничен ротацией (`50` МБ + один файл `.1`), а HMAC и выключенные признаки уменьшают утечку данных. Но:
   - `threading.Lock` работает только внутри одного процесса `uvicorn` — несколько воркеров или подов будут писать в разные файлы (либо мешать друг другу на общем диске);
   - общего сетевого хранилища между репликами Kubernetes нет, TTL по времени нет — файл старше последних двух ротаций перезаписывается только по размеру, а не по расписанию очистки;
   - `request_key` псевдонимен, но не анонимен: человек с доступом к секрету `MONITORING_LOG_SECRET_KEY` при предсказуемых ID способен перебрать соответствия. Поэтому секрет не должен лежать рядом с файлом лога или в Git.
5. **Липкость по `request_id`, а не по пользователю.** По требованию этапа выбор варианта стабилен при одинаковом `request_id`. Но если один и тот же клиент приходит с **разными** `request_id` (например, повторная заявка через день), он может попасть в другую вариантную группу — между запросами одного клиента стабильности не будет. В боевом A/B обычно хэшируют псевдонимный ключ клиента/договора (с солью) и проверяют, что клиент не попал одновременно в обе группы по бизнес-сущностям. Также важно, чтобы клиенты/шлюз передавали уникальный `request_id` (если все будут слать один и тот же ID, 100% трафика пойдёт в один вариант).
6. **Нет статистической значимости и доверительных интервалов.** Сравнение метрик A/B и дельт качества точечное: на маленьких выборках разница ROC-AUC в `0.005` может быть просто шумом. Скрипт ничего не переключает автоматически; решение о внедрении B должно приниматься человеком после накопления достаточного объёма размеченных наблюдений и проверки статистической значимости.
7. **Разные пороги классификации моделей.** GB (`0.5`) и ONNX (`0.6238`) используют штатные для себя пороги. Это честно для сравнения «как модель работает в проде сейчас», но метрики Precision/Recall/F1 отражают и различие архитектуры, и различие порогов. Для чистого сравнения архитектур при равном Recall/F1 можно отдельно пересчитать метрики при едином или калиброванном пороге (в текущую задачу не добавлялось, чтобы не менять поведение production-инференса).
8. **Пакетные gauges показывают последний запуск.** `pd_data_drift_detected` и метрики качества в Prometheus — снимок последнего файла summary, а не скользящее окно самого Prometheus. Поэтому обязательно смотреть `pd_drift_report_timestamp_seconds` / `pd_quality_report_timestamp_seconds` (или строить алерт на отсутствие свежего отчёта), чтобы не принять старый результат за сегодняшний.
9. **Локальные метрики качества модели вероятности vs базовый уровень.** GB обучалась с весами классов (`class_weight='balanced'`), поэтому средняя предсказанная вероятность (`~0.426`) выше наблюдаемой доли дефолта (`~0.221`). ROC-AUC от этого не страдает, но перед использованием вероятности как точного кредитного PD в экономической логике нужна калибровка вероятностей (отдельная задача, выходит за рамки этапа 6).

### Что нужно для настоящего production-запуска

Решение спроектировано так, чтобы перенос на managed ML-платформу (например, Google Cloud Vertex AI, без выполнения здесь реальных деплоев) менял транспорт и хранилище, но не смысл проверок:

1. **Model Registry и версии моделей:** зарегистрировать GB (через Custom sklearn/pipeline serving container или упаковку препроцессора) и ONNX/MLP (ONNX/Custom container или Vertex AI PyTorch/ONNX serving) в **Vertex AI Model Registry** с неизменяемыми version IDs и тегами. Наши `model_variant` / `model_version` (sha256 артефакта) напрямую отображаются на registry model + version; локальный `MODEL_ARTIFACTS` заменяется ссылками на версии реестра.
2. **Разделение трафика A/B и стабильная маршрутизация:** вместо локального чтения `AB_*` env использовать **Traffic Split на Vertex AI Endpoint** (поддерживает деление трафика между моделями, например 90/10 или 50/50, и липкость маршрутизации по параметрам запроса у managed endpoints) либо API Gateway / Envoy / Istio / Cloud Service Mesh перед GKE с consistent-hash балансировкой по псевдонимному ключу субъекта (не просто `request_id`, если нужна сквозная липкость клиента). Вместо ручного переключения env — управляемый rollout (canary/traffic split через CI/CD с ручным approval gate) и мгновенный rollback доли трафика в `0`.
3. **Логирование предсказаний:** вместо локального JSONL включить **Vertex AI Prediction Logging** в BigQuery (или писать structured events в Pub/Sub -> BigQuery / Cloud Logging с последующей выгрузкой), где хранятся `request_id`, timestamp, model version, вероятность и input-инстанс с учётом политики приватности (шифрование, ограничение доступа IAM, срок хранения, маскирование чувствительных полей). Это снимает проблему многопроцессной записи, нескольких подов и отсутствия ротации.
4. **Сбор и соединение истинных меток:** поток или ежедневный batch из витрины кредитного портфеля, где по `request_id` (или ключу заявки) к исходу подтягиваются метки, дозревшие через расчётный горизонт (например, 30 дней), с проверкой дубликатов `request_id` и контролем доли размеченных прогнозов (label coverage). Задержку появления меток учитывать в алертах.
5. **Планировщик батч-мониторинга:** вместо локального `--repeat-seconds` или Windows Task Scheduler — **Cloud Scheduler + Cloud Run Jobs** (или **Vertex AI Pipelines**) с расписанием, запускающие те же функции `run_data_drift_report`, `run_prediction_drift_report`, `evaluate_quality_change` на окнах из BigQuery. Версию окружения мониторинга (`pandas<3` до выхода совместимой версии Evidently) закрепить в собственном container image мониторинга, отдельном от backend API. Сравнивать не `train.csv` с `test.csv` вечно, а скользящее эталонное окно (reference) с последним временным окном (current) заданного размера и минимального числа наблюдений/меток.
6. **Метрики и алерты:** писать результаты в Cloud Monitoring (Managed Service for Prometheus / Cloud Monitoring custom metrics) или продолжать складывать сводные summary в место, откуда экспортеры публикуют gauges (вместо локального bind mount — GCS / Cloud SQL / Redis с ограничением доступа). Добавить алерты на:
   - срабатывание data/prediction drift в онлайн-окне (с `for`, чтобы не будить от одиночного шума);
   - деградацию `roc_auc`/`f1` сверх согласованного порога **только при** `labels_available == 1` и достаточном размере окна;
   - устаревание мониторинга (`time() - report_timestamp > max_age`) и отсутствие свежих меток (`pd_model_labels_available == 0` дольше ожидаемого лага разметки);
   - долю ошибок варианта B (HTTP 5xx по конкретной модели) в трафике endpoint.
7. **MLflow / управление экспериментом:** существующий MLflow Tracking (`Model_Monitoring`) можно заменить на managed MLflow / Vertex AI Experiments с общим tracking URI для хранения сравнений, метрик и артефактов отчётов; решение о смене production-модели оформлять через Model Registry alias/stage + ручной approval в CI/CD, а не автоматический редеплой по флагу в JSON.
