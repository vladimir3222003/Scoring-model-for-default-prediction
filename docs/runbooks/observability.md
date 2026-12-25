# Runbook: локальный observability stack (этап 5)

Документ описывает запуск, диагностику и реагирование на инциденты локального стека мониторинга `pd-default-pipeline` на Windows 10/11 с Docker Desktop (Linux containers / WSL2). Все команды даны для PowerShell и предполагают, что текущая папка — корень репозитория.

Во всех командах используется объединённый запуск двух файлов:

```powershell
Set-Location "C:\Users\HP\Projects\Default credit prediction\pd-default-pipeline"
```

- `docker-compose.yml` — существующие `backend` и `frontend` (не дублируются и не меняются по портам);
- `docker-compose.observability.yml` — добавляет `prometheus`, `grafana`, `loki`, `alloy`, `cadvisor`, `node-exporter` и передаёт backend переменную `SERVICE_NAME=pd-default-backend`.

Внешние зависимости (Promtail, Grafana Cloud, Slack, Telegram, SMTP, GCP, GKE) не используются.

---

## 1. Архитектура мониторинга

```text
Клиент / smoke-тесты
      |
      v
frontend (Nginx, :8080) ---> backend (FastAPI, :8000)
                                 |-- HTTP /metrics --------------------------> Prometheus (:9090)
                                 |     targets: backend, cadvisor,              ^           |
                                 |     node-exporter, prometheus,               |           | PromQL
                                 |     grafana, loki, alloy                     |           v
                                 |                                             |      Grafana Alerting
                                 |-- stdout (JSON-логи)                         |           |
                                            |                                  |           |
Docker Engine (чтение логов через Docker API)                                   |           |
      ^                                                                         |           |
      |-- Grafana Alloy (:12345) --Loki Push API--> Loki (:3100) --LogQL---------> Grafana (:3000)
```

- **Метрики приложения** собираются пакетом `prometheus-client==0.27.0` в `src/pd_model/api/app.py` и отдаются на `/metrics` (endpoint не указан в OpenAPI-схеме `/docs`, но доступен по HTTP).
- **Метрики инфраструктуры**: cAdvisor читает метрики Docker-контейнеров; node-exporter читает `/proc`, `/sys` и rootfs Linux VM.
- **Логи**: backend пишет JSON в stdout. Стандартный Docker logging driver (`json-file`) остаётся без изменений, поэтому `docker logs` и `docker compose logs` продолжают работать. Alloy через Docker socket (`/var/run/docker.sock`) читает логи **только** контейнеров текущего Compose-проекта с label сервиса `backend`, отправляет их в Loki по HTTP (`http://loki:3100/loki/api/v1/push`). Promtail не используется (EOL 2 марта 2026).
- **Дашборды и правила алертинга**: провизионируются Grafana из файлов (`observability/grafana/`) автоматически при старте — ручное создание панелей и правил в UI не нужно.

### Метрики приложения и типы

| Метрика | Тип | Labels | Что измеряет |
|---|---|---|---|
| `http_requests_total` | Counter | `method`, `path`, `status` | Количество HTTP-запросов; `status` позволяет считать 2xx/4xx/5xx и ошибки |
| `http_request_duration_seconds` | Histogram | `method`, `path` | Время обработки HTTP-запроса, секунды; из buckets считается p95 |
| `ml_predictions_total` | Counter | нет | Количество успешно выполненных ML-предсказаний |
| `ml_inference_duration_seconds` | Histogram | нет | Время вызова `predict_default` (подготовка признаков + модель), секунды |
| `up{job="backend"}` | Gauge (создаёт Prometheus) | стандартные labels target | Доступность backend для scrape: `1` = UP, `0` = DOWN |

Дополнительно `prometheus-client` отдаёт стандартные низкокардинальные метрики процесса (`process_resident_memory_bytes`, `process_cpu_seconds_total` и др.) и Python GC.

### Защита от высокой кардинальности и утечек данных

- В `path` записывается **шаблон маршрута** (`/predict`, `/health`, `/`, а для встроенных `/openapi.json`, `/docs`, `/redoc` — их статический путь). Для несуществующих URL всегда ставится фиксированное значение `unmatched`, а не сырой URL — случайные 404 не создают бесконечно новых time series.
- `method` ограничен стандартным набором HTTP-методов (остальные сводятся к `OTHER`), `status` — числовым кодам ответа.
- В labels не попадают IP, `user_id`, query string, параметры клиента и тело заявки.
- Сам `/metrics` исключён из HTTP-метрик и логов запросов, чтобы scrape Prometheus каждые 15 с не искажал статистику и графики.
- В логи не пишутся поля входной заявки (`LIMIT_BAL`, `BILL_AMT*` и др.), содержимое `ClientData`, вероятность дефолта, IP и query string.

---

## 2. Как запустить observability stack

### Предварительные условия и порты

1. Docker Desktop запущен в режиме Linux containers. Проверка:

   ```powershell
   docker version --format "Client={{.Client.Version}} Server={{.Server.Version}} OS={{.Server.Os}}"
   docker compose version
   ```

2. Свободны порты на локальной машине: `8000` (backend), `8080` (frontend), `3000` (Grafana), `3100` (Loki), `9090` (Prometheus), `8081` (cAdvisor на хосте; внутри сети контейнер слушает `8080`), `9100` (node-exporter), `12345` (Alloy UI).

   Проверка занятых портов:

   ```powershell
   Get-NetTCPConnection -State Listen | Where-Object { $_.LocalPort -in @(3000, 3100, 8000, 8080, 8081, 9090, 9100, 12345) } |
       Select-Object LocalAddress, LocalPort, OwningProcess | Sort-Object LocalPort -Unique
   ```

   Если порт занят чужим процессом или контейнером, **не удаляйте и не останавливайте чужой контейнер** — сначала разберитесь, какой сервис занимает порт, и при необходимости измените левую (host) часть `ports` в соответствующем Compose-файле. Порт `5000` этим проектом не используется (может быть занят MLflow или другим вашим проектом — стеку это не мешает).

### Запуск

```powershell
# Проверка синтаксиса обычного запуска и объединённого запуска
docker compose -f docker-compose.yml config -q
docker compose -f docker-compose.yml -f docker-compose.observability.yml config -q

# Сборка образов приложения (обязательно после изменения requirements-api.txt или кода)
docker compose -f docker-compose.yml -f docker-compose.observability.yml build

# Запуск приложения и observability stack
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d

# Состояние контейнеров
docker compose -f docker-compose.yml -f docker-compose.observability.yml ps
```

Особенности первого старта на Docker Desktop:

- Grafana при первом запуске выполняет миграции SQLite — до открытия HTTP-сервера может пройти около 1–1.5 минуты. Пока `STATUS` не стал `healthy`, повторяйте проверку `ps`, не перезапуская контейнер.
- Loki обычно готов через 10–20 с (`/ready` возвращает `ready`).
- Alloy обнаруживает новые контейнеры раз в `15s` (`discovery.docker`). При первом обнаружении контейнера он читает его логи с начала (`positions` ещё нет в volume `alloy-data`).
- Модель ML загружается лениво при первом вызове `predict_default`. Первый `/predict` сразу после пересоздания контейнера на нагруженном Windows-хосте может занять ~10 с (прогретые запросы — десятки/сотни мс). Если штатный smoke-скрипт поймал холодный старт на границе своего timeout 10 с, дождитесь `healthy` и повторите его один раз — не меняйте пороги тестов:

  ```powershell
  .\.venv\Scripts\python.exe scripts/smoke_test_api.py http://127.0.0.1:8000
  .\.venv\Scripts\python.exe scripts/smoke_test_api.py http://127.0.0.1:8080 --frontend
  ```

- Если Compose-проект запускается нестандартным именем, Alloy должен знать то же имя (он фильтрует контейнеры по Docker label `com.docker.compose.project`). Стандартный проект называется `pd-default-pipeline` и работает без дополнительных переменных. Для собственного имени задайте переменную окружения **перед** командой Compose, тогда она совпадёт и у Compose, и внутри Alloy:

  ```powershell
  $env:COMPOSE_PROJECT_NAME = "pd-default-pipeline"
  docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d
  ```

### Остановка и сохранность данных

Остановить сервисы без удаления контейнеров и volumes:

```powershell
docker compose -f docker-compose.yml -f docker-compose.observability.yml stop
```

Удалить только контейнеры и сеть этого Compose-проекта (без удаления named volumes):

```powershell
docker compose -f docker-compose.yml -f docker-compose.observability.yml down
```

**Никогда не добавляйте флаг `-v` к `down` и не запускайте очистку Docker (`prune`)**: флаг `-v` удалит named volumes с историей метрик Prometheus, логов Loki и базой Grafana. Не трогайте сторонние контейнеры машины (например, контейнеры других проектов или старый `pd-default-container`).

Для запуска **только приложения без мониторинга** (как в этапе 3) используйте основной файл:

```powershell
docker compose -f docker-compose.yml up -d
```

Основной `docker-compose.yml` не изменён; добавление `-f docker-compose.observability.yml` полностью опционально.

### Named volumes (создаются Compose с префиксом проекта)

| Volume (при проекте `pd-default-pipeline`) | Содержимое | Срок хранения |
|---|---|---|
| `pd-default-pipeline_prometheus-data` | TSDB метрик Prometheus | `7d` (`--storage.tsdb.retention.time=7d`) |
| `pd-default-pipeline_loki-data` | Чанки и индексы логов Loki, рабочие каталоги compactor | `168h` (7 дней, retention включён в compactor) |
| `pd-default-pipeline_grafana-data` | SQLite БД Grafana, настройки, история состояний алертов и аннотации | Постоянно, пока volume существует |
| `pd-default-pipeline_alloy-data` | Позиции прочитанных логов Docker (`positions`), чтобы не перечитывать логи после рестарта Alloy | Постоянно, пока volume существует |

Все опубликованные порты компонентов мониторинга привязаны к `127.0.0.1` — они доступны только с этого компьютера, не из LAN. Порты `backend` и `frontend` остаются как в основном Compose этапа 3 (`8000` и `8080`).

---

## 3. Адреса сервисов и доступ

| Компонент | Адрес | Назначение / проверка |
|---|---|---|
| Backend API | http://localhost:8000 | `/health`, `/docs`, `/openapi.json`, `/predict` |
| Метрики backend | http://localhost:8000/metrics | Prometheus text format (`prometheus-client`) |
| Frontend | http://localhost:8080 | HTML-форма и Nginx proxy к backend |
| Prometheus | http://localhost:9090 | UI запросов PromQL; `/-/healthy` |
| Prometheus Targets | http://localhost:9090/targets | Статус `UP`/`DOWN` каждого scrape target |
| Grafana | http://localhost:3000 | UI, дашборды, Explore, Alerting; `/api/health` |
| Grafana: дашборды | http://localhost:3000/d/pd-application и http://localhost:3000/d/pd-infrastructure | Папка `pd-default` в списке Dashboards |
| Grafana: Explore | http://localhost:3000/explore | Выбор datasource `Loki` для LogQL или `Prometheus` для PromQL |
| Grafana: Alert rules | http://localhost:3000/alerting/list | Папка `pd-default-alerts` |
| Loki API | http://localhost:3100 | `/ready`, `/metrics`, `/loki/api/v1/labels`. Встроенного UI у Loki нет — логи смотрятся через Grafana Explore |
| cAdvisor | http://localhost:8081 | Веб-UI метрик контейнеров и `/metrics` (на хосте порт `8081`, чтобы не конфликтовать с frontend на `8080`) |
| node-exporter | http://localhost:9100/metrics | Метрики **Linux VM (WSL2)**, не Windows-хоста |
| Grafana Alloy UI | http://localhost:12345 | Граф компонентов Alloy, debug-информация `loki.source.docker` и `discovery.relabel` |
| Alloy readiness | http://localhost:12345/-/ready | HTTP 200 и текст `Alloy is ready.` |

### Вход в Grafana

По умолчанию для локального стека:

- пользователь: `admin`
- пароль: `admin`

Пароль и пользователь не зашиты как секреты в репозиторий — значения задаются через переменные окружения с локальным значением по умолчанию (`docker-compose.observability.yml`, `GF_SECURITY_ADMIN_USER` / `GF_SECURITY_ADMIN_PASSWORD`). Чтобы задать свой локальный пароль **до первого запуска** (или изменить его через сброс/пересоздание БД — при смене env для уже существующей БД Grafana не всегда перезаписывает пароль существующего admin):

```powershell
$env:GRAFANA_ADMIN_USER = "admin"
$env:GRAFANA_ADMIN_PASSWORD = "ваш-локальный-пароль"
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d grafana
```

Для нового named volume `grafana-data` заданный при первом старте пароль применяется сразу. Для проверок API ниже используется пара `admin:admin` по умолчанию — при смене пароля подставьте свой в строку `$pair`.

Автоматические обновления и preinstall-плагины Grafana отключены через `GF_ANALYTICS_*` и `GF_PLUGINS_PREINSTALL_DISABLED=true`, чтобы локальный стек не скачивал внешние плагины и не отправлял телеметрию. В логах Grafana при старте может встречаться одно предупреждение `resource-client-auth-interceptor` — это внутреннее информационное предупреждение Grafana 12, оно не мешает provisioning.

---

## 4. Как проверить состояние сервисов

### Состояние контейнеров и health endpoints

```powershell
docker compose -f docker-compose.yml -f docker-compose.observability.yml ps

$backendHealth = Invoke-RestMethod http://localhost:8000/health
$backendHealth.status   # ожидается: healthy

$grafanaHealth = Invoke-RestMethod http://localhost:3000/api/health
$grafanaHealth.database # ожидается: ok

$promCode = (Invoke-WebRequest -UseBasicParsing http://localhost:9090/-/healthy).StatusCode
$lokiReady = (Invoke-WebRequest -UseBasicParsing http://localhost:3100/ready).Content
$alloyCode = (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:12345/-/ready).StatusCode

"prometheus HTTP: $promCode"      # ожидается: 200
"loki ready: $($lokiReady.Trim())" # ожидается: ready
"alloy HTTP: $alloyCode"          # ожидается: 200
```

Все четыре значения (HTTP 200 у Prometheus/Alloy, `ready` у Loki, `healthy`/`ok` у backend/Grafana) проверяются без сторонних утилит на хосте — `curl.exe` тоже можно использовать, но `-UseBasicParsing` работает и в Windows PowerShell 5.1 без зависимости от IE.

### Проверка targets в Prometheus

Все 7 целей должны иметь `health = up` и пустой `lastError`:

```powershell
$targets = (Invoke-RestMethod 'http://localhost:9090/api/v1/targets?state=active').data.activeTargets
$targets | Select-Object @{Name='job';Expression={$_.labels.job}}, health, lastError | Format-Table -AutoSize
$targets | Group-Object { $_.labels.job } | Select-Object Name, Count | Format-Table -AutoSize
```

Ожидаемые `job`:

- `backend` (`backend:8000/metrics`) — метрики FastAPI и ML;
- `cadvisor` (`cadvisor:8080/metrics`) — метрики контейнеров;
- `node-exporter` (`node-exporter:9100/metrics`) — метрики Linux VM;
- `prometheus` (`localhost:9090/metrics`) — сам Prometheus;
- `grafana` (`grafana:3000/metrics`) — сама Grafana;
- `loki` (`loki:3100/metrics`) — сам Loki;
- `alloy` (`alloy:12345/metrics`) — сам Grafana Alloy.

Если `backend` временно `down` с ошибкой DNS `lookup backend ...` сразу после остановки контейнера — это ожидаемо: Docker DNS отдаёт имя сервиса, пока запущен хотя бы один его контейнер.

---

## 5. Как посмотреть метрики приложения

### Напрямую с backend

```powershell
$metricsText = (Invoke-WebRequest -UseBasicParsing http://localhost:8000/metrics).Content
$metricsText | Select-String -Pattern 'http_requests_total|http_request_duration_seconds_count|ml_predictions_total|ml_inference_duration_seconds_count' | Select-Object -First 20
```

### В Prometheus UI (`http://localhost:9090`)

Вставляйте выражения в поле PromQL:

```promql
# Запросов в секунду по кодам ответа (rate за 5 минут)
sum by (status) (rate(http_requests_total[5m]))

# Доля 5xx среди всех запросов (0..1)
(sum(rate(http_requests_total{status=~"5.."}[5m])) or vector(0)) / clamp_min(sum(rate(http_requests_total[5m])), 0.000001)

# Скорость 4xx и 5xx
sum by (status) (rate(http_requests_total{status=~"4..|5.."}[5m]))

# p95 времени ответа HTTP (в секундах)
histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))

# Успешные ML-предсказания: всего и в секунду
sum(ml_predictions_total)
sum(rate(ml_predictions_total[5m]))

# Время инференса: p95 и среднее
histogram_quantile(0.95, sum by (le) (rate(ml_inference_duration_seconds_bucket[5m])))
sum(rate(ml_inference_duration_seconds_sum[5m])) / clamp_min(sum(rate(ml_inference_duration_seconds_count[5m])), 0.000001)

# Доступность backend по мнению Prometheus (Gauge)
up{job="backend"}
```

Проверка `up` из PowerShell:

```powershell
$promQL = [uri]::EscapeDataString('up{job="backend"}')
$upRes = Invoke-RestMethod "http://localhost:9090/api/v1/query?query=$promQL"
[double]$upRes.data.result[0].value[1]   # ожидается 1 при работающем backend
```

Важные свойства интерпретации:

- `rate(...[5m])` и `histogram_quantile` используют окно 5 минут: после перезапуска или на пустом трафике значения p95 и ratio меняются плавно, а не мгновенно.
- Counter (`http_requests_total`, `ml_predictions_total`) хранится в памяти процесса backend и **обнуляется при перезапуске контейнера backend** — `rate()`/`increase()` Prometheus корректно обрабатывает сброс счётчика, но накопленный `sum(ml_predictions_total)` показывает количество с момента последнего старта процесса.
- `or vector(0)` заменяет пустой вектор `sum(rate(http_requests_total{status=~"5.."}[5m]))` (когда серий 5xx за окно не было) на вектор со значением `0`, чтобы при живом трафике доля 5xx вычислялась как числовой `0`, а не уходила в `NoData`. При этом `sum(rate(http_requests_total{status=~"5.."}[5m])) or vector(0)` и знаменатель имеют пустой набор меток `{}`, поэтому деление сопоставляет их корректно.
- `clamp_min(sum(rate(http_requests_total[5m])), 0.000001)` защищает знаменатель от деления на ноль (`0/0` → `NaN`) в случае полного отсутствия HTTP-трафика за окно.

### Application dashboard (`http://localhost:3000/d/pd-application`)

Панели и на какие вопросы отвечают:

1. **Backend availability** — `up{job="backend"}` с маппингом `UP`/`DOWN`.
2. **ML predictions (total)** — всего успешных предсказаний за время жизни процесса.
3. **HTTP error rate (5xx ratio)** — доля 5xx за 5 минут (`percentunit`: `0.05` = 5%).
4. **HTTP requests per second** — RPS по `status` (2xx, 4xx, 5xx на одном графике).
5. **p95 HTTP response latency** — 95-й перцентиль времени ответа в секундах.
6. **4xx and 5xx responses** — скорость ответов 4xx и 5xx по кодам (422 валидация входных данных относится к 4xx и видна здесь).
7. **ML predictions per second** — скорость успешных предсказаний.
8. **ML inference latency** — p95 и mean времени `predict_default` рядом, чтобы отличить общий рост latency от роста времени самой модели.
9. **Backend logs (ERROR and WARNING)** — Loki-логи уровней `ERROR` и `WARNING` на одной странице и с общим селектором времени с графиками выше. Если выделить область на графике 5xx (или выбрать окно времени в правом верхнем углу дашборда), в нижней панели видны именно те ошибки, которые дали всплеск метрики — так ошибки приложения сопоставляются с метриками.

### Infrastructure dashboard (`http://localhost:3000/d/pd-infrastructure`)

1. **Services availability (up)** — `up` по всем 7 targets (`1` = сервис отвечает Prometheus на `/metrics`).
2. **Container state (tracked running containers)** — значение `1` у каждого контейнера, метрики которого сейчас отдаёт cAdvisor. Исчезновение карточки контейнера означает, что контейнер остановлен и больше не экспортирует метрики (на графике с окном 5 минут старая точка может оставаться видимой до выхода из окна — смотрите последнее значение stat-панели).
3. **Container CPU usage** — потребление CPU контейнерами в ядрах CPU (`rate(container_cpu_usage_seconds_total[5m])`, значение `1` = одно полностью загруженное ядро).
4. **Container memory utilization** — working set памяти контейнеров (`container_memory_working_set_bytes`) в байтах.
5. **Container network traffic** — входящий (`receive`) и исходящий (`transmit`) сетевой трафик контейнеров в байтах/с.
6. **Linux VM CPU utilization (WSL2, not Windows host)** — доля занятого CPU **Linux VM WSL2** по `node_cpu_seconds_total`.
7. **Linux VM memory utilization (WSL2, not Windows host)** — доля занятой памяти **Linux VM WSL2** по `node_memory_*`.

Панели 6 и 7 намеренно названы `Linux VM ... (WSL2, not Windows host)`: на Docker Desktop контейнер `node-exporter` видит виртуальную Linux-машину, внутри которой работает Docker Engine, а **не** Windows-хост напрямую. Это нормальные метрики окружения контейнеров, но их нельзя выдавать за CPU/память Windows. Про то, как при необходимости добавить настоящие метрики Windows через `windows_exporter`, см. раздел 12.

---

## 6. Как искать логи

### В Grafana Explore

1. Откройте http://localhost:3000/explore (или меню **Explore** в левом столбце).
2. В выпадающем списке datasource вверху слева выберите **Loki** (uid `loki`).
3. Переключите режим запроса в **Code** (или вставьте LogQL в поле запроса) и нажмите **Run query** (`Shift+Enter`).

Полезные LogQL-запросы:

```logql
# Все логи backend (JSON и редкие не-JSON строки entrypoint)
{job="backend"}

# Только ERROR (label level выставляет Alloy из JSON-поля level)
{job="backend", level="ERROR"}

# ERROR и WARNING вместе
{job="backend", level=~"ERROR|WARNING"}

# Только INFO
{job="backend", level="INFO"}

# Только ошибки конкретного маршрута: label + текстовый/JSON фильтр
{job="backend", level="ERROR"} |= `"/predict"`

# Поиск по подстроке в тексте сообщения
{job="backend"} |= "HTTP request failed"
{job="backend"} |= "MODEL_BACKEND"

# Регулярное выражение (например, ошибки модели/файла)
{job="backend", level="ERROR"} |~ "ValueError|FileNotFoundError"

# Поиск по тексту (находит и не-JSON строки без label level, например сообщения entrypoint)
{job="backend"} |~ "ERROR|Error"

# Число ERROR за 5 минут (выражение алерта pd-backend-log-errors)
sum(count_over_time({job="backend",level="ERROR"}[5m]))
```

Почему можно фильтровать по `level="ERROR"` без просмотра всех строк:

- В `observability/alloy/config.alloy` компонент `loki.process` стадией `stage.json` извлекает поле `level` из JSON-лога, `stage.labels` превращает его в label `level`, а `stage.label_keep` оставляет только labels `job`, `container` и `level`.
- Метки логов низкой кардинальности: значение `level` принимает значения `INFO`, `WARNING`, `ERROR` (для JSON-строк backend; стандартные уровни Python), `job` всегда `backend`, `container` — имя контейнера backend (`pd-default-pipeline-backend-1`).
- Если в JSON нет поля `level` или строка не является JSON (например, диагностический `echo` entrypoint при `DVC_PULL_ON_START=true`), строка **не теряется**, а отправляется в Loki без label `level` — её видно через `{job="backend"}` и поиск `|=`.

Поля JSON-лога приложения (`pd_model.api`):

- `timestamp` — время в UTC в формате ISO 8601 (`+00:00`). На дашбордах и в Explore Grafana показывает время в выбранной для браузера таймзоне;
- `level` — `INFO`, `WARNING` или `ERROR`;
- `service` — `pd-default-backend` (переменная `SERVICE_NAME`);
- `logger` — имя Python logger (`pd_model.api`, `uvicorn`, `uvicorn.error`);
- `message` — короткое статическое описание события (`HTTP request completed`, `HTTP client error`, `HTTP request failed`);
- `method`, `path` — метод и шаблон маршрута (`/predict`, `unmatched` для несуществующих URL);
- `status_code` — HTTP-код ответа;
- `duration_ms` — длительность запроса в миллисекундах;
- для ошибок 5xx дополнительно: `error_type` (например, `ValueError`, `FileNotFoundError`) и `exception` (полный traceback без значений локальных переменных).

Политика частоты логирования:

- один завершённый запрос 2xx/3xx (кроме `/health` и `/metrics`) — одна строка `INFO`;
- ответы 4xx (например, 422 при невалидных полях заявки) — `WARNING` с `path` и `status_code` без тела запроса и без traceback;
- ответы 5xx и необработанные исключения — **одна** запись `ERROR` на запрос. Дублирующий traceback Uvicorn (`uvicorn.error`, сообщение `Exception in ASGI application`) отбрасывается фильтром `AsgiDuplicateFilter` на handler, но traceback не теряется — он уже находится в поле `exception` нашей записи вместе с `path` и `status_code`;
- стартовые сообщения Uvicorn (`Started server process`, `Application startup complete` и т.п.) тоже выводятся в JSON через настроенный handler.

### Проверка логов из PowerShell через Grafana proxy

Сниппет ниже работает и в Windows PowerShell 5.1, и в PowerShell 7+. Он ходит в Loki **через datasource Grafana**, поэтому проверяет сразу и Grafana datasource, и сам Loki:

```powershell
$pair = 'admin:admin'
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($pair))
$headers = @{ Authorization = "Basic $b64" }

$logql = [uri]::EscapeDataString('{job="backend", level="WARNING"}')
$endTime = [uri]::EscapeDataString([DateTimeOffset]::UtcNow.ToString('o'))
$startTime = [uri]::EscapeDataString([DateTimeOffset]::UtcNow.AddMinutes(-30).ToString('o'))

$lokiRes = Invoke-RestMethod -Headers $headers "http://localhost:3000/api/datasources/proxy/uid/loki/loki/api/v1/query_range?query=$logql&start=$startTime&end=$endTime&limit=50"
$lokiRes.data.result | ForEach-Object {
    $_.stream
    $_.values | Select-Object -First 3
}
```

Для прямой проверки Loki без Grafana можно заменить URL на `http://localhost:3100/loki/api/v1/query_range?...` (заголовок `Authorization` Loki при `auth_enabled: false` просто игнорирует).

### Как связать ошибки в логах с метриками

1. На Application dashboard посмотрите момент роста панели **4xx and 5xx responses** или **HTTP error rate (5xx ratio)**.
2. Выберите в правом верхнем углу дашборда окно времени вокруг этого всплеска (например, `Last 15 minutes` или `Absolute time range`).
3. В нижней панели **Backend logs (ERROR and WARNING)** или в Explore откройте `{job="backend", level="ERROR"}`. Сопоставьте `path`, `status_code`, `duration_ms` и время `timestamp` с сериями метрик `http_requests_total` (label `status`) и `http_request_duration_seconds`.
4. В поле `exception` смотрите последнюю строку `Исключение: причина` и путь в стеке. Например, `ValueError: Неизвестный MODEL_BACKEND` означает ошибку конфигурации окружения, а `FileNotFoundError` — отсутствие файла модели в контейнере.

---

## 7. Какие алерты существуют и что они означают

### Общие параметры

- Правила хранятся в `observability/grafana/provisioning/alerting/alerts.yml` и автоматически загружаются в Grafana Alerting.
- Папка в Grafana UI: **`pd-default-alerts`**, группа правил: **`pd-default-observability`**.
- Интервал оценки группы: `30s` (каждое правило проверяется раз в 30 с). Scrape Prometheus — каждые `15s` (`scrape_interval` в `observability/prometheus/prometheus.yml`).
- Правила на метриках выполняются **Grafana Alerting** с запросами PromQL к datasource `Prometheus`; правило на логах выполняется той же Grafana Alerting с запросом LogQL к datasource `Loki`. Это даёт единый список состояний в Grafana и единый provisioning-файл без установки Alertmanager. Prometheus в этом проекте отвечает за сбор и хранение метрик (`rule_files` в `prometheus.yml` не подключаются, дублирующих алертов в самом Prometheus нет).
- `execErrState: Error` у всех правил: если запрос к Prometheus или Loki сломался (неверный синтаксис, недоступный datasource), правило уходит в состояние `Error` с `health = error`, а не маскируется как `OK`. В таком случае смотрите поле `lastError` и логи Grafana.
- Состояния в UI Grafana и в JSON API `/api/prometheus/grafana/api/v1/rules`:
  - **Normal** в UI = `"state": "inactive"` в JSON API;
  - **Pending** — условие истинно, но время `for` ещё не прошло (`"state": "pending"`);
  - **Alerting / Firing** в UI = `"state": "firing"` (в истории аннотаций Grafana `newState` равен `Alerting`, переход `prevState` → `newState` фиксируется в Alert history);
  - **NoData** и **Error** — по значениям `noDataState` и `execErrState`.
- После перехода в `Firing` и затем обратно в `Normal` Grafana сохраняет аннотации переходов в базе (`grafana-data` volume). Их можно посмотреть в UI (Alerting → Alert rules → конкретное правило → **History** / State history) или через API `/api/annotations?type=alert`.

### Таблица правил

Пороговые значения заданы прямо в конфигурационном файле `alerts.yml` (`evaluator.params` в условии `B` и диапазон `expr` в запросе `A`).

1. **Backend metrics endpoint unavailable** (`uid: pd-api-unavailable`)
   - Запрос: PromQL `up{job="backend"}` (`datasourceUid: prometheus`).
   - Условие: последнее значение `< 1` (то есть `0`).
   - `for: 30s`, `noDataState: Alerting`, `labels.severity: critical`.
   - Смысл: Prometheus не может получить ответ с endpoint метрик `http://backend:8000/metrics` (`up{job="backend"}` равен 0) дольше 30 с. Это проверка **доступности scrape `/metrics`**, а не гарантия работы `/health` или `/predict`: например, при ошибке модели `/predict` может отдавать 500 при полностью доступном `/metrics` (`up` при этом равен 1 — такой случай ловят `pd-http-5xx-high` и `pd-backend-log-errors`). Обратное тоже возможно: сбой самого scrape при живом `/health` с хоста. Если time series пропала полностью (`NoData`), правило тоже переходит в `Alerting` благодаря `noDataState: Alerting`. Пауза `for: 30s` отсекает короткий перезапуск контейнера на 2–5 с.

2. **High HTTP 5xx error ratio (> 5%)** (`uid: pd-http-5xx-high`)
   - Запрос: PromQL `(sum(rate(http_requests_total{status=~"5.."}[5m])) or vector(0)) / clamp_min(sum(rate(http_requests_total[5m])), 0.000001)`.
   - Условие: `> 0.05` (доля 5xx больше 5% за окно 5 минут).
   - `for: 2m`, `noDataState: OK`, `severity: critical`.
   - Смысл: сервер устойчиво отвечает внутренними ошибками (5xx). Ошибки клиента 4xx (например, валидация 422) в эту долю не входят — для них отдельная панель дашборда. Без трафика правило не поднимается (`noDataState: OK`).

3. **High API p95 latency (> 0.5s)** (`uid: pd-http-latency-high`)
   - Запрос: PromQL `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))`.
   - Условие: `> 0.5` секунды.
   - `for: 2m`, `noDataState: OK`, `severity: warning`.
   - Смысл: 95% HTTP-запросов обрабатываются медленнее 0.5 с в течение 2 минут. Учитывается весь обработанный HTTP-трафик (кроме `/metrics`); на холодном старте модели один медленный запрос может временно поднять p95 до выхода старта из окна 5 минут.

4. **High backend container memory (> 1 GiB)** (`uid: pd-backend-memory-high`)
   - Запрос: PromQL `sum(container_memory_working_set_bytes{container_label_com_docker_compose_service="backend"})` (метрика cAdvisor).
   - Условие: `> 1073741824` байт (1 GiB).
   - `for: 5m`, `noDataState: OK`, `severity: warning`.
   - Почему порог абсолютный: в `docker-compose.yml` для backend не задан `mem_limit` (лимит cgroup бесконечен или равен памяти VM), поэтому деление на `container_spec_memory_limit_bytes` было бы нестабильным. В манифестах K8s этапа 3 лимит памяти backend равен `1Gi` — порог 1 GiB выбран как ориентир этого лимита. Нормальный рабочий размер backend с загруженной sklearn-моделью в проверках составлял ~150–320 МБ. Если метрики контейнера нет (`NoData`), правило не тревожит (`OK`).

5. **Many ERROR entries in backend logs (> 5 in 5m)** (`uid: pd-backend-log-errors`)
   - Запрос: LogQL `sum(count_over_time({job="backend",level="ERROR"}[5m]))` (`datasourceUid: loki`, `queryType: instant`).
   - Условие: `> 5` записей `ERROR` за 5 минут.
   - `for: 0m` (оценивается сразу на каждом тике 30 с, без дополнительного `for`), `noDataState: OK`, `severity: warning`.
   - Почему `queryType: instant`, а не `range`: нужно значение суммы окна «на текущий момент», а не временной ряд таких сумм, вычисленных для каждой минуты последних 5 минут. С `range` старые ненулевые точки оставались бы в диапазоне запроса ещё на 5 минут дольше, а с `instant` правило сразу видит и рост счётчика, и `NoData` после выхода ошибок из окна (что при `noDataState: OK` переводит правило в `Normal`).
   - Смысл: в логах backend за последние 5 минут больше 5 ошибок уровня ERROR. Поскольку одна ошибка запроса даёт ровно одну JSON-строку `ERROR`, порог соответствует примерно «более 5 неудачных запросов с внутренней ошибкой за 5 минут». Когда `ERROR` нет, `sum(count_over_time(...))` возвращает пустой результат — поэтому `noDataState: OK` критичен, чтобы правило стояло в `Normal`.

### Важно про скользящие окна 5 минут

Правила `High HTTP 5xx error ratio`, `High API p95 latency` и `Many ERROR entries in backend logs` используют функции `rate(...[5m])` или `count_over_time(...[5m])`.

После устранения причины они **не выходят из `Firing` мгновенно**: старые 5xx и старые строки `ERROR` остаются внутри 5-минутного окна, пока для них не пройдёт 5 минут с момента последней ошибки. Это корректная математика PromQL/LogQL, а не неисправность. При проверке восстановления сначала убедитесь, что новые ошибки не поступают, и учитывайте время выхода старого окна (до ~5 минут + до 30 с интервал оценки группы).

### Как проверить загрузку правил и состояния из PowerShell

```powershell
$pair = 'admin:admin'
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($pair))
$headers = @{ Authorization = "Basic $b64" }

# Список provisioned-правил (5 штук)
$provRules = Invoke-RestMethod -Headers $headers 'http://localhost:3000/api/v1/provisioning/alert-rules'
$provRules | Select-Object uid, title, for, noDataState | Format-Table -AutoSize

# Фактические состояния оценки (state = inactive означает Normal в UI)
$rulesRes = Invoke-RestMethod -Headers $headers 'http://localhost:3000/api/prometheus/grafana/api/v1/rules'
$rulesRes.data.groups | ForEach-Object { $_.rules } |
    Select-Object name, state, health, lastError | Format-Table -AutoSize

# История переходов (Pending -> Alerting -> Normal)
Invoke-RestMethod -Headers $headers 'http://localhost:3000/api/annotations?type=alert&limit=20' |
    Select-Object time, newState, prevState, text | Format-List
```

### Внешние уведомления (contact points) — честный статус

**Сейчас внешние уведомления НЕ настраивались и НЕ отправляются намеренно.** В стеке нет реальных SMTP-сервера, Slack/Discord/Telegram webhook, Grafana Cloud или других внешних приёмников и нет их секретов. Правила проходят полный цикл оценки и меняют состояние в Grafana (включая переходы `Pending` → `Alerting` → `Normal` и аннотации в истории), но для реальной доставки сообщения наружу нужен реальный contact point.

Штатный contact point Grafana `grafana-default-email` без настроенного SMTP (`GF_SMTP_ENABLED`, `GF_SMTP_HOST`, учётные данные и т.д.) письма не доставит — не считайте его работающим каналом уведомлений.

Если позже появится реальный приёмник уведомлений, настройте его отдельно:

1. **Email / SMTP**: задайте параметры SMTP в `environment` сервиса `grafana` (`GF_SMTP_ENABLED=true`, `GF_SMTP_HOST`, `GF_SMTP_FROM_ADDRESS`, при необходимости `GF_SMTP_USER` и `GF_SMTP_PASSWORD` — пароль передавайте через локальную переменную окружения, не коммитьте в Git). Пересоздайте Grafana командой `up -d grafana`.
2. **UI**: в Grafana откройте **Alerting → Contact points → Add contact point**, выберите реальный тип (`Email`, `Webhook` или официальную интеграцию), укажите реальный адрес/email/URL (не выдуманные), нажмите **Test** и дождитесь успешной тестовой доставки, затем **Save contact point**.
3. **Маршрутизация**: в **Alerting → Notification policies** добавьте или измените маршрут на созданный contact point (по умолчанию корневая политика отправляет на `grafana-default-email`, поэтому без новой маршрутизации firing-алерты пойдут на старый адрес). Например, маршрут с matchers `severity = critical` на ваш новый contact point.
4. **Проверка**: безопасно остановите только backend (`stop backend`, см. раздел 10), дождитесь `Firing`, проверьте фактическое получение уведомления в вашем канале и статус попытки отправки в Grafana (**Alerting → Notification history** или логи `grafana`), после чего верните backend (`start backend`).
5. Для версионирования вместо UI можно экспортировать созданный contact point через **Alerting → Contact points → Export** (или API `/api/v1/provisioning/contact-points`) и положить YAML в `observability/grafana/provisioning/alerting/` — без секретов в открытом виде в Git (используйте переменные окружения там, где Grafana их поддерживает). Не кладите файл с placeholder-токенами в provisioning: Grafana начнёт пытаться отправлять на несуществующий адрес и логировать ошибки.

---

## 8. Как реагировать на каждый тип инцидента

Перед любыми перезапусками помните главное преимущество Loki: **логи backend уже сохранены в Loki в течение 7 дней**, поэтому пересоздание контейнера backend не уничтожает историю ошибок. Всё равно полезно сначала посмотреть `docker logs` и состояние контейнера, а затем перезапускать.

Общие сокращения ниже раскрыты полными командами — в каждом блоке указаны полные флаги Compose.

### 8.1. Алерт `Backend metrics endpoint unavailable` (`pd-api-unavailable`)

Что фактически проверяет алерт: метрику Prometheus `up{job="backend"}` — результат HTTP scrape `http://backend:8000/metrics`. Он сообщает, что Prometheus не видит endpoint метрик backend, но сам по себе **не гарантирует** ни недоступность `/health`, ни неработоспособность `/predict` (и наоборот, `up = 1` не доказывает, что модель выдаёт успешный предсказательный ответ). Поэтому в диагностике ниже проверяются и scrape из сети контейнеров, и отдельно `/health` (а полная проверка предсказания приведена в разделе 11).

Что может быть причиной недоступности `/metrics`:

- контейнер `backend` остановлен, завершился с ошибкой (`Exited`), перезагружается или завис;
- Uvicorn упал или не проходит healthcheck (`unhealthy`);
- сбой сети `pd-network` или Docker DNS;
- backend жив (`/health` с хоста отвечает), но Prometheus не видит target (ошибка конфигурации scrape или сеть между контейнерами).

Порядок действий в PowerShell:

```powershell
# 1. Статус контейнеров проекта и коды/причины завершения backend
docker compose -f docker-compose.yml -f docker-compose.observability.yml ps
docker inspect pd-default-pipeline-backend-1 --format "State={{.State.Status}} ExitCode={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}} Health={{if .State.Health}}{{.State.Health.Status}}{{end}}"

# 2. Логи контейнера (stdout/stderr) и уже накопленные логи в Loki
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs --tail=150 backend

# 3. Локальный health backend с Windows-хоста (проверка /predict — в разделе 11)
Invoke-RestMethod http://localhost:8000/health

# 4. Статус target в Prometheus и ошибка scrape
$targets = (Invoke-RestMethod 'http://localhost:9090/api/v1/targets?state=active').data.activeTargets
$targets | Where-Object { $_.labels.job -eq 'backend' } | Select-Object health, lastError, lastScrape | Format-List
```

Действия:

- Если `State=exited`: посмотрите последние строки логов и `ExitCode`/`OOMKilled` (если `OOMKilled=True` — см. также инцидент памяти 8.4). Запустите backend:

  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.observability.yml start backend
  ```

- Если `State=running`, но `/health` с хоста не отвечает или `Health=unhealthy`, после сохранения диагностики перезапустите backend:

  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.observability.yml restart backend
  ```

- Если с хоста `/health` отвечает, а target в Prometheus `down` — проверьте, что контейнеры `prometheus` и `backend` в одной сети и сам путь `/metrics` доступен по сети из контейнера Prometheus (`--spider` проверяет ответ без вывода всего тела метрик; ожидаемый код `$LASTEXITCODE` — `0`):

  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.observability.yml exec prometheus wget --spider -q http://backend:8000/metrics
  $LASTEXITCODE
  ```

  (`prometheus:v3.17.0-busybox` содержит BusyBox `wget` — команда реально работает в этом образе.)

- Если меняли код или env в Compose — пересоздайте сервис через `up -d backend` (раздел 10).

### 8.2. Алерт `High HTTP 5xx error ratio (> 5%)` (`pd-http-5xx-high`)

Что означает: доля серверных ошибок 5xx выше 5% за 5 минут. В отличие от 422 (`4xx`), клиентские невалидные поля здесь ни при чём — что-то ломается внутри приложения или модели.

Порядок действий:

1. На Application dashboard откройте **4xx and 5xx responses** (есть ли `500` или только другие коды — например `503` от внешнего прокси) и **HTTP requests per second** (ошибки на фоне общего трафика или весь трафик мал).
2. Найдите соответствующие ERROR в Loki (Explore → datasource `Loki`):

   ```logql
   {job="backend", level="ERROR"}
   {job="backend", level="ERROR"} |= `"/predict"`
   ```

3. По полю `error_type` и последней строке `exception` определите класс сбоя:
   - `ValueError: Неизвестный MODEL_BACKEND: ...` — в контейнер задан некорректный `MODEL_BACKEND` (допустимы только `gradient_boosting` и `onnx`).
   - `FileNotFoundError` — отсутствует файл модели/препроцессора в `/app/models` внутри контейнера (например, после неполной сборки или неудачного `dvc pull` при `DVC_PULL_ON_START=true`).
   - `ModuleNotFoundError` / `ImportError` — проблема зависимости в образе.
   - Ошибки `onnxruntime` / `sklearn` — несовместимость формата модели и версии пакета или повреждённый артефакт.

Полезные команды проверки конфигурации и моделей в контейнере:

```powershell
# Какой backend модели выбран внутри контейнера
docker exec pd-default-pipeline-backend-1 python -c "import os; print('MODEL_BACKEND=', os.getenv('MODEL_BACKEND'), 'DVC_PULL_ON_START=', os.getenv('DVC_PULL_ON_START'))"

# Проверка наличия файлов моделей внутри контейнера
docker exec pd-default-pipeline-backend-1 python -c "from pathlib import Path; [print(p) for p in sorted(str(x) for x in Path('/app/models').rglob('*')) if x.is_file()]"
```

Действия:

- Если ошибка вызвана локальным экспериментом с переменной `MODEL_BACKEND` (например, `$env:MODEL_BACKEND = "..."` остался в текущей сессии PowerShell и подставился при `up -d`) — уберите переопределение и пересоздайте сервис с настройками файла:

  ```powershell
  Remove-Item Env:MODEL_BACKEND -ErrorAction SilentlyContinue
  docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d backend
  ```

- Если битые файлы модели внутри образа — пересоберите образ из репозитория без изменения моделей (`docker compose ... build backend`, затем `up -d backend`).
- После устранения причины проверьте, что новые `/predict` возвращают `200` и новых строк в `{job="backend", level="ERROR"}` больше не появляется. Учтите: правило останется `Firing`, пока старые 5xx не выйдут из 5-минутного окна `rate[5m]`.

### 8.3. Алерт `High API p95 latency (> 0.5s)` (`pd-http-latency-high`)

Что означает: p95 HTTP-запросов за 5 минут выше 0.5 с дольше 2 минут.

Диагностика:

1. Сравните на Application dashboard **p95 HTTP response latency** и **ML inference latency**:
   - **Обе панели выросли вместе** → медленная работа модели/предобработки или процесс упирается в CPU. Откройте Infrastructure dashboard (**Container CPU usage** и **Container memory utilization** для `pd-default-pipeline-backend-1`), проверьте `docker stats`.
   - **p95 HTTP вырос, а ML inference низкий** → задержка возникает до/после модели: очередь в Uvicorn из-за большой параллельной нагрузки, медленный I/O Docker Desktop, сеть между frontend Nginx и backend, или редкий холодный запрос (загрузка joblib/ONNX при первом обращении после перезапуска), а не постоянная деградация модели.
   - **Один всплеск сразу после перезапуска** → проверьте время `duration_ms` первого `/predict` в логах Loki: запрос `{job="backend", level="INFO"}` с текстовым фильтром `|=` по подстроке `"/predict"` (синтаксис в примерах раздела 6); если следующие запросы быстрые, достаточно дождаться выхода холодного пика из 5-минутного окна.

Команды диагностики:

```powershell
# Текущее потребление CPU и памяти контейнерами нашего стека
docker stats --no-stream pd-default-pipeline-backend-1 pd-default-pipeline-frontend-1 pd-default-pipeline-prometheus-1 pd-default-pipeline-grafana-1 pd-default-pipeline-loki-1

# Нагрузка на CPU внутри Linux VM WSL2 (видна также на графике Linux VM CPU)
# Проверка времени реального ответа /predict через Python smoke (или Invoke-RestMethod ниже)
Measure-Command { Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body (@{LIMIT_BAL=20000;SEX=2;EDUCATION=2;MARRIAGE=1;AGE=24;PAY_0=2;PAY_2=2;PAY_3=0;PAY_4=0;PAY_5=0;PAY_6=0;BILL_AMT1=3913;BILL_AMT2=3102;BILL_AMT3=689;BILL_AMT4=0;BILL_AMT5=0;BILL_AMT6=0;PAY_AMT1=0;PAY_AMT2=689;PAY_AMT3=0;PAY_AMT4=0;PAY_AMT5=0;PAY_AMT6=0} | ConvertTo-Json) }
```

Действия:

- Снимите параллельную тяжёлую локальную нагрузку (обучение, benchmark, тяжёлое сканирование нескольких контейнеров одновременно), дождитесь окончания фоновых задач.
- Проверьте, не настроено ли у Docker Desktop критически малое выделение CPU/RAM для WSL2.
- Если процесс завис (latency растёт, CPU 0 или 100%, `/health` тоже долго отвечает) — перезапустите backend (`restart backend`). Помните, что метрики за 5 минут после перезапуска перестраиваются заново.

### 8.4. Алерт `High backend container memory (> 1 GiB)` (`pd-backend-memory-high`)

Что означает: working set памяти контейнера backend больше 1 GiB в течение 5 минут (метрика `container_memory_working_set_bytes` от cAdvisor).

Диагностика:

```powershell
# Проверка OOM, кода завершения и лимита памяти контейнера (0 = явный лимит Docker не задан)
docker inspect pd-default-pipeline-backend-1 --format "Status={{.State.Status}} OOMKilled={{.State.OOMKilled}} ExitCode={{.State.ExitCode}}"
docker inspect pd-default-pipeline-backend-1 --format "HostConfig.Memory={{.HostConfig.Memory}}"

# Реальное потребление памяти контейнером прямо сейчас по данным Docker
docker stats --no-stream --format "table {{.Name}}\t{{.MemUsage}}\t{{.MemPerc}}" pd-default-pipeline-backend-1 pd-default-pipeline-frontend-1

# RSS именно процесса сервера Uvicorn (PID 1 в контейнере, т.к. entrypoint использует exec uvicorn)
docker exec pd-default-pipeline-backend-1 python -c "import psutil; print('backend PID1 RSS MB=', round(psutil.Process(1).memory_info().rss/1024/1024, 1))"
```

(`psutil` в backend-образе уже есть как зависимость DVC, а `exec uvicorn` в `docker/entrypoint.sh` делает сервер процессом PID 1 — обе команды проверены в живом контейнере.)

Действия:

- Посмотрите график **Container memory utilization** на Infrastructure dashboard за 1–6 часов: плавный монотонный рост до 1 GiB и выше похож на утечку/накопление объектов в процессе; ступенчатый скачок после первого запроса — обычная загрузка модели и библиотек в память (у нас обычно ~150–320 МБ).
- Проверьте, не выполняется ли параллельно тяжёлая операция с большими DataFrame/скриптами внутри того же контейнера.
- Безопасное временное восстановление — перезапуск backend (контейнер освобождает память процесса, named volumes не затрагиваются):

  ```powershell
  docker compose -f docker-compose.yml -f docker-compose.observability.yml restart backend
  ```

  После перезапуска первый `/predict` прогревает модель заново; остальной стек продолжает работать. Если рост повторяется регулярно, зафиксируйте график и логи и ищите источник роста (не меняйте обученную модель без необходимости).

### 8.5. Алерт `Many ERROR entries in backend logs (> 5 in 5m)` (`pd-backend-log-errors`)

Что означает: за последние 5 минут в Loki больше 5 строк с label `level="ERROR"` от backend.

Диагностика:

1. В Grafana Explore выберите datasource `Loki`, выполните:

   ```logql
   {job="backend", level="ERROR"}
   ```

2. Ограничьте верхнее время окна моментом «сейчас» (кнопка выбора времени вверху справа) и посмотрите поля:
   - `error_type` — класс исключения;
   - `path` и `status_code` — какой маршрут отдал ошибку;
   - `message` и `exception` — суть и traceback.
3. Сгруппируйте ошибки мысленно (или через Explore **Log details**) по `error_type`:
   - все ошибки на `/predict` с `500` и одним типом исключения → почти всегда та же первопричина, что у 5xx-алерта (см. 8.2);
   - единичные ошибки с разными причинами → смотрите конкретные tracebacks;
   - ошибки вне HTTP-запросов (например, ошибки старта приложения `uvicorn.error` без поля `path`) → backend мог падать и перезапускаться Docker restart policy; проверьте `docker compose ... ps` и логи запуска.

Действия: устранить первопричину по соответствующему разделу (8.1 или 8.2). После того как новые ERROR перестанут поступать, правило само вернётся в `Normal`, когда последняя ERROR-запись выйдет за границу 5-минутного окна (обычно до ~5–6 минут с учётом доставки логов Alloy, тика оценки 30 с и `NoData` при пустом ответе Loki).

---

## 9. Какие Docker-команды использовать для диагностики

Все команды ниже безопасны для данных (не удаляют контейнеры и volumes) и привязаны к реальным сервисам и именам проекта `pd-default-pipeline`.

### Статус, логи, ресурсы

```powershell
# Статус контейнеров конкретного Compose-набора
docker compose -f docker-compose.yml config --services
docker compose -f docker-compose.yml -f docker-compose.observability.yml config --services
docker compose -f docker-compose.yml -f docker-compose.observability.yml ps

# Логи одного сервиса (через Compose — надёжно, не нужно помнить имя контейнера)
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs --tail=100 backend
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs --tail=100 alloy
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs --tail=100 loki
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs --tail=100 prometheus
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs --tail=100 grafana

# Обычный docker logs тоже работает: мы не меняли logging driver backend
docker logs --tail=100 pd-default-pipeline-backend-1

# Следить за логами в реальном времени (выход Ctrl+C, сам контейнер не останавливается)
docker compose -f docker-compose.yml -f docker-compose.observability.yml logs -f --tail=50 backend

# Потребление CPU/памяти сейчас по контейнерам проекта
docker stats --no-stream --filter "name=pd-default-pipeline-"

# Информация о падении/OOM/healthcheck/сети конкретного контейнера
docker inspect pd-default-pipeline-backend-1 --format "Image={{.Config.Image}} State={{.State.Status}} ExitCode={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}}"
docker inspect pd-default-pipeline-backend-1 --format "{{json .State.Health}}"
docker inspect pd-default-pipeline-backend-1 --format "{{json .NetworkSettings.Networks}}"
```

### Сеть, образы и порты

```powershell
# Фактическое имя сети Compose (имя сети в docker-compose.yml — pd-network, реальное имя содержит проект)
docker network ls --filter "name=pd-default-pipeline"
docker network inspect pd-default-pipeline_pd-network --format '{{range .Containers}}{{.Name}} {{.IPv4Address}}{{"\n"}}{{end}}'

# Какие процессы Windows слушают нужные порты (сопоставить PID с процессом)
$pids = Get-NetTCPConnection -State Listen | Where-Object { $_.LocalPort -in @(3000,3100,8000,8080,8081,9090,9100,12345) } | Select-Object -ExpandProperty OwningProcess -Unique
$pids | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue | Select-Object Id, ProcessName }

# Список образов (только просмотр)
docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}" | Select-String -Pattern 'pd-default|prometheus|grafana|loki|alloy|cadvisor|node-exporter|REPOSITORY'

# Наличие named volumes проекта (только просмотр)
docker volume ls --filter "name=pd-default-pipeline"
```

### Проверка внутренней доступности между контейнерами

```powershell
# Из контейнера Prometheus доступны /health и /metrics backend по имени сервиса
docker compose -f docker-compose.yml -f docker-compose.observability.yml exec prometheus wget -q -O- http://backend:8000/health

# Из Alloy/сети Compose имя loki резолвится на порт 3100 — удобно проверить через ready-эндпоинт из контейнера Prometheus
docker compose -f docker-compose.yml -f docker-compose.observability.yml exec prometheus wget -q -O- http://loki:3100/ready
```

**Правила безопасности при работе с Docker на этом компьютере:**

- Не запускайте команды очистки Docker (`prune` для system/container/image/volume) — они могут удалить остановленные контейнеры, кэш или данные других ваших проектов.
- Не используйте флаг `-v` в команде `down` и не удаляйте volumes через `docker volume rm`, если хотите сохранить историю метрик, логов и настроек Grafana.
- Не останавливайте и не удаляйте контейнеры, которые не принадлежат этому Compose-проекту (`docker ps -a` показывает имена, labels проекта видны через `docker inspect <имя> --format '{{json .Config.Labels}}'`).
- Команды `stop`, `restart` и `up -d <сервис>` в этом runbook всегда направлены только на сервисы проекта `pd-default-pipeline`.

---

## 10. Как перезапустить отдельный сервис

Во всех командах ниже данные в named volumes сохраняются. `restart` перезапускает существующий контейнер с теми же настройками; `up -d <сервис>` применяет изменения из Compose/env и пересоздаёт контейнер **только** указанного сервиса, если конфигурация изменилась.

### Простой перезапуск без изменения конфигурации

```powershell
docker compose -f docker-compose.yml -f docker-compose.observability.yml restart backend
```

Так же для любого сервиса мониторинга (подставьте имя вместо `<service>`): `prometheus`, `grafana`, `loki`, `alloy`, `cadvisor`, `node-exporter`:

```powershell
docker compose -f docker-compose.yml -f docker-compose.observability.yml restart prometheus
docker compose -f docker-compose.yml -f docker-compose.observability.yml restart grafana
```

### Пересоздание одного сервиса после изменения Compose или переменной окружения

```powershell
# Например, после изменения docker-compose.observability.yml для backend
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d backend

# После изменения env только для Grafana (Grafana перечитает provisioning при старте)
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d grafana
```

`frontend` зависит от `backend` (`depends_on: service_healthy`), но перезапуск `backend` сам по себе не требует пересоздания `frontend`: Nginx проксирует на DNS-имя `http://backend:8000` (имя сервиса стабильно при перезапуске и пересоздании). Проверить связку можно штатным smoke-тестом frontend.

### Пересборка backend после изменения кода Python или зависимостей

`requirements-api.txt` скопирован в образ до кода, поэтому изменение `app.py` использует кеш слоя зависимостей и пересобирается быстро:

```powershell
docker compose -f docker-compose.yml -f docker-compose.observability.yml build backend
docker compose -f docker-compose.yml -f docker-compose.observability.yml up -d backend
```

### Безопасное применение изменённых конфигов мониторинга (с проверкой ДО перезапуска)

Штатные валидаторы уже внутри контейнеров — можно проверить отредактированный bind-mount конфиг до перезапуска демона:

```powershell
# 1. Prometheus
docker compose -f docker-compose.yml -f docker-compose.observability.yml exec prometheus promtool check config /etc/prometheus/prometheus.yml
docker compose -f docker-compose.yml -f docker-compose.observability.yml restart prometheus

# 2. Loki
docker compose -f docker-compose.yml -f docker-compose.observability.yml exec loki /usr/bin/loki -config.file=/etc/loki/loki-config.yml -verify-config
docker compose -f docker-compose.yml -f docker-compose.observability.yml restart loki

# 3. Alloy (проверяет River-синтаксис и схемы компонентов; COMPOSE_PROJECT_NAME уже есть в env контейнера)
docker compose -f docker-compose.yml -f docker-compose.observability.yml exec alloy alloy validate /etc/alloy/config.alloy
docker compose -f docker-compose.yml -f docker-compose.observability.yml restart alloy
```

Примечания по мониторингу:

- **Alloy**: благодаря volume `alloy-data` позиции чтения сохраняются между перезапусками — логи не начинают читаться заново и не дублируются в Loki. Если Alloy перезапущен, а новые логи в Loki не появляются в течение 30–60 с, проверьте:
  1. `docker compose ... ps` (контейнер Alloy работает);
  2. `docker compose ... logs --tail=100 alloy` (ошибки подключения к Docker socket или `http://loki:3100`);
  3. UI Alloy `http://localhost:12345` — компонент `loki.source.docker.backend` показывает число активных targets и время последней прочитанной записи;
  4. метрику Alloy `loki_source_docker_target_entries_total` на `http://localhost:12345/metrics` (растёт при чтении новых строк).
- **Grafana**: провайдер дашбордов перечитывает JSON из `/var/lib/grafana/dashboards` каждые 30 с (`updateIntervalSeconds: 30`). Datasources и alert rules надёжнее всего применяются перезапуском `restart grafana` (или командой `up -d grafana`, если менялся `docker-compose.observability.yml`). Правила с `provenance: file` нельзя редактировать в UI без сброса — меняйте файл `observability/grafana/provisioning/alerting/alerts.yml`, чтобы изменения сохранялись в Git.
- **Prometheus retention и scrape-конфиг**: при перезапуске Prometheus читает тот же volume `/prometheus`, поэтому уже накопленные метрики за последние дни не пропадают.

---

## 11. Как проверить восстановление приложения

После перезапуска или устранения инцидента выполните проверку целиком из PowerShell (блок проверен на Windows PowerShell):

```powershell
# 1. Контейнеры должны быть запущены, backend healthy
docker compose -f docker-compose.yml -f docker-compose.observability.yml ps

# 2. Health endpoint
$health = Invoke-RestMethod http://localhost:8000/health
if ($health.status -ne 'healthy') { throw "Backend не healthy: $($health | ConvertTo-Json)" }
Write-Output "OK: /health = $($health.status)"

# 3. Реальное ML-предсказание синтетическими тестовыми данными (не персональными)
$payload = [ordered]@{
  LIMIT_BAL = 20000; SEX = 2; EDUCATION = 2; MARRIAGE = 1; AGE = 24
  PAY_0 = 2; PAY_2 = 2; PAY_3 = 0; PAY_4 = 0; PAY_5 = 0; PAY_6 = 0
  BILL_AMT1 = 3913; BILL_AMT2 = 3102; BILL_AMT3 = 689; BILL_AMT4 = 0; BILL_AMT5 = 0; BILL_AMT6 = 0
  PAY_AMT1 = 0; PAY_AMT2 = 689; PAY_AMT3 = 0; PAY_AMT4 = 0; PAY_AMT5 = 0; PAY_AMT6 = 0
}
$pred = Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body ($payload | ConvertTo-Json)
if ($pred.prediction -notin @(0, 1) -or $pred.default_probability -lt 0 -or $pred.default_probability -gt 1) {
    throw "Некорректный ответ /predict"
}
Write-Output "OK: /predict вернул prediction=$($pred.prediction), default_probability=$($pred.default_probability)"

# Необязательно: полный штатный smoke-тест этапа 3/4 (требует .venv с зависимостями API)
# .\.venv\Scripts\python.exe scripts/smoke_test_api.py http://127.0.0.1:8000
# .\.venv\Scripts\python.exe scripts/smoke_test_api.py http://127.0.0.1:8080 --frontend

# 4. Prometheus снова видит backend как UP
$promQL = [uri]::EscapeDataString('up{job="backend"}')
$upRes = Invoke-RestMethod "http://localhost:9090/api/v1/query?query=$promQL"
$upVal = [double]$upRes.data.result[0].value[1]
if ($upVal -ne 1) { throw "up{job=`"backend`"} = $upVal, ожидалось 1" }
Write-Output "OK: Prometheus up{job=`"backend`"} = $upVal"

# 5. Свежие логи backend доходят в Loki через Alloy (окно 5 минут)
$pair = 'admin:admin'
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($pair))
$headers = @{ Authorization = "Basic $b64" }
$logql = [uri]::EscapeDataString('{job="backend", level="INFO"}')
$endTime = [uri]::EscapeDataString([DateTimeOffset]::UtcNow.ToString('o'))
$startTime = [uri]::EscapeDataString([DateTimeOffset]::UtcNow.AddMinutes(-5).ToString('o'))
$lokiRes = Invoke-RestMethod -Headers $headers "http://localhost:3000/api/datasources/proxy/uid/loki/loki/api/v1/query_range?query=$logql&start=$startTime&end=$endTime&limit=10"
if (@($lokiRes.data.result).Count -lt 1) { throw "Свежих INFO-логов backend в Loki не найдено" }
Write-Output "OK: логи INFO backend поступают в Loki"

# 6. Datasources и alert rules здоровы
$rulesRes = Invoke-RestMethod -Headers $headers 'http://localhost:3000/api/prometheus/grafana/api/v1/rules'
$rules = @($rulesRes.data.groups | ForEach-Object { $_.rules })
$badHealth = @($rules | Where-Object { $_.health -ne 'ok' })
if ($rules.Count -ne 5 -or $badHealth.Count -ne 0) {
    throw "Есть правила с ошибкой оценки (health != ok) или правил не 5"
}
$rules | Select-Object name, state, health | Format-Table -AutoSize | Out-String | Write-Output
Write-Output "OK: все 5 правил оцениваются без ошибок. state=inactive соответствует Normal в UI."
```

На шаге 6 дополнительно проверьте `state`:

- `pd-api-unavailable` (доступность scrape `/metrics`) должен быть `inactive` (`Normal`), как только Prometheus снова успешно получает `/metrics` backend и прошло пара тактов scrape (до 30–45 с);
- правила с окном `5m` (`pd-http-5xx-high`, `pd-http-latency-high`, `pd-backend-log-errors`) могут оставаться `pending`/`firing` несколько минут после последних ошибок, пока скользящее окно содержит старые значения — это ожидаемо (см. раздел 7). Если новых ошибок нет и 5-минутное окно уже прошло, все правила должны быть в `inactive` (`Normal`).

Финальная визуальная проверка в браузере:

1. http://localhost:8000/health — JSON `{"status":"healthy"}`.
2. http://localhost:3000/d/pd-application — панель **Backend availability** показывает `UP`, графики заполнены, в панели логов нет свежих `ERROR` после времени инцидента.
3. http://localhost:3000/d/pd-infrastructure — **Services availability (up)** равен `1` по всем job, карточки контейнеров отображаются.
4. http://localhost:9090/targets — все 7 targets `UP`.

### Как самостоятельно повторить безопасную проверку срабатывания алерта

Проверенный сценарий, который не требует менять код и не удаляет контейнеры и volumes:

```powershell
# 1. Мягко останавливаем ТОЛЬКО наш backend (Docker контейнер остаётся, volumes не трогаются)
docker compose -f docker-compose.yml -f docker-compose.observability.yml stop backend

# 2. Через 15–35 с условие up==0 выполняется -> правило уходит в Pending,
#    ещё через ~30 с (for: 30s + тик оценки) -> в Firing (Alerting в истории).
#    Смотрите таблицу из раздела 7 командой PowerShell выше.

# 3. Сразу после подтверждения Firing возвращаем backend
docker compose -f docker-compose.yml -f docker-compose.observability.yml start backend

# 4. Проверяем восстановление по разделу 11
```

В истории правила (`/api/annotations?type=alert` или UI State history) появятся реальные переходы `Normal -> Pending -> Alerting` и затем `Alerting -> Normal`.

---

## 12. Ограничения и необязательные расширения

### Метрики Windows-хоста и `node-exporter`

- `node-exporter` в `docker-compose.observability.yml` монтирует `/proc`, `/sys` и `/` виртуальной Linux-машины Docker Desktop (WSL2 backend). Поэтому `node_*` метрики описывают именно эту Linux VM и её виртуальные блочные/сетевые устройства, а **не** Windows 10/11 хост напрямую. Панели дашборда честно помечены `Linux VM ... (WSL2, not Windows host)`.
- На самой Windows-машине `windows_exporter` в рамках этапа **не устанавливался и не проверялся** (служба `windows_exporter` в системе отсутствует, проверено через `Get-Service windows_exporter`). Поэтому job для него в `prometheus.yml` намеренно **закомментирован**: иначе Prometheus показывал бы постоянно падающий target `DOWN`.
- Метрики Docker-контейнеров от **cAdvisor** при этом являются реальными метриками cgroup каждого контейнера (CPU, working set памяти, сеть, время старта), а не приблизительной оценкой хоста.

### Необязательный вариант: установка `windows_exporter` для настоящих метрик Windows

Выполняется владельцем вручную вне Docker, только если действительно нужны метрики Windows-хоста:

1. Скачайте установщик `.msi` со страницы официальных релизов `prometheus-community/windows_exporter`: https://github.com/prometheus-community/windows_exporter/releases (официальная документация: https://github.com/prometheus-community/windows_exporter).
2. Установите `.msi` стандартно (он зарегистрирует Windows-сервис `windows_exporter`; по умолчанию порт `9182`, путь `/metrics`, health-эндпоинт `/health`). Учтите, что по умолчанию метрики отдаются без аутентификации и слушаются на сетевых интерфейсах — ограничивайте доступ Windows Firewall доверенными адресами (для scrape из Docker нужен доступ из WSL/Docker-подсети или через `host.docker.internal`).
3. Проверьте службу и метрики на Windows:

   ```powershell
   Get-Service windows_exporter
   (Invoke-WebRequest -UseBasicParsing http://localhost:9182/health).StatusCode
   (Invoke-WebRequest -UseBasicParsing http://localhost:9182/metrics).StatusCode
   ```

4. Раскомментируйте готовый блок `windows-host` в конце `observability/prometheus/prometheus.yml`:

   ```yaml
     - job_name: windows-host
       static_configs:
         - targets:
             - host.docker.internal:9182
   ```

   Имя `host.docker.internal` резолвится контейнерами Docker Desktop в IP хост-машины Windows. Примените без пересборки:

   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.observability.yml exec prometheus promtool check config /etc/prometheus/prometheus.yml
   docker compose -f docker-compose.yml -f docker-compose.observability.yml restart prometheus
   ```

5. Проверьте в `http://localhost:9090/targets`, что job `windows-host` стал `UP`. Если `localhost:9182` на Windows отвечает, а target `host.docker.internal:9182` `DOWN` — проверьте правило Windows Firewall для входящих подключений на TCP 9182 из подсети WSL/Docker (при установке MSI это можно включить параметром `ADDLOCAL=FirewallException` и свойством `REMOTE_ADDR` для ограничения диапазона адресов).
6. Метрики Windows имеют собственные имена `windows_*` (например, `windows_cpu_time_total`, `windows_memory_available_bytes`, `windows_logical_disk_free_bytes`) и отделены label `job="windows-host"` — они не смешиваются с `node_*` Linux VM. Панели в provisioned Infrastructure dashboard для них специально не добавлены, чтобы дефолтный дашборд работал из коробки без `DOWN`-запросов; при включении job можно добавить отдельную панель вручную в копии дашборда (не забывайте, что provisioned JSON в репозитории — источник истины при перезапуске/пересинхронизации файла).

### Ограничения безопасности Docker socket

Alloy получает доступ к `/var/run/docker.sock` с опцией `:ro`. На Linux монтирование `:ro` защищает сам файл сокета от перезаписи, **но не превращает Docker API в read-only API**: любой root-процесс, у которого есть доступ к Docker socket, потенциально может отправлять команды Docker daemon. В нашей конфигурации:

- Alloy запускается только для чтения discovery-списка контейнеров (`discovery.docker`) и логов выбранных контейнеров (`loki.source.docker`) — никакие команды создания/остановки контейнеров в конфиге отсутствуют;
- Alloy работает в изолированном bridge-контуре стека, его UI/порт опубликован только на `127.0.0.1:12345`;
- в стеке нет привилегированных контейнеров (cAdvisor работает с `:ro` монтированиями файловой системы и cgroup без `privileged: true`, проверено вживую).

Это допустимое упрощение для локального учебного стека на одной доверенной машине, а не архитектура для публичного production-кластера. Для серверного production используют ограниченные syslog/OTel пайплайны, сокет-прокси с read-only политикой или Kubernetes DaemonSet с RBAC — в рамках этапа не требуется.

### Что относится только к локальному стеку (K8s и GCP)

- Стек этапа 5 спроектирован для локального Docker Compose. Облачные ресурсы GCP не создавались, Terraform apply и развёртывание в GKE не выполнялись.
- Манифесты `k8s/` не менялись, но новый endpoint `/metrics` автоматически доступен и в backend-контейнере на порту `8000` в K8s (сбор метрик Prometheus внутри кластера и сбор подовых логов в K8s потребовали бы отдельной установки Prometheus/Alloy в кластере — это вне объёма локального этапа 5 и здесь не проверялось).
- Пока backend запущен через объединённый Compose, ему передаётся `SERVICE_NAME=pd-default-backend` (совпадает с значением по умолчанию в коде `app.py`), поэтому один и тот же образ работает одинаково и при обычном `docker compose up -d`, и при объединённом запуске с observability.
