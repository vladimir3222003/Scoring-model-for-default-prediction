import argparse
import json
import time
import urllib.error
import urllib.request

VALID_PAYLOAD = {
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0,
}


def send_request(base_url, method, path, payload=None, timeout=10):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_for_health(base_url, wait_seconds):
    deadline = time.time() + wait_seconds
    last_status = None

    while time.time() < deadline:
        try:
            status, body = send_request(base_url, "GET", "/health", timeout=5)
            last_status = status
            if status == 200 and json.loads(body).get("status") == "healthy":
                print(f"OK /health: {status} {body.decode('utf-8')}")
                return
        except Exception as error:
            print(f"Health check retry: {error}")

        time.sleep(2)

    raise RuntimeError(
        f"Сервис {base_url} не стал healthy за {wait_seconds} секунд "
        f"(последний HTTP-код: {last_status})"
    )


def run_smoke_tests(base_url, frontend=False, wait_seconds=60):
    base_url = base_url.rstrip("/")
    wait_for_health(base_url, wait_seconds)

    status, body = send_request(base_url, "GET", "/openapi.json")
    assert status == 200, f"Ожидался 200 от /openapi.json, получен {status}"
    assert "/predict" in json.loads(body).get("paths", {}), "В OpenAPI нет /predict"
    print(f"OK /openapi.json: {status}")

    status, body = send_request(base_url, "POST", "/predict", VALID_PAYLOAD)
    assert status == 200, f"/predict вернул {status}: {body.decode('utf-8', 'replace')}"
    result = json.loads(body)
    assert result["prediction"] in (0, 1), f"Некорректный класс: {result}"
    assert (
        0.0 <= result["default_probability"] <= 1.0
    ), f"Некорректная вероятность: {result}"
    print(f"OK /predict valid: {status} {result}")

    bad_payload = dict(VALID_PAYLOAD, LIMIT_BAL=-100)
    status, _ = send_request(base_url, "POST", "/predict", bad_payload)
    assert status == 422, f"Ожидался 422 на ошибочных данных, получен {status}"
    print(f"OK /predict invalid: {status}")

    if frontend:
        status, body = send_request(base_url, "GET", "/")
        assert status == 200, f"Главная страница frontend вернула {status}"
        assert b'id="predict-form"' in body, "HTML не содержит форму скоринга"
        print(f"OK frontend HTML /: {status} ({len(body)} байт)")

    print(f"Все smoke-проверки пройдены для {base_url}")


def main():
    parser = argparse.ArgumentParser(
        description="Лёгкий HTTP smoke test API и frontend"
    )
    parser.add_argument("base_url", help="Базовый URL, например http://127.0.0.1:8000")
    parser.add_argument(
        "--frontend",
        action="store_true",
        help="Проверить также HTML-страницу frontend (прокси-запросы)",
    )
    parser.add_argument("--wait-seconds", type=int, default=60)
    args = parser.parse_args()

    run_smoke_tests(args.base_url, args.frontend, args.wait_seconds)


if __name__ == "__main__":
    main()
