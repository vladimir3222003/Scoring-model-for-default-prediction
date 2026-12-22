import json
from pathlib import Path


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models" / "production" / "neural_network"
REPORTS_DIR = PROJECT_ROOT / "reports" / "stage1"
TARGET = "default.payment.next.month"
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE", "AGE_GROUP"]
