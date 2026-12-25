import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pd_model.models.predict import predict_with_model
from pd_model.monitoring.ab_testing import get_model_version, read_inference_log
from pd_model.monitoring.drift import (
    RAW_FEATURES,
    run_data_drift_report,
    run_prediction_drift_report,
)
from pd_model.monitoring.quality import unlabeled_quality_status

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "monitoring"


def _sample_frame(df, size, seed=42):
    if size is None or size <= 0 or size >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=size, random_state=seed).reset_index(drop=True)


def run_once(args):
    feature_columns = (
        [col.strip() for col in args.features.split(",") if col.strip()]
        if args.features
        else RAW_FEATURES
    )
    if not feature_columns:
        raise ValueError("Список --features пуст")

    reference_path = Path(args.reference_path)
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference CSV не найден: {reference_path}")
    reference_df = _sample_frame(pd.read_csv(reference_path), args.reference_size)

    model_version = get_model_version(args.variant)
    current_probs = None
    if args.inference_log:
        records = read_inference_log(args.inference_log)
        if records and any("model_version" not in r for r in records):
            raise ValueError(
                "В inference-логе нет model_version (старый формат лога). "
                "Перезапишите локальный лог текущей версией API"
            )

        selected = [r for r in records if r.get("model_variant") == args.variant]
        if args.model_version:
            selected = [
                r for r in selected if str(r.get("model_version")) == args.model_version
            ]
        if not selected:
            raise ValueError(
                f"В inference-логе нет записей для variant={args.variant}, "
                f"model_version={args.model_version or 'любая'}"
            )

        versions = sorted({str(r["model_version"]) for r in selected})
        if len(versions) > 1:
            raise ValueError(
                f"Для варианта {args.variant} в логе несколько версий модели: "
                f"{versions}. Укажите одну через --model-version"
            )
        if versions[0] != model_version:
            raise ValueError(
                f"Версия модели в логе ({versions[0]}) не совпадает с версией "
                f"локального файла модели ({model_version}). Prediction Drift "
                "корректен только для одной версии модели"
            )

        if any(r.get("features") is None for r in selected):
            raise ValueError(
                "В записях inference-лога нет features. Для локального среза "
                "признаков включите INFERENCE_LOG_FEATURES_ENABLED=true "
                "и MONITORING_LOG_SECRET_KEY при запуске API"
            )

        current_df = pd.DataFrame([r["features"] for r in selected])
        current_probs = [float(r["default_probability"]) for r in selected]
        if args.current_size and args.current_size < len(current_df):
            indices = np.random.default_rng(42).choice(
                len(current_df), size=args.current_size, replace=False
            )
            current_df = current_df.iloc[indices].reset_index(drop=True)
            current_probs = [current_probs[i] for i in indices]

        mode = "local_inference_log"
        current_source = (
            f"{args.inference_log} (variant={args.variant}, "
            f"model_version={versions[0]})"
        )
    elif args.current_path:
        current_path = Path(args.current_path)
        if not current_path.exists():
            raise FileNotFoundError(f"Current CSV не найден: {current_path}")
        current_df = _sample_frame(pd.read_csv(current_path), args.current_size)
        mode = "offline_current_csv"
        current_source = str(current_path)
    else:
        if not TEST_PATH.exists():
            raise FileNotFoundError(f"Holdout CSV не найден: {TEST_PATH}")
        current_df = _sample_frame(pd.read_csv(TEST_PATH), args.current_size)
        mode = "offline_holdout_evaluation"
        current_source = str(TEST_PATH)

    reference_scores = predict_with_model(reference_df, args.variant)
    ref_prob_df = pd.DataFrame(
        {"default_probability": reference_scores["default_probabilities"]}
    )

    if current_probs is None:
        current_scores = predict_with_model(current_df, args.variant)
        current_probs = current_scores["default_probabilities"]
    cur_prob_df = pd.DataFrame({"default_probability": current_probs})

    data_snapshot, data_summary = run_data_drift_report(
        reference_df,
        current_df,
        feature_columns=feature_columns,
        drift_share=args.drift_share_threshold,
    )
    pred_snapshot, pred_summary = run_prediction_drift_report(ref_prob_df, cur_prob_df)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "data_html": output_dir / "data_drift_report.html",
        "data_json": output_dir / "data_drift_evidently.json",
        "prediction_html": output_dir / "prediction_drift_report.html",
        "prediction_json": output_dir / "prediction_drift_evidently.json",
        "summary_json": output_dir / "drift_summary.json",
        "history_jsonl": output_dir / "drift_history.jsonl",
    }
    data_snapshot.save_html(str(files["data_html"]))
    data_snapshot.save_json(str(files["data_json"]))
    pred_snapshot.save_html(str(files["prediction_html"]))
    pred_snapshot.save_json(str(files["prediction_json"]))

    now = datetime.now(timezone.utc)
    summary = {
        "generated_at": now.isoformat(),
        "generated_at_unix": now.timestamp(),
        "mode": mode,
        "is_offline_holdout": mode == "offline_holdout_evaluation",
        "reference_source": str(reference_path),
        "current_source": current_source,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "score_model": args.variant,
        "model_version": model_version,
        "drift_share_threshold": data_summary["drift_share_threshold"],
        "drifted_columns_count": data_summary["drifted_columns_count"],
        "features_total": data_summary["features_total"],
        "drift_share": data_summary["drift_share"],
        "data_drift_detected": data_summary["data_drift_detected"],
        "features": data_summary["features"],
        "prediction_drift_detected": pred_summary["prediction_drift_detected"],
        "prediction_drift": pred_summary,
        "quality_assessment": unlabeled_quality_status(args.variant),
        "report_files": {
            "data_html": str(files["data_html"]),
            "data_json": str(files["data_json"]),
            "prediction_html": str(files["prediction_html"]),
            "prediction_json": str(files["prediction_json"]),
        },
        "limitations": [
            "Режим offline_holdout_evaluation сравнивает train и holdout test.csv; "
            "это offline-проверка, а не production-мониторинг.",
            "Prediction Drift отражает сдвиг вероятностей модели, но без меток "
            "не доказывает ухудшение качества или Concept Drift.",
        ],
    }

    with open(files["summary_json"], "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    with open(files["history_jsonl"], "a", encoding="utf-8") as file:
        file.write(json.dumps(summary, ensure_ascii=False) + "\n")

    drifted_names = [
        item["feature"] for item in summary["features"] if item["drift_detected"]
    ]
    print(
        f"\nРежим: {mode} "
        f"(reference={summary['reference_rows']}, "
        f"current={summary['current_rows']} строк)"
    )
    print(
        f"Data Drift: detected={summary['data_drift_detected']}, "
        f"дрейфующих признаков {summary['drifted_columns_count']}"
        f"/{summary['features_total']} (share={summary['drift_share']:.3f}, "
        f"порог={summary['drift_share_threshold']:.2f})"
    )
    print(f"Признаки с дрейфом: {drifted_names if drifted_names else 'нет'}")
    print(
        f"Prediction Drift: detected={summary['prediction_drift_detected']}, "
        f"mean proba ref={pred_summary['reference_mean_probability']:.4f} "
        f"cur={pred_summary['current_mean_probability']:.4f}, "
        f"{pred_summary['method']} score={pred_summary['drift_score']:.6g}"
    )
    print(
        "Concept Drift / качество: не оцениваются без истинных меток current "
        "(см. run_quality_monitoring.py)."
    )
    print(f"HTML и JSON сохранены в: {output_dir.resolve()}")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Периодический Data Drift и Prediction Drift мониторинг через Evidently"
        )
    )
    parser.add_argument(
        "--reference-path", default=str(TRAIN_PATH), help="CSV reference признаков"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--current-path", help="CSV current признаков (offline CSV)")
    source.add_argument(
        "--inference-log",
        help="JSONL inference-лог локального API (фильтр по --variant)",
    )
    parser.add_argument(
        "--variant",
        choices=["gradient_boosting", "onnx"],
        default="gradient_boosting",
        help="Модель для вероятностей Prediction Drift и фильтра inference-лога",
    )
    parser.add_argument(
        "--model-version",
        default=None,
        help=(
            "Конкретная model_version записей при чтении --inference-log "
            "(обязательна, если для варианта в логе несколько версий)"
        ),
    )
    parser.add_argument(
        "--features",
        default=None,
        help=(
            "Список признаков Data Drift через запятую "
            "(по умолчанию 23 входных признака API, без ID и target)"
        ),
    )
    parser.add_argument("--drift-share-threshold", type=float, default=0.5)
    parser.add_argument("--reference-size", type=int, default=5000)
    parser.add_argument("--current-size", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--repeat-seconds",
        type=float,
        default=0.0,
        help="0 — один запуск; больше 0 — повторять проверку с таким интервалом",
    )
    parser.add_argument("--fail-on-drift", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    if args.repeat_seconds < 0:
        print("Ошибка: --repeat-seconds не может быть отрицательным")
        return 1

    last_summary = None
    try:
        while True:
            last_summary = run_once(args)
            if args.repeat_seconds == 0:
                break
            print(f"Следующий запуск через {args.repeat_seconds} сек. Ctrl+C — стоп.")
            time.sleep(args.repeat_seconds)
    except KeyboardInterrupt:
        print("Мониторинг остановлен пользователем.")
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"Ошибка мониторинга: {exc}")
        return 1

    if (
        args.repeat_seconds == 0
        and args.fail_on_drift
        and last_summary is not None
        and (
            last_summary["data_drift_detected"]
            or last_summary["prediction_drift_detected"]
        )
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
