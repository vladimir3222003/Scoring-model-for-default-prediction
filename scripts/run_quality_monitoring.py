import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pd_model.monitoring.ab_testing import read_inference_log
from pd_model.monitoring.quality import (
    METRIC_NAMES,
    TARGET,
    compare_models_on_dataset,
    evaluate_inference_log_with_labels,
    evaluate_quality_change,
    split_labeled_dataset,
    unlabeled_quality_status,
)

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "monitoring"


def _read_csv(path, description):
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"{description} не найден: {csv_path}")
    return pd.read_csv(csv_path)


def _save_outputs(output_dir, summary, history_name):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "quality_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    with open(output_dir / history_name, "a", encoding="utf-8") as file:
        file.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary_path


def _with_meta(summary, mode, extra_meta=None):
    now = datetime.now(timezone.utc)
    result = {
        "generated_at": now.isoformat(),
        "generated_at_unix": now.timestamp(),
        "mode": mode,
        "is_offline_holdout": mode == "offline_holdout_evaluation",
    }
    result.update(summary)
    if extra_meta:
        result.update(extra_meta)
    return result


def _log_mlflow(summary, artifact_path, run_name):
    import mlflow

    mlflow_db = (ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    mlflow.set_experiment("Model_Monitoring")

    metrics = {}
    if summary.get("labels_available") and "baseline" in summary:
        for prefix, block in (
            ("baseline", summary["baseline"]),
            ("current", summary["current"]),
        ):
            for name, value in block["metrics"].items():
                if value is not None:
                    metrics[f"{prefix}_{name}"] = value
    elif summary.get("labels_available") and "models" in summary:
        for variant, block in summary["models"].items():
            for name, value in block["metrics"].items():
                if value is not None:
                    metrics[f"{variant}_{name}"] = value

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(
            {
                "task": "model_monitoring",
                "mode": summary["mode"],
                "is_offline_holdout": str(summary["is_offline_holdout"]),
            }
        )
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact_path))


def run_quality_change_mode(args):
    if (args.reference_path is None) != (args.current_path is None):
        raise ValueError(
            "Укажите оба параметра --reference-path и --current-path или ни одного"
        )

    if args.reference_path and args.current_path:
        if Path(args.reference_path).resolve() == Path(args.current_path).resolve():
            raise ValueError(
                "--reference-path и --current-path указывают на один файл: "
                "сравнение с самим собой запрещено"
            )
        baseline_df = _read_csv(args.reference_path, "Baseline CSV")
        current_df = _read_csv(args.current_path, "Current CSV")
        baseline_source = str(args.reference_path)
        current_source = str(args.current_path)
    else:
        if not TEST_PATH.exists():
            raise FileNotFoundError(f"Holdout CSV не найден: {TEST_PATH}")
        holdout = pd.read_csv(TEST_PATH)
        baseline_df, current_df = split_labeled_dataset(
            holdout, target_col=args.target_column, seed=args.seed
        )
        baseline_source = f"{TEST_PATH} (disjoint holdout part A, seed={args.seed})"
        current_source = f"{TEST_PATH} (disjoint holdout part B, seed={args.seed})"

    result = evaluate_quality_change(
        baseline_df,
        current_df,
        model_name=args.model,
        target_col=args.target_column,
        drop_threshold=args.drop_threshold,
    )
    summary = _with_meta(
        result,
        mode=(
            "offline_holdout_evaluation"
            if not args.reference_path
            else "offline_labeled_pair"
        ),
        extra_meta={
            "baseline_source": baseline_source,
            "current_source": current_source,
        },
    )
    summary_path = _save_outputs(args.output_dir, summary, "quality_history.jsonl")

    if args.log_mlflow:
        _log_mlflow(summary, summary_path, f"quality_change_{args.model}")

    print(
        "\n=== OFFLINE LABELED QUALITY EVALUATION ==="
        if not args.reference_path
        else "\n=== LABELED QUALITY EVALUATION ==="
    )
    print(f"Модель: {args.model}, режим: {summary['mode']}")
    print(
        f"Baseline ({result['baseline']['rows']} строк) и current "
        f"({result['current']['rows']} строк) — разные выборки."
    )
    for metric in METRIC_NAMES:
        base_val = result["baseline"]["metrics"][metric]
        cur_val = result["current"]["metrics"][metric]
        delta = result["metric_deltas"][metric]
        base_text = f"{base_val:.4f}" if base_val is not None else "n/a"
        cur_text = f"{cur_val:.4f}" if cur_val is not None else "n/a"
        delta_text = f"{delta:+.4f}" if delta is not None else "n/a"
        print(
            f"  {metric:20s}: baseline={base_text} "
            f" current={cur_text}  delta={delta_text}"
        )
    print(
        f"Performance degradation: {result['performance_degradation_detected']} "
        f"(порог падения {args.drop_threshold})"
    )
    print(f"Concept drift assessment: {result['concept_drift_assessment']}")
    print(f"Отчёт: {summary_path}")
    return summary


def run_compare_mode(args):
    models = [m.strip() for m in args.compare_models.split(",") if m.strip()]
    labeled_df = _read_csv(args.eval_path or TEST_PATH, "Размеченная выборка")
    if len(models) != 2:
        raise ValueError("--compare-models должен содержать две модели через запятую")

    comparison = compare_models_on_dataset(
        labeled_df,
        model_names=tuple(models),
        target_col=args.target_column,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = output_dir / "ab_comparison.json"
    csv_path = output_dir / "ab_comparison.csv"

    with open(comparison_path, "w", encoding="utf-8") as file:
        json.dump(comparison, file, ensure_ascii=False, indent=2)

    rows = []
    for name in models:
        row = {"model": name, **comparison["models"][name]["metrics"]}
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    summary = _with_meta(
        {
            "labels_available": True,
            "by_model_variant": {
                name: {
                    "samples": comparison["rows"],
                    "metrics": comparison["models"][name]["metrics"],
                }
                for name in models
            },
        },
        mode="offline_model_comparison",
        extra_meta={"eval_source": str(args.eval_path or TEST_PATH)},
    )
    _save_outputs(output_dir, summary, "quality_history.jsonl")

    if args.log_mlflow:
        mlflow_summary = dict(summary)
        mlflow_summary["models"] = comparison["models"]
        _log_mlflow(
            mlflow_summary, comparison_path, f"compare_{models[0]}_vs_{models[1]}"
        )

    print("\n=== MODEL COMPARISON ON THE SAME LABELED DATASET ===")
    table = pd.DataFrame(rows).set_index("model")
    print(table.round(4).to_string())
    print(f"\nРазница ({models[1]} - {models[0]}): {comparison['b_minus_a']}")
    print(f"Лучший ROC-AUC: {comparison['better_by_roc_auc']}")
    print("Production-модель автоматически не переключается.")
    print(f"Файлы: {comparison_path}, {csv_path}")
    return comparison


def run_inference_log_mode(args):
    records = read_inference_log(args.inference_log)
    if args.model_version:
        records = [
            r for r in records if str(r.get("model_version")) == args.model_version
        ]
    if not records:
        raise ValueError(
            f"Inference-лог пуст или не содержит записей "
            f"model_version={args.model_version}"
        )

    if args.labels_path:
        labels_df = _read_csv(args.labels_path, "CSV истинных меток")
        quality_result = evaluate_inference_log_with_labels(
            records, labels_df, target_col=args.target_column
        )
        mode = "local_inference_log_labeled"
    else:
        quality_result = unlabeled_quality_status("all_variants_in_log")
        quality_result["log_records"] = len(records)
        quality_result["variants_in_log"] = sorted(
            {str(r.get("model_variant")) for r in records}
        )
        mode = "local_inference_log_unlabeled"

    summary = _with_meta(
        quality_result,
        mode=mode,
        extra_meta={
            "inference_log": str(args.inference_log),
            "model_version_filter": args.model_version,
        },
    )
    summary_path = _save_outputs(args.output_dir, summary, "quality_history.jsonl")
    print(f"\nРежим: {mode}, записей в логе: {len(records)}")
    print(quality_result.get("explanation", ""))
    if quality_result["labels_available"]:
        for variant, block in quality_result["by_model_variant"].items():
            print(f"  {variant} ({block['samples']} запросов): {block['metrics']}")
    print(f"Отчёт: {summary_path}")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Оценка качества модели по истинным меткам и сравнение моделей"
    )
    parser.add_argument(
        "--model", choices=["gradient_boosting", "onnx"], default="gradient_boosting"
    )
    parser.add_argument(
        "--reference-path", default=None, help="Размеченный CSV baseline"
    )
    parser.add_argument("--current-path", default=None, help="Размеченный CSV current")
    parser.add_argument("--inference-log", default=None, help="JSONL inference-лог API")
    parser.add_argument(
        "--model-version",
        default=None,
        help="Фильтр по model_version при чтении --inference-log",
    )
    parser.add_argument(
        "--labels-path", default=None, help="CSV с request_id и истинными метками"
    )
    parser.add_argument(
        "--compare-models",
        default=None,
        help="Две модели через запятую, например gradient_boosting,onnx",
    )
    parser.add_argument(
        "--eval-path", default=None, help="Общий размеченный CSV для --compare-models"
    )
    parser.add_argument("--target-column", default=TARGET)
    parser.add_argument("--drop-threshold", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="Дополнительно залогировать run в существующий mlflow.db",
    )
    return parser


def main():
    args = build_parser().parse_args()
    try:
        if args.compare_models:
            run_compare_mode(args)
        elif args.inference_log:
            run_inference_log_mode(args)
        else:
            run_quality_change_mode(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"Ошибка оценки качества: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
