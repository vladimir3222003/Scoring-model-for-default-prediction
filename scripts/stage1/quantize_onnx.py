import argparse
import json
import time

import numpy as np
import onnx
import onnxruntime as ort

from pd_model.production import MODEL_DIR, PROJECT_ROOT, REPORTS_DIR, save_json
from pd_model.production.inference import (
    create_onnx_session,
    load_metadata,
    load_test_arrays,
    predict_onnx,
)
from pd_model.production.optimization import quantize_onnx_model
from pd_model.production.training import classification_metrics


def measure_latency(session, features, warmup, repeats):
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    batch = np.ascontiguousarray(features)

    for _ in range(warmup):
        session.run([output_name], {input_name: batch})

    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        session.run([output_name], {input_name: batch})
        durations.append(time.perf_counter() - started)

    durations = np.asarray(durations)
    mean_seconds = float(durations.mean())
    return {
        "batch_size": int(len(batch)),
        "warmup": warmup,
        "repeats": repeats,
        "mean_batch_ms": mean_seconds * 1000,
        "median_batch_ms": float(np.median(durations)) * 1000,
        "p95_batch_ms": float(np.percentile(durations, 95)) * 1000,
        "throughput_samples_per_sec": len(batch) / mean_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description="Dynamic INT8 quantization ONNX")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    fp32_path = MODEL_DIR / "mlp_fp32.onnx"
    int8_path = MODEL_DIR / "mlp_int8.onnx"
    quantize_onnx_model(fp32_path, int8_path)
    onnx.checker.check_model(str(fp32_path))

    fp32_session = create_onnx_session(
        fp32_path, providers=["CPUExecutionProvider"], num_threads=args.threads
    )
    int8_session = create_onnx_session(
        int8_path, providers=["CPUExecutionProvider"], num_threads=args.threads
    )
    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    X_test, y_test = load_test_arrays(MODEL_DIR, test_path)
    metadata = load_metadata(MODEL_DIR)
    threshold = metadata["classification_threshold"]

    fp32_probabilities = predict_onnx(fp32_session, X_test)
    int8_probabilities = predict_onnx(int8_session, X_test)
    fp32_metrics = classification_metrics(y_test, fp32_probabilities, threshold)
    int8_metrics = classification_metrics(y_test, int8_probabilities, threshold)
    metric_deltas = {
        key: int8_metrics[key] - fp32_metrics[key]
        for key in [
            "roc_auc",
            "pr_auc",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
        ]
    }

    fp32_size = fp32_path.stat().st_size
    int8_size = int8_path.stat().st_size
    benchmark_batch = X_test[: args.batch_size]
    fp32_latency = measure_latency(
        fp32_session, benchmark_batch, args.warmup, args.repeats
    )
    int8_latency = measure_latency(
        int8_session, benchmark_batch, args.warmup, args.repeats
    )
    latency_change = int8_latency["mean_batch_ms"] / fp32_latency["mean_batch_ms"] - 1
    report = {
        "method": "ONNX Runtime dynamic post-training quantization",
        "onnxruntime_version": ort.__version__,
        "pre_processing": "quant_pre_process on a temporary copy",
        "weight_type": "QInt8",
        "op_types": ["MatMul", "Gemm"],
        "per_channel": True,
        "onnx_checker_int8": "passed",
        "classification_threshold": threshold,
        "threshold_source": "fixed on validation before test evaluation",
        "quality": {
            "fp32": fp32_metrics,
            "int8": int8_metrics,
            "int8_minus_fp32": metric_deltas,
        },
        "size": {
            "fp32_bytes": fp32_size,
            "int8_bytes": int8_size,
            "relative_change": int8_size / fp32_size - 1,
            "reduction_fraction": 1 - int8_size / fp32_size,
        },
        "latency": {
            "threads": args.threads,
            "fp32": fp32_latency,
            "int8": int8_latency,
            "relative_mean_batch_time_change": latency_change,
            "fp32_over_int8_speedup": (
                fp32_latency["mean_batch_ms"] / int8_latency["mean_batch_ms"]
            ),
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(report, REPORTS_DIR / "quantization_report.json")

    metrics_path = REPORTS_DIR / "model_metrics.json"
    with open(metrics_path, encoding="utf-8") as file:
        model_metrics = json.load(file)
    model_metrics["test"]["onnx_fp32"] = fp32_metrics
    model_metrics["test"]["onnx_int8"] = int8_metrics
    save_json(model_metrics, metrics_path)

    print(json.dumps(report, indent=2))
    print(f"INT8-модель сохранена: {int8_path}")


if __name__ == "__main__":
    main()
