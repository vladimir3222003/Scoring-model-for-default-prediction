import argparse
import json

import onnx
import onnxruntime as ort
import torch
from scipy.special import expit

from pd_model.production import MODEL_DIR, PROJECT_ROOT, REPORTS_DIR, save_json
from pd_model.production.inference import (
    compare_probabilities,
    create_onnx_session,
    load_metadata,
    load_pytorch_model,
    load_test_arrays,
    predict_onnx_logits,
    predict_pytorch_logits,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Проверка соответствия PyTorch и ONNX")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 128, 512])
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-6)
    return parser.parse_args()


def validate_batch(model, session, features, threshold, device, rtol, atol):
    batch_size = len(features)
    pytorch_logits = predict_pytorch_logits(
        model, features, device=device, batch_size=batch_size
    )
    onnx_logits = predict_onnx_logits(session, features, batch_size=batch_size)
    pytorch_probabilities = expit(pytorch_logits).reshape(-1)
    onnx_probabilities = expit(onnx_logits).reshape(-1)
    result = compare_probabilities(
        pytorch_probabilities,
        onnx_probabilities,
        threshold,
        rtol=rtol,
        atol=atol,
    )
    result["pytorch_logits_shape"] = list(pytorch_logits.shape)
    result["onnx_logits_shape"] = list(onnx_logits.shape)
    result["output_shape_correct"] = bool(
        pytorch_logits.shape == (batch_size, 1)
        and onnx_logits.shape == (batch_size, 1)
        and onnx_probabilities.shape == (batch_size,)
    )
    result["dynamic_batch_works"] = result["output_shape_correct"]
    return result


def main():
    args = parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "mlp_fp32.onnx"
    onnx.checker.check_model(str(model_path))
    model = load_pytorch_model(MODEL_DIR, device="cpu")
    metadata = load_metadata(MODEL_DIR)
    with open(MODEL_DIR / "feature_names.json", encoding="utf-8") as file:
        feature_names = json.load(file)

    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    X_test, _ = load_test_arrays(MODEL_DIR, test_path)
    session = create_onnx_session(
        model_path, providers=["CPUExecutionProvider"], num_threads=4
    )
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    threshold = metadata["classification_threshold"]

    results = {}
    skipped = []
    for batch_size in args.batch_sizes:
        if batch_size > len(X_test):
            skipped.append(
                {"batch_size": batch_size, "reason": "Размер больше test-выборки"}
            )
            continue
        results[str(batch_size)] = validate_batch(
            model,
            session,
            X_test[:batch_size],
            threshold,
            "cpu",
            args.rtol,
            args.atol,
        )

    results["full_test"] = validate_batch(
        model, session, X_test, threshold, "cpu", args.rtol, args.atol
    )
    required_checks = [
        "allclose",
        "probabilities_finite",
        "probabilities_in_range",
        "output_shape_correct",
        "dynamic_batch_works",
    ]
    input_checks = {
        "name_correct": input_info.name == "features",
        "float32_input": input_info.type == "tensor(float)",
        "feature_dimension_correct": input_info.shape[1]
        == len(feature_names["transformed_features"])
        == X_test.shape[1],
        "dynamic_batch_dimension": not isinstance(input_info.shape[0], int),
        "output_name_correct": output_info.name == "logits",
    }
    passed = all(input_checks.values()) and all(
        result[check] for result in results.values() for check in required_checks
    )
    report = {
        "passed": passed,
        "threshold": threshold,
        "tolerance_rationale": (
            "FP32-инференс: rtol=1e-4 и atol=1e-6 учитывают порядок округления "
            "линейных операций и sigmoid без маскировки существенных расхождений"
        ),
        "onnx_checker": "passed",
        "exporter": "torch.onnx.export(dynamo=True)",
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "execution_provider": session.get_providers(),
        "available_providers": ort.get_available_providers(),
        "input": {
            "name": input_info.name,
            "shape": input_info.shape,
            "type": input_info.type,
            "feature_count": len(feature_names["transformed_features"]),
        },
        "output": {"name": output_info.name, "shape": output_info.shape},
        "input_checks": input_checks,
        "batch_results": results,
        "skipped_batches": skipped,
    }
    save_json(report, REPORTS_DIR / "onnx_validation.json")

    print(json.dumps(results, indent=2))
    if not passed:
        raise RuntimeError("Проверка соответствия PyTorch и ONNX не пройдена")
    print(f"Проверка пройдена. Отчёт: {REPORTS_DIR / 'onnx_validation.json'}")


if __name__ == "__main__":
    main()
