import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from pd_model.production import TARGET


def load_pytorch_model(model_dir, device="cpu"):
    import torch

    from pd_model.production.model import build_model

    model_dir = Path(model_dir)
    with open(model_dir / "mlp_config.json", encoding="utf-8") as file:
        config = json.load(file)

    model = build_model(config)
    state_dict = torch.load(
        model_dir / "mlp_best.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_preprocessor(model_dir):
    return joblib.load(Path(model_dir) / "preprocessor.joblib")


def load_metadata(model_dir):
    with open(Path(model_dir) / "training_metadata.json", encoding="utf-8") as file:
        return json.load(file)


def load_test_arrays(model_dir, data_path):
    test_df = pd.read_csv(data_path)
    features = test_df.drop(columns=[TARGET, "ID"])
    target = test_df[TARGET].to_numpy()
    preprocessor = load_preprocessor(model_dir)
    transformed = preprocessor.transform(features).astype(np.float32)
    return transformed, target


def predict_pytorch_logits(model, features, device="cpu", batch_size=1024):
    import torch

    features = np.asarray(features, dtype=np.float32)
    outputs = []
    model.eval()

    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(device)
            logits = model(batch)
            outputs.append(logits.cpu().numpy())

    return np.concatenate(outputs, axis=0)


def predict_pytorch(model, features, device="cpu", batch_size=1024):
    logits = predict_pytorch_logits(model, features, device, batch_size)
    return expit(logits).reshape(-1)


def create_onnx_session(model_path, providers=None, num_threads=4):
    import onnxruntime as ort

    if providers and "CUDAExecutionProvider" in providers:
        ort.preload_dlls()
    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=providers
    )


def predict_onnx_logits(session, features, batch_size=1024):
    features = np.asarray(features, dtype=np.float32)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    outputs = []

    for start in range(0, len(features), batch_size):
        batch = np.ascontiguousarray(features[start : start + batch_size])
        logits = session.run([output_name], {input_name: batch})[0]
        outputs.append(logits)

    return np.concatenate(outputs, axis=0)


def predict_onnx(session, features, batch_size=1024):
    logits = predict_onnx_logits(session, features, batch_size)
    return expit(logits).reshape(-1)


def compare_probabilities(
    pytorch_probabilities,
    onnx_probabilities,
    threshold,
    rtol=1e-4,
    atol=1e-6,
):
    pytorch_probabilities = np.asarray(pytorch_probabilities)
    onnx_probabilities = np.asarray(onnx_probabilities)
    errors = np.abs(pytorch_probabilities - onnx_probabilities)
    pytorch_classes = pytorch_probabilities >= threshold
    onnx_classes = onnx_probabilities >= threshold

    return {
        "samples": int(len(errors)),
        "max_absolute_error": float(errors.max()),
        "mean_absolute_error": float(errors.mean()),
        "p99_absolute_error": float(np.percentile(errors, 99)),
        "class_match_rate": float(np.mean(pytorch_classes == onnx_classes)),
        "allclose": bool(
            np.allclose(pytorch_probabilities, onnx_probabilities, rtol=rtol, atol=atol)
        ),
        "rtol": rtol,
        "atol": atol,
        "probabilities_finite": bool(
            np.isfinite(pytorch_probabilities).all()
            and np.isfinite(onnx_probabilities).all()
        ),
        "probabilities_in_range": bool(
            ((pytorch_probabilities >= 0) & (pytorch_probabilities <= 1)).all()
            and ((onnx_probabilities >= 0) & (onnx_probabilities <= 1)).all()
        ),
        "probability_shape": list(onnx_probabilities.shape),
    }
