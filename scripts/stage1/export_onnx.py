import argparse

import numpy as np
import onnx
import torch

from pd_model.production import MODEL_DIR, PROJECT_ROOT
from pd_model.production.inference import (
    create_onnx_session,
    load_pytorch_model,
    load_test_arrays,
    predict_onnx_logits,
    predict_pytorch_logits,
)
from pd_model.production.model import export_to_onnx


def main():
    parser = argparse.ArgumentParser(description="Экспорт PyTorch MLP в ONNX")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    model_path = MODEL_DIR / "mlp_fp32.onnx"
    model = load_pytorch_model(MODEL_DIR, device="cpu")
    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    X_test, _ = load_test_arrays(MODEL_DIR, test_path)
    sample = torch.from_numpy(X_test[:2])
    export_to_onnx(model, sample, model_path, opset_version=args.opset)

    onnx.checker.check_model(str(model_path))
    session = create_onnx_session(
        model_path, providers=["CPUExecutionProvider"], num_threads=1
    )
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    if input_info.name != "features":
        raise ValueError(f"Неожиданное имя входа: {input_info.name}")
    if input_info.shape[1] != X_test.shape[1]:
        raise ValueError(f"Неожиданная размерность входа: {input_info.shape}")
    if isinstance(input_info.shape[0], int):
        raise ValueError("Batch dimension ONNX должна быть динамической")

    for batch_size in [1, 16]:
        pytorch_logits = predict_pytorch_logits(model, X_test[:batch_size])
        onnx_logits = predict_onnx_logits(
            session, X_test[:batch_size], batch_size=batch_size
        )
        if onnx_logits.shape != (batch_size, 1):
            raise ValueError(f"Неожиданная форма выхода: {onnx_logits.shape}")
        if not np.allclose(pytorch_logits, onnx_logits, rtol=1e-4, atol=1e-6):
            raise ValueError("Расхождение PyTorch и ONNX после экспорта")

    print(f"ONNX-модель сохранена: {model_path}")
    print(f"Вход: {input_info.name}, {input_info.shape}, {input_info.type}")
    print(f"Выход: {output_info.name}, {output_info.shape}, {output_info.type}")
    print("Проверки ONNX checker, ONNX Runtime и batch 1/16 пройдены")


if __name__ == "__main__":
    main()
