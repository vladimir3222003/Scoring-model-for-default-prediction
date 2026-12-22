import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from pd_model.production.inference import (  # noqa: E402
    create_onnx_session,
    predict_onnx,
)
from pd_model.production.model import CreditDefaultMLP, export_to_onnx  # noqa: E402
from pd_model.production.optimization import quantize_onnx_model  # noqa: E402


def test_dynamic_int8_quantization_produces_valid_model(tmp_path):
    torch.manual_seed(42)
    model = CreditDefaultMLP(input_dim=4, hidden_dims=[8, 4], dropout=0.0)
    model.eval()
    features = np.random.default_rng(42).normal(size=(16, 4)).astype(np.float32)
    fp32_path = tmp_path / "model_fp32.onnx"
    int8_path = tmp_path / "model_int8.onnx"
    export_to_onnx(model, torch.from_numpy(features[:2]), fp32_path)
    quantize_onnx_model(fp32_path, int8_path)

    onnx.checker.check_model(str(int8_path))
    quantized_graph = onnx.load(int8_path)
    operator_types = {node.op_type for node in quantized_graph.graph.node}
    assert "DynamicQuantizeLinear" in operator_types
    assert "MatMulInteger" in operator_types

    session = create_onnx_session(
        int8_path, providers=["CPUExecutionProvider"], num_threads=1
    )
    probabilities = predict_onnx(session, features)
    assert probabilities.shape == (16,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert int8_path.stat().st_size > 0
