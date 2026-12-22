import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from scipy.special import expit  # noqa: E402

from pd_model.production.inference import (  # noqa: E402
    compare_probabilities,
    create_onnx_session,
    predict_onnx_logits,
    predict_pytorch_logits,
)
from pd_model.production.model import CreditDefaultMLP, export_to_onnx  # noqa: E402


def test_onnx_export_preserves_outputs_and_dynamic_batch(tmp_path):
    torch.manual_seed(42)
    model = CreditDefaultMLP(input_dim=4, hidden_dims=[8, 4], dropout=0.0)
    model.eval()
    features = np.random.default_rng(42).normal(size=(16, 4)).astype(np.float32)
    model_path = tmp_path / "model.onnx"
    export_to_onnx(model, torch.from_numpy(features[:2]), model_path)

    onnx.checker.check_model(str(model_path))
    session = create_onnx_session(
        model_path, providers=["CPUExecutionProvider"], num_threads=1
    )
    assert "CPUExecutionProvider" in session.get_providers()
    assert session.get_inputs()[0].name == "features"
    assert session.get_inputs()[0].shape[1] == 4
    assert not isinstance(session.get_inputs()[0].shape[0], int)

    for batch_size in [1, 2, 16]:
        pytorch_logits = predict_pytorch_logits(model, features[:batch_size])
        onnx_logits = predict_onnx_logits(session, features[:batch_size])
        comparison = compare_probabilities(
            expit(pytorch_logits).reshape(-1),
            expit(onnx_logits).reshape(-1),
            threshold=0.5,
        )
        assert onnx_logits.shape == (batch_size, 1)
        assert comparison["allclose"]
        assert comparison["probabilities_finite"]
        assert comparison["probabilities_in_range"]

    assert ort.__version__
