import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from pd_model.production import save_json  # noqa: E402
from pd_model.production.inference import (  # noqa: E402
    load_pytorch_model,
    predict_pytorch,
)
from pd_model.production.model import CreditDefaultMLP  # noqa: E402
from pd_model.production.training import (  # noqa: E402
    classification_metrics,
    create_preprocessor,
    select_threshold,
)


def test_mlp_architecture_and_output_shape():
    model = CreditDefaultMLP(input_dim=45)
    linear_layers = [
        layer for layer in model.network if isinstance(layer, torch.nn.Linear)
    ]

    assert [(layer.in_features, layer.out_features) for layer in linear_layers] == [
        (45, 64),
        (64, 32),
        (32, 1),
    ]
    assert model(torch.randn(3, 45)).shape == (3, 1)


def test_preprocessor_is_fitted_only_on_train():
    train = pd.DataFrame(
        {
            "AGE": [20.0, 40.0],
            "SEX": [1, 2],
            "EDUCATION": [1, 2],
            "MARRIAGE": [1, 2],
            "AGE_GROUP": ["18-25", "36-45"],
        }
    )
    preprocessor = create_preprocessor(["AGE"])
    transformed = preprocessor.fit_transform(train)

    assert preprocessor.named_transformers_["num"].named_steps[
        "scaler"
    ].mean_.tolist() == [30.0]
    np.testing.assert_allclose(transformed[:, 0], [-1.0, 1.0])


def test_threshold_and_classification_metrics():
    target = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])
    threshold = select_threshold(target, probabilities)
    metrics = classification_metrics(target, probabilities, threshold)

    assert threshold == pytest.approx(0.6)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]


def test_save_and_load_pytorch_weights(tmp_path):
    config = {"input_dim": 4, "hidden_dims": [8, 4], "dropout": 0.0}
    save_json(config, tmp_path / "mlp_config.json")
    model = CreditDefaultMLP(**config)
    torch.save(model.state_dict(), tmp_path / "mlp_best.pt")
    loaded = load_pytorch_model(tmp_path)
    features = np.random.default_rng(42).normal(size=(5, 4)).astype(np.float32)

    np.testing.assert_allclose(
        predict_pytorch(model, features), predict_pytorch(loaded, features), atol=1e-7
    )
