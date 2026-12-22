import hashlib
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from pd_model.production import (
    CATEGORICAL_FEATURES,
    PROJECT_ROOT,
    TARGET,
    save_json,
)
from pd_model.production.inference import predict_pytorch
from pd_model.production.model import build_model


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data():
    train_path = PROJECT_ROOT / "data" / "processed" / "train.csv"
    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    for name, df in [("train", train_df), ("test", test_df)]:
        if TARGET not in df.columns:
            raise ValueError(f"В {name} отсутствует целевой столбец {TARGET}")
        if not set(df[TARGET].unique()).issubset({0, 1}):
            raise ValueError(f"Целевая переменная в {name} должна быть бинарной")

    return train_df, test_df


def create_preprocessor(numerical_features):
    numerical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def prepare_data(train_df, test_df, validation_size=0.2, seed=42):
    fit_df, validation_df = train_test_split(
        train_df,
        test_size=validation_size,
        random_state=seed,
        stratify=train_df[TARGET],
    )
    raw_features = train_df.drop(columns=[TARGET, "ID"]).columns.tolist()
    numerical_features = [
        column for column in raw_features if column not in CATEGORICAL_FEATURES
    ]
    preprocessor = create_preprocessor(numerical_features)

    X_train = preprocessor.fit_transform(fit_df[raw_features]).astype(np.float32)
    X_validation = preprocessor.transform(validation_df[raw_features]).astype(
        np.float32
    )
    X_test = preprocessor.transform(test_df[raw_features]).astype(np.float32)

    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train": fit_df[TARGET].to_numpy(dtype=np.float32),
        "y_validation": validation_df[TARGET].to_numpy(dtype=np.float32),
        "y_test": test_df[TARGET].to_numpy(),
        "raw_features": raw_features,
        "transformed_features": preprocessor.get_feature_names_out().tolist(),
        "preprocessor": preprocessor,
    }


def select_threshold(target, probabilities):
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    if len(thresholds) == 0:
        return 0.5

    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds, dtype=float),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def classification_metrics(target, probabilities, threshold):
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "pr_auc": float(average_precision_score(target, probabilities)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "confusion_matrix": confusion_matrix(
            target, predictions, labels=[0, 1]
        ).tolist(),
    }


def resolve_device(requested_device):
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA недоступна в текущем окружении")
    return torch.device(requested_device)


def train_network(data, config, device):
    set_seed(config["seed"])
    model = build_model(config).to(device)
    train_dataset = TensorDataset(
        torch.from_numpy(data["X_train"]),
        torch.from_numpy(data["y_train"]),
    )
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=generator,
    )

    negatives = int(np.sum(data["y_train"] == 0))
    positives = int(np.sum(data["y_train"] == 1))
    if positives == 0 or negatives == 0:
        raise ValueError("Для обучения нужны объекты обоих классов")

    pos_weight = torch.tensor(
        [negatives / positives], dtype=torch.float32, device=device
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    best_auc = -np.inf
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total_loss = 0.0

        for features, target in train_loader:
            features = features.to(device)
            target = target.to(device).unsqueeze(1)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(features)

        validation_probabilities = predict_pytorch(
            model, data["X_validation"], device=device
        )
        validation_auc = roc_auc_score(data["y_validation"], validation_probabilities)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss / len(train_dataset)),
                "validation_roc_auc": float(validation_auc),
            }
        )
        print(
            f"Epoch {epoch:03d}: loss={total_loss / len(train_dataset):.5f}, "
            f"validation ROC-AUC={validation_auc:.5f}"
        )

        if validation_auc > best_auc + config["min_delta"]:
            best_auc = validation_auc
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config["patience"]:
            print(f"Early stopping на эпохе {epoch}")
            break

    model.load_state_dict(best_state)
    training_details = {
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_roc_auc": float(best_auc),
        "pos_weight": float(negatives / positives),
        "train_negative_count": negatives,
        "train_positive_count": positives,
        "history": history,
    }
    return model, training_details


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_training(model_dir, reports_dir, config=None, requested_device="auto"):
    if config is None:
        config = {
            "seed": 42,
            "validation_size": 0.2,
            "hidden_dims": [64, 32],
            "dropout": 0.2,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 256,
            "max_epochs": 100,
            "patience": 12,
            "min_delta": 0.0,
        }

    model_dir = Path(model_dir)
    reports_dir = Path(reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(requested_device)
    train_df, test_df = load_data()
    data = prepare_data(train_df, test_df, config["validation_size"], config["seed"])
    config = dict(config)
    config["input_dim"] = len(data["transformed_features"])
    model, training_details = train_network(data, config, device)

    validation_probabilities = predict_pytorch(
        model, data["X_validation"], device=device
    )
    test_probabilities = predict_pytorch(model, data["X_test"], device=device)
    threshold = select_threshold(data["y_validation"], validation_probabilities)
    validation_metrics = classification_metrics(
        data["y_validation"], validation_probabilities, threshold
    )
    test_metrics = classification_metrics(data["y_test"], test_probabilities, threshold)

    architecture_config = {
        key: config[key] for key in ["input_dim", "hidden_dims", "dropout"]
    }
    save_json(architecture_config, model_dir / "mlp_config.json")
    torch.save(model.state_dict(), model_dir / "mlp_best.pt")
    joblib.dump(data["preprocessor"], model_dir / "preprocessor.joblib")
    save_json(
        {
            "target": TARGET,
            "excluded_columns": ["ID", TARGET],
            "raw_features": data["raw_features"],
            "transformed_features": data["transformed_features"],
        },
        model_dir / "feature_names.json",
    )

    train_path = PROJECT_ROOT / "data" / "processed" / "train.csv"
    test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_device": str(device),
        "torch_version": torch.__version__,
        "classification_threshold": threshold,
        "threshold_selection": "maximum F1 on validation",
        "training_config": config,
        "split_sizes": {
            "train": int(len(data["y_train"])),
            "validation": int(len(data["y_validation"])),
            "test": int(len(data["y_test"])),
        },
        "data_files": {
            "train": {
                "path": str(train_path.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(train_path),
            },
            "test": {
                "path": str(test_path.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(test_path),
            },
        },
        **training_details,
    }
    save_json(metadata, model_dir / "training_metadata.json")

    metrics = {
        "threshold": threshold,
        "pr_auc_definition": "average precision",
        "validation": {"pytorch": validation_metrics},
        "test": {"pytorch": test_metrics},
    }
    save_json(metrics, reports_dir / "model_metrics.json")
    return metrics
