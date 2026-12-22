from pathlib import Path

import torch
from torch import nn


class CreditDefaultMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(64, 32), dropout=0.2):
        super().__init__()
        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [nn.Linear(previous_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            )
            previous_dim = hidden_dim

        layers.pop()
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features):
        return self.network(features)


def build_model(config):
    return CreditDefaultMLP(
        input_dim=config["input_dim"],
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
    )


def export_to_onnx(model, sample, output_path, opset_version=18):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    batch_dimension = torch.export.Dim("batch_size")

    torch.onnx.export(
        model,
        (sample,),
        str(output_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_shapes=({0: batch_dimension},),
        opset_version=opset_version,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
