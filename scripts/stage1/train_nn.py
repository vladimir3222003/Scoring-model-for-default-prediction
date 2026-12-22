import argparse
import json

from pd_model.production import MODEL_DIR, REPORTS_DIR
from pd_model.production.training import run_training


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение MLP для кредитного скоринга")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    config = {
        "seed": args.seed,
        "validation_size": args.validation_size,
        "hidden_dims": [64, 32],
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.0001,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "min_delta": 0.0,
    }
    metrics = run_training(MODEL_DIR, REPORTS_DIR, config, args.device)
    print(json.dumps(metrics["test"]["pytorch"], indent=2))


if __name__ == "__main__":
    main()
