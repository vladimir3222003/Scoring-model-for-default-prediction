import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from pd_model.retraining import pipeline

ROOT = Path(__file__).resolve().parents[1]


def _add_common_path_args(parser):
    parser.add_argument("--incoming-dir", type=Path, default=None)
    parser.add_argument("--retrain-root", type=Path, default=None)
    parser.add_argument("--base-train-path", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--drift-summary-path", type=Path, default=None)


def _add_run_args(parser):
    _add_common_path_args(parser)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "JSON строка с переопределениями порогов "
            "(min_new_rows, eval_fraction и т.д.)"
        ),
    )


def _resolve_paths(args):
    retrain_root = (
        Path(args.retrain_root)
        if args.retrain_root is not None
        else ROOT / "reports" / "retraining"
    )
    incoming_dir = (
        Path(args.incoming_dir)
        if args.incoming_dir is not None
        else ROOT / "data" / "incoming"
    )
    base_train_path = (
        Path(args.base_train_path)
        if args.base_train_path is not None
        else ROOT / "data" / "processed" / "train.csv"
    )
    model_path = (
        Path(args.model_path)
        if args.model_path is not None
        else ROOT / "models" / "pd_model_gradient_boosting.joblib"
    )
    drift_summary_path = (
        Path(args.drift_summary_path)
        if args.drift_summary_path is not None
        else ROOT / "reports" / "monitoring" / "drift_summary.json"
    )
    return {
        "retrain_root": retrain_root,
        "state_path": retrain_root / "state.json",
        "archive_dir": retrain_root / "processed_batches",
        "backups_dir": retrain_root / "backups",
        "mlflow_dir": retrain_root / "mlflow",
        "history_path": retrain_root / "retrain_history.jsonl",
        "incoming_dir": incoming_dir,
        "base_train_path": base_train_path,
        "model_path": model_path,
        "drift_summary_path": drift_summary_path,
    }


def _staging_dir(args, paths):
    if getattr(args, "staging_dir", None) is not None:
        return Path(args.staging_dir)
    return paths["retrain_root"] / "staging" / pipeline.safe_run_dirname(args.run_id)


def _parse_config(args):
    raw = getattr(args, "config", None)
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--config must be a JSON object")
    return parsed


def _print_json(data):
    print(json.dumps(data, ensure_ascii=False))


def _cmd_check(args, paths):
    # Сначала восстанавливаем возможный прерванный промоушн, затем инициализируем state.
    pipeline.recover_incomplete_promotion(
        state_path=paths["state_path"], current_model_path=paths["model_path"]
    )
    pipeline.init_state(paths["state_path"], paths["model_path"])

    config = _parse_config(args)
    result = pipeline.evaluate_triggers(
        incoming_dir=paths["incoming_dir"],
        state_path=paths["state_path"],
        base_train_path=paths["base_train_path"],
        archive_dir=paths["archive_dir"],
        drift_summary_path=paths["drift_summary_path"],
        force=args.force,
        config=config,
    )

    staging_dir = _staging_dir(args, paths)
    staging_dir.mkdir(parents=True, exist_ok=True)
    pipeline.atomic_write_json(
        staging_dir / "candidates.json",
        {
            "run_id": args.run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "should_retrain": result["should_retrain"],
            "reason": result["reason"],
            "candidates": result["candidates"],
            "config": config or {},
        },
    )
    pipeline.atomic_write_json(
        paths["retrain_root"] / "last_trigger_check.json", result
    )

    _print_json(
        {
            "command": "check",
            "should_retrain": result["should_retrain"],
            "reason": result["reason"],
            "new_labeled_rows": result["new_labeled_rows"],
        }
    )
    return 0


def _cmd_prepare(args, paths):
    staging_dir = _staging_dir(args, paths)
    cand_path = staging_dir / "candidates.json"
    if not cand_path.is_file():
        raise FileNotFoundError(
            f"candidates.json not found, run check first: {cand_path}"
        )
    cand_doc = json.loads(cand_path.read_text(encoding="utf-8"))
    config = _parse_config(args) or cand_doc.get("config") or {}

    result = pipeline.prepare_training_data(
        new_batches=cand_doc["candidates"],
        base_train_path=paths["base_train_path"],
        archive_dir=paths["archive_dir"],
        state=pipeline.read_state(paths["state_path"]),
        config=config,
        gx_work_dir=staging_dir / "gx_work",
        staging_dir=staging_dir,
        run_id=args.run_id,
        run_validation=True,
    )
    summary = {
        "staging_dir": str(staging_dir),
        "manifest": result["manifest"],
    }
    pipeline.atomic_write_json(staging_dir / "prepare_summary.json", summary)
    _print_json(
        {
            "command": "prepare",
            "fit_rows": result["manifest"]["fit_rows"],
            "eval_rows": result["manifest"]["eval_rows"],
        }
    )
    return 0


def _cmd_train(args, paths):
    staging_dir = _staging_dir(args, paths)
    result = pipeline.run_candidate_training(staging_dir, timeout_seconds=args.timeout)
    pipeline.atomic_write_json(staging_dir / "train_result.json", result)
    _print_json(
        {
            "command": "train",
            "gb_model_path": result["gb_model_path"],
            "gb_sha256": result["gb_sha256"],
        }
    )
    return 0


def _cmd_compare(args, paths):
    staging_dir = _staging_dir(args, paths)
    result = pipeline.compare_candidate_with_current(
        staging_dir,
        current_model_path=paths["model_path"],
        min_roc_auc_delta=args.min_roc_auc_delta,
        f1_tolerance=args.f1_tolerance,
    )
    _print_json(
        {
            "command": "compare",
            "decision": result["decision"],
            "reason": result["reason"],
            "deltas": result["deltas"],
        }
    )
    return 0


def _cmd_finalize(args, paths):
    staging_dir = _staging_dir(args, paths)
    result = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=paths["model_path"],
        archive_dir=paths["archive_dir"],
        state_path=paths["state_path"],
        backups_dir=paths["backups_dir"],
        mlflow_dir=paths["mlflow_dir"],
        run_id=args.run_id,
    )
    _print_json(
        {
            "command": "finalize",
            "decision": result["decision"],
            "reason": result["reason"],
            "current_model_version": result["current_model_version"],
            "restart_backend_command": result.get("restart_backend_command"),
        }
    )
    return 0


def _cmd_recover(args, paths):
    result = pipeline.recover_incomplete_promotion(
        state_path=paths["state_path"], current_model_path=paths["model_path"]
    )
    _print_json(result)
    return 0


def _cmd_rollback(args, paths):
    result = pipeline.rollback_to_backup(
        backup_path=args.backup,
        state_path=paths["state_path"],
        current_model_path=paths["model_path"],
    )
    _print_json(result)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Шаги пайплайна переобучения модели (Stage 7)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_check = subparsers.add_parser("check")
    _add_run_args(p_check)
    p_check.add_argument("--force", action="store_true")

    p_prepare = subparsers.add_parser("prepare")
    _add_run_args(p_prepare)

    p_train = subparsers.add_parser("train")
    _add_run_args(p_train)
    p_train.add_argument("--timeout", type=float, default=3600)

    p_compare = subparsers.add_parser("compare")
    _add_run_args(p_compare)
    p_compare.add_argument("--min-roc-auc-delta", type=float, default=0.005)
    p_compare.add_argument("--f1-tolerance", type=float, default=0.01)

    p_finalize = subparsers.add_parser("finalize")
    _add_run_args(p_finalize)

    p_recover = subparsers.add_parser("recover")
    _add_common_path_args(p_recover)

    p_rollback = subparsers.add_parser("rollback")
    _add_common_path_args(p_rollback)
    p_rollback.add_argument("--backup", type=Path, required=True)

    return parser


_HANDLERS = {
    "check": _cmd_check,
    "prepare": _cmd_prepare,
    "train": _cmd_train,
    "compare": _cmd_compare,
    "finalize": _cmd_finalize,
    "recover": _cmd_recover,
    "rollback": _cmd_rollback,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    paths = _resolve_paths(args)
    try:
        return int(_HANDLERS[args.command](args, paths))
    except Exception as exc:
        pipeline.append_history(
            paths["history_path"],
            {
                "status": "failed",
                "step": args.command,
                "run_id": getattr(args, "run_id", None),
                "error": f"{type(exc).__name__}: {exc}",
                "at": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(f"Step {args.command} failed: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
