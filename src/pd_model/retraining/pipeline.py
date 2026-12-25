import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess  # nosec B404 — только наш модуль, список аргументов
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

import pd_model.data.validation as validation_module
from pd_model.features.build_features import create_features
from pd_model.monitoring.psi import calculate_psi
from pd_model.monitoring.quality import calculate_classification_metrics

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TARGET = "default.payment.next.month"
ID_COLUMN = "ID"
DEFAULT_EXPECTATIONS_DIR = PROJECT_ROOT / "data" / "expectations"
RANDOM_SEED = 42

PSI_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

DEFAULT_CONFIG = {
    "min_new_rows": 1500,
    "eval_fraction": 0.3,
    "min_eval_rows": 400,
    "psi_threshold": 0.25,
    "psi_share_threshold": 0.3,
    "drift_report_max_age_seconds": 86400,
}


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _merged_config(config):
    merged = dict(DEFAULT_CONFIG)
    if config:
        merged.update(config)
    return merged


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def read_state(state_path):
    state_path = Path(state_path)
    if not state_path.exists():
        return {"batches": {}}
    with open(state_path, encoding="utf-8") as file:
        state = json.load(file)
    if not isinstance(state, dict):
        raise ValueError(f"state.json must contain a JSON object: {state_path}")
    state.setdefault("batches", {})
    return state


def write_state(state_path, state):
    atomic_write_json(state_path, state)


def init_state(state_path, model_path):
    state_path = Path(state_path)
    if state_path.exists():
        return read_state(state_path)
    digest = sha256_file(model_path)
    state = {
        "current_model_version": digest[:12],
        "current_model_sha256": digest,
        "batches": {},
        "updated_at": _utc_now_iso(),
    }
    write_state(state_path, state)
    return state


def safe_run_dirname(run_id):
    raw = str(run_id)
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).strip(" .")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"run_{cleaned[:60]}_{digest}"


def make_archive_name(filename, sha256):
    clean_name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(filename).name)[:80]
    return f"{sha256[:12]}_{clean_name}"


def find_new_batches(incoming_dir, state):
    incoming_dir = Path(incoming_dir)
    if not incoming_dir.exists():
        return []

    known_batches = state.get("batches", {})
    new_items = []
    csv_paths = sorted(incoming_dir.glob("*.csv"), key=lambda p: p.name)
    for csv_path in csv_paths:
        if not csv_path.is_file() or csv_path.name.startswith((".", "~$")):
            continue
        digest = sha256_file(csv_path)
        record = known_batches.get(csv_path.name)
        if record and record.get("sha256") == digest:
            continue
        new_items.append(
            {
                "filename": csv_path.name,
                "path": str(csv_path),
                "sha256": digest,
                "size": csv_path.stat().st_size,
            }
        )
    return new_items


def has_target_labels(df, target=TARGET):
    return target in df.columns and not df[target].isna().all()


def scan_incoming_batches(incoming_dir, state_path, target=TARGET):
    state = read_state(state_path)
    candidates = find_new_batches(incoming_dir, state)

    labeled = []
    unlabeled = []
    state_changed = False

    for item in candidates:
        df = pd.read_csv(item["path"])
        if has_target_labels(df, target):
            labeled.append(item)
            continue

        record = {
            "sha256": item["sha256"],
            "status": "unlabeled",
            "decision": None,
            "reason": "target column is missing or all values are null",
            "rows": int(len(df)),
            "updated_at": _utc_now_iso(),
        }
        state["batches"][item["filename"]] = record
        state["updated_at"] = record["updated_at"]
        state_changed = True
        unlabeled.append(
            {
                "filename": item["filename"],
                "sha256": item["sha256"],
                "rows": int(len(df)),
            }
        )

    if state_changed:
        write_state(state_path, state)

    return {"labeled": labeled, "unlabeled": unlabeled, "state": state}


@contextmanager
def isolated_expectations(expectations_source_dir=None, work_dir=None):
    source_dir = (
        Path(expectations_source_dir)
        if expectations_source_dir is not None
        else DEFAULT_EXPECTATIONS_DIR
    )
    if not source_dir.exists():
        raise FileNotFoundError(f"Expectations dir not found: {source_dir}")

    original_dir = validation_module.EXPECTATIONS_DIR
    if work_dir is not None:
        work_path = Path(work_dir)
        work_path.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(
        tempfile.mkdtemp(dir=str(work_dir) if work_dir is not None else None)
    )
    copy_dir = tmp_dir / "expectations"
    try:
        # Копируем конфигурацию GX без старых результатов uncommitted/validations.
        shutil.copytree(
            source_dir,
            copy_dir,
            ignore=shutil.ignore_patterns("validations", "__pycache__"),
        )
        validation_module.EXPECTATIONS_DIR = copy_dir
        yield copy_dir
    finally:
        validation_module.EXPECTATIONS_DIR = original_dir
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _check_batch_columns(df):
    if df is None or df.empty:
        raise ValueError("Batch is empty")
    required = validation_module.REQUIRED_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Batch is missing columns: {missing}")


def validate_batches(frames, expectations_source_dir=None, work_dir=None):
    frames = list(frames)
    for df in frames:
        _check_batch_columns(df)

    validated = []
    with isolated_expectations(expectations_source_dir, work_dir):
        for df in frames:
            validated.append(validation_module.validate_data(df))
    return validated


def validate_batch(df, expectations_source_dir=None, work_dir=None):
    return validate_batches([df], expectations_source_dir, work_dir)[0]


def calculate_batch_psi(reference_df, current_df, features=None):
    columns = list(features) if features is not None else list(PSI_FEATURES)
    return {
        col: calculate_psi(reference_df[col].values, current_df[col].values)
        for col in columns
    }


def detect_batch_drift(
    reference_df,
    current_df,
    psi_threshold=0.25,
    share_threshold=0.3,
    features=None,
):
    if current_df is None or current_df.empty:
        return {
            "batch_drift_detected": False,
            "drift_share": 0.0,
            "drifted_features": [],
            "psi": {},
            "reason": "empty_current",
        }

    columns = list(features) if features is not None else list(PSI_FEATURES)
    psi_values = calculate_batch_psi(reference_df, current_df, columns)
    drifted = [col for col, val in psi_values.items() if val >= psi_threshold]
    share = len(drifted) / len(columns) if columns else 0.0
    return {
        "batch_drift_detected": bool(share >= share_threshold),
        "drift_share": float(share),
        "drifted_features": drifted,
        "psi": psi_values,
        "psi_threshold": float(psi_threshold),
        "share_threshold": float(share_threshold),
        "reason": "ok",
    }


def check_drift_summary(
    summary_path,
    max_age_seconds=86400,
    now_unix=None,
    expected_model="gradient_boosting",
):
    result = {
        "usable": False,
        "data_drift_detected": False,
        "reason": "ok",
        "age_seconds": None,
        "drift_share": None,
    }
    if summary_path is None:
        result["reason"] = "not_provided"
        return result

    summary_path = Path(summary_path)
    if not summary_path.is_file():
        result["reason"] = "report_missing"
        return result

    try:
        with open(summary_path, encoding="utf-8") as file:
            summary = json.load(file)
    except (OSError, json.JSONDecodeError):
        result["reason"] = "invalid_json"
        return result

    if not isinstance(summary, dict):
        result["reason"] = "invalid_json"
        return result

    generated_at = summary.get("generated_at_unix")
    if not isinstance(generated_at, (int, float)) or not math.isfinite(generated_at):
        result["reason"] = "missing_timestamp"
        return result

    now = time.time() if now_unix is None else float(now_unix)
    age = now - generated_at
    result["age_seconds"] = float(age)
    result["drift_share"] = summary.get("drift_share")

    if age > max_age_seconds:
        result["reason"] = "stale_report"
    elif summary.get("score_model") != expected_model:
        result["reason"] = "different_model"
    elif (
        summary.get("mode") == "offline_holdout_evaluation"
        or summary.get("is_offline_holdout") is True
    ):
        result["reason"] = "offline_holdout_report"
    else:
        result["usable"] = True
        result["data_drift_detected"] = bool(summary.get("data_drift_detected", False))
        result["reason"] = "ok"

    return result


def load_archive_batches(state, archive_dir, id_col=ID_COLUMN):
    records = [
        record
        for record in state.get("batches", {}).values()
        if record.get("status") == "evaluated" and record.get("archive_name")
    ]
    records.sort(key=lambda r: (r.get("seq", 0), r["archive_name"]))

    archive_dir = Path(archive_dir)
    frames = []
    for record in records:
        file_path = archive_dir / record["archive_name"]
        if not file_path.is_file():
            raise FileNotFoundError(f"Archived batch not found: {file_path}")
        if sha256_file(file_path) != record.get("sha256"):
            raise ValueError(f"Archived batch checksum mismatch: {file_path}")
        frames.append(pd.read_csv(file_path))

    if not frames:
        return pd.DataFrame(columns=list(validation_module.REQUIRED_COLUMNS))

    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=[id_col], keep="first").reset_index(
        drop=True
    )


def evaluate_triggers(
    incoming_dir,
    state_path,
    base_train_path,
    archive_dir,
    drift_summary_path=None,
    force=False,
    config=None,
    now_unix=None,
    target=TARGET,
):
    cfg = _merged_config(config)

    # Помечаем новые неразмеченные партии в state.json и получаем свежий state.
    scan = scan_incoming_batches(incoming_dir, state_path, target=target)
    state = scan["state"]

    base_train = pd.read_csv(base_train_path)
    archive_raw = load_archive_batches(state, archive_dir)

    base_train_ids = set(base_train[ID_COLUMN])
    archive_ids = set(archive_raw[ID_COLUMN]) if not archive_raw.empty else set()
    known_ids = base_train_ids | archive_ids

    labeled_frames = []
    for item in scan["labeled"]:
        df = pd.read_csv(item["path"])
        if ID_COLUMN not in df.columns:
            raise ValueError(f"Batch has no {ID_COLUMN} column: {item['filename']}")
        labeled_frames.append(df)

    if labeled_frames:
        new_raw = pd.concat(labeled_frames, ignore_index=True)
        fresh_rows = new_raw[~new_raw[ID_COLUMN].isin(known_ids)]
        fresh_unique = fresh_rows.drop_duplicates(
            subset=[ID_COLUMN], keep="first"
        ).reset_index(drop=True)
    else:
        fresh_unique = pd.DataFrame(columns=list(base_train.columns))

    new_labeled_rows = int(len(fresh_unique))
    new_classes = int(fresh_unique[target].nunique())
    expected_eval_rows = (
        int(math.ceil(new_labeled_rows * cfg["eval_fraction"]))
        if new_labeled_rows > 0
        else 0
    )
    classes_ok = new_classes >= 2
    eval_size_ok = (
        expected_eval_rows >= cfg["min_eval_rows"]
        and expected_eval_rows < new_labeled_rows
    )

    batch_drift = detect_batch_drift(
        base_train,
        fresh_unique,
        psi_threshold=cfg["psi_threshold"],
        share_threshold=cfg["psi_share_threshold"],
    )
    report_drift = check_drift_summary(
        drift_summary_path,
        max_age_seconds=cfg["drift_report_max_age_seconds"],
        now_unix=now_unix,
    )
    drift_detected = bool(
        batch_drift["batch_drift_detected"]
        or (report_drift["usable"] and report_drift["data_drift_detected"])
    )

    trigger_reasons = []
    if new_labeled_rows >= cfg["min_new_rows"]:
        trigger_reasons.append("new_data")
    if drift_detected and new_labeled_rows > 0:
        trigger_reasons.append("data_drift")

    if force:
        if new_labeled_rows == 0:
            should_retrain, reason = False, "no_new_labeled_data"
        elif not classes_ok:
            should_retrain, reason = False, "insufficient_target_classes"
        elif not eval_size_ok:
            should_retrain, reason = False, "insufficient_rows_for_eval"
        else:
            should_retrain, reason = True, "forced"
    elif not trigger_reasons:
        if new_labeled_rows == 0:
            should_retrain, reason = False, "no_new_labeled_data"
        else:
            should_retrain, reason = False, "triggers_not_met"
    elif not classes_ok:
        should_retrain, reason = False, "insufficient_target_classes"
    elif not eval_size_ok:
        should_retrain, reason = False, "insufficient_rows_for_eval"
    else:
        should_retrain, reason = True, "+".join(trigger_reasons)

    return {
        "should_retrain": bool(should_retrain),
        "reason": reason,
        "force": bool(force),
        "new_batch_files": [item["filename"] for item in scan["labeled"]],
        "candidates": scan["labeled"],
        "new_labeled_rows": new_labeled_rows,
        "expected_new_eval_rows": expected_eval_rows,
        "min_new_rows": int(cfg["min_new_rows"]),
        "min_eval_rows": int(cfg["min_eval_rows"]),
        "eval_fraction": float(cfg["eval_fraction"]),
        "drift_detected": drift_detected,
        "batch_drift": batch_drift,
        "stage6_drift_report": report_drift,
        "unlabeled_marked_files": [item["filename"] for item in scan["unlabeled"]],
    }


def prepare_training_data(
    new_batches,
    base_train_path,
    archive_dir,
    state,
    config=None,
    expectations_source_dir=None,
    gx_work_dir=None,
    staging_dir=None,
    run_id=None,
    run_validation=True,
    target=TARGET,
):
    if not new_batches:
        raise ValueError("new_batches is empty")

    cfg = _merged_config(config)
    items = sorted(new_batches, key=lambda x: x["filename"])
    filenames = [item["filename"] for item in items]
    if len(set(filenames)) != len(filenames):
        raise ValueError("Duplicate filenames in new_batches")

    prepared = []
    raw_frames = []
    manifest_batches = []
    for item in items:
        path = Path(item["path"])
        raw_bytes = path.read_bytes()
        if sha256_bytes(raw_bytes) != item["sha256"]:
            raise ValueError(f"Batch file changed since selection: {item['filename']}")
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if not has_target_labels(df, target):
            raise ValueError(f"Batch has no labels: {item['filename']}")

        archive_name = make_archive_name(item["filename"], item["sha256"])
        prepared.append((raw_bytes, archive_name))
        raw_frames.append(df)
        manifest_batches.append(
            {
                "filename": item["filename"],
                "sha256": item["sha256"],
                "archive_name": archive_name,
                "rows": int(len(df)),
            }
        )

    if run_validation:
        validate_batches(
            raw_frames,
            expectations_source_dir=expectations_source_dir,
            work_dir=gx_work_dir,
        )

    base_train = pd.read_csv(base_train_path)
    if ID_COLUMN not in base_train.columns:
        raise ValueError(f"Base train has no {ID_COLUMN} column")

    archive_raw = load_archive_batches(state, archive_dir, id_col=ID_COLUMN)
    pool_parts = [base_train]
    if not archive_raw.empty:
        pool_parts.append(create_features(archive_raw))

    # Первое появление ID: исходный train, затем архив по seq.
    known_pool = pd.concat(pool_parts, ignore_index=True).drop_duplicates(
        subset=[ID_COLUMN], keep="first"
    )
    known_ids = set(known_pool[ID_COLUMN])

    new_raw = pd.concat(raw_frames, ignore_index=True)
    fresh_raw = new_raw[~new_raw[ID_COLUMN].isin(known_ids)]
    # Дедупликация новых ID между CSV текущего цикла до разбиения.
    new_unique_raw = fresh_raw.drop_duplicates(
        subset=[ID_COLUMN], keep="first"
    ).reset_index(drop=True)

    if new_unique_raw.empty:
        raise ValueError("No new labeled rows left after removing known IDs")
    if new_unique_raw[target].nunique() < 2:
        raise ValueError("New rows contain only one target class")

    new_features = create_features(new_unique_raw)
    new_fit, new_eval = train_test_split(
        new_features,
        test_size=cfg["eval_fraction"],
        random_state=RANDOM_SEED,
        stratify=new_features[target],
    )
    new_eval = new_eval.reset_index(drop=True)
    new_fit = new_fit.reset_index(drop=True)

    if len(new_eval) < cfg["min_eval_rows"]:
        raise ValueError(
            f"new_eval size {len(new_eval)} < min_eval_rows {cfg['min_eval_rows']}"
        )
    if new_eval[target].nunique() != 2:
        raise ValueError("new_eval does not contain both target classes")

    eval_ids = set(new_eval[ID_COLUMN])
    train_pool = known_pool[~known_pool[ID_COLUMN].isin(eval_ids)]
    train_df = pd.concat([train_pool, new_fit], ignore_index=True).reset_index(
        drop=True
    )

    if not train_df[ID_COLUMN].is_unique:
        raise ValueError("Duplicate IDs in candidate train data")
    if set(train_df[ID_COLUMN]) & set(new_eval[ID_COLUMN]):
        raise ValueError("Overlap of IDs between train and new_eval")

    manifest = {
        "run_id": run_id,
        "batches": manifest_batches,
        "eval_ids": sorted(int(value) for value in new_eval[ID_COLUMN].tolist()),
        "fit_rows": int(len(new_fit)),
        "eval_rows": int(len(new_eval)),
        "removed_duplicate_rows": int(len(new_raw) - len(new_unique_raw)),
        "base_train_rows": int(len(base_train)),
        "archive_rows_used": int(len(archive_raw)),
        "eval_fraction": float(cfg["eval_fraction"]),
    }

    if staging_dir is not None:
        staging_dir = Path(staging_dir)
        snapshots_dir = staging_dir / "snapshots"
        processed_dir = staging_dir / "data" / "processed"
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        for raw_bytes, archive_name in prepared:
            with open(snapshots_dir / archive_name, "wb") as file:
                file.write(raw_bytes)

        train_df.to_csv(processed_dir / "train.csv", index=False)
        new_eval.to_csv(processed_dir / "test.csv", index=False)
        atomic_write_json(staging_dir / "manifest.json", manifest)

    return {"train_df": train_df, "eval_df": new_eval, "manifest": manifest}


def _atomic_copy_file(src_path, dst_path, expected_sha256=None):
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.{os.getpid()}.tmp"
    try:
        shutil.copyfile(src_path, tmp_path)
        if expected_sha256 is not None and sha256_file(tmp_path) != expected_sha256:
            raise ValueError(f"Checksum mismatch after copying: {src_path}")
        os.replace(tmp_path, dst_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return str(dst_path)


def append_history(history_path, entry):
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run_candidate_training(
    staging_dir,
    timeout_seconds=3600,
    src_dir=None,
    python_executable=None,
    extra_env=None,
):
    staging_dir = Path(staging_dir).resolve()
    project_root = PROJECT_ROOT.resolve()
    if staging_dir == project_root or staging_dir == (project_root / "models"):
        raise ValueError(f"Staging must not be the project root: {staging_dir}")

    data_dir = staging_dir / "data" / "processed"
    for name in ("train.csv", "test.csv"):
        if not (data_dir / name).is_file():
            raise FileNotFoundError(
                f"Prepared {name} not found in staging: {data_dir / name}"
            )

    source_src = (
        Path(src_dir).resolve()
        if src_dir is not None
        else Path(__file__).resolve().parents[2]
    )
    if not (source_src / "pd_model" / "models" / "train.py").is_file():
        raise FileNotFoundError(f"train.py not found in src dir: {source_src}")

    dest_src = staging_dir / "src"
    if dest_src.is_symlink():
        dest_src.unlink()
    elif dest_src.exists():
        shutil.rmtree(dest_src)
    shutil.copytree(
        source_src,
        dest_src,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )

    train_copy = dest_src / "pd_model" / "models" / "train.py"
    if not train_copy.is_file() or train_copy.resolve().parents[3] != staging_dir:
        raise ValueError(f"Staged train.py would use wrong PROJECT_ROOT: {train_copy}")

    env = dict(os.environ)
    # Заменяем PYTHONPATH целиком: только staging/src, без исходного src проекта.
    env["PYTHONPATH"] = str(dest_src.resolve())
    env["LOKY_MAX_CPU_COUNT"] = "2"
    env["MPLBACKEND"] = "Agg"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)

    python_bin = str(python_executable or sys.executable)
    cmd = [python_bin, "-B", "-m", "pd_model.models.train"]
    # Команда — фиксированный список без shell=True, cwd изолирован в staging.
    subprocess.run(  # nosec B603
        cmd,
        cwd=str(staging_dir),
        env=env,
        check=True,
        timeout=timeout_seconds,
    )

    gb_path = staging_dir / "models" / "pd_model_gradient_boosting.joblib"
    if not gb_path.is_file() or gb_path.stat().st_size == 0:
        raise FileNotFoundError(f"Candidate GB model not created: {gb_path}")

    metrics_path = staging_dir / "reports" / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics file not created: {metrics_path}")
    with open(metrics_path, encoding="utf-8") as file:
        metrics = json.load(file)

    required_metrics = ("gb_roc_auc", "gb_precision", "gb_recall", "gb_f1")
    for key in required_metrics:
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid metric {key} in {metrics_path}: {value}")

    loaded_model = joblib.load(gb_path)
    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError(f"Loaded model has no predict_proba: {gb_path}")

    return {
        "staging_dir": str(staging_dir),
        "gb_model_path": str(gb_path),
        "metrics_path": str(metrics_path),
        "metrics": metrics,
        "gb_sha256": sha256_file(gb_path),
    }


def compare_candidate_with_current(
    staging_dir,
    current_model_path=None,
    min_roc_auc_delta=0.005,
    f1_tolerance=0.01,
    threshold=0.5,
    output_path=None,
    target=TARGET,
):
    staging_dir = Path(staging_dir)
    current_path = (
        Path(current_model_path)
        if current_model_path is not None
        else PROJECT_ROOT / "models" / "pd_model_gradient_boosting.joblib"
    )
    candidate_path = staging_dir / "models" / "pd_model_gradient_boosting.joblib"

    eval_path = staging_dir / "data" / "processed" / "test.csv"
    if not eval_path.is_file():
        raise FileNotFoundError(f"new_eval CSV not found: {eval_path}")
    for path in (current_path, candidate_path):
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

    eval_df = pd.read_csv(eval_path)
    if target not in eval_df.columns or eval_df.empty:
        raise ValueError(f"Invalid new_eval dataset: {eval_path}")
    if eval_df[target].nunique() != 2:
        raise ValueError("new_eval must contain both target classes")

    # Прямая загрузка через joblib, чтобы не брать модель из lru_cache API.
    current_model = joblib.load(current_path)
    candidate_model = joblib.load(candidate_path)

    X_eval = eval_df.drop(columns=[target, ID_COLUMN], errors="ignore")
    y_eval = eval_df[target].to_numpy()

    metrics_pair = {}
    for label, model in (("current", current_model), ("candidate", candidate_model)):
        proba = model.predict_proba(X_eval)[:, 1]
        pred = (proba >= threshold).astype(int)
        values = calculate_classification_metrics(y_eval, pred, proba)
        if values["roc_auc"] is None:
            raise ValueError(f"ROC-AUC is None for {label} model")
        metrics_pair[label] = values

    current_m = metrics_pair["current"]
    candidate_m = metrics_pair["candidate"]
    deltas = {}
    for key, cur_value in current_m.items():
        cand_value = candidate_m[key]
        deltas[key] = (
            float(cand_value - cur_value)
            if cur_value is not None and cand_value is not None
            else None
        )

    roc_auc_delta = deltas["roc_auc"]
    f1_delta = deltas["f1"]
    fail_reasons = []
    if roc_auc_delta <= min_roc_auc_delta:
        fail_reasons.append(
            f"roc_auc delta {roc_auc_delta:+.4f} <= min_roc_auc_delta "
            f"{min_roc_auc_delta:.4f}"
        )
    if f1_delta < -f1_tolerance:
        fail_reasons.append(f"f1 delta {f1_delta:+.4f} < allowed {-f1_tolerance:.4f}")

    if fail_reasons:
        decision = "keep_current"
        reason = "; ".join(fail_reasons)
    else:
        decision = "promote"
        reason = (
            f"roc_auc improved by {roc_auc_delta:+.4f} "
            f"(> {min_roc_auc_delta:.4f}) and f1 delta {f1_delta:+.4f} "
            f"(allowed >= {-f1_tolerance:.4f})"
        )

    current_sha = sha256_file(current_path)
    candidate_sha = sha256_file(candidate_path)
    result = {
        "decision": decision,
        "reason": reason,
        "min_roc_auc_delta": float(min_roc_auc_delta),
        "f1_tolerance": float(f1_tolerance),
        "decision_threshold": float(threshold),
        "eval_rows": int(len(eval_df)),
        "eval_positive_rate": float(eval_df[target].mean()),
        "current_model": {
            "path": str(current_path),
            "sha256": current_sha,
            "model_version": current_sha[:12],
            "metrics": current_m,
        },
        "candidate_model": {
            "path": str(candidate_path),
            "sha256": candidate_sha,
            "model_version": candidate_sha[:12],
            "metrics": candidate_m,
        },
        "deltas": deltas,
    }

    out_path = (
        Path(output_path)
        if output_path is not None
        else staging_dir / "comparison.json"
    )
    atomic_write_json(out_path, result)
    return result


def _archive_snapshots_to_dir(staging_dir, archive_dir, manifest_batches):
    staging_dir = Path(staging_dir)
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)

    for batch in manifest_batches:
        archive_name = batch["archive_name"]
        if Path(archive_name).name != archive_name or not archive_name:
            raise ValueError(f"Unsafe archive_name: {archive_name}")
        snapshot_path = staging_dir / "snapshots" / archive_name
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")
        if sha256_file(snapshot_path) != batch["sha256"]:
            raise ValueError(f"Snapshot checksum mismatch: {snapshot_path}")

        dest_path = archive_dir / archive_name
        _atomic_copy_file(snapshot_path, dest_path, expected_sha256=batch["sha256"])


def log_retraining_mlflow(comparison, manifest, summary, mlflow_dir):
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow is not installed; skipping MLflow logging")
        return False

    mlflow_dir = Path(mlflow_dir)
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    db_path = mlflow_dir / "mlflow_retrain.db"
    tracking_uri = f"sqlite:///{db_path.resolve().as_posix()}"
    artifact_uri = (mlflow_dir / "artifacts").resolve().as_uri()
    experiment_name = "Credit_Default_Retraining"

    old_tracking_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(tracking_uri)
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            mlflow.create_experiment(experiment_name, artifact_location=artifact_uri)
        mlflow.set_experiment(experiment_name)

        current_m = comparison["current_model"]["metrics"]
        candidate_m = comparison["candidate_model"]["metrics"]
        params = {
            "decision": summary["decision"],
            "eval_fraction": manifest["eval_fraction"],
            "fit_rows": manifest["fit_rows"],
            "eval_rows": manifest["eval_rows"],
            "archive_rows_used": manifest["archive_rows_used"],
            "min_roc_auc_delta": comparison["min_roc_auc_delta"],
            "f1_tolerance": comparison["f1_tolerance"],
            "decision_threshold": comparison["decision_threshold"],
            "current_model_version": comparison["current_model"]["model_version"],
            "current_sha256": comparison["current_model"]["sha256"],
            "candidate_model_version": comparison["candidate_model"]["model_version"],
            "candidate_sha256": comparison["candidate_model"]["sha256"],
        }
        params["published_model_version"] = summary["current_model_version"]

        metrics = {}
        for key, value in current_m.items():
            if value is not None and math.isfinite(value):
                metrics[f"current_{key}"] = float(value)
        for key, value in candidate_m.items():
            if value is not None and math.isfinite(value):
                metrics[f"candidate_{key}"] = float(value)
        for key in ("roc_auc", "f1"):
            value = comparison["deltas"][key]
            if value is not None and math.isfinite(value):
                metrics[f"{key}_delta"] = float(value)

        with mlflow.start_run(run_name=f"retrain_{summary['decision']}"):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "decision": summary["decision"],
                    "decision_reason": summary["reason"],
                    "run_id": str(summary["run_id"] or ""),
                }
            )
    finally:
        mlflow.set_tracking_uri(old_tracking_uri)

    return True


def finalize_retraining_cycle(
    staging_dir,
    current_model_path,
    archive_dir,
    state_path,
    backups_dir=None,
    mlflow_dir=None,
    run_id=None,
    log_mlflow=True,
    target=TARGET,
):
    staging_dir = Path(staging_dir)
    current_model_path = Path(current_model_path)
    archive_dir = Path(archive_dir)
    state_path = Path(state_path)
    retrain_root = state_path.parent

    backups_dir = (
        Path(backups_dir) if backups_dir is not None else retrain_root / "backups"
    )
    mlflow_dir = Path(mlflow_dir) if mlflow_dir is not None else retrain_root / "mlflow"
    pending_path = retrain_root / "pending_promotion.json"

    manifest_path = staging_dir / "manifest.json"
    comparison_path = staging_dir / "comparison.json"
    if not manifest_path.is_file() or not comparison_path.is_file():
        raise FileNotFoundError(
            "manifest.json and comparison.json are required before finalize; "
            "batches are not archived or marked processed"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    decision = comparison["decision"]
    if decision not in ("promote", "keep_current"):
        raise ValueError(f"Unknown comparison decision: {decision}")

    run_id_str = str(run_id or manifest.get("run_id") or "")

    candidate_model_path = staging_dir / "models" / "pd_model_gradient_boosting.joblib"
    if not candidate_model_path.is_file():
        raise FileNotFoundError(f"Candidate model not found: {candidate_model_path}")
    cand_sha = sha256_file(candidate_model_path)
    if cand_sha != comparison["candidate_model"]["sha256"]:
        raise ValueError("Candidate model changed after comparison")

    # Гарантируем, что state.json с версией текущей модели уже существует до транзакции.
    init_state(state_path, current_model_path)
    state = read_state(state_path)
    if run_id_str and state.get("last_finalized_run_id") == run_id_str:
        summary_path = retrain_root / "retrain_summary.json"
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("run_id") == run_id_str:
                return existing
        return {"already_finalized": True, "run_id": run_id_str, "decision": decision}

    # Снапшоты партий копируются в архив; state.json обновится в конце.
    _archive_snapshots_to_dir(staging_dir, archive_dir, manifest["batches"])

    backup_path = None
    if decision == "promote":
        old_sha = sha256_file(current_model_path)
        old_version = old_sha[:12]
        backup_path = backups_dir / f"pd_model_gradient_boosting_{old_version}.joblib"
        _atomic_copy_file(current_model_path, backup_path, expected_sha256=old_sha)
        if sha256_file(backup_path) != old_sha:
            raise RuntimeError("Backup SHA-256 verification failed")

        journal = {
            "run_id": run_id_str,
            "created_at": _utc_now_iso(),
            "old_model_sha256": old_sha,
            "old_model_version": old_version,
            "backup_path": str(backup_path.resolve()),
            "new_model_sha256": cand_sha,
            "new_model_version": cand_sha[:12],
            "target_model_path": str(current_model_path.resolve()),
        }
        atomic_write_json(pending_path, journal)

        # Проверяем кандидата до переключения production-модели.
        cand_model = joblib.load(candidate_model_path)
        preview_df = pd.read_csv(staging_dir / "data" / "processed" / "test.csv").drop(
            columns=[target, ID_COLUMN], errors="ignore"
        )
        proba_preview = cand_model.predict_proba(preview_df.head(5))
        if len(proba_preview) != min(5, len(preview_df)):
            raise ValueError("Candidate predict_proba sanity check failed")

        # Временный файл и os.replace внутри одной папки models/ (один mount).
        _atomic_copy_file(
            candidate_model_path, current_model_path, expected_sha256=cand_sha
        )

    # Формируем обновление реестра партий и текущей версии модели.
    state = read_state(state_path)
    current_seqs = [
        int(record["seq"])
        for record in state.get("batches", {}).values()
        if isinstance(record.get("seq"), int)
    ]
    next_seq = max(current_seqs) + 1 if current_seqs else 1

    final_model_sha = (
        cand_sha if decision == "promote" else sha256_file(current_model_path)
    )
    final_model_version = final_model_sha[:12]

    for batch in manifest["batches"]:
        existing = state["batches"].get(batch["filename"])
        if (
            existing
            and existing.get("status") == "evaluated"
            and existing.get("sha256") == batch["sha256"]
        ):
            # Эта версия партии уже заархивирована ранее — не дублируем и seq не меняем.
            continue

        seq_value = next_seq
        next_seq += 1
        state["batches"][batch["filename"]] = {
            "sha256": batch["sha256"],
            "archive_name": batch["archive_name"],
            "seq": seq_value,
            "status": "evaluated",
            "decision": decision,
            "reason": comparison["reason"],
            "rows": int(batch["rows"]),
            "model_version": final_model_version,
            "run_id": run_id_str,
            "updated_at": _utc_now_iso(),
        }

    if decision == "promote":
        state["previous_model"] = {
            "version": old_version,
            "sha256": old_sha,
            "backup_path": str(backup_path.resolve()),
        }
    state["current_model_version"] = final_model_version
    state["current_model_sha256"] = final_model_sha
    if run_id_str:
        state["last_finalized_run_id"] = run_id_str
    state["updated_at"] = _utc_now_iso()

    # Если здесь произойдёт ошибка, pending_promotion.json останется для recover().
    write_state(state_path, state)

    # pending-файл удаляем только после успешного обновления state.json.
    if decision == "promote":
        pending_path.unlink(missing_ok=True)

    runs_dir = retrain_root / "runs"
    run_folder_name = (
        safe_run_dirname(run_id_str) if run_id_str else f"run_{int(time.time())}"
    )
    run_dest = runs_dir / run_folder_name
    run_dest.mkdir(parents=True, exist_ok=True)
    copy_pairs = [
        (manifest_path, "manifest.json"),
        (comparison_path, "comparison.json"),
        (staging_dir / "reports" / "metrics.json", "metrics.json"),
        (
            staging_dir / "reports" / "figures" / "roc_curve_comparison.png",
            "roc_curve_comparison.png",
        ),
        (candidate_model_path, "candidate_gb.joblib"),
    ]
    for src_file, dest_name in copy_pairs:
        if src_file.is_file():
            shutil.copy2(src_file, run_dest / dest_name)

    summary = {
        "status": "completed",
        "run_id": run_id_str,
        "decision": decision,
        "promoted": decision == "promote",
        "reason": comparison["reason"],
        "finished_at": _utc_now_iso(),
        "current_model_version": state["current_model_version"],
        "current_model_sha256": state["current_model_sha256"],
        "model_version_before_cycle": (
            sha256_file(current_model_path)[:12]
            if decision != "promote"
            else old_version
        ),
        "metrics": {
            "current": comparison["current_model"]["metrics"],
            "candidate": comparison["candidate_model"]["metrics"],
            "deltas": comparison["deltas"],
        },
        "eval_rows": comparison["eval_rows"],
        "batches": [
            {
                "filename": batch["filename"],
                "sha256": batch["sha256"],
                "archive_name": batch["archive_name"],
            }
            for batch in manifest["batches"]
        ],
        "archive_dir": str(archive_dir),
        "backup_path": str(backup_path) if backup_path is not None else None,
        "restart_backend_required": decision == "promote",
        "restart_backend_command": (
            "docker compose restart backend" if decision == "promote" else None
        ),
    }

    summary["mlflow_logged"] = (
        log_retraining_mlflow(comparison, manifest, summary, mlflow_dir)
        if log_mlflow
        else False
    )
    atomic_write_json(retrain_root / "retrain_summary.json", summary)
    append_history(retrain_root / "retrain_history.jsonl", summary)

    # Цикл успешно зафиксирован — удаляем только тяжёлые временные файлы staging.
    cleanup_staging_temp(staging_dir)
    return summary


def cleanup_staging_temp(staging_dir):
    staging_dir = Path(staging_dir)
    temp_dirs = ("src", "data", "snapshots", "gx_work", "mlruns")
    temp_files = ("mlflow.db", "mlflow.db-wal", "mlflow.db-shm")

    for name in temp_dirs:
        target = staging_dir / name
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
        except OSError as exc:
            logger.warning("Could not remove staging temp dir %s: %s", target, exc)

    for name in temp_files:
        target = staging_dir / name
        try:
            if target.is_file():
                target.unlink()
        except OSError as exc:
            logger.warning("Could not remove staging temp file %s: %s", target, exc)


def _load_model_checked(model_path):
    model = joblib.load(model_path)
    if not hasattr(model, "predict_proba"):
        raise ValueError(f"File does not contain a classifier: {model_path}")
    return model


def recover_incomplete_promotion(state_path=None, current_model_path=None):
    state_path = Path(
        state_path
        if state_path is not None
        else PROJECT_ROOT / "reports" / "retraining" / "state.json"
    )
    current_model_path = Path(
        current_model_path
        if current_model_path is not None
        else PROJECT_ROOT / "models" / "pd_model_gradient_boosting.joblib"
    )
    retrain_root = state_path.parent
    pending_path = retrain_root / "pending_promotion.json"
    history_path = retrain_root / "retrain_history.jsonl"

    if not pending_path.is_file():
        if state_path.is_file() and current_model_path.is_file():
            state = read_state(state_path)
            actual_sha = sha256_file(current_model_path)
            if state.get("current_model_sha256") != actual_sha:
                # Модель изменена вне промоушна Stage 7 (например вручную или DVC).
                state["previous_model_sha256"] = state.get("current_model_sha256")
                state["current_model_sha256"] = actual_sha
                state["current_model_version"] = actual_sha[:12]
                state["updated_at"] = _utc_now_iso()
                write_state(state_path, state)
                entry = {
                    "status": "recovered",
                    "action": "synced_state_to_external_model_change",
                    "rolled_back": False,
                    "model_version": actual_sha[:12],
                    "at": _utc_now_iso(),
                }
                append_history(history_path, entry)
                return entry
        return {"recovered": False, "action": "none", "rolled_back": False}

    journal = json.loads(pending_path.read_text(encoding="utf-8"))
    state = read_state(state_path)
    state_sha = state.get("current_model_sha256")
    if not state_sha:
        raise ValueError(
            "state.json has no current_model_sha256 while pending_promotion.json exists"
        )
    actual_sha = sha256_file(current_model_path)

    if actual_sha == state_sha:
        # state.json уже обновлён — успешную публикацию не откатываем.
        entry = {
            "status": "recovered",
            "action": "cleared_stale_pending_journal",
            "rolled_back": False,
            "model_version": state_sha[:12],
            "run_id": journal.get("run_id"),
            "at": _utc_now_iso(),
        }
        append_history(history_path, entry)
        pending_path.unlink(missing_ok=True)
        return entry

    # Модель заменена, а state.json не обновился: нужен проверенный бэкап для отката.
    backup_path = Path(journal["backup_path"])
    if not backup_path.is_file():
        raise FileNotFoundError(
            f"Pending backup is missing; model left unchanged. Backup: {backup_path}"
        )
    if sha256_file(backup_path) != journal.get("old_model_sha256"):
        raise ValueError(
            f"Backup SHA-256 differs from journal; model unchanged: {backup_path}"
        )
    if journal.get("old_model_sha256") != state_sha:
        raise ValueError(
            "Backup version differs from state.json current_model_sha256; "
            f"manual check needed. Backup: {backup_path}"
        )
    _load_model_checked(backup_path)

    # Восстанавливаем бэкап атомарно через временный файл внутри models/.
    _atomic_copy_file(backup_path, current_model_path, expected_sha256=state_sha)
    if sha256_file(current_model_path) != state_sha:
        raise RuntimeError("Model checksum after recovery does not match state.json")

    entry = {
        "status": "recovered",
        "action": "rollback_to_backup",
        "rolled_back": True,
        "run_id": journal.get("run_id"),
        "from_sha256": actual_sha,
        "to_sha256": state_sha,
        "to_model_version": state_sha[:12],
        "backup_path": str(backup_path),
        "at": _utc_now_iso(),
    }
    append_history(history_path, entry)
    pending_path.unlink(missing_ok=True)
    return entry


def rollback_to_backup(backup_path, state_path=None, current_model_path=None):
    backup_path = Path(backup_path)
    state_path = Path(
        state_path
        if state_path is not None
        else PROJECT_ROOT / "reports" / "retraining" / "state.json"
    )
    current_model_path = Path(
        current_model_path
        if current_model_path is not None
        else PROJECT_ROOT / "models" / "pd_model_gradient_boosting.joblib"
    )
    retrain_root = state_path.parent
    history_path = retrain_root / "retrain_history.jsonl"

    if not backup_path.is_file():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    _load_model_checked(backup_path)

    backup_sha = sha256_file(backup_path)
    prev_sha = sha256_file(current_model_path) if current_model_path.is_file() else None
    prev_backup_path = None
    if prev_sha and prev_sha != backup_sha:
        prev_backup_path = (
            retrain_root
            / "backups"
            / f"pd_model_gradient_boosting_{prev_sha[:12]}.joblib"
        )
        _atomic_copy_file(
            current_model_path, prev_backup_path, expected_sha256=prev_sha
        )

    _atomic_copy_file(backup_path, current_model_path, expected_sha256=backup_sha)

    state = read_state(state_path)
    if prev_backup_path is not None:
        state["previous_model"] = {
            "version": prev_sha[:12],
            "sha256": prev_sha,
            "backup_path": str(prev_backup_path.resolve()),
        }
    state["current_model_version"] = backup_sha[:12]
    state["current_model_sha256"] = backup_sha
    state["updated_at"] = _utc_now_iso()
    write_state(state_path, state)

    entry = {
        "status": "manual_rollback",
        "action": "manual_rollback",
        "backup_path": str(backup_path),
        "model_version": backup_sha[:12],
        "sha256": backup_sha,
        "at": _utc_now_iso(),
    }
    append_history(history_path, entry)

    return {
        "rolled_back": True,
        "model_version": backup_sha[:12],
        "sha256": backup_sha,
        "restart_backend_required": True,
        "restart_backend_command": "docker compose restart backend",
    }
