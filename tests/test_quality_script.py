import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pd_model.monitoring import ab_testing

ROOT = Path(__file__).resolve().parents[1]
TARGET = "default.payment.next.month"


def _write_labeled_csv(path, rows=120, seed=1):
    rng = np.random.default_rng(seed)
    data = {
        "LIMIT_BAL": rng.uniform(10000, 200000, rows),
        "SEX": rng.choice([1, 2], rows),
        "EDUCATION": rng.choice([1, 2, 3], rows),
        "MARRIAGE": rng.choice([1, 2], rows),
        "AGE": rng.integers(21, 65, rows),
        "PAY_0": rng.choice([-1, 0, 2], rows),
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        **{f"BILL_AMT{i}": rng.uniform(0, 50000, rows) for i in range(1, 7)},
        **{f"PAY_AMT{i}": rng.uniform(0, 5000, rows) for i in range(1, 7)},
    }
    df = pd.DataFrame(data)
    df[TARGET] = ([0, 1] * (rows // 2))[:rows]
    df.to_csv(path, index=False)
    return df


def _run_script(args, env_extra=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("MONITORING_LOG_SECRET_KEY", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_quality_monitoring.py"), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_quality_script_labeled_pair_and_self_path_guard(tmp_path):
    ref_csv = tmp_path / "ref.csv"
    cur_csv = tmp_path / "cur.csv"
    _write_labeled_csv(ref_csv, seed=1)
    _write_labeled_csv(cur_csv, seed=2)
    out = tmp_path / "out"

    run = _run_script(
        [
            "--reference-path",
            str(ref_csv),
            "--current-path",
            str(cur_csv),
            "--output-dir",
            str(out),
        ]
    )
    assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"
    summary = json.loads((out / "quality_summary.json").read_text(encoding="utf-8"))
    assert summary["labels_available"] is True
    assert summary["mode"] == "offline_labeled_pair"
    assert summary["baseline"]["rows"] == 120
    assert summary["current"]["rows"] == 120
    assert (out / "quality_history.jsonl").exists()

    summary_before = (out / "quality_summary.json").read_text(encoding="utf-8")
    same_run = _run_script(
        [
            "--reference-path",
            str(ref_csv),
            "--current-path",
            str(ref_csv),
            "--output-dir",
            str(out),
        ]
    )
    assert same_run.returncode == 1
    assert "самим собой" in same_run.stdout
    assert (out / "quality_summary.json").read_text(encoding="utf-8") == summary_before


def test_quality_script_compare_models_saves_files(tmp_path):
    eval_csv = tmp_path / "eval.csv"
    _write_labeled_csv(eval_csv, rows=80, seed=5)
    out = tmp_path / "out"

    run = _run_script(
        [
            "--compare-models",
            "gradient_boosting,onnx",
            "--eval-path",
            str(eval_csv),
            "--output-dir",
            str(out),
        ]
    )
    assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"

    comparison = json.loads((out / "ab_comparison.json").read_text(encoding="utf-8"))
    assert comparison["rows"] == 80
    assert (out / "ab_comparison.csv").stat().st_size > 0
    summary = json.loads((out / "quality_summary.json").read_text(encoding="utf-8"))
    assert set(summary["by_model_variant"]) == {"gradient_boosting", "onnx"}


def test_quality_script_inference_log_without_labels_is_explicit(tmp_path):
    secret = "script-secret"
    log_path = tmp_path / "inference.jsonl"
    record = {
        "request_key": ab_testing.compute_request_key("req-1", secret_key=secret),
        "model_variant": "gradient_boosting",
        "model_version": "gb-v1",
        "prediction": 1,
        "default_probability": 0.8,
    }
    log_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    out = tmp_path / "out"

    run = _run_script(["--inference-log", str(log_path), "--output-dir", str(out)])
    assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"
    summary = json.loads((out / "quality_summary.json").read_text(encoding="utf-8"))
    assert summary["labels_available"] is False
    assert summary["performance_degradation_detected"] is None
    assert summary["mode"] == "local_inference_log_unlabeled"

    labels_path = tmp_path / "labels.csv"
    pd.DataFrame({"request_id": ["req-1"], TARGET: [1]}).to_csv(
        labels_path, index=False
    )
    args = [
        "--inference-log",
        str(log_path),
        "--labels-path",
        str(labels_path),
        "--output-dir",
        str(out),
    ]

    no_secret_run = _run_script(args)
    assert no_secret_run.returncode == 1
    assert "MONITORING_LOG_SECRET_KEY" in no_secret_run.stdout

    wrong_secret_run = _run_script(
        args, env_extra={"MONITORING_LOG_SECRET_KEY": "wrong"}
    )
    assert wrong_secret_run.returncode == 1

    labeled_run = _run_script(args, env_extra={"MONITORING_LOG_SECRET_KEY": secret})
    assert labeled_run.returncode == 0, f"{labeled_run.stdout}\n{labeled_run.stderr}"
    labeled_summary = json.loads(
        (out / "quality_summary.json").read_text(encoding="utf-8")
    )
    assert labeled_summary["labels_available"] is True
    gb_block = labeled_summary["by_model_variant"]["gradient_boosting"]
    assert gb_block["samples"] == 1
    assert gb_block["model_version"] == "gb-v1"

    saved_good_summary = (out / "quality_summary.json").read_bytes()
    wrong_after_good = _run_script(
        args, env_extra={"MONITORING_LOG_SECRET_KEY": "wrong-again"}
    )
    assert wrong_after_good.returncode == 1
    assert (out / "quality_summary.json").read_bytes() == saved_good_summary

    filter_out = _run_script(
        args + ["--model-version", "other-version"],
        env_extra={"MONITORING_LOG_SECRET_KEY": secret},
    )
    assert filter_out.returncode == 1
    assert (out / "quality_summary.json").read_bytes() == saved_good_summary

    missing_log_out = tmp_path / "missing_out"
    missing_run = _run_script(
        [
            "--inference-log",
            str(tmp_path / "missing.jsonl"),
            "--output-dir",
            str(missing_log_out),
        ]
    )
    assert missing_run.returncode == 1
    assert not (missing_log_out / "quality_summary.json").exists()
