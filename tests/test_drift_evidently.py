import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

evidently_module = pytest.importorskip("evidently")
if getattr(evidently_module, "__file__", None) is None:
    pytest.skip("Пакет evidently не установлен (пустой каталог namespace)")

from pd_model.monitoring.ab_testing import get_model_version  # noqa: E402
from pd_model.monitoring.drift import (  # noqa: E402
    ID_COLUMN,
    RAW_FEATURES,
    TARGET,
    run_data_drift_report,
    run_prediction_drift_report,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_features_df(n, seed=11):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.normal(size=n) for col in RAW_FEATURES})
    for col in ("SEX", "EDUCATION", "MARRIAGE"):
        df[col] = rng.choice([1, 2], n)
    for col in ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        df[col] = rng.choice([-1, 0, 1], n)
    df[TARGET] = (rng.uniform(size=n) < 0.2).astype(int)
    return df


@pytest.fixture
def drift_frames():
    rng = np.random.default_rng(42)
    n = 300
    reference = pd.DataFrame(
        {
            "LIMIT_BAL": rng.normal(100000, 20000, n),
            "BILL_AMT1": rng.normal(50000, 15000, n),
            "AGE": rng.integers(21, 65, n),
            "SEX": rng.choice([1, 2], n),
            "EDUCATION": rng.choice([1, 2, 3], n),
            "PAY_0": rng.choice([-1, 0, 1, 2], n),
        }
    )
    current = reference.copy()
    return reference, current


def test_evidently_runs_and_excludes_target_and_id(drift_frames, tmp_path):
    ref, cur = drift_frames
    ref["ID"] = np.arange(len(ref))
    cur["ID"] = np.arange(len(cur)) + 100000
    ref[TARGET] = 0
    cur[TARGET] = 1

    columns = ["LIMIT_BAL", "BILL_AMT1", "AGE", "SEX"]
    snapshot, summary = run_data_drift_report(ref, cur, columns)

    html_path = tmp_path / "drift.html"
    json_path = tmp_path / "drift.json"
    snapshot.save_html(str(html_path))
    snapshot.save_json(str(json_path))

    assert html_path.stat().st_size > 0
    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert "metrics" in saved_json
    assert summary["features_total"] == len(columns)
    assert summary["drifted_columns_count"] == 0
    assert summary["data_drift_detected"] is False
    reported = {item["feature"] for item in summary["features"]}
    assert reported == set(columns)
    assert TARGET not in reported
    assert ID_COLUMN not in reported


def test_controlled_distribution_shift_detected(drift_frames):
    ref, cur = drift_frames
    columns = ["LIMIT_BAL", "BILL_AMT1", "AGE", "SEX", "EDUCATION", "PAY_0"]

    shifted = cur.copy()
    shifted["LIMIT_BAL"] = shifted["LIMIT_BAL"] + 400000
    shifted["BILL_AMT1"] = shifted["BILL_AMT1"] + 200000
    shifted["AGE"] = shifted["AGE"] + 30

    _, summary_low_share = run_data_drift_report(ref, shifted, columns, drift_share=0.4)
    _, summary_high_share = run_data_drift_report(
        ref, shifted, columns, drift_share=0.9
    )

    by_feature = {f["feature"]: f for f in summary_low_share["features"]}
    assert by_feature["LIMIT_BAL"]["drift_detected"] is True
    assert by_feature["BILL_AMT1"]["drift_detected"] is True
    assert by_feature["AGE"]["drift_detected"] is True
    assert by_feature["SEX"]["drift_detected"] is False
    assert summary_low_share["drifted_columns_count"] >= 3
    assert summary_low_share["data_drift_detected"] is True
    assert summary_high_share["data_drift_detected"] is False


def test_drift_validation_errors(drift_frames):
    ref, cur = drift_frames
    with pytest.raises(ValueError, match="не должен включаться"):
        run_data_drift_report(ref, cur, ["AGE", TARGET])
    with pytest.raises(ValueError, match="ID"):
        run_data_drift_report(ref, cur, ["AGE", ID_COLUMN])

    bad_cur = cur.drop(columns=["LIMIT_BAL"])
    with pytest.raises(ValueError, match="отсутствуют признаки"):
        run_data_drift_report(ref, bad_cur, ["AGE", "LIMIT_BAL"])

    with pytest.raises(ValueError, match="пуст"):
        run_data_drift_report(ref, ref.iloc[:0], ["AGE"])


def test_prediction_drift_separated_from_features():
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"default_probability": rng.beta(2, 8, 500)})
    cur_same = ref.copy()
    cur_shift = pd.DataFrame({"default_probability": rng.uniform(0, 1, 500)})

    _, same_summary = run_prediction_drift_report(ref, cur_same)
    assert same_summary["prediction_drift_detected"] is False

    _, shift_summary = run_prediction_drift_report(ref, cur_shift)
    assert shift_summary["prediction_drift_detected"] is True
    assert shift_summary["drift_score"] is not None
    assert (
        shift_summary["current_mean_probability"]
        > shift_summary["reference_mean_probability"]
    )

    bad = pd.DataFrame({"default_probability": [0.2, np.nan, 0.5]})
    with pytest.raises(ValueError, match="NaN"):
        run_prediction_drift_report(ref, bad)


def test_string_category_in_custom_features(drift_frames):
    ref, _ = drift_frames
    cur = ref.copy()
    ref = ref.copy()
    ref["AGE_GROUP"] = (["18-25", "26-35", "36-45"] * 100)[: len(ref)]
    cur["AGE_GROUP"] = "36-45"

    _, summary = run_data_drift_report(ref, cur, ["AGE", "AGE_GROUP"])
    age_group = next(f for f in summary["features"] if f["feature"] == "AGE_GROUP")
    assert age_group["drift_detected"] is True


def test_drift_cli_script_on_shifted_csv_and_inference_log(tmp_path):
    base = _make_features_df(400)

    ref_csv = tmp_path / "ref.csv"
    base.to_csv(ref_csv, index=False)

    shifted = base.copy()
    shift_cols = RAW_FEATURES[:13]
    for col in shift_cols:
        shifted[col] = shifted[col] + 50.0
    cur_csv = tmp_path / "shifted.csv"
    shifted.to_csv(cur_csv, index=False)

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    out1 = tmp_path / "cli_csv_out"
    run1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_drift_monitoring.py"),
            "--reference-path",
            str(ref_csv),
            "--current-path",
            str(cur_csv),
            "--reference-size",
            "0",
            "--output-dir",
            str(out1),
            "--fail-on-drift",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert run1.returncode == 2, f"{run1.stdout}\n{run1.stderr}"

    summary1 = json.loads((out1 / "drift_summary.json").read_text(encoding="utf-8"))
    assert summary1["mode"] == "offline_current_csv"
    assert summary1["data_drift_detected"] is True
    assert summary1["quality_assessment"]["labels_available"] is False
    assert (
        summary1["quality_assessment"]["concept_drift_assessment"]
        == "not_assessed_no_true_labels"
    )
    assert (out1 / "data_drift_report.html").stat().st_size > 0
    assert (out1 / "prediction_drift_report.html").stat().st_size > 0
    assert (out1 / "data_drift_evidently.json").stat().st_size > 0

    log_path = tmp_path / "inference.jsonl"
    records = []
    int_cols = {
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
    }
    for i in range(30):
        row_features = {
            col: (
                int(base.iloc[i][col]) if col in int_cols else float(base.iloc[i][col])
            )
            for col in RAW_FEATURES
        }
        variant = "onnx" if i % 2 == 0 else "gradient_boosting"
        records.append(
            {
                "request_key": f"key-{i}",
                "model_variant": variant,
                "model_version": get_model_version(variant),
                "prediction": 0,
                "default_probability": 0.3,
                "features": row_features,
            }
        )
    log_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )

    out2 = tmp_path / "cli_log_out"
    run2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_drift_monitoring.py"),
            "--reference-path",
            str(ref_csv),
            "--inference-log",
            str(log_path),
            "--variant",
            "onnx",
            "--reference-size",
            "0",
            "--output-dir",
            str(out2),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert run2.returncode == 0, f"{run2.stdout}\n{run2.stderr}"
    summary2 = json.loads((out2 / "drift_summary.json").read_text(encoding="utf-8"))
    assert summary2["mode"] == "local_inference_log"
    assert summary2["current_rows"] == 15
    assert summary2["is_offline_holdout"] is False
    assert summary2["model_version"] == get_model_version("onnx")


def test_drift_cli_rejects_version_mix_and_missing_features(tmp_path):
    ref = _make_features_df(150, seed=21)
    ref_csv = tmp_path / "ref.csv"
    ref.to_csv(ref_csv, index=False)

    onnx_version = get_model_version("onnx")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    def run_cli(log_path, out_dir, extra=None):
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_drift_monitoring.py"),
                "--reference-path",
                str(ref_csv),
                "--inference-log",
                str(log_path),
                "--variant",
                "onnx",
                "--reference-size",
                "0",
                "--output-dir",
                str(out_dir),
                *(extra or []),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    rows = []
    for i in range(40):
        version = onnx_version if i < 30 else "older-model-version"
        rows.append(
            {
                "request_key": f"k-{i}",
                "model_variant": "onnx",
                "model_version": version,
                "prediction": 0,
                "default_probability": 0.2,
                "features": ref.iloc[i][RAW_FEATURES].to_dict(),
            }
        )
    mixed_log = tmp_path / "mixed.jsonl"
    mixed_log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out_mixed = tmp_path / "out_mixed"
    r1 = run_cli(mixed_log, out_mixed)
    assert r1.returncode == 1 and "несколько версий" in r1.stdout
    assert not (out_mixed / "drift_summary.json").exists()

    out_filtered = tmp_path / "out_filtered"
    r2 = run_cli(mixed_log, out_filtered, extra=["--model-version", onnx_version])
    assert r2.returncode == 0, f"{r2.stdout}\n{r2.stderr}"
    summary = json.loads(
        (out_filtered / "drift_summary.json").read_text(encoding="utf-8")
    )
    assert summary["current_rows"] == 30
    assert summary["model_version"] == onnx_version

    for r in rows:
        r["model_version"] = "older-model-version"
    old_version_log = tmp_path / "old_version.jsonl"
    old_version_log.write_text(
        "".join(json.dumps(r) + "\n" for r in rows[:5]), encoding="utf-8"
    )
    out_old = tmp_path / "out_old"
    r3 = run_cli(old_version_log, out_old)
    assert r3.returncode == 1 and "не совпадает с версией" in r3.stdout
    assert not (out_old / "drift_summary.json").exists()

    for r in rows[:5]:
        r["model_version"] = onnx_version
        del r["features"]
    no_features_log = tmp_path / "no_features.jsonl"
    no_features_log.write_text(
        "".join(json.dumps(r) + "\n" for r in rows[:5]), encoding="utf-8"
    )
    out_nf = tmp_path / "out_nf"
    r4 = run_cli(no_features_log, out_nf)
    assert r4.returncode == 1 and "INFERENCE_LOG_FEATURES_ENABLED" in r4.stdout
    assert not (out_nf / "drift_summary.json").exists()
