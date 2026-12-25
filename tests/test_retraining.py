import ast
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.dummy import DummyClassifier

import pd_model.data.validation as validation_module
from pd_model.data.validation import REQUIRED_COLUMNS
from pd_model.retraining import pipeline

ROOT = Path(__file__).resolve().parents[1]
TARGET = pipeline.TARGET
ID_COLUMN = pipeline.ID_COLUMN

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


class _FixedProbaModel:
    def __init__(self, probas):
        self.probas = np.asarray(probas, dtype=float)

    def predict_proba(self, X):
        p = self.probas[: len(X)]
        return np.column_stack([1.0 - p, p])


def _load_cli_module():
    script_path = ROOT / "scripts" / "run_retraining_step.py"
    spec = importlib.util.spec_from_file_location("run_retraining_step", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load_cli_module()


def _make_df(n, seed=1, start_id=1, ids=None, single_class=None, shift=False):
    rng = np.random.default_rng(seed)
    row_ids = (
        np.arange(start_id, start_id + n) if ids is None else np.asarray(ids, dtype=int)
    )
    if single_class is not None:
        target = np.full(n, single_class, dtype=int)
    else:
        target = (np.arange(n) % 4 == 0).astype(int)

    data = {
        "ID": row_ids.astype(int),
        "LIMIT_BAL": rng.integers(20000, 300000, n),
        "SEX": rng.choice([1, 2], n).astype(int),
        "EDUCATION": rng.choice([1, 2, 3], n).astype(int),
        "MARRIAGE": rng.choice([1, 2], n).astype(int),
        "AGE": rng.integers(21, 65, n).astype(int),
        "default.payment.next.month": target,
    }
    for col in PAY_COLS:
        data[col] = rng.choice([-1, 0, 1], n).astype(int)
    for i in range(1, 7):
        data[f"BILL_AMT{i}"] = rng.uniform(1000, 100000, n)
        data[f"PAY_AMT{i}"] = rng.uniform(500, 10000, n)

    df = pd.DataFrame(data)[REQUIRED_COLUMNS]
    if shift:
        shifted = [
            "LIMIT_BAL",
            "BILL_AMT1",
            "BILL_AMT2",
            "BILL_AMT3",
            "BILL_AMT4",
            "BILL_AMT5",
        ]
        for col in shifted:
            df[col] = df[col] + 1000000.0
        df["PAY_AMT1"] = df["PAY_AMT1"] + 500000.0
        df["PAY_AMT2"] = df["PAY_AMT2"] + 500000.0
    return df


def _save_batch(incoming_dir, filename, df):
    path = Path(incoming_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return {
        "filename": filename,
        "path": str(path),
        "sha256": pipeline.sha256_file(path),
        "size": path.stat().st_size,
    }


def _write_base_train(path, df=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = _make_df(80, seed=100, start_id=1) if df is None else df
    feat_df = pipeline.create_features(df)
    feat_df.to_csv(path, index=False)
    return feat_df


def _put_in_archive(state, archive_dir, item, seq, decision="keep_current"):
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_name = pipeline.make_archive_name(item["filename"], item["sha256"])
    shutil.copy2(item["path"], archive_dir / archive_name)
    state.setdefault("batches", {})[item["filename"]] = {
        "sha256": item["sha256"],
        "archive_name": archive_name,
        "seq": seq,
        "status": "evaluated",
        "decision": decision,
        "rows": item.get("rows", 0),
        "updated_at": "2026-12-24T00:00:00+00:00",
    }
    return archive_name


def _hashes_in_dir(directory):
    directory = Path(directory)
    return {
        str(p.relative_to(directory)): pipeline.sha256_file(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


# --- SHA-256 и обнаружение файлов ---


def test_sha256_file_and_find_new_batches(tmp_path):
    file_path = tmp_path / "a.csv"
    file_path.write_bytes(b"hello world")
    assert (
        pipeline.sha256_file(file_path)
        == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    )

    incoming = tmp_path / "incoming"
    _save_batch(incoming, "b.csv", _make_df(10, start_id=1))
    _save_batch(incoming, "a.csv", _make_df(10, start_id=20))
    # Не CSV и временные файлы должны игнорироваться.
    (incoming / "notes.txt").write_text("not csv", encoding="utf-8")
    (incoming / ".partial.csv").write_text("hidden", encoding="utf-8")
    (incoming / "b.csv.tmp").write_text("tmp", encoding="utf-8")

    found = pipeline.find_new_batches(incoming, {"batches": {}})
    assert [item["filename"] for item in found] == ["a.csv", "b.csv"]
    assert pipeline.find_new_batches(tmp_path / "no_such_dir", {}) == []


def test_changed_csv_detected_again(tmp_path):
    incoming = tmp_path / "incoming"
    first = _save_batch(incoming, "batch.csv", _make_df(20, start_id=1))
    state = {
        "batches": {
            "batch.csv": {
                "sha256": first["sha256"],
                "status": "evaluated",
                "archive_name": "x.csv",
            }
        }
    }
    assert pipeline.find_new_batches(incoming, state) == []

    # Перезаписываем тот же файл другим содержимым -> новый SHA-256.
    _save_batch(incoming, "batch.csv", _make_df(20, seed=2, start_id=50))
    changed = pipeline.find_new_batches(incoming, state)
    assert len(changed) == 1
    assert changed[0]["sha256"] != first["sha256"]


# --- state.json и атомарная запись ---


def test_state_read_write_and_init(tmp_path):
    state_path = tmp_path / "nested" / "state.json"
    assert pipeline.read_state(state_path) == {"batches": {}}

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"fake model content")
    state = pipeline.init_state(state_path, model_path)
    assert state["current_model_version"] == pipeline.sha256_file(model_path)[:12]
    assert state["current_model_sha256"] == pipeline.sha256_file(model_path)
    assert state["batches"] == {}

    state["batches"]["a.csv"] = {"sha256": "abc", "status": "evaluated"}
    pipeline.write_state(state_path, state)
    loaded = pipeline.read_state(state_path)
    assert loaded["batches"]["a.csv"]["sha256"] == "abc"

    # Повторный init_state не перезаписывает уже существующий state.json.
    loaded2 = pipeline.init_state(state_path, tmp_path / "other.joblib")
    assert "a.csv" in loaded2["batches"]


def test_atomic_state_write_keeps_old_on_failure_and_cleans_tmp(tmp_path):
    state_path = tmp_path / "state.json"
    pipeline.write_state(state_path, {"batches": {"old": {"n": 1}}})
    before = state_path.read_bytes()

    with pytest.raises(TypeError):
        pipeline.atomic_write_json(state_path, {"bad": object()})

    assert state_path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []

    # Короткий JSON не оставляет хвоста от длинного.
    pipeline.write_state(state_path, {"batches": {}})
    assert pipeline.read_state(state_path) == {"batches": {}}
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"batches": {}}


# --- Статусы unlabeled и восстановление после меток ---


def test_unlabeled_marked_once_and_processed_after_labels_added(tmp_path):
    incoming = tmp_path / "incoming"
    state_path = tmp_path / "state.json"

    raw_df = _make_df(30, start_id=500).drop(columns=[TARGET])
    _save_batch(incoming, "unlabeled.csv", raw_df)
    _save_batch(incoming, "labeled.csv", _make_df(30, start_id=600))

    first = pipeline.scan_incoming_batches(incoming, state_path)
    assert len(first["unlabeled"]) == 1
    assert first["unlabeled"][0]["filename"] == "unlabeled.csv"
    assert [x["filename"] for x in first["labeled"]] == ["labeled.csv"]

    saved_state = pipeline.read_state(state_path)
    assert saved_state["batches"]["unlabeled.csv"]["status"] == "unlabeled"

    # Второй сканирование того же файла не повторяет пометку и не выбирает его.
    second = pipeline.scan_incoming_batches(incoming, state_path)
    assert second["unlabeled"] == []
    assert [x["filename"] for x in second["labeled"]] == ["labeled.csv"]

    # Появляются метки -> SHA-256 меняется -> партия снова обнаруживается.
    labeled_version = _make_df(30, seed=99, start_id=500)
    labeled_item = _save_batch(incoming, "unlabeled.csv", labeled_version)
    third = pipeline.scan_incoming_batches(incoming, state_path)
    labeled_names = [x["filename"] for x in third["labeled"]]
    assert "unlabeled.csv" in labeled_names
    assert labeled_item["sha256"] != first["unlabeled"][0]["sha256"]

    # После успешной обработки новой версии партия больше не выбирается.
    saved_state = pipeline.read_state(state_path)
    saved_state["batches"]["unlabeled.csv"] = {
        "sha256": labeled_item["sha256"],
        "status": "evaluated",
        "archive_name": pipeline.make_archive_name(
            "unlabeled.csv", labeled_item["sha256"]
        ),
        "seq": 1,
    }
    pipeline.write_state(state_path, saved_state)
    remaining_new = pipeline.find_new_batches(incoming, saved_state)
    assert [x["filename"] for x in remaining_new] == ["labeled.csv"]


# --- validate_data и изолированные expectations ---


def test_validate_batch_isolates_expectations_and_restores_original(
    tmp_path, monkeypatch
):
    source_dir = tmp_path / "source_expectations"
    shutil.copytree(
        pipeline.DEFAULT_EXPECTATIONS_DIR,
        source_dir,
        ignore=shutil.ignore_patterns("validations", "__pycache__"),
    )
    before_hashes = _hashes_in_dir(source_dir)

    original_expect_dir = validation_module.EXPECTATIONS_DIR
    real_validate = validation_module.validate_data
    seen_dirs = []
    seen_exists = []

    def spy_validate(df):
        seen_dirs.append(validation_module.EXPECTATIONS_DIR)
        seen_exists.append(validation_module.EXPECTATIONS_DIR.exists())
        return real_validate(df)

    monkeypatch.setattr(validation_module, "validate_data", spy_validate)

    sample = _make_df(40, seed=7)
    work_dir = tmp_path / "gx_work"
    out = pipeline.validate_batch(sample, source_dir, work_dir)

    assert len(out) == 40
    assert len(seen_dirs) == 1
    assert seen_dirs[0] != original_expect_dir
    assert str(seen_dirs[0]).startswith(str(work_dir))
    assert seen_exists == [True]
    # Временная копия удалена после проверки, а исходный каталог не тронут.
    assert not seen_dirs[0].exists()
    # После вызова исходная переменная модуля восстановлена.
    assert validation_module.EXPECTATIONS_DIR == original_expect_dir
    assert _hashes_in_dir(source_dir) == before_hashes


def test_expectations_restored_on_error_and_invalid_batches_rejected(tmp_path):
    original_expect_dir = validation_module.EXPECTATIONS_DIR
    source_dir = pipeline.DEFAULT_EXPECTATIONS_DIR
    before_hashes = _hashes_in_dir(source_dir)

    bad_sex = _make_df(30)
    bad_sex.loc[0, "SEX"] = 99
    with pytest.raises(ValueError):
        pipeline.validate_batch(bad_sex, source_dir, tmp_path / "work")

    assert validation_module.EXPECTATIONS_DIR == original_expect_dir
    assert _hashes_in_dir(source_dir) == before_hashes

    # Ошибка до входа в GX (не хватает колонок / пустая выборка).
    with pytest.raises(ValueError):
        pipeline.validate_batch(
            _make_df(10).drop(columns=["LIMIT_BAL"]),
            source_dir,
            tmp_path / "work2",
        )
    with pytest.raises(ValueError):
        pipeline.validate_batch(_make_df(0), source_dir, tmp_path / "work2")

    # Проверка уникальности ID и типа AGE работает и на копии expectations.
    dup = _make_df(20)
    dup.loc[1, "ID"] = dup.loc[0, "ID"]
    with pytest.raises(ValueError):
        pipeline.validate_batch(dup, source_dir, tmp_path / "work3")
    float_age = _make_df(20)
    float_age["AGE"] = float_age["AGE"].astype(float)
    with pytest.raises(TypeError):
        pipeline.validate_batch(float_age, source_dir, tmp_path / "work4")


def test_prepare_training_data_runs_real_validation_on_archive_and_new(
    tmp_path,
):
    base_train_path = tmp_path / "base_train.csv"
    _write_base_train(base_train_path)
    incoming = tmp_path / "incoming"
    archive_dir = tmp_path / "archive"
    state = {"batches": {}}

    arch_item = _save_batch(incoming, "arch.csv", _make_df(20, start_id=200))
    _put_in_archive(state, archive_dir, arch_item, seq=1)

    # Новая партия с нарушением правил -> проверка валидации блокирует подготовку.
    bad_new = _save_batch(incoming, "bad.csv", _make_df(20, start_id=300))
    df_bad = pd.read_csv(bad_new["path"])
    df_bad.loc[0, "PAY_AMT1"] = -50.0
    bad_new = _save_batch(incoming, "bad.csv", df_bad)

    with pytest.raises(ValueError):
        pipeline.prepare_training_data(
            [bad_new],
            base_train_path,
            archive_dir,
            state,
            config={"eval_fraction": 0.25, "min_eval_rows": 3},
            expectations_source_dir=pipeline.DEFAULT_EXPECTATIONS_DIR,
            gx_work_dir=tmp_path / "gx",
            run_validation=True,
        )


# --- PSI и дрейф ---


def test_psi_detects_controlled_drift_and_ignores_iid():
    ref = _make_df(500, seed=10, start_id=1)
    same = _make_df(500, seed=11, start_id=1000)
    shifted = _make_df(200, seed=12, start_id=2000, shift=True)

    iid_drift = pipeline.detect_batch_drift(
        ref, same, psi_threshold=0.25, share_threshold=0.3
    )
    assert iid_drift["batch_drift_detected"] is False
    assert len(iid_drift["psi"]) == len(pipeline.PSI_FEATURES)

    real_drift = pipeline.detect_batch_drift(
        ref, shifted, psi_threshold=0.25, share_threshold=0.3
    )
    assert real_drift["batch_drift_detected"] is True
    assert real_drift["drift_share"] >= 0.3
    assert len(real_drift["drifted_features"]) >= 8
    for col in real_drift["drifted_features"]:
        assert real_drift["psi"][col] >= 0.25

    # Сдвиг одного признака не достигает порога доли признаков.
    one_feature = pipeline.detect_batch_drift(
        ref,
        shifted,
        psi_threshold=0.25,
        share_threshold=0.3,
        features=["LIMIT_BAL", "AGE", "PAY_AMT3", "BILL_AMT5"],
    )
    # В этом списке сдвинуты LIMIT_BAL и BILL_AMT5 (2 из 4 = 50% >= 30%).
    assert one_feature["batch_drift_detected"] is True

    empty_drift = pipeline.detect_batch_drift(ref, ref.iloc[0:0])
    assert empty_drift["batch_drift_detected"] is False


# --- drift_summary.json Stage 6 ---


def test_check_drift_summary_freshness_and_applicability(tmp_path):
    path = tmp_path / "drift_summary.json"
    now = 1_800_000_000.0
    base_report = {
        "generated_at_unix": now - 100,
        "mode": "offline_current_csv",
        "is_offline_holdout": False,
        "score_model": "gradient_boosting",
        "data_drift_detected": True,
        "drift_share": 0.6,
    }

    assert pipeline.check_drift_summary(None)["usable"] is False
    assert pipeline.check_drift_summary(path)["reason"] == "report_missing"

    path.write_text("{broken json", encoding="utf-8")
    assert pipeline.check_drift_summary(path)["reason"] == "invalid_json"

    path.write_text(json.dumps(base_report), encoding="utf-8")
    ok = pipeline.check_drift_summary(path, max_age_seconds=3600, now_unix=now)
    assert ok["usable"] is True and ok["data_drift_detected"] is True

    # Устаревший отчёт не даёт сигнал дрифта, даже если в JSON флаг True.
    stale = pipeline.check_drift_summary(path, max_age_seconds=50, now_unix=now)
    assert stale["usable"] is False
    assert stale["data_drift_detected"] is False
    assert stale["reason"] == "stale_report"

    # Offline holdout train vs test не считается дрифтом новой партии.
    holdout = dict(
        base_report, mode="offline_holdout_evaluation", is_offline_holdout=True
    )
    path.write_text(json.dumps(holdout), encoding="utf-8")
    res = pipeline.check_drift_summary(path, max_age_seconds=3600, now_unix=now)
    assert res["usable"] is False and res["data_drift_detected"] is False

    # Отчёт по другой модели не подходит для переобучения GB.
    onnx_report = dict(base_report, score_model="onnx")
    path.write_text(json.dumps(onnx_report), encoding="utf-8")
    res = pipeline.check_drift_summary(path, max_age_seconds=3600, now_unix=now)
    assert res["usable"] is False and res["reason"] == "different_model"

    # Свежий и применимый отчёт без дрейфа -> usable=True, но флаг False.
    no_drift = dict(base_report, data_drift_detected=False)
    path.write_text(json.dumps(no_drift), encoding="utf-8")
    res = pipeline.check_drift_summary(path, max_age_seconds=3600, now_unix=now)
    assert res["usable"] is True and res["data_drift_detected"] is False


# --- Условия запуска переобучения ---


def _trigger_kwargs(tmp_path, min_new_rows=20, min_eval_rows=5, psi_threshold=100.0):
    incoming = tmp_path / "incoming"
    archive_dir = tmp_path / "archive"
    base_train_path = tmp_path / "base_train.csv"
    _write_base_train(base_train_path)
    return {
        "incoming_dir": incoming,
        "state_path": tmp_path / "state.json",
        "base_train_path": base_train_path,
        "archive_dir": archive_dir,
        "config": {
            "min_new_rows": min_new_rows,
            "min_eval_rows": min_eval_rows,
            "eval_fraction": 0.5,
            # В тестах порога объёма отключаем шум PSI на крошечных выборках;
            # сам дрифт-триггер проверяется отдельным тестом с psi_threshold=0.25.
            "psi_threshold": psi_threshold,
        },
    }


def test_triggers_skip_when_data_insufficient(tmp_path):
    kwargs = _trigger_kwargs(tmp_path, min_new_rows=20, min_eval_rows=5)

    # Нет папки incoming -> штатный пропуск.
    res = pipeline.evaluate_triggers(**kwargs)
    assert res["should_retrain"] is False
    assert res["reason"] == "no_new_labeled_data"

    # Новая партия меньше min_new_rows и без дрифта -> пропуск, не помечается оценённой.
    _save_batch(kwargs["incoming_dir"], "small.csv", _make_df(10, start_id=100))
    res = pipeline.evaluate_triggers(**kwargs)
    assert res["should_retrain"] is False
    assert res["reason"] == "triggers_not_met"
    state = pipeline.read_state(kwargs["state_path"])
    assert state["batches"].get("small.csv", {}).get("status") != "evaluated"

    # Повторная проверка снова видит ту же необработанную партию.
    res2 = pipeline.evaluate_triggers(**kwargs)
    assert res2["new_batch_files"] == ["small.csv"]


def test_triggers_force_immediate_but_not_reprocessed_after_done(tmp_path):
    kwargs = _trigger_kwargs(tmp_path, min_new_rows=100, min_eval_rows=5)
    item = _save_batch(kwargs["incoming_dir"], "new.csv", _make_df(16, start_id=100))

    # Без force объём мал (16 < 100) -> пропуск.
    res_no_force = pipeline.evaluate_triggers(**kwargs)
    assert res_no_force["should_retrain"] is False

    # force=True снимает min_new_rows и запускает цикл немедленно.
    res_force = pipeline.evaluate_triggers(**kwargs, force=True)
    assert res_force["should_retrain"] is True
    assert res_force["reason"] == "forced"

    # Сами партии при проверке триггеров ещё не отмечаются как обработанные.
    # Имитируем завершение цикла и архивацию, затем force=True не выбирает её снова.
    state = pipeline.read_state(kwargs["state_path"])
    _put_in_archive(state, kwargs["archive_dir"], item, seq=1, decision="promote")
    pipeline.write_state(kwargs["state_path"], state)

    res_after = pipeline.evaluate_triggers(**kwargs, force=True)
    assert res_after["should_retrain"] is False
    assert res_after["candidates"] == []
    assert res_after["new_batch_files"] == []


def test_triggers_force_still_requires_eval_size_and_classes(tmp_path):
    kwargs = _trigger_kwargs(tmp_path, min_new_rows=1000, min_eval_rows=10)

    # 12 строк при eval_fraction=0.5 дают new_eval=6 < min_eval_rows=10.
    _save_batch(kwargs["incoming_dir"], "tiny.csv", _make_df(12, start_id=1000))
    res = pipeline.evaluate_triggers(**kwargs, force=True)
    assert res["should_retrain"] is False
    assert res["reason"] == "insufficient_rows_for_eval"

    # Один класс target -> нельзя оценивать и обучать.
    kwargs2 = _trigger_kwargs(tmp_path / "single", min_new_rows=10, min_eval_rows=3)
    _save_batch(
        kwargs2["incoming_dir"],
        "one_class.csv",
        _make_df(20, start_id=500, single_class=0),
    )
    res_one = pipeline.evaluate_triggers(**kwargs2)
    assert res_one["should_retrain"] is False
    assert res_one["reason"] == "insufficient_target_classes"


def test_triggers_by_data_drift_and_boundary_of_min_eval_rows(tmp_path):
    # 12 строк дают new_eval=6 при eval_fraction=0.5 и min_eval_rows=5,
    # но 12 < min_new_rows=50: обычный триггер молчит, дрифт-триггер запускает.
    kwargs = _trigger_kwargs(
        tmp_path, min_new_rows=50, min_eval_rows=5, psi_threshold=0.25
    )
    _save_batch(
        kwargs["incoming_dir"], "shifted.csv", _make_df(12, start_id=100, shift=True)
    )
    res = pipeline.evaluate_triggers(**kwargs)
    assert res["should_retrain"] is True
    assert "data_drift" in res["reason"]
    assert res["batch_drift"]["batch_drift_detected"] is True

    # Дрифт есть, но данных слишком мало даже для new_eval -> штатный пропуск.
    kwargs_small = _trigger_kwargs(
        tmp_path / "small_drift", min_new_rows=50, min_eval_rows=10, psi_threshold=0.25
    )
    _save_batch(
        kwargs_small["incoming_dir"],
        "shifted_small.csv",
        _make_df(12, start_id=100, shift=True),
    )
    res_small = pipeline.evaluate_triggers(**kwargs_small)
    assert res_small["should_retrain"] is False
    assert res_small["reason"] == "insufficient_rows_for_eval"

    # Граница math.ceil совпадает с реальным train_test_split:
    # при eval_fraction=0.5 и min_eval_rows=10 19 строк дают ceil(9.5)=10.
    boundary = _trigger_kwargs(
        tmp_path / "boundary", min_new_rows=1000, min_eval_rows=10
    )
    _save_batch(boundary["incoming_dir"], "b.csv", _make_df(18, start_id=5000))
    res_18 = pipeline.evaluate_triggers(**boundary, force=True)
    assert res_18["expected_new_eval_rows"] == 9
    assert res_18["should_retrain"] is False

    _save_batch(boundary["incoming_dir"], "c.csv", _make_df(1, start_id=5018))
    res_19 = pipeline.evaluate_triggers(**boundary, force=True)
    assert res_19["expected_new_eval_rows"] == 10
    assert res_19["should_retrain"] is True

    # Дрифт из свежего drift_summary.json Stage 6 тоже учитывается.
    summary_path = tmp_path / "drift_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at_unix": 1_800_000_000.0,
                "mode": "offline_current_csv",
                "score_model": "gradient_boosting",
                "data_drift_detected": True,
            }
        ),
        encoding="utf-8",
    )
    from_stage6 = _trigger_kwargs(tmp_path / "s6", min_new_rows=500, min_eval_rows=5)
    from_stage6["config"]["drift_report_max_age_seconds"] = 3600
    _save_batch(from_stage6["incoming_dir"], "plain.csv", _make_df(20, start_id=3000))
    res_s6 = pipeline.evaluate_triggers(
        **from_stage6,
        drift_summary_path=summary_path,
        now_unix=1_800_000_100.0,
    )
    assert res_s6["batch_drift"]["batch_drift_detected"] is False
    assert res_s6["drift_detected"] is True
    assert res_s6["should_retrain"] is True


def test_unlabeled_batches_do_not_trigger_retraining(tmp_path):
    kwargs = _trigger_kwargs(tmp_path, min_new_rows=5, min_eval_rows=3)
    raw = _make_df(30, start_id=100).drop(columns=[TARGET])
    _save_batch(kwargs["incoming_dir"], "u.csv", raw)
    res = pipeline.evaluate_triggers(**kwargs, force=True)
    assert res["should_retrain"] is False
    assert res["unlabeled_marked_files"] == ["u.csv"]


# --- run_id ---


def test_safe_run_dirname():
    real_run_id = "manual__2026-12-24T19:13:45.317940+00:00"
    name = pipeline.safe_run_dirname(real_run_id)
    assert ":" not in name and "+" not in name
    assert name.startswith("run_")
    assert pipeline.safe_run_dirname(real_run_id) == name

    # Разные run_id, одинаковые после очистки символов -> разные папки.
    assert pipeline.safe_run_dirname("a:b") != pipeline.safe_run_dirname("a_b")

    for weird in ("..CON", ".", "", "a/b\\c:d*e?f<g>h|i", "x" * 500):
        cleaned = pipeline.safe_run_dirname(weird)
        assert len(cleaned) <= 80
        assert cleaned.startswith("run_")
        assert ":" not in cleaned and "/" not in cleaned and "\\" not in cleaned
        assert cleaned not in ("CON", "NUL")


# --- Архивные партии, накопление и подготовка разбиения ---


def test_load_archive_respects_state_seq_keep_first_and_sha(tmp_path):
    archive_dir = tmp_path / "processed_batches"
    state = {"batches": {}}

    # Имена выбраны так, чтобы алфавитный порядок отличался от seq.
    # В партии seq=1 ID: 555, 561..569 (10 уникальных).
    df_seq1 = _make_df(10, seed=1, start_id=561)
    df_seq1.loc[0, "ID"] = 555
    # В партии seq=2 ID: 555 и 1001..1009 (одна строка заменена на дубль 555).
    df_seq2 = _make_df(10, seed=2, start_id=1000)
    df_seq2.loc[0, "ID"] = 555
    item1 = _save_batch(tmp_path / "in", "z_last_alpha.csv", df_seq1)
    item2 = _save_batch(tmp_path / "in", "a_first_alpha.csv", df_seq2)

    # Записываем seq=2 первым, чтобы проверить сортировку по seq.
    _put_in_archive(state, archive_dir, item2, seq=2)
    _put_in_archive(state, archive_dir, item1, seq=1)

    # Неразмеченные записи и записи без archive_name в архив не попадают.
    state["batches"]["unl.csv"] = {"sha256": "u", "status": "unlabeled"}
    # Сиротский файл в папке архива без записи в state.json тоже игнорируется.
    orphan = _save_batch(archive_dir, "orphan.csv", _make_df(5, start_id=90000))
    assert orphan["filename"] == "orphan.csv"

    loaded = pipeline.load_archive_batches(state, archive_dir)
    assert len(loaded) == 19  # 20 строк минус 1 дубликат ID=555
    assert (
        loaded.loc[loaded["ID"] == 555, "LIMIT_BAL"].iloc[0]
        == df_seq1.loc[0, "LIMIT_BAL"]
    )
    assert 90000 not in set(loaded["ID"])

    # Порча архивного файла ловится по SHA-256.
    target_arch = archive_dir / state["batches"]["z_last_alpha.csv"]["archive_name"]
    target_arch.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        pipeline.load_archive_batches(state, archive_dir)

    # Удаление архивного файла -> понятный FileNotFoundError.
    target_arch.unlink()
    with pytest.raises(FileNotFoundError):
        pipeline.load_archive_batches(state, archive_dir)


def test_dedup_ids_across_base_archive_and_new_batches(tmp_path):
    archive_dir = tmp_path / "archive"
    base_train_path = tmp_path / "base_train.csv"
    base_raw = _make_df(30, seed=1, start_id=1)  # ID 1..30
    base_features = _write_base_train(base_train_path, base_raw)

    state = {"batches": {}}
    # Архивная партия 1 (seq=1): ID 31..60
    arch1_item = _save_batch(
        tmp_path / "in", "arch1.csv", _make_df(30, seed=2, start_id=31)
    )
    _put_in_archive(state, archive_dir, arch1_item, seq=1)
    # Архивная партия 2 (seq=2): ID 61..80 + дубликат ID=31 с другим LIMIT_BAL
    arch2_df = _make_df(21, seed=3, start_id=61)
    arch2_df.loc[20, "ID"] = 31
    arch2_item = _save_batch(tmp_path / "in", "arch2.csv", arch2_df)
    _put_in_archive(state, archive_dir, arch2_item, seq=2)

    # Новые CSV текущего цикла:
    # n1 содержит ID 1..15 (из base_train), ID 31..35 (из архива) и новые ID 1001..1040.
    n1_ids = list(range(1, 16)) + list(range(31, 36)) + list(range(1001, 1041))
    n1_df = _make_df(len(n1_ids), seed=4, ids=n1_ids)
    # Маркер на строках дубликатов: если они попадут в train, заменят старые значения.
    n1_df.loc[n1_df["ID"] < 100, "LIMIT_BAL"] = 777777777
    item_n1 = _save_batch(tmp_path / "in_new", "b_new1.csv", n1_df)

    # n2 содержит повтор новых ID 1001..1010 из n1 и новые ID 1041..1060.
    n2_ids = list(range(1001, 1011)) + list(range(1041, 1061))
    item_n2 = _save_batch(
        tmp_path / "in_new", "a_new2.csv", _make_df(len(n2_ids), seed=5, ids=n2_ids)
    )

    res = pipeline.prepare_training_data(
        [item_n1, item_n2],  # специально не в алфавитном порядке: сортировка внутри
        base_train_path,
        archive_dir,
        state,
        config={"eval_fraction": 0.3, "min_eval_rows": 5},
        run_validation=False,
    )
    train_df, eval_df, manifest = (
        res["train_df"],
        res["eval_df"],
        res["manifest"],
    )

    # ID из base_train и архива не попали в new_eval.
    assert set(eval_df[ID_COLUMN]).isdisjoint(set(range(1, 81)))
    # Один ID не встречается и в new_fit, и в new_eval.
    assert set(train_df[ID_COLUMN]).isdisjoint(set(eval_df[ID_COLUMN]))
    assert train_df[ID_COLUMN].is_unique
    assert eval_df[ID_COLUMN].is_unique

    # Строки-дубликаты из новых CSV не перезаписали исходные данные и архив.
    assert 777777777 not in set(train_df["LIMIT_BAL"])
    for base_id in range(1, 31):
        expected_limit = base_features.loc[
            base_features["ID"] == base_id, "LIMIT_BAL"
        ].iloc[0]
        got = train_df.loc[train_df["ID"] == base_id, "LIMIT_BAL"].iloc[0]
        assert got == expected_limit

    # Все новые уникальные ID (1001..1060, 60 штук) присутствуют ровно в одной части.
    new_expected_ids = set(range(1001, 1061))
    all_out_ids = set(train_df[ID_COLUMN]) | set(eval_df[ID_COLUMN])
    assert new_expected_ids.issubset(all_out_ids)
    # 30 строк повторов отброшено: 20 со старыми ID и 10 повторов между новыми CSV.
    assert manifest["removed_duplicate_rows"] == 30
    # Все 80 известных ID (из base_train и архива) остались в обучении.
    assert set(range(1, 81)).issubset(set(train_df[ID_COLUMN]))
    assert len(train_df) + len(eval_df) == 80 + 60


def test_staging_files_and_no_overlap_new_eval(tmp_path):
    base_train_path = tmp_path / "base_train.csv"
    _write_base_train(base_train_path)
    staging_dir = tmp_path / "staging" / "run_test"

    items = [
        _save_batch(tmp_path / "in", "p1.csv", _make_df(40, seed=1, start_id=500)),
        _save_batch(tmp_path / "in", "p2.csv", _make_df(40, seed=2, start_id=600)),
    ]
    res = pipeline.prepare_training_data(
        items,
        base_train_path,
        tmp_path / "empty_archive",
        {"batches": {}},
        config={"eval_fraction": 0.25, "min_eval_rows": 10},
        staging_dir=staging_dir,
        run_id="manual__2026-12-24T10:00:00+00:00",
        run_validation=False,
    )
    train_df, eval_df, manifest = (
        res["train_df"],
        res["eval_df"],
        res["manifest"],
    )

    assert manifest["fit_rows"] + manifest["eval_rows"] == 80
    assert manifest["eval_rows"] == len(eval_df)
    assert len(eval_df) >= 10
    assert eval_df[TARGET].nunique() == 2
    assert set(train_df[ID_COLUMN]).isdisjoint(set(eval_df[ID_COLUMN]))

    # Файлы для неизменного train.py лежат в staging/data/processed с полной схемой.
    saved_train = pd.read_csv(staging_dir / "data" / "processed" / "train.csv")
    saved_test = pd.read_csv(staging_dir / "data" / "processed" / "test.csv")
    assert set(saved_train.columns) == set(train_df.columns)
    assert set(saved_train.columns) == set(saved_test.columns)
    assert len(saved_train) == len(train_df) and len(saved_test) == len(eval_df)

    # Полные исходные партии лежат отдельно в snapshots и совпадают по SHA-256.
    for b in manifest["batches"]:
        snap = staging_dir / "snapshots" / b["archive_name"]
        assert snap.is_file()
        assert pipeline.sha256_file(snap) == b["sha256"]
        raw = pd.read_csv(snap)
        assert list(raw.columns) == REQUIRED_COLUMNS

    saved_manifest = json.loads(
        (staging_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert saved_manifest["run_id"] == "manual__2026-12-24T10:00:00+00:00"
    assert saved_manifest["eval_ids"] == manifest["eval_ids"]


def test_prepare_training_data_rejects_bad_inputs(tmp_path):
    base_train_path = tmp_path / "base_train.csv"
    _write_base_train(base_train_path)
    archive_dir = tmp_path / "archive"
    state = {"batches": {}}
    empty_cfg = {"eval_fraction": 0.25, "min_eval_rows": 3}

    with pytest.raises(ValueError):
        pipeline.prepare_training_data(
            [],
            base_train_path,
            archive_dir,
            state,
            config=empty_cfg,
            run_validation=False,
        )

    # Все ID уже известны из base_train -> новых строк нет.
    known_only = _save_batch(tmp_path / "in", "known.csv", _make_df(10, start_id=1))
    with pytest.raises(ValueError):
        pipeline.prepare_training_data(
            [known_only],
            base_train_path,
            archive_dir,
            state,
            config=empty_cfg,
            run_validation=False,
        )

    # new_eval меньше min_eval_rows.
    few = _save_batch(tmp_path / "in", "few.csv", _make_df(20, start_id=500))
    with pytest.raises(ValueError):
        pipeline.prepare_training_data(
            [few],
            base_train_path,
            archive_dir,
            state,
            config={"eval_fraction": 0.2, "min_eval_rows": 10},
            run_validation=False,
        )

    # Новые данные только одного класса.
    one_class = _save_batch(
        tmp_path / "in", "onec.csv", _make_df(20, start_id=800, single_class=1)
    )
    with pytest.raises(ValueError):
        pipeline.prepare_training_data(
            [one_class],
            base_train_path,
            archive_dir,
            state,
            config=empty_cfg,
            run_validation=False,
        )

    # Файл изменился после формирования списка кандидатов -> ошибка по SHA-256.
    changed_item = _save_batch(
        tmp_path / "in", "changed.csv", _make_df(20, start_id=900)
    )
    _save_batch(tmp_path / "in", "changed.csv", _make_df(20, seed=77, start_id=900))
    with pytest.raises(ValueError):
        pipeline.prepare_training_data(
            [changed_item],
            base_train_path,
            archive_dir,
            state,
            config=empty_cfg,
            run_validation=False,
        )


def test_historical_new_eval_enters_next_cycle_training_not_eval(tmp_path):
    base_train_path = tmp_path / "base_train.csv"
    _write_base_train(base_train_path)
    archive_dir = tmp_path / "archive"

    # Цикл 1: две новые партии, разбиение на fit/eval, staging с снапшотами.
    items1 = [
        _save_batch(tmp_path / "in", "c1_a.csv", _make_df(40, seed=11, start_id=1000)),
        _save_batch(tmp_path / "in", "c1_b.csv", _make_df(40, seed=12, start_id=1100)),
    ]
    res1 = pipeline.prepare_training_data(
        items1,
        base_train_path,
        archive_dir,
        {"batches": {}},
        config={"eval_fraction": 0.25, "min_eval_rows": 10},
        staging_dir=tmp_path / "staging1",
        run_validation=False,
    )
    eval_ids_cycle1 = set(res1["manifest"]["eval_ids"])
    assert len(eval_ids_cycle1) == 20

    # Архивируем полные партии цикла 1 (как это сделает finalize на следующем шаге).
    state = {"batches": {}}
    for i, item in enumerate(items1, start=1):
        _put_in_archive(state, archive_dir, item, seq=i, decision="keep_current")

    # Цикл 2: новая партия с новыми ID.
    items2 = [
        _save_batch(tmp_path / "in", "c2_a.csv", _make_df(40, seed=13, start_id=2000))
    ]
    res2 = pipeline.prepare_training_data(
        items2,
        base_train_path,
        archive_dir,
        state,
        config={"eval_fraction": 0.25, "min_eval_rows": 10},
        run_validation=False,
    )
    train2_ids = set(res2["train_df"][ID_COLUMN])
    eval2_ids = set(res2["eval_df"][ID_COLUMN])

    # Старый new_eval цикла 1 теперь в обучающем пуле цикла 2 через архив,
    # но не попадает повторно в оценочную выборку цикла 2.
    assert eval_ids_cycle1.issubset(train2_ids)
    assert eval2_ids.isdisjoint(eval_ids_cycle1)
    assert train2_ids.isdisjoint(eval2_ids)

    # В manifest цикла 2 попадают только партии цикла 2 для будущей архивации.
    assert [b["filename"] for b in res2["manifest"]["batches"]] == ["c2_a.csv"]


# --- Неизменность исходных DVC-файлов и данных проекта ---


def test_real_dvc_files_and_data_untouched(tmp_path):
    required_files = [
        ROOT / "dvc.yaml",
        ROOT / "dvc.lock",
    ]
    for path in required_files:
        assert path.is_file()

    # CSV создаются через DVC и не гарантированно присутствуют после git checkout.
    local_csv_files = [
        ROOT / "data" / "processed" / "train.csv",
        ROOT / "data" / "processed" / "test.csv",
    ]
    tracked_files = required_files + [p for p in local_csv_files if p.exists()]
    before = {p: pipeline.sha256_file(p) for p in tracked_files}
    exp_before = _hashes_in_dir(pipeline.DEFAULT_EXPECTATIONS_DIR)
    model_before = pipeline.sha256_file(
        ROOT / "models" / "pd_model_gradient_boosting.joblib"
    )

    # Настоящий base train используем, если он есть локально; иначе тестовый набор.
    base_train_path = ROOT / "data" / "processed" / "train.csv"
    if not base_train_path.exists():
        base_train_path = tmp_path / "base_train.csv"
        _write_base_train(base_train_path)
    incoming = tmp_path / "incoming"
    _save_batch(incoming, "real_p1.csv", _make_df(60, seed=21, start_id=50000))
    _save_batch(incoming, "real_p2.csv", _make_df(60, seed=22, start_id=50060))

    state_path = tmp_path / "state.json"
    trig = pipeline.evaluate_triggers(
        incoming_dir=incoming,
        state_path=state_path,
        base_train_path=base_train_path,
        archive_dir=tmp_path / "archive",
        config={"min_new_rows": 100, "min_eval_rows": 10, "eval_fraction": 0.25},
    )
    assert trig["should_retrain"] is True

    staging_dir = tmp_path / "staging_real"
    res = pipeline.prepare_training_data(
        trig["candidates"],
        base_train_path,
        tmp_path / "archive",
        pipeline.read_state(state_path),
        config={"eval_fraction": 0.25, "min_eval_rows": 10},
        staging_dir=staging_dir,
        run_id="scheduled__2026-12-24T12:00:00+00:00",
        run_validation=True,
    )

    # Схема колонок staging CSV полностью совпадает с базовым набором.
    real_columns = list(pd.read_csv(base_train_path, nrows=2).columns)
    staging_train = pd.read_csv(staging_dir / "data" / "processed" / "train.csv")
    staging_test = pd.read_csv(staging_dir / "data" / "processed" / "test.csv")
    assert list(staging_train.columns) == real_columns
    assert list(staging_test.columns) == real_columns

    # 120 новых уникальных ID (50000..50119) распределены на fit и eval,
    # а все строки базового набора сохранены в обучении.
    base_ids = set(pd.read_csv(base_train_path, usecols=[ID_COLUMN])[ID_COLUMN])
    assert base_ids.issubset(set(staging_train[ID_COLUMN]))
    new_ids_all = set(staging_train[ID_COLUMN]) | set(staging_test[ID_COLUMN])
    assert new_ids_all == base_ids | set(range(50000, 50120))

    assert set(staging_train[ID_COLUMN]).isdisjoint(set(staging_test[ID_COLUMN]))
    assert set(res["eval_df"][ID_COLUMN]).issubset(
        set(pd.read_csv(staging_dir / "data" / "processed" / "test.csv")[ID_COLUMN])
    )

    for path, digest in before.items():
        assert pipeline.sha256_file(path) == digest
    assert _hashes_in_dir(pipeline.DEFAULT_EXPECTATIONS_DIR) == exp_before
    assert (
        pipeline.sha256_file(ROOT / "models" / "pd_model_gradient_boosting.joblib")
        == model_before
    )


# --- Обучение кандидата, сравнение, публикация, архив и восстановление ---


def _make_dummy_gb():
    return DummyClassifier(strategy="constant", constant=0).fit(
        np.zeros((4, 30)), np.array([0, 1, 0, 1])
    )


def _cycle_paths(tmp_path):
    retrain_root = tmp_path / "retraining_root"
    base_train_path = tmp_path / "base_train.csv"
    _write_base_train(base_train_path, _make_df(80, seed=100, start_id=1))
    model_path = tmp_path / "models" / "pd_model_gradient_boosting.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_make_dummy_gb(), model_path)
    return {
        "incoming_dir": tmp_path / "incoming",
        "retrain_root": retrain_root,
        "state_path": retrain_root / "state.json",
        "archive_dir": retrain_root / "processed_batches",
        "backups_dir": retrain_root / "backups",
        "mlflow_dir": retrain_root / "mlflow",
        "base_train_path": base_train_path,
        "model_path": model_path,
    }


def _seed_incoming(dirs, count=2, rows=30, start_id=10000):
    items = []
    for i in range(count):
        items.append(
            _save_batch(
                dirs["incoming_dir"],
                f"batch_{i}.csv",
                _make_df(rows, seed=50 + i, start_id=start_id + i * 100),
            )
        )
    return items


def _prepare_cycle(dirs, run_id="run_1", run_validation=False):
    trig = pipeline.evaluate_triggers(
        incoming_dir=dirs["incoming_dir"],
        state_path=dirs["state_path"],
        base_train_path=dirs["base_train_path"],
        archive_dir=dirs["archive_dir"],
        config={"min_new_rows": 20, "min_eval_rows": 5, "eval_fraction": 0.3},
    )
    assert trig["should_retrain"] is True
    staging_dir = dirs["retrain_root"] / "staging" / pipeline.safe_run_dirname(run_id)
    prep = pipeline.prepare_training_data(
        trig["candidates"],
        dirs["base_train_path"],
        dirs["archive_dir"],
        pipeline.read_state(dirs["state_path"]),
        config={"eval_fraction": 0.3, "min_eval_rows": 5},
        staging_dir=staging_dir,
        run_id=run_id,
        run_validation=run_validation,
    )
    return staging_dir, prep


def _stage_candidate_and_compare(staging_dir, model_path, mode="promote"):
    eval_df = pd.read_csv(staging_dir / "data" / "processed" / "test.csv")
    y_eval = eval_df[TARGET].to_numpy()
    if mode == "promote":
        # Идеальный кандидат против слабой текущей DummyClassifier (ROC-AUC 0.5).
        cand = _FixedProbaModel(np.where(y_eval == 1, 0.99, 0.01))
    else:
        # Такая же слабая модель -> дельта ROC-AUC = 0 -> keep_current.
        cand = _make_dummy_gb()

    cand_path = staging_dir / "models" / "pd_model_gradient_boosting.joblib"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cand, cand_path)

    reports_dir = staging_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pipeline.atomic_write_json(
        reports_dir / "metrics.json",
        {
            "gb_roc_auc": 0.9,
            "gb_precision": 0.5,
            "gb_recall": 0.6,
            "gb_f1": 0.55,
        },
    )

    return pipeline.compare_candidate_with_current(
        staging_dir, current_model_path=model_path
    )


def test_run_candidate_training_uses_only_staging_and_preserves_production(
    tmp_path, monkeypatch
):
    dirs = _cycle_paths(tmp_path)
    _seed_incoming(dirs, count=2, rows=30, start_id=10000)
    staging_dir, _ = _prepare_cycle(dirs, run_id="manual__t1")

    watched = [
        ROOT / "models" / "pd_model_gradient_boosting.joblib",
        ROOT / "models" / "pd_model.joblib",
        ROOT / "mlflow.db",
        ROOT / "reports" / "metrics.json",
        dirs["base_train_path"],
    ]
    before = {p: pipeline.sha256_file(p) for p in watched if p.exists()}
    staging_gb_before = staging_dir / "models" / "pd_model_gradient_boosting.joblib"
    assert not staging_gb_before.exists()

    monkeypatch.setenv("PYTHONPATH", "/opt/project/src")
    recorded = {}

    def fake_subprocess_run(cmd, cwd=None, env=None, check=None, timeout=None):
        recorded["cmd"] = cmd
        recorded["cwd"] = cwd
        recorded["env_pythonpath"] = env["PYTHONPATH"]
        recorded["loky"] = env["LOKY_MAX_CPU_COUNT"]
        recorded["check"] = check
        recorded["timeout"] = timeout

        # Структура как у train.py: модели в PROJECT_ROOT/models, метрики в reports.
        proj = Path(cwd)
        assert (proj / "src" / "pd_model" / "models" / "train.py").is_file()
        assert (proj / "data" / "processed" / "train.csv").is_file()
        assert (proj / "data" / "processed" / "test.csv").is_file()

        clf = _make_dummy_gb()
        models_out = proj / "models"
        models_out.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, models_out / "pd_model_gradient_boosting.joblib")
        joblib.dump(clf, models_out / "pd_model.joblib")
        reports_out = proj / "reports"
        reports_out.mkdir(parents=True, exist_ok=True)
        pipeline.atomic_write_json(
            reports_out / "metrics.json",
            {
                "gb_roc_auc": 0.77,
                "gb_precision": 0.45,
                "gb_recall": 0.62,
                "gb_f1": 0.52,
            },
        )
        # Локальный mlflow.db staging — боевой mlflow.db не трогается.
        (proj / "mlflow.db").write_bytes(b"local staging mlflow db")
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(pipeline.subprocess, "run", fake_subprocess_run)

    result = pipeline.run_candidate_training(staging_dir, timeout_seconds=120)

    staging_resolved = str(staging_dir.resolve())
    assert recorded["cwd"] == staging_resolved
    assert recorded["env_pythonpath"] == str(Path(staging_resolved) / "src")
    assert "/opt/project/src" not in recorded["env_pythonpath"]
    assert recorded["loky"] == "2"
    assert recorded["check"] is True
    assert recorded["timeout"] == 120
    assert recorded["cmd"][-2:] == ["-m", "pd_model.models.train"]

    assert Path(result["gb_model_path"]).is_file()
    assert result["metrics"]["gb_roc_auc"] == 0.77
    # Боевая папка models/ проекта и общий mlflow.db не изменились.
    for path, digest in before.items():
        assert pipeline.sha256_file(path) == digest


def test_run_candidate_training_guards_and_artifact_checks(tmp_path, monkeypatch):
    called = []

    def should_not_run(*args, **kwargs):
        called.append(1)
        raise AssertionError("subprocess must not be called")

    monkeypatch.setattr(pipeline.subprocess, "run", should_not_run)
    with pytest.raises(ValueError):
        pipeline.run_candidate_training(ROOT)
    assert called == []

    # Отсутствие CSV до запуска.
    with pytest.raises(FileNotFoundError):
        pipeline.run_candidate_training(tmp_path / "empty_staging")

    # Мок подпроцесса завершился с кодом 0, но модель не создал.
    staging_dir = tmp_path / "stage_no_model"
    (staging_dir / "data" / "processed").mkdir(parents=True)
    (staging_dir / "data" / "processed" / "train.csv").write_text("a", encoding="utf-8")
    (staging_dir / "data" / "processed" / "test.csv").write_text("a", encoding="utf-8")

    def fake_ok_no_output(cmd, cwd=None, env=None, check=None, timeout=None):
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pipeline.subprocess, "run", fake_ok_no_output)
    with pytest.raises(FileNotFoundError):
        pipeline.run_candidate_training(staging_dir)


def test_compare_models_metrics_thresholds_and_reasons(tmp_path):
    staging_dir = tmp_path / "stage_cmp"
    data_dir = staging_dir / "data" / "processed"
    data_dir.mkdir(parents=True)
    models_dir = staging_dir / "models"
    models_dir.mkdir(parents=True)

    # 8 строк с известным target и 30 признаками модели.
    raw = _make_df(8, seed=7, start_id=1)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    raw[TARGET] = y
    eval_df = pipeline.create_features(raw)
    eval_df.to_csv(data_dir / "test.csv", index=False)

    current_path = tmp_path / "models" / "current_gb.joblib"
    current_path.parent.mkdir(parents=True)

    # Идеальные -> F1=1, AUC=1; перевёрнутые -> F1=0, AUC=0.
    p_good = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
    p_bad = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1])

    joblib.dump(_FixedProbaModel(p_bad), current_path)
    joblib.dump(
        _FixedProbaModel(p_good), models_dir / "pd_model_gradient_boosting.joblib"
    )

    res_promote = pipeline.compare_candidate_with_current(
        staging_dir, current_model_path=current_path
    )
    assert res_promote["decision"] == "promote"
    assert res_promote["decision_threshold"] == 0.5
    assert set(res_promote["current_model"]["metrics"].keys()) == {
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "balanced_accuracy",
    }
    assert res_promote["current_model"]["metrics"]["f1"] == pytest.approx(0.0)
    assert res_promote["candidate_model"]["metrics"]["f1"] == pytest.approx(1.0)
    assert res_promote["deltas"]["roc_auc"] == pytest.approx(1.0)
    saved_cmp = json.loads(
        (staging_dir / "comparison.json").read_text(encoding="utf-8")
    )
    assert saved_cmp == res_promote

    # Кандидат хуже текущей -> keep_current с причиной про roc_auc.
    joblib.dump(_FixedProbaModel(p_good), current_path)
    joblib.dump(
        _FixedProbaModel(p_bad), models_dir / "pd_model_gradient_boosting.joblib"
    )
    res_keep = pipeline.compare_candidate_with_current(
        staging_dir, current_model_path=current_path
    )
    assert res_keep["decision"] == "keep_current"
    assert "roc_auc" in res_keep["reason"]

    # При большом min_roc_auc_delta хороший кандидат тоже не проходит порог.
    joblib.dump(_FixedProbaModel(p_bad), current_path)
    joblib.dump(
        _FixedProbaModel(p_good), models_dir / "pd_model_gradient_boosting.joblib"
    )
    res_big_delta = pipeline.compare_candidate_with_current(
        staging_dir, current_model_path=current_path, min_roc_auc_delta=1.5
    )
    assert res_big_delta["decision"] == "keep_current"
    assert "min_roc_auc_delta" in res_big_delta["reason"]

    # Изоляция условия F1: ROC-AUC порог отключён (-2.0), а F1 падает с 1.0 до 0.0.
    joblib.dump(_FixedProbaModel(p_good), current_path)
    joblib.dump(
        _FixedProbaModel(p_bad), models_dir / "pd_model_gradient_boosting.joblib"
    )
    res_f1 = pipeline.compare_candidate_with_current(
        staging_dir,
        current_model_path=current_path,
        min_roc_auc_delta=-2.0,
        f1_tolerance=0.01,
    )
    assert res_f1["deltas"]["f1"] < -0.01
    assert res_f1["decision"] == "keep_current"
    assert "f1 delta" in res_f1["reason"]
    assert "min_roc_auc_delta" not in res_f1["reason"]


def test_finalize_promote_and_keep_current_cycle(tmp_path):
    # Сценарий A: promote (публикация новой модели).
    dirs = _cycle_paths(tmp_path)
    old_sha = pipeline.sha256_file(dirs["model_path"])
    items = _seed_incoming(dirs, count=2, rows=30, start_id=10000)

    staging_dir, _ = _prepare_cycle(dirs, run_id="cycle_promote")
    comparison = _stage_candidate_and_compare(
        staging_dir, dirs["model_path"], mode="promote"
    )
    assert comparison["decision"] == "promote"
    cand_sha = comparison["candidate_model"]["sha256"]
    # До finalize боевая модель не перезаписана.
    assert pipeline.sha256_file(dirs["model_path"]) == old_sha

    summary = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        log_mlflow=False,
    )
    assert summary["decision"] == "promote" and summary["promoted"] is True
    assert pipeline.sha256_file(dirs["model_path"]) == cand_sha

    backup_path = (
        dirs["backups_dir"] / f"pd_model_gradient_boosting_{old_sha[:12]}.joblib"
    )
    assert backup_path.is_file()
    assert pipeline.sha256_file(backup_path) == old_sha
    assert not (dirs["retrain_root"] / "pending_promotion.json").exists()

    # Партии заархивированы полными CSV, хэши совпадают, state обновлён.
    archived_files = list(dirs["archive_dir"].glob("*.csv"))
    assert len(archived_files) == 2
    state = pipeline.read_state(dirs["state_path"])
    assert state["current_model_sha256"] == cand_sha
    for i, item in enumerate(items):
        record = state["batches"][item["filename"]]
        assert record["status"] == "evaluated"
        assert record["decision"] == "promote"
        assert record["seq"] == i + 1
        assert record["sha256"] == item["sha256"]
        assert record["archive_name"] == pipeline.make_archive_name(
            item["filename"], item["sha256"]
        )
        assert record["run_id"] == "cycle_promote"
        arch_path = dirs["archive_dir"] / record["archive_name"]
        assert arch_path.is_file()
        assert pipeline.sha256_file(arch_path) == item["sha256"]
        raw_arch = pd.read_csv(arch_path)
        assert list(raw_arch.columns) == REQUIRED_COLUMNS

    assert (dirs["retrain_root"] / "retrain_summary.json").is_file()
    history_lines = (
        (dirs["retrain_root"] / "retrain_history.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(history_lines) == 1

    # Повторный check: уже архивированные партии не выбираются даже с force=True.
    trig_again = pipeline.evaluate_triggers(
        incoming_dir=dirs["incoming_dir"],
        state_path=dirs["state_path"],
        base_train_path=dirs["base_train_path"],
        archive_dir=dirs["archive_dir"],
        force=True,
        config={"min_new_rows": 20, "min_eval_rows": 5, "eval_fraction": 0.3},
    )
    assert trig_again["should_retrain"] is False
    assert trig_again["candidates"] == []

    # Повторный finalize того же run_id — идемпотентен (без новых seq и истории).
    repeat_summary = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        log_mlflow=False,
    )
    assert repeat_summary["run_id"] == summary["run_id"]
    state_after_repeat = pipeline.read_state(dirs["state_path"])
    assert [
        state_after_repeat["batches"][item["filename"]]["seq"] for item in items
    ] == [1, 2]
    history_after = (
        (dirs["retrain_root"] / "retrain_history.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(history_after) == 1
    assert len(list(dirs["archive_dir"].glob("*.csv"))) == 2

    # Сценарий B: keep_current — модель прежняя, но партии архивируются.
    dirs2 = _cycle_paths(tmp_path / "keep")
    old_sha2 = pipeline.sha256_file(dirs2["model_path"])
    items2 = _seed_incoming(dirs2, count=2, rows=30, start_id=30000)
    staging2, _ = _prepare_cycle(dirs2, run_id="cycle_keep")
    comp_keep = _stage_candidate_and_compare(
        staging2, dirs2["model_path"], mode="keep_current"
    )
    assert comp_keep["decision"] == "keep_current"

    summary_keep = pipeline.finalize_retraining_cycle(
        staging2,
        current_model_path=dirs2["model_path"],
        archive_dir=dirs2["archive_dir"],
        state_path=dirs2["state_path"],
        log_mlflow=False,
    )
    assert summary_keep["decision"] == "keep_current"
    assert summary_keep["promoted"] is False
    assert summary_keep["reason"]
    assert pipeline.sha256_file(dirs2["model_path"]) == old_sha2
    assert not (dirs2["retrain_root"] / "pending_promotion.json").exists()
    assert len(list(dirs2["archive_dir"].glob("*.csv"))) == 2

    state2 = pipeline.read_state(dirs2["state_path"])
    assert state2["current_model_sha256"] == old_sha2
    for item in items2:
        record = state2["batches"][item["filename"]]
        assert record["status"] == "evaluated"
        assert record["decision"] == "keep_current"
        assert record["reason"]


def test_no_archive_or_state_mark_on_train_or_compare_failure(tmp_path, monkeypatch):
    dirs = _cycle_paths(tmp_path)
    old_sha = pipeline.sha256_file(dirs["model_path"])
    _seed_incoming(dirs, count=2, rows=30, start_id=40000)

    # Сквозной запуск шагов через CLI: check и prepare успешны, train падает.
    common = [
        "--incoming-dir",
        str(dirs["incoming_dir"]),
        "--retrain-root",
        str(dirs["retrain_root"]),
        "--base-train-path",
        str(dirs["base_train_path"]),
        "--model-path",
        str(dirs["model_path"]),
    ]
    assert (
        cli.main(
            [
                "check",
                "--run-id",
                "run_fail",
                *common,
                "--config",
                '{"min_new_rows": 20, "min_eval_rows": 5, "eval_fraction": 0.3}',
            ]
        )
        == 0
    )
    assert cli.main(["prepare", "--run-id", "run_fail", *common]) == 0

    def failing_subprocess(cmd, **kwargs):
        raise subprocess.CalledProcessError(2, cmd)

    monkeypatch.setattr(pipeline.subprocess, "run", failing_subprocess)
    assert cli.main(["train", "--run-id", "run_fail", *common]) == 1

    # Если вызвать finalize после неудачного train -> comparison.json нет, ошибка.
    assert cli.main(["finalize", "--run-id", "run_fail", *common]) == 1

    state = pipeline.read_state(dirs["state_path"])
    evaluated = [
        k for k, v in state["batches"].items() if v.get("status") == "evaluated"
    ]
    assert evaluated == []
    assert not dirs["archive_dir"].exists() or not list(
        dirs["archive_dir"].glob("*.csv")
    )
    assert pipeline.sha256_file(dirs["model_path"]) == old_sha

    history_text = (dirs["retrain_root"] / "retrain_history.jsonl").read_text(
        encoding="utf-8"
    )
    assert '"status": "failed"' in history_text
    assert "CalledProcessError" in history_text

    # Даже при успешном обучении, но без успешного compare finalize не архивирует.
    dirs_ok = _cycle_paths(tmp_path / "no_compare")
    _seed_incoming(dirs_ok, count=2, rows=30, start_id=41000)
    staging_ok, _ = _prepare_cycle(dirs_ok, run_id="no_cmp")
    with pytest.raises(FileNotFoundError):
        pipeline.finalize_retraining_cycle(
            staging_ok,
            current_model_path=dirs_ok["model_path"],
            archive_dir=dirs_ok["archive_dir"],
            state_path=dirs_ok["state_path"],
            log_mlflow=False,
        )
    assert not dirs_ok["archive_dir"].exists()


def _make_stuck_pending_state(tmp_path, monkeypatch, dirs):
    _seed_incoming(dirs, count=2, rows=30, start_id=42000)
    staging_dir, _ = _prepare_cycle(dirs, run_id="stuck_run")
    _stage_candidate_and_compare(staging_dir, dirs["model_path"], mode="promote")
    # Инициализируем state.json до мока, чтобы мок упал только на финальной записи.
    pipeline.init_state(dirs["state_path"], dirs["model_path"])
    old_sha = pipeline.sha256_file(dirs["model_path"])

    real_write_state = pipeline.write_state

    def failing_write_state(state_path, state):
        raise OSError("simulated disk error writing state.json")

    monkeypatch.setattr(pipeline, "write_state", failing_write_state)
    with pytest.raises(OSError):
        pipeline.finalize_retraining_cycle(
            staging_dir,
            current_model_path=dirs["model_path"],
            archive_dir=dirs["archive_dir"],
            state_path=dirs["state_path"],
            log_mlflow=False,
        )
    monkeypatch.setattr(pipeline, "write_state", real_write_state)
    return staging_dir, old_sha


def test_recover_restores_backup_after_failed_state_write(tmp_path, monkeypatch):
    dirs = _cycle_paths(tmp_path)
    staging_dir, old_sha = _make_stuck_pending_state(tmp_path, monkeypatch, dirs)

    # Модель уже заменена на кандидата, а state.json остался со старой версией.
    assert pipeline.sha256_file(dirs["model_path"]) != old_sha
    state_after_fail = pipeline.read_state(dirs["state_path"])
    assert state_after_fail["current_model_sha256"] == old_sha
    assert not any(
        v.get("status") == "evaluated" for v in state_after_fail["batches"].values()
    )
    pending_file = dirs["retrain_root"] / "pending_promotion.json"
    assert pending_file.is_file()

    result = pipeline.recover_incomplete_promotion(
        state_path=dirs["state_path"], current_model_path=dirs["model_path"]
    )
    assert result["rolled_back"] is True
    assert pipeline.sha256_file(dirs["model_path"]) == old_sha
    assert not pending_file.exists()
    # Партии по-прежнему необработаны — их можно повторно обработать.
    assert not any(
        v.get("status") == "evaluated"
        for v in pipeline.read_state(dirs["state_path"])["batches"].values()
    )
    history_text = (dirs["retrain_root"] / "retrain_history.jsonl").read_text(
        encoding="utf-8"
    )
    assert '"action": "rollback_to_backup"' in history_text

    # Повторный запуск finalize после восстановления проходит нормально.
    retry_summary = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        log_mlflow=False,
    )
    assert retry_summary["decision"] == "promote"
    assert pipeline.sha256_file(dirs["model_path"]) != old_sha


def test_recover_does_not_rollback_already_completed_state(tmp_path):
    dirs = _cycle_paths(tmp_path)
    _seed_incoming(dirs, count=2, rows=30, start_id=45000)
    staging_dir, _ = _prepare_cycle(dirs, run_id="done_run")
    comp = _stage_candidate_and_compare(staging_dir, dirs["model_path"], mode="promote")
    pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        log_mlflow=False,
    )
    new_sha = pipeline.sha256_file(dirs["model_path"])
    assert new_sha != comp["current_model"]["sha256"]
    old_sha = comp["current_model"]["sha256"]

    # Журнал остался на диске после успешного обновления state.json.
    pending_path = dirs["retrain_root"] / "pending_promotion.json"
    pipeline.atomic_write_json(
        pending_path,
        {
            "run_id": "done_run",
            "old_model_sha256": old_sha,
            "new_model_sha256": new_sha,
            "backup_path": str(
                dirs["backups_dir"]
                / f"pd_model_gradient_boosting_{old_sha[:12]}.joblib"
            ),
        },
    )

    result = pipeline.recover_incomplete_promotion(
        state_path=dirs["state_path"], current_model_path=dirs["model_path"]
    )
    assert result["rolled_back"] is False
    assert result["action"] == "cleared_stale_pending_journal"
    assert pipeline.sha256_file(dirs["model_path"]) == new_sha
    assert not pending_path.exists()


def test_recover_refuses_corrupted_or_missing_backup(tmp_path, monkeypatch):
    # Повреждённый бэкап.
    dirs = _cycle_paths(tmp_path)
    _, old_sha = _make_stuck_pending_state(tmp_path, monkeypatch, dirs)
    new_model_sha = pipeline.sha256_file(dirs["model_path"])
    assert new_model_sha != old_sha

    journal = json.loads(
        (dirs["retrain_root"] / "pending_promotion.json").read_text(encoding="utf-8")
    )
    backup_path = Path(journal["backup_path"])
    backup_path.write_bytes(b"corrupted backup bytes")

    with pytest.raises(ValueError):
        pipeline.recover_incomplete_promotion(
            state_path=dirs["state_path"], current_model_path=dirs["model_path"]
        )
    assert pipeline.sha256_file(dirs["model_path"]) == new_model_sha
    assert (dirs["retrain_root"] / "pending_promotion.json").is_file()

    # Отсутствующий бэкап: CLI recover возвращает код 1, модель не перезаписана.
    backup_path.unlink()
    rc = cli.main(
        [
            "recover",
            "--retrain-root",
            str(dirs["retrain_root"]),
            "--model-path",
            str(dirs["model_path"]),
        ]
    )
    assert rc == 1
    assert pipeline.sha256_file(dirs["model_path"]) == new_model_sha


def test_manual_rollback_updates_model_and_state_but_keeps_batches(tmp_path):
    dirs = _cycle_paths(tmp_path)
    old_sha = pipeline.sha256_file(dirs["model_path"])
    _seed_incoming(dirs, count=2, rows=30, start_id=50000)
    staging_dir, _ = _prepare_cycle(dirs, run_id="for_rollback")
    _stage_candidate_and_compare(staging_dir, dirs["model_path"], mode="promote")
    pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        log_mlflow=False,
    )
    assert pipeline.sha256_file(dirs["model_path"]) != old_sha

    backup_path = (
        dirs["backups_dir"] / f"pd_model_gradient_boosting_{old_sha[:12]}.joblib"
    )
    res = pipeline.rollback_to_backup(
        backup_path,
        state_path=dirs["state_path"],
        current_model_path=dirs["model_path"],
    )
    assert res["rolled_back"] is True
    assert pipeline.sha256_file(dirs["model_path"]) == old_sha

    state = pipeline.read_state(dirs["state_path"])
    assert state["current_model_sha256"] == old_sha
    assert state["current_model_version"] == old_sha[:12]
    # История уже обработанных партий сохранена — они не возвращаются в очередь.
    evaluated = [
        k for k, v in state["batches"].items() if v.get("status") == "evaluated"
    ]
    assert len(evaluated) == 2
    assert pipeline.find_new_batches(dirs["incoming_dir"], state) == []
    history_lines = (
        (dirs["retrain_root"] / "retrain_history.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    last_entry = json.loads(history_lines[-1])
    assert last_entry["status"] == "manual_rollback"


def test_mlflow_written_to_separate_retraining_db(tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    project_mlflow_db = ROOT / "mlflow.db"
    project_db_before = (
        pipeline.sha256_file(project_mlflow_db) if project_mlflow_db.exists() else None
    )

    dirs = _cycle_paths(tmp_path)
    _seed_incoming(dirs, count=2, rows=30, start_id=60000)
    staging_dir, _ = _prepare_cycle(dirs, run_id="mlflow_run")
    comp = _stage_candidate_and_compare(staging_dir, dirs["model_path"], mode="promote")
    summary = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        run_id="mlflow_run",
        log_mlflow=True,
    )
    assert summary["mlflow_logged"] is True

    expected_db = dirs["retrain_root"] / "mlflow" / "mlflow_retrain.db"
    assert expected_db.is_file()

    client = MlflowClient(tracking_uri=f"sqlite:///{expected_db.as_posix()}")
    experiment = client.get_experiment_by_name("Credit_Default_Retraining")
    assert experiment is not None
    runs = client.search_runs(experiment.experiment_id)
    assert len(runs) == 1
    run_data = runs[0].data
    assert run_data.params["decision"] == "promote"
    assert run_data.tags["decision_reason"] == comp["reason"]
    assert run_data.params["candidate_sha256"] == comp["candidate_model"]["sha256"]
    assert run_data.params["candidate_model_version"] == (
        comp["candidate_model"]["model_version"]
    )
    for metric in (
        "roc_auc",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "balanced_accuracy",
    ):
        assert f"current_{metric}" in run_data.metrics
        assert f"candidate_{metric}" in run_data.metrics
    assert "roc_auc_delta" in run_data.metrics

    # Общая mlflow.db проекта вообще не менялась.
    after_hash = (
        pipeline.sha256_file(project_mlflow_db) if project_mlflow_db.exists() else None
    )
    assert after_hash == project_db_before


def test_source_dvc_models_and_reports_untouched_by_cycle(tmp_path, monkeypatch):
    required_files = [
        ROOT / "dvc.yaml",
        ROOT / "dvc.lock",
        ROOT / "models" / "pd_model.joblib",
        ROOT / "models" / "pd_model_gradient_boosting.joblib",
        ROOT / "reports" / "metrics.json",
    ]
    for path in required_files:
        assert path.is_file()

    local_csv_files = [
        ROOT / "data" / "processed" / "train.csv",
        ROOT / "data" / "processed" / "test.csv",
    ]
    tracked = required_files + [p for p in local_csv_files if p.exists()]
    before = {p: pipeline.sha256_file(p) for p in tracked}
    exp_before = _hashes_in_dir(pipeline.DEFAULT_EXPECTATIONS_DIR)

    # Полный проход CLI check -> prepare (с настоящей validate_data) -> train(mock)
    # -> compare -> finalize внутри tmp_path.
    dirs = _cycle_paths(tmp_path)
    old_model_sha = pipeline.sha256_file(dirs["model_path"])
    _seed_incoming(dirs, count=2, rows=30, start_id=70000)

    common = [
        "--incoming-dir",
        str(dirs["incoming_dir"]),
        "--retrain-root",
        str(dirs["retrain_root"]),
        "--base-train-path",
        str(dirs["base_train_path"]),
        "--model-path",
        str(dirs["model_path"]),
    ]
    run_id = "cli_full_cycle"
    assert (
        cli.main(
            [
                "check",
                "--run-id",
                run_id,
                *common,
                "--config",
                '{"min_new_rows": 20, "min_eval_rows": 5, "eval_fraction": 0.3}',
            ]
        )
        == 0
    )
    assert cli.main(["prepare", "--run-id", run_id, *common]) == 0

    def fake_train(cmd, cwd=None, env=None, check=None, timeout=None):
        proj = Path(cwd)
        eval_df = pd.read_csv(proj / "data" / "processed" / "test.csv")
        y_eval = eval_df[TARGET].to_numpy()
        cand = _FixedProbaModel(np.where(y_eval == 1, 0.99, 0.01))
        (proj / "models").mkdir(parents=True, exist_ok=True)
        joblib.dump(cand, proj / "models" / "pd_model_gradient_boosting.joblib")
        (proj / "reports").mkdir(parents=True, exist_ok=True)
        pipeline.atomic_write_json(
            proj / "reports" / "metrics.json",
            {
                "gb_roc_auc": 0.99,
                "gb_precision": 0.95,
                "gb_recall": 0.95,
                "gb_f1": 0.95,
            },
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pipeline.subprocess, "run", fake_train)
    assert cli.main(["train", "--run-id", run_id, *common]) == 0
    # До finalize боевая модель всё ещё старая.
    assert pipeline.sha256_file(dirs["model_path"]) == old_model_sha

    assert cli.main(["compare", "--run-id", run_id, *common]) == 0
    assert cli.main(["finalize", "--run-id", run_id, *common]) == 0
    assert pipeline.sha256_file(dirs["model_path"]) != old_model_sha

    # Повторный check на тех же CSV — партии не выбираются повторно.
    assert (
        cli.main(
            [
                "check",
                "--run-id",
                "cli_full_cycle_next",
                *common,
                "--force",
            ]
        )
        == 0
    )
    last_check = json.loads(
        (dirs["retrain_root"] / "last_trigger_check.json").read_text(encoding="utf-8")
    )
    assert last_check["should_retrain"] is False
    assert last_check["candidates"] == []

    for path, digest in before.items():
        assert pipeline.sha256_file(path) == digest
    assert _hashes_in_dir(pipeline.DEFAULT_EXPECTATIONS_DIR) == exp_before


# --- Структура DAG и Compose Airflow ---

DAG_FILE = ROOT / "airflow" / "dags" / "model_retraining_dag.py"


class _FakeOperator:
    def __init__(self, task_id, python_callable=None, **kwargs):
        self.task_id = task_id
        self.python_callable = python_callable
        self.kwargs = kwargs
        self.downstream_task_ids = set()
        self.upstream_task_ids = set()

    def __rshift__(self, other):
        self.downstream_task_ids.add(other.task_id)
        other.upstream_task_ids.add(self.task_id)
        return other


class _FakeDAG:
    def __init__(self, dag_id, **kwargs):
        self.dag_id = dag_id
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _load_dag_with_fake_airflow(monkeypatch):
    fake_airflow = types.ModuleType("airflow")
    fake_airflow.__path__ = []

    fake_sdk = types.ModuleType("airflow.sdk")
    fake_sdk.DAG = _FakeDAG

    fake_py_ops = types.ModuleType("airflow.providers.standard.operators.python")
    fake_py_ops.PythonOperator = type("PythonOperator", (_FakeOperator,), {})
    fake_py_ops.ShortCircuitOperator = type(
        "ShortCircuitOperator", (_FakeOperator,), {}
    )

    package_names = [
        "airflow.providers",
        "airflow.providers.standard",
        "airflow.providers.standard.operators",
    ]
    fake_packages = {}
    for name in package_names:
        mod = types.ModuleType(name)
        mod.__path__ = []
        fake_packages[name] = mod

    modules = {
        "airflow": fake_airflow,
        "airflow.sdk": fake_sdk,
        "airflow.providers.standard.operators.python": fake_py_ops,
        **fake_packages,
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    module_name = "model_retraining_dag_for_test"
    spec = importlib.util.spec_from_file_location(module_name, DAG_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dag_ast_syntax_and_imports_airflow3():
    source = DAG_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                assert not (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                )

    assert "airflow.sdk" in imported_modules
    assert "airflow.providers.standard.operators.python" in imported_modules
    assert "pd_model" not in " ".join(imported_modules)


def test_dag_structure_schedule_tasks_and_linear_order(monkeypatch):
    mod = _load_dag_with_fake_airflow(monkeypatch)
    dag = mod.dag

    assert dag.dag_id == "pd_default_model_retraining"
    assert dag.kwargs["schedule"] == "@hourly"
    assert dag.kwargs["catchup"] is False
    assert dag.kwargs["max_active_runs"] == 1
    assert dag.kwargs["is_paused_upon_creation"] is True

    expected_order = [
        "check_triggers",
        "prepare_data",
        "train_candidate",
        "compare_models",
        "finalize_cycle",
    ]
    tasks = [getattr(mod, task_id) for task_id in expected_order]
    assert [t.task_id for t in tasks] == expected_order
    assert type(tasks[0]).__name__ == "ShortCircuitOperator"
    for task in tasks[1:]:
        assert type(task).__name__ == "PythonOperator"
        assert callable(task.python_callable)

    for i, task in enumerate(tasks):
        expected_up = {expected_order[i - 1]} if i > 0 else set()
        expected_down = (
            {expected_order[i + 1]} if i + 1 < len(expected_order) else set()
        )
        assert task.upstream_task_ids == expected_up
        assert task.downstream_task_ids == expected_down


def test_dag_callables_force_run_id_short_circuit_and_restart_hint(
    tmp_path, monkeypatch, capsys
):
    mod = _load_dag_with_fake_airflow(monkeypatch)

    check_file = tmp_path / "last_trigger_check.json"
    summary_file = tmp_path / "retrain_summary.json"
    monkeypatch.setattr(mod, "LAST_TRIGGER_CHECK_PATH", check_file)
    monkeypatch.setattr(mod, "RETRAIN_SUMMARY_PATH", summary_file)

    state = {"should_retrain": False}
    calls = []

    def fake_subprocess_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        pipeline.atomic_write_json(
            check_file,
            {"should_retrain": state["should_retrain"], "reason": "test"},
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", fake_subprocess_run)

    run_id = "manual__2026-12-25T10:15:30+00:00"

    # Нет необходимости в переобучении -> False (ShortCircuit останавливает цепочку),
    # и ни одна другая задача не запускалась.
    result_false = mod.check_triggers.python_callable(run_id=run_id, conf={})
    assert result_false is False
    assert len(calls) == 1
    cmd0, kw0 = calls[0]
    assert cmd0[0] == sys.executable
    assert cmd0[1] == str(mod.CLI_SCRIPT)
    assert cmd0[2] == "check"
    assert cmd0[cmd0.index("--run-id") + 1] == run_id
    assert "--force" not in cmd0
    assert kw0.get("check") is True
    assert kw0.get("shell") in (None, False)

    # force=True из dag_run.conf -> добавляется --force в check.
    state["should_retrain"] = True
    dag_run = types.SimpleNamespace(conf={"force": True})
    result_true = mod.check_triggers.python_callable(run_id=run_id, dag_run=dag_run)
    assert result_true is True
    cmd_force = calls[1][0]
    assert "--force" in cmd_force
    assert cmd_force[cmd_force.index("--run-id") + 1] == run_id

    # Остальные шаги получают ровно тот же run_id и вызывают нужные команды CLI.
    calls.clear()
    mod.prepare_data.python_callable(run_id=run_id)
    mod.train_candidate.python_callable(run_id=run_id)
    mod.compare_models.python_callable(run_id=run_id)

    summary_file.write_text(
        json.dumps(
            {
                "promoted": True,
                "restart_backend_required": True,
                "restart_backend_command": "docker compose restart backend",
            }
        ),
        encoding="utf-8",
    )
    mod.finalize_cycle.python_callable(run_id=run_id)
    out_promote = capsys.readouterr().out
    assert "docker compose restart backend" in out_promote

    commands_run = [c[0][2] for c in calls]
    assert commands_run == ["prepare", "train", "compare", "finalize"]
    for cmd, kwargs in calls:
        assert cmd[1] == str(mod.CLI_SCRIPT)
        assert cmd[cmd.index("--run-id") + 1] == run_id
        assert kwargs.get("check") is True
        assert kwargs.get("shell") in (None, False)

    # При keep_current перезапуск backend не предлагается.
    summary_file.write_text(
        json.dumps({"promoted": False, "restart_backend_required": False}),
        encoding="utf-8",
    )
    mod.finalize_cycle.python_callable(run_id=run_id)
    out_keep = capsys.readouterr().out
    assert "docker compose restart backend" not in out_keep


def test_compose_airflow_mounts_and_services():
    compose_path = ROOT / "docker-compose.airflow.yml"
    data = yaml.load(compose_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    services = data["services"]

    # Только airflow и override backend: никаких Postgres, Redis, Celery.
    assert set(services.keys()) == {"airflow", "backend"}

    airflow = services["airflow"]
    volumes = airflow["volumes"]
    expected_volumes = [
        "airflow_home:/opt/airflow",
        "./airflow/dags:/opt/airflow/dags:ro",
        "./scripts:/opt/project/scripts:ro",
        "./src:/opt/project/src:ro",
        "./data:/opt/project/data:ro",
        "./models:/opt/project/models",
        "./reports:/opt/project/reports",
    ]
    for mount in expected_volumes:
        assert mount in volumes
    assert not any("docker.sock" in v for v in volumes)

    env = airflow["environment"]
    assert env["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"
    for value in env.values():
        lowered = str(value).lower()
        assert "docker.sock" not in lowered
        assert "postgres" not in lowered
        assert "redis" not in lowered
        assert "celery" not in lowered

    backend = services["backend"]
    assert backend["image"] == "pd-default-backend:latest"
    assert "./models:/app/models:ro" in backend["volumes"]


# --- Очистка staging после успешной финализации ---


def test_finalize_cleanup_removes_heavy_temp_and_keeps_idempotency(tmp_path):
    dirs = _cycle_paths(tmp_path)
    _seed_incoming(dirs, count=2, rows=30, start_id=80000)
    run_id = "cleanup_run"
    staging_dir, _ = _prepare_cycle(dirs, run_id=run_id)
    _stage_candidate_and_compare(staging_dir, dirs["model_path"], mode="promote")

    # Создаём имитацию тяжёлых временных файлов обучения, которые не успел записать мок.
    (staging_dir / "src" / "pd_model").mkdir(parents=True, exist_ok=True)
    (staging_dir / "src" / "pd_model" / "dummy.py").write_text("x", encoding="utf-8")
    (staging_dir / "mlruns" / "1").mkdir(parents=True, exist_ok=True)
    (staging_dir / "mlruns" / "1" / "artifact.bin").write_bytes(b"12345")
    (staging_dir / "mlflow.db").write_bytes(b"sqlite-staging")

    summary1 = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        run_id=run_id,
        log_mlflow=False,
    )

    # Тяжёлые временные каталоги и файлы удалены.
    for name in ("src", "data", "snapshots", "gx_work", "mlruns", "mlflow.db"):
        assert not (staging_dir / name).exists(), f"{name} should be removed"

    # Манифест, сравнение, модель кандидата и компактный отчёт сохранены.
    assert (staging_dir / "manifest.json").is_file()
    assert (staging_dir / "comparison.json").is_file()
    assert (staging_dir / "models" / "pd_model_gradient_boosting.joblib").is_file()
    assert (dirs["retrain_root"] / "retrain_summary.json").is_file()
    assert list((dirs["retrain_root"] / "runs").glob("*/candidate_gb.joblib"))
    assert len(list(dirs["archive_dir"].glob("*.csv"))) == 2

    # Повторный вызов finalize после очистки не падает и не меняет state.json.
    state_hash_before = pipeline.sha256_file(dirs["state_path"])
    repeat_summary = pipeline.finalize_retraining_cycle(
        staging_dir,
        current_model_path=dirs["model_path"],
        archive_dir=dirs["archive_dir"],
        state_path=dirs["state_path"],
        run_id=run_id,
        log_mlflow=False,
    )
    assert repeat_summary == summary1
    assert pipeline.sha256_file(dirs["state_path"]) == state_hash_before

    # Ошибочный цикл (без comparison.json) не очищается.
    dirs_err = _cycle_paths(tmp_path / "err")
    _seed_incoming(dirs_err, count=2, rows=30, start_id=81000)
    staging_err, _ = _prepare_cycle(dirs_err, run_id="bad_run")
    (staging_err / "src").mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError):
        pipeline.finalize_retraining_cycle(
            staging_err,
            current_model_path=dirs_err["model_path"],
            archive_dir=dirs_err["archive_dir"],
            state_path=dirs_err["state_path"],
            run_id="bad_run",
            log_mlflow=False,
        )
    assert (staging_err / "data").is_dir()
    assert (staging_err / "snapshots").is_dir()
    assert (staging_err / "src").is_dir()
