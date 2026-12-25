import json
import logging
import subprocess  # nosec B404 — запускаем только наш скрипт шагов переобучения
import sys
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.python import (
    PythonOperator,
    ShortCircuitOperator,
)
from airflow.sdk import DAG

logger = logging.getLogger(__name__)

PROJECT_DIR = Path("/opt/project")
CLI_SCRIPT = PROJECT_DIR / "scripts" / "run_retraining_step.py"
LAST_TRIGGER_CHECK_PATH = (
    PROJECT_DIR / "reports" / "retraining" / "last_trigger_check.json"
)
RETRAIN_SUMMARY_PATH = PROJECT_DIR / "reports" / "retraining" / "retrain_summary.json"


def _run_cli_step(command, run_id, extra_args=None):
    cmd = [sys.executable, str(CLI_SCRIPT), command, "--run-id", run_id]
    if extra_args:
        cmd.extend(extra_args)
    logger.info("Running retraining step %s for run_id %s", command, run_id)
    subprocess.run(cmd, check=True)  # nosec B603 — фиксированный скрипт без shell


def _get_dag_conf(context):
    conf = context.get("conf")
    if conf is None and context.get("dag_run") is not None:
        conf = getattr(context["dag_run"], "conf", None)
    return conf or {}


def _check_triggers(**context):
    run_id = context["run_id"]
    force = bool(_get_dag_conf(context).get("force", False))
    extra_args = ["--force"] if force else []
    _run_cli_step("check", run_id, extra_args=extra_args)

    summary = json.loads(LAST_TRIGGER_CHECK_PATH.read_text(encoding="utf-8"))
    should_retrain = bool(summary.get("should_retrain", False))
    logger.info(
        "Trigger check: should_retrain=%s, reason=%s",
        should_retrain,
        summary.get("reason"),
    )
    return should_retrain


def _prepare_data(**context):
    _run_cli_step("prepare", context["run_id"])


def _train_candidate(**context):
    _run_cli_step("train", context["run_id"])


def _compare_models(**context):
    _run_cli_step("compare", context["run_id"])


def _finalize_cycle(**context):
    _run_cli_step("finalize", context["run_id"])
    summary = json.loads(RETRAIN_SUMMARY_PATH.read_text(encoding="utf-8"))
    if summary.get("promoted") or summary.get("restart_backend_required"):
        print(
            "Model published. To apply it in API, run manually: "
            "docker compose restart backend"
        )


with DAG(
    dag_id="pd_default_model_retraining",
    description="Переобучение Gradient Boosting по новым данным и Data Drift",
    schedule="@hourly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    tags=["stage7", "retraining"],
) as dag:
    check_triggers = ShortCircuitOperator(
        task_id="check_triggers",
        python_callable=_check_triggers,
    )
    prepare_data = PythonOperator(
        task_id="prepare_data",
        python_callable=_prepare_data,
    )
    train_candidate = PythonOperator(
        task_id="train_candidate",
        python_callable=_train_candidate,
    )
    compare_models = PythonOperator(
        task_id="compare_models",
        python_callable=_compare_models,
    )
    finalize_cycle = PythonOperator(
        task_id="finalize_cycle",
        python_callable=_finalize_cycle,
    )

    (
        check_triggers
        >> prepare_data
        >> train_candidate
        >> compare_models
        >> finalize_cycle
    )
