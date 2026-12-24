import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(relative_path):
    text = (ROOT / relative_path).read_text(encoding="utf-8")
    return yaml.load(text, Loader=yaml.BaseLoader)


def test_ci_triggers_stage6_branch_and_keeps_existing():
    ci = _load_yaml(".github/workflows/ci.yml")
    expected = {
        "main",
        "feature/stage-4-cicd",
        "feature/stage-5-observability",
        "feature/stage-6-model-monitoring",
    }
    assert expected.issubset(set(ci["on"]["push"]["branches"]))
    assert expected.issubset(set(ci["on"]["pull_request"]["branches"]))


def test_ci_security_gates_not_weakened_and_monitoring_step_added():
    workflow = _load_yaml(".github/workflows/build-and-test.yml")
    steps = workflow["jobs"]["test"]["steps"]
    runs = "\n".join(str(step.get("run", "")) for step in steps)

    assert "python -m black --check src tests scripts" in runs
    assert "python -m flake8 src tests scripts" in runs
    assert "python -m pytest -q" in runs
    assert "requirements-monitoring.txt" in runs
    assert "tests/test_drift_evidently.py" in runs

    workflow_text = (ROOT / ".github/workflows/build-and-test.yml").read_text(
        encoding="utf-8"
    )
    assert "bandit -r src" in workflow_text
    assert "pip-audit -r requirements-api.txt" in workflow_text
    for vuln_id in (
        "PYSEC-2026-4403",
        "PYSEC-2026-4404",
        "PYSEC-2026-4405",
        "PYSEC-2026-4406",
    ):
        assert f"--ignore-vuln {vuln_id}" in workflow_text


def test_requirements_separation_keeps_backend_image_clean():
    api_req = (ROOT / "requirements-api.txt").read_text(encoding="utf-8")
    ci_req = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    mon_req = (ROOT / "requirements-monitoring.txt").read_text(encoding="utf-8")
    assert "evidently" not in api_req.lower()
    assert "scikit-learn==1.9.1" in api_req
    assert "scikit-learn==1.9.1" in ci_req
    assert "evidently==0.7.23" in mon_req
    assert "pandas==2.3.3" in mon_req


def test_compose_ab_disabled_by_default():
    compose = _load_yaml("docker-compose.yml")
    backend = compose["services"]["backend"]
    assert backend["environment"]["AB_TEST_ENABLED"] == ("${AB_TEST_ENABLED:-false}")
    assert (
        backend["environment"]["INFERENCE_LOG_FEATURES_ENABLED"]
        == "${INFERENCE_LOG_FEATURES_ENABLED:-false}"
    )
    assert (
        backend["environment"]["MONITORING_LOG_SECRET_KEY"]
        == "${MONITORING_LOG_SECRET_KEY:-}"
    )
    assert "./reports/monitoring:/app/reports/monitoring" in backend["volumes"]

    _load_yaml("docker-compose.observability.yml")
    _load_yaml("observability/prometheus/prometheus.yml")


def test_grafana_dashboards_and_stage5_alerts_unchanged():
    dashboards_dir = ROOT / "observability/grafana/dashboards"
    dashboards = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(dashboards_dir.glob("*.json"))
    ]
    uids = [d["uid"] for d in dashboards]
    assert len(uids) == len(set(uids))
    assert {"pd-application", "pd-infrastructure", "pd-model-monitoring"} == set(uids)

    model_dashboard = next(d for d in dashboards if d["uid"] == "pd-model-monitoring")
    panel_ids = [p["id"] for p in model_dashboard["panels"]]
    assert len(panel_ids) == len(set(panel_ids))
    for panel in model_dashboard["panels"]:
        for target in panel.get("targets", []):
            assert target.get("datasource", {}).get("uid") == "prometheus"

    alerts = _load_yaml("observability/grafana/provisioning/alerting/alerts.yml")
    rules = alerts["groups"][0]["rules"]
    assert len(rules) == 5
