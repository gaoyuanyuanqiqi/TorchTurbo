from __future__ import annotations

import json
from pathlib import Path

from ci.execution.producer.facts import (
    INTEGRATION_RUNNER_SCRIPT,
    INTEGRATION_SUITE_DIRECTORY,
    _collect_integration_facts,
    load_facts,
)


def _write_integration_fixture(root: Path, case_catalog: dict) -> None:
    suite = root / INTEGRATION_SUITE_DIRECTORY / "base_suite.py"
    suite.parent.mkdir(parents=True)
    suite.write_text("TEST_CASES = []\n", encoding="utf-8")
    runner = root / INTEGRATION_RUNNER_SCRIPT
    runner.parent.mkdir(parents=True)
    runner.write_text(
        f"print({json.dumps(case_catalog)!r})\n",
        encoding="utf-8",
    )


def test_missing_integration_runner_is_diagnostic(tmp_path: Path) -> None:
    suite = tmp_path / INTEGRATION_SUITE_DIRECTORY / "base_suite.py"
    suite.parent.mkdir(parents=True)
    suite.write_text("TEST_CASES = []\n", encoding="utf-8")

    facts, issues = _collect_integration_facts(tmp_path)

    assert facts == []
    assert len(issues) == 1
    assert "case catalog failed" in issues[0].message


def test_compare_false_does_not_require_golden(tmp_path: Path) -> None:
    _write_integration_fixture(tmp_path, {
        "schema_version": 1,
        "suite": "base_suite",
        "cases": [{
            "case_id": "case",
            "model_type": "tiny_model",
            "framework": "swift",
            "device": "cpu",
            "ranks": 1,
            "compare": False,
            "update_golden": False,
            "config": "config.yaml",
        }],
    })
    (tmp_path / "config.yaml").write_text("value: 1\n", encoding="utf-8")

    facts, issues = _collect_integration_facts(tmp_path)

    assert [issue.message for issue in issues] == [
        "CI integration cases must compare"
    ]
    assert [fact.case_id for fact in facts] == ["case"]


def test_compare_requires_existing_golden(tmp_path: Path) -> None:
    _write_integration_fixture(tmp_path, {
        "schema_version": 1,
        "suite": "base_suite",
        "cases": [{
            "case_id": "case",
            "model_type": "tiny_model",
            "framework": "swift",
            "device": "cpu",
            "ranks": 1,
            "compare": True,
            "update_golden": False,
            "config": "config.yaml",
            "golden": "golden.yaml",
        }],
    })

    _, issues = _collect_integration_facts(tmp_path)

    assert [issue.message for issue in issues] == ["golden file is missing"]


def test_load_facts_does_not_require_unit_test_files(tmp_path: Path) -> None:
    _write_integration_fixture(tmp_path, {
        "schema_version": 1,
        "suite": "base_suite",
        "cases": [{
            "case_id": "case",
            "model_type": "tiny_model",
            "framework": "swift",
            "device": "cpu",
            "ranks": 1,
            "compare": True,
            "update_golden": False,
            "golden": "golden.yaml",
        }],
    })
    (tmp_path / "golden.yaml").write_text("value: 1\n", encoding="utf-8")

    facts = load_facts(tmp_path)

    assert [fact.case_id for fact in facts.integration] == ["case"]
