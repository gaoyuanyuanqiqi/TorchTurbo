"""Derive integration test facts from repository content."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...contracts.base import Diagnostic, DiagnosticError

INTEGRATION_ROOT = Path("tests/integration_tests")
INTEGRATION_RUNNER_SCRIPT = (INTEGRATION_ROOT / "scripts/run_tests.py").as_posix()
INTEGRATION_SUITE_DIRECTORY = INTEGRATION_ROOT / "test_suite"
MODEL_DATASET_DIR = Path("scripts/ci/execution/consumer/runtime")


class FactsError(DiagnosticError):
    """Raised when repository test facts are missing or inconsistent."""


@dataclass(frozen=True)
class IntegrationFact:
    suite: str
    case_id: str
    model_type: str
    framework: str
    device: str
    ranks: int


@dataclass(frozen=True)
class CiFacts:
    integration: tuple[IntegrationFact, ...]


def _issue(path: str, message: str, code: str = "invalid-test-facts") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


def _load_integration_suite_cases(
    root: Path, suite: str
) -> tuple[list[Any] | None, Diagnostic | None]:
    def error(message: str) -> tuple[None, Diagnostic]:
        return None, _issue(
            INTEGRATION_RUNNER_SCRIPT,
            f"integration suite {suite!r} case catalog {message}",
            "integration-case-catalog",
        )

    try:
        env = os.environ.copy()
        import_root = str(root / MODEL_DATASET_DIR)
        env["PYTHONPATH"] = os.pathsep.join(
            value for value in (import_root, env.get("PYTHONPATH")) if value
        )
        process = subprocess.run(
            [
                sys.executable,
                str(root / INTEGRATION_RUNNER_SCRIPT),
                "--suite", suite,
                "--list-cases",
                "--json",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            env=env,
        )
    except OSError as exc:
        return error(f"cannot start: {exc}")
    if process.returncode:
        return error(
            f"failed with rc={process.returncode}: "
            f"{(process.stderr or process.stdout).strip()}"
        )
    try:
        catalog = json.loads(process.stdout)
    except ValueError as exc:
        return error(f"is not JSON: {exc}")
    if not isinstance(catalog, dict):
        return error("must be a mapping")
    cases = catalog.get("cases")
    return (cases, None) if isinstance(cases, list) else error("cases must be a list")


def _build_integration_case_fact(
    root: Path, suite: str, raw: Any, index: int
) -> tuple[IntegrationFact | None, list[Diagnostic]]:
    where = f"integration/{suite}/cases[{index}]"
    if not isinstance(raw, dict):
        return None, [_issue(where, "case must be a mapping")]
    case_id = raw.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        return None, [_issue(f"{where}.case_id", "case_id is required")]
    model_type = raw.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        return None, [_issue(f"{where}.model_type", "model_type is required")]
    issues: list[Diagnostic] = []
    ranks = raw.get("ranks")
    if not isinstance(ranks, int) or isinstance(ranks, bool) or ranks < 1:
        issues.append(_issue(f"{where}.ranks", "ranks must be an integer >= 1"))
        ranks = 1
    compare = raw.get("compare") is True
    if not compare:
        issues.append(_issue(f"{where}.compare", "CI integration cases must compare"))
    if raw.get("update_golden") is not False:
        issues.append(_issue(
            f"{where}.update_golden", "CI must not update golden values"
        ))
    if compare:
        golden = raw.get("golden")
        if not isinstance(golden, str) or not (root / golden).is_file():
            issues.append(_issue(f"{where}.golden", "golden file is missing"))
    return IntegrationFact(
        suite=suite,
        case_id=case_id,
        model_type=model_type,
        framework=str(raw.get("framework") or ""),
        device=str(raw.get("device") or ""),
        ranks=ranks,
    ), issues


def _collect_integration_facts(
    root: Path,
) -> tuple[list[IntegrationFact], list[Diagnostic]]:
    facts: list[IntegrationFact] = []
    issues: list[Diagnostic] = []
    for path in sorted((root / INTEGRATION_SUITE_DIRECTORY).glob("*_suite.py")):
        suite = path.stem
        cases, catalog_issue = _load_integration_suite_cases(root, suite)
        if catalog_issue is not None:
            issues.append(catalog_issue)
            continue
        assert cases is not None
        for index, raw in enumerate(cases):
            fact, case_issues = _build_integration_case_fact(root, suite, raw, index)
            issues.extend(case_issues)
            if fact is not None:
                facts.append(fact)
    return facts, issues


def load_facts(root: Path) -> CiFacts:
    """Load integration case facts."""
    integration, integration_issues = _collect_integration_facts(root)
    if integration_issues:
        raise FactsError(integration_issues)
    return CiFacts(
        integration=tuple(
            sorted(integration, key=lambda item: (item.suite, item.case_id))
        ),
    )
