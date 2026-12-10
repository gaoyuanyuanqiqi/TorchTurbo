#!/usr/bin/env python3
"""Finalize an ExecutionPlan against JobResults and write a GateDecision."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...contracts.base import Contract, ContractError, SCHEMA_VERSION
from ...contracts.executor_contract import JOB_RESULT_FILENAME, JobResult, TaskResult, load_job_result
from ...contracts.planner_contract import ExecutionPlan, Job, PlannerOutput, PytestSpec, load_planner_output
from ...tools.json_io import canonical_json, write_json


@dataclass(frozen=True)
class GateDecision(Contract):
    schema_version: int
    plan_id: str
    status: str
    summary: dict[str, int]
    failures: tuple[dict[str, Any], ...]


def _failure(
    code: str, detail: str, *, job_id: str = "", task_id: str = "", path: str = ""
) -> dict[str, Any]:
    value = {"code": code, "detail": detail}
    if job_id:
        value["job_id"] = job_id
    if task_id:
        value["task_id"] = task_id
    if path:
        value["path"] = path
    return value


def _plan_failures(plan: ExecutionPlan) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    routes: set[tuple[str, str, str, str]] = set()
    for job in plan.jobs:
        for task in job.tasks:
            if not isinstance(task.spec, PytestSpec):
                continue
            for path in task.spec.test_files:
                route = (job.runtime.image.image_id, path, job.runtime.target, job.runtime.device)
                if route in routes:
                    failures.append(_failure(
                        "duplicate-route", f"duplicate route {route}",
                        job_id=job.id, task_id=task.id,
                    ))
                routes.add(route)
    return failures


def _task_results(job: Job, result: JobResult) -> tuple[dict[str, TaskResult], list[dict[str, Any]]]:
    expected = {task.id for task in job.tasks}
    actual: dict[str, TaskResult] = {}
    failures: list[dict[str, Any]] = []
    for task in result.tasks:
        if task.id in actual:
            failures.append(_failure(
                "duplicate-task-result", "duplicate task result",
                job_id=job.id, task_id=task.id,
            ))
        elif task.id not in expected:
            failures.append(_failure(
                "unknown-task-result", "task result is not in plan",
                job_id=job.id, task_id=task.id,
            ))
        actual[task.id] = task
    return actual, failures


def _passed_failures(job: Job, result: JobResult, actual: dict[str, TaskResult]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []

    def add(code: str, detail: str, task_id: str = "") -> None:
        failures.append(_failure(code, detail, job_id=job.id, task_id=task_id))

    if set(actual) != {task.id for task in job.tasks}:
        add("result-tasks", "passed result does not cover all planned tasks")
    if any(task.status != "passed" or task.exit_code != 0 for task in actual.values()):
        add("result-task-status", "passed job has a non-passing task")
    if job.kind == "pytest":
        for task_id, task in actual.items():
            evidence = task.evidence
            if evidence is None:
                add("pytest-no-evidence", "pytest task has no execution evidence", task_id)
                continue
            if evidence.tests_total == 0:
                add("pytest-no-tests", "pytest collected no tests", task_id)
            elif evidence.tests_skipped == evidence.tests_total:
                add("pytest-all-skipped", "pytest skipped all collected tests", task_id)
            if evidence.tests_failed or evidence.tests_errors:
                add("pytest-failures", "pytest evidence contains failures or errors", task_id)
    elif not result.artifact_paths.get("integration"):
        add("integration-artifact", "integration result has no artifact directory")
    return failures


def _result_failures(plan: ExecutionPlan, job: Job, result: JobResult) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    if result.plan_id != plan.plan_id:
        failures.append(_failure("result-plan-id", "result plan_id differs from Plan", job_id=job.id))
    if result.kind != job.kind:
        failures.append(_failure("result-kind", "result kind differs from Plan", job_id=job.id))
    if result.runtime.to_dict() != job.runtime.to_dict():
        failures.append(_failure("result-runtime", "result runtime differs from Plan", job_id=job.id))
    actual, task_failures = _task_results(job, result)
    failures.extend(task_failures)
    if result.status == "passed":
        failures.extend(_passed_failures(job, result, actual))
    elif result.status == "failed" and result.failure is None and not any(
        task.status == "failed" and task.failure is not None for task in result.tasks
    ):
        failures.append(_failure("failed-detail", "failed result has no failure evidence", job_id=job.id))
    return failures


def _empty_summary() -> dict[str, int]:
    return dict.fromkeys(
        ("expected_jobs", "reported_jobs", "passed", "failed", "missing", "unexpected"), 0
    )


def _decision(plan_id: str, failures: list[dict[str, Any]], summary: dict[str, int]) -> GateDecision:
    return GateDecision(
        schema_version=SCHEMA_VERSION,
        plan_id=plan_id,
        status="passed" if not failures else "failed",
        summary=summary,
        failures=tuple(failures),
    )


def decide_plan(plan: ExecutionPlan, results: list[JobResult]) -> GateDecision:
    """Judge one ExecutionPlan and its JobResults."""
    failures = _plan_failures(plan)
    by_id: dict[str, list[JobResult]] = {}
    for result in results:
        by_id.setdefault(result.job_id, []).append(result)
    expected = {job.id: job for job in plan.jobs}
    for job_id, values in sorted(by_id.items()):
        if len(values) > 1:
            failures.append(_failure("duplicate-result", "multiple results for one job", job_id=job_id))
        if job_id not in expected:
            failures.append(_failure("unexpected-result", "result job is not in Plan", job_id=job_id))
    missing = sorted(set(expected) - set(by_id))
    failures.extend(
        _failure("missing-result", "planned job has no result", job_id=job_id) for job_id in missing
    )
    for job_id in sorted(set(expected) & set(by_id)):
        values = by_id[job_id]
        if len(values) != 1:
            continue
        result = values[0]
        failures.extend(_result_failures(plan, expected[job_id], result))
        if result.status in {"failed", "infra_error", "cancelled"}:
            failures.append(_failure(
                f"job-{result.status}", f"job finished with status {result.status}", job_id=job_id
            ))
    counts = Counter(
        values[0].status for job_id, values in by_id.items()
        if job_id in expected and len(values) == 1
    )
    summary = {
        "expected_jobs": len(plan.jobs),
        "reported_jobs": len(results),
        "passed": counts["passed"],
        "failed": counts["failed"] + counts["infra_error"] + counts["cancelled"],
        "missing": len(missing),
        "unexpected": sum(job_id not in expected for job_id in by_id),
    }
    return _decision(plan.plan_id, failures, summary)


def decide_planner_output(output: PlannerOutput) -> GateDecision:
    """Turn a failed PlannerOutput into a failed GateDecision."""
    if output.status == "ready" and output.plan is not None:
        return decide_plan(output.plan, [])
    failures = [
        _failure(f"planner-output-{issue.code}", issue.message, path=issue.location)
        for issue in output.errors
    ] or [_failure(
        "planner-output-not-ready", f"planner output status is {output.status!r}, not 'ready'"
    )]
    return _decision(output.plan.plan_id if output.plan else "", failures, _empty_summary())


def _load_results(path: Path | None) -> list[JobResult]:
    if path is None:
        return []
    if path.is_file():
        return [load_job_result(path)]
    if path.is_dir():
        return [load_job_result(item) for item in sorted(path.rglob(JOB_RESULT_FILENAME))]
    raise ContractError(f"results path does not exist: {path}")


def render_summary(decision: GateDecision) -> str:
    summary = decision.summary
    lines = [
        f"## CI Gate: {decision.status}", "",
        "| expected | reported | passed | failed | missing | unexpected |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {summary['expected_jobs']} | {summary['reported_jobs']} | {summary['passed']} | "
        f"{summary['failed']} | {summary['missing']} | {summary['unexpected']} |",
    ]
    if decision.failures:
        lines += ["", "### Failures", ""]
        for failure in decision.failures:
            target = failure.get("job_id") or failure.get("task_id") or failure.get("path") or ""
            prefix = f"`{target}`: " if target else ""
            lines.append(f"- `{failure['code']}`: {prefix}{failure['detail']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--results", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--summary", default="")
    args = parser.parse_args(argv)
    try:
        output = load_planner_output(Path(args.plan))
        if output.status != "ready":
            decision = decide_planner_output(output)
        elif output.plan is None:
            raise ContractError("ready planner output has no plan")
        else:
            decision = decide_plan(
                output.plan, _load_results(Path(args.results) if args.results else None)
            )
    except (ContractError, OSError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 2
    if args.output:
        write_json(Path(args.output), decision.to_dict())
    else:
        print(canonical_json(decision.to_dict()))
    if args.summary:
        with Path(args.summary).open("a", encoding="utf-8") as summary:
            summary.write(render_summary(decision))
    return 0 if decision.status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
