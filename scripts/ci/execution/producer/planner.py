"""Compile CI configuration and test facts into an execution plan."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from ...contracts.base import PROFILE_NAMES, Diagnostic, DiagnosticError
from ...contracts.image_contract import ResolvedImage
from ...contracts.planner_contract import (
    ExecutionPlan,
    IntegrationSpec,
    Job,
    PytestSpec,
    Runtime,
    TestTask,
    VenvSpec,
    plan_digest,
)
from ...image.build_image import resolve_image
from ...image.image_config import RuntimeImage
from ...image.registry import RegistryError
from .config import FRAMEWORK_VENVS, CiConfig, OverrideConfig
from .facts import CiFacts, IntegrationFact, PytestFact

_DIGEST_REF = re.compile(r"[^@]+@sha256:[0-9a-f]{64}\Z")


def _issue(path: str, message: str, code: str = "invalid-plan") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


class PlanError(DiagnosticError):
    """Raised when selected work cannot be compiled into a valid plan."""


@dataclass(frozen=True)
class PlanOptions:
    ci_type: str
    image_filter: str = ""
    target_filter: str = ""
    image_bindings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ci_type not in PROFILE_NAMES:
            message = f"unknown ci_type {self.ci_type!r}"
            raise PlanError((_issue("plan.ci_type", message, "invalid-ci-type"),))


@dataclass(frozen=True)
class _Selection:
    image: RuntimeImage
    device: str
    pytest: tuple[PytestFact, ...]
    integration: tuple[IntegrationFact, ...]


@dataclass
class _PytestGroup:
    image: RuntimeImage
    venv_name: str
    entries: dict[str, PytestFact] = field(default_factory=dict)
    max_ranks: int = 1


@dataclass(frozen=True)
class _JobPlan:
    id: str
    kind: str
    timeout_minutes: int
    ranks: int
    runner_label: str
    image: RuntimeImage
    venv_name: str
    tasks: tuple[TestTask, ...]


def slugify(value: str) -> str:
    """Return a lowercase identifier safe for Job IDs."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "job"


def _resolve_venv_name(
    config: CiConfig,
    override: OverrideConfig | None,
    model_type: str | None,
    framework: str | None,
) -> str:
    if override is not None and override.venv is not None:
        return override.venv
    framework = FRAMEWORK_VENVS.get(framework, framework) if framework else None
    names = (
        f"{model_type}_{framework}" if model_type and framework else "",
        framework,
        model_type,
        "default",
    )
    return next((name for name in names if name in config.venvs), "default")


def _select_profile(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> tuple[tuple[_Selection, ...], tuple[Diagnostic, ...]]:
    profile_name = options.ci_type
    if options.image_filter and options.image_filter not in config.runtime_images:
        return (), (
            _issue(
                "image_filter",
                f"unknown image {options.image_filter!r}",
                "unknown-image",
            ),
        )
    targets = set(options.target_filter.replace(",", " ").split())
    selections: list[_Selection] = []
    issues: list[Diagnostic] = []
    matched_targets: set[str] = set()
    known_cases = {f"{case.suite}/{case.case_id}" for case in facts.integration}
    for index, entry in enumerate(config.profiles[profile_name]):
        if options.image_filter and entry.image != options.image_filter:
            continue
        image = config.runtime_images[entry.image]
        if targets and image.target not in targets:
            continue
        where = f"profiles.{profile_name}[{index}]"
        matched_targets.add(image.target)
        pytest_dirs = tuple(entry.pytest_dirs or ())
        integration_cases = tuple(entry.integration_cases or ())
        device = config.platforms[image.target].device
        pytest_facts = tuple(
            fact
            for fact in facts.pytest
            if ("all" in pytest_dirs or fact.directory in pytest_dirs)
            and (device == "npu" or device in fact.ranks_by_device)
        )
        seen_directories = {_task_group_directory(fact) for fact in pytest_facts}
        issues.extend(
            _issue(
                f"{where}.pytest_dirs",
                f"pytest directory {directory!r} has no tests for {image.target}",
                "empty-pytest-directory",
            )
            for directory in pytest_dirs
            if directory != "all" and directory not in seen_directories
        )
        selected_cases = tuple(
            case
            for case in facts.integration
            if "all" in integration_cases
            or f"{case.suite}/{case.case_id}" in integration_cases
        )
        integration_facts = tuple(
            case for case in selected_cases if case.device == device
        )
        issues.extend(
            _issue(
                f"{where}.integration_cases.{case.suite}/{case.case_id}",
                f"case device {case.device!r} does not match {image.target!r}",
                "integration-device-mismatch",
            )
            for case in selected_cases
            if case.device != device and "all" not in integration_cases
        )
        issues.extend(
            _issue(
                f"{where}.integration_cases.{case_id}",
                f"unknown integration case {case_id!r}",
                "unknown-case",
            )
            for case_id in integration_cases
            if case_id != "all" and case_id not in known_cases
        )
        selection = _Selection(image, device, pytest_facts, integration_facts)
        if pytest_facts or integration_facts:
            selections.append(selection)
    unknown = sorted(targets - matched_targets)
    if unknown:
        issues.extend(
            _issue(
                target,
                f"target {target!r} is not selected by profile {profile_name!r}",
                "unknown-target",
            )
            for target in unknown
        )
    if options.image_filter and not matched_targets:
        issues.append(
            _issue(
                "image_filter",
                f"profile {profile_name!r} does not select {options.image_filter!r}",
                "unused-image-filter",
            )
        )
    return tuple(selections), tuple(issues)


def _resolve_plan_images(
    config: CiConfig,
    options: PlanOptions,
    required_image_ids: Iterable[str],
) -> tuple[dict[str, ResolvedImage], tuple[Diagnostic, ...]]:
    images: dict[str, ResolvedImage] = {}
    issues: list[Diagnostic] = []
    for image_id in sorted(set(required_image_ids)):
        image = config.runtime_images.get(image_id)
        if image is None:
            issues.append(_issue(image_id, "unknown image", "unknown-image"))
            continue
        where = f"runtime_images.{image_id}.ref"
        binding = options.image_bindings.get(image_id)
        ref = image.ref if binding is None else binding
        if image.kind == "container" and not _DIGEST_REF.fullmatch(ref):
            if binding is not None:
                issues.append(
                    _issue(
                        where,
                        "must be repository@sha256:<64 lowercase hex>",
                        "invalid-image",
                    )
                )
                continue
            spec = config.image_specs.get(image_id)
            if spec is None:
                issues.append(
                    _issue(where, "no image build specification", "image-resolution")
                )
                continue
            try:
                ref = resolve_image(spec).ref
            except RegistryError as exc:
                issues.append(_issue(where, str(exc), "image-resolution"))
                continue
        images[image_id] = ResolvedImage(
            image.image_id,
            image.target,
            image.kind,
            ref,
        )
    return (images, ()) if not issues else ({}, tuple(issues))


def _marker(device: str) -> str:
    if device == "cpu":
        return "cpu or (not npu and not multi_npu and not gpu and not multi_gpu)"
    return f"{device} or multi_{device}"


def _task_group_directory(fact: PytestFact) -> str:
    return fact.directory or "unit_tests"


def _claim_job_id(base: str, seen: set[str], suffix: str) -> str:
    candidate = base
    index = 1
    while candidate in seen:
        tail = f"-{index}" if index > 1 else ""
        candidate = slugify(f"{base}-{suffix}{tail}")
        index += 1
    seen.add(candidate)
    return candidate


def _timeout(
    config: CiConfig,
    suite_name: str,
    device: str,
    override_keys: Iterable[str],
) -> int | None:
    policy = getattr(config.tests, suite_name)
    timeout = policy.timeout_minutes.get(device)
    if timeout is None:
        return None
    extra = [
        override.timeout_minutes
        for key in override_keys
        if (override := policy.overrides.get(key)) is not None
        and override.timeout_minutes is not None
    ]
    return max((timeout, *extra))


def _job_plan(
    config: CiConfig,
    job_ids: set[str],
    issues: list[Diagnostic],
    *,
    base: str,
    kind: str,
    image: RuntimeImage,
    ranks: int,
    venv_name: str,
    task_defs: tuple[tuple[str, PytestSpec | IntegrationSpec], ...],
    timeout: int | None,
) -> _JobPlan | None:
    target = image.target
    platform = config.platforms[target]
    device = platform.device
    runner = platform.runner
    capacities = sorted(capacity for capacity in runner.capacities if capacity >= ranks)
    if not capacities:
        issues.append(
            _issue(
                f"platforms.{target}.runner.capacities",
                f"no runner capacity >= {ranks}",
                "missing-runner",
            )
        )
        return None
    if timeout is None:
        issues.append(
            _issue(
                f"tests.{kind}.timeout_minutes.{device}",
                f"missing {kind} timeout",
                "missing-timeout",
            )
        )
        return None
    capacity = capacities[0]
    runner_label = runner.label or f"{runner.label_prefix}-{capacity}"
    job_id = _claim_job_id(slugify(base), job_ids, f"{target}/{capacity}")
    return _JobPlan(
        id=job_id,
        kind=kind,
        timeout_minutes=timeout,
        ranks=ranks,
        runner_label=runner_label,
        image=image,
        venv_name=venv_name,
        tasks=tuple(
            TestTask(f"{job_id}/{task_id}", spec) for task_id, spec in task_defs
        ),
    )


def _materialize_job(
    config: CiConfig,
    plan: _JobPlan,
    image: ResolvedImage,
) -> Job:
    venv = config.venvs[plan.venv_name]
    target = plan.image.target
    runtime = Runtime(
        config.platforms[target].device,
        target,
        plan.ranks,
        plan.runner_label,
        "--user root",
        image,
        VenvSpec(plan.venv_name, tuple(venv.requirements), tuple(venv.overrides)),
    )
    return Job(plan.id, plan.kind, plan.timeout_minutes, runtime, plan.tasks)


def _pytest_job_plans(
    config: CiConfig,
    selections: tuple[_Selection, ...],
) -> tuple[tuple[_JobPlan, ...], tuple[Diagnostic, ...]]:
    issues: list[Diagnostic] = []
    job_ids: set[str] = set()
    groups: dict[tuple[str, str], _PytestGroup] = {}
    for selection in selections:
        image = selection.image
        for fact in selection.pytest:
            venv_name = _resolve_venv_name(
                config,
                config.tests.pytest.overrides.get(fact.path),
                fact.model_type,
                fact.framework,
            )
            key = (image.image_id, venv_name)
            group = groups.setdefault(key, _PytestGroup(image, venv_name))
            group.entries.setdefault(fact.path, fact)
            group.max_ranks = max(
                group.max_ranks,
                fact.ranks_by_device.get(selection.device, 1),
            )
    plans: list[_JobPlan] = []
    for _, group in sorted(groups.items()):
        device = config.platforms[group.image.target].device
        by_directory: dict[str, list[PytestFact]] = {}
        for fact in group.entries.values():
            by_directory.setdefault(_task_group_directory(fact), []).append(fact)
        device_marker = "" if device == "npu" else _marker(device)
        task_defs = tuple(
            (
                f"{slugify(directory)}-{slugify(device)}",
                PytestSpec(
                    directory,
                    tuple(sorted(fact.path for fact in facts)),
                    device_marker,
                ),
            )
            for directory, facts in sorted(by_directory.items())
        )
        plan = _job_plan(
            config,
            job_ids,
            issues,
            base=f"pytest-{device}-{group.image.image_id}-{group.venv_name}",
            kind="pytest",
            image=group.image,
            ranks=group.max_ranks,
            venv_name=group.venv_name,
            task_defs=task_defs,
            timeout=_timeout(config, "pytest", device, group.entries),
        )
        if plan is not None:
            plans.append(plan)
    return tuple(plans), tuple(issues)


def _integration_job_plans(
    config: CiConfig,
    selections: tuple[_Selection, ...],
) -> tuple[tuple[_JobPlan, ...], tuple[Diagnostic, ...]]:
    issues: list[Diagnostic] = []
    job_ids: set[str] = set()
    plans: list[_JobPlan] = []
    seen: set[tuple[str, str, str]] = set()
    for selection in selections:
        image = selection.image
        for case in selection.integration:
            dedupe = (case.suite, case.case_id, image.image_id)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            plan = _job_plan(
                config,
                job_ids,
                issues,
                base=f"integration-{case.suite}-{case.case_id}",
                kind="integration",
                image=image,
                ranks=case.ranks,
                venv_name=_resolve_venv_name(
                    config,
                    config.tests.integration.overrides.get(case.case_id),
                    case.model_type,
                    case.framework,
                ),
                task_defs=(
                    (
                        "run",
                        IntegrationSpec(
                            case.suite,
                            case.case_id,
                            case.framework,
                            "tests/integration_tests/scripts/run_tests.py",
                        ),
                    ),
                ),
                timeout=_timeout(config, "integration", case.device, (case.case_id,)),
            )
            if plan is not None:
                plans.append(plan)
    return tuple(plans), tuple(issues)


def _build_jobs(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> tuple[tuple[Job, ...], tuple[Diagnostic, ...]]:
    selections, issues = _select_profile(config, facts, options)
    if issues:
        return (), issues

    pytest_plans, pytest_issues = _pytest_job_plans(config, selections)
    integration_plans, integration_issues = _integration_job_plans(config, selections)
    issues = (*pytest_issues, *integration_issues)
    if issues:
        return (), issues

    plans = sorted((*pytest_plans, *integration_plans), key=lambda plan: plan.id)
    images, issues = _resolve_plan_images(
        config,
        options,
        {plan.image.image_id for plan in plans},
    )
    if issues:
        return (), issues

    jobs = tuple(
        _materialize_job(config, plan, images[plan.image.image_id]) for plan in plans
    )
    return jobs, ()


def build_plan(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> ExecutionPlan:
    jobs, issues = _build_jobs(config, facts, options)
    if issues:
        raise PlanError(issues)
    plan = ExecutionPlan(plan_id="", ci_type=options.ci_type, jobs=jobs)
    return replace(plan, plan_id=plan_digest(plan))
