"""Compile CI configuration and test facts into an execution plan."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping

from ... import repository_root
from ...contracts.base import (
    PROFILE_NAMES,
    Diagnostic,
    DiagnosticError,
    GitSource,
)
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
from ...image.image_config import ImageError, RuntimeImage
from ...image.registry import RegistryError
from .config import (
    CiConfig,
    OverrideConfig,
    RunnerConfig,
)
from .facts import CiFacts, IntegrationFact, PytestFact

FRAMEWORK_ALIASES = {
    "llamafactory_v0": "lf",
    "llamafactory": "lf",
    "lf": "lf",
    "msswift": "swift",
    "swift": "swift",
}
_DIGEST_REF = re.compile(r"[^@]+@sha256:[0-9a-f]{64}\Z")


class PlanError(DiagnosticError):
    """Raised when selected work cannot be compiled into a valid plan."""


@dataclass(frozen=True)
class PlanOptions:
    """Invocation options that select and shape one execution plan."""

    ci_type: str
    git_source: GitSource
    image_filter: str = ""
    target_filter: str = ""
    image_bindings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ci_type not in PROFILE_NAMES:
            raise PlanError([Diagnostic(
                code="invalid-ci-type",
                location="plan.ci_type",
                message=f"unknown ci_type {self.ci_type!r}",
            )])


@dataclass(frozen=True)
class _Selection:
    """One profile row with its facts already filtered by device and scope."""

    image: RuntimeImage
    device: str
    pytest: tuple[PytestFact, ...]
    integration: tuple[IntegrationFact, ...]

@dataclass
class _PytestGroup:
    device: str
    target: str
    image: ResolvedImage
    venv_name: str
    entries: dict[str, PytestFact] = field(default_factory=dict)
    max_ranks: int = 1


def _issue(path: str, message: str, code: str = "invalid-plan") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


def slugify(value: str) -> str:
    """Return a lowercase identifier safe for Job IDs."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "job"


def _values(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        part for part in re.split(r"[,\s]+", value.strip()) if part
    ))


def _runner_choice(
    runner: RunnerConfig,
    target: str,
    ranks: int,
) -> tuple[str, str]:
    capacities = sorted({
        capacity for capacity in runner.capacities if capacity >= ranks
    })
    if not capacities:
        raise PlanError([_issue(
            f"platforms.{target}.runner.capacities",
            f"no runner capacity >= {ranks}",
            "missing-runner",
        )])
    capacity = capacities[0]
    label = runner.label or f"{runner.label_prefix}-{capacity}"
    return label, f"{target}/{capacity}"


def _framework_key(framework: str | None) -> str | None:
    return FRAMEWORK_ALIASES.get(framework, framework) if framework else None


def _resolve_venv_name(
    config: CiConfig,
    override: OverrideConfig | None,
    model_type: str | None,
    framework: str | None,
) -> str:
    if override is not None and override.venv is not None:
        return override.venv
    framework = _framework_key(framework)
    combo = f"{model_type}_{framework}" if model_type and framework else ""
    return next(
        (name for name in (combo, framework, model_type, "default")
         if name in config.venvs),
        "default",
    )


def _select_profile(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> tuple[tuple[_Selection, ...], tuple[Diagnostic, ...]]:
    profile_name = options.ci_type
    if options.image_filter and options.image_filter not in config.runtime_images:
        return (), (_issue(
            "image_filter",
            f"unknown image {options.image_filter!r}",
            "unknown-image",
        ),)
    targets = set(_values(options.target_filter))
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
        matched_targets.add(image.target)
        pytest_dirs = tuple(entry.pytest_dirs or ())
        integration_cases = tuple(entry.integration_cases or ())
        device = config.platforms[image.target].device
        pytest_facts = tuple(
            fact for fact in facts.pytest
            if _pytest_directory_selected(pytest_dirs, fact.directory)
            and device in fact.ranks_by_device
        )
        seen_directories = {_task_group_directory(fact) for fact in pytest_facts}
        issues.extend(
            _issue(
                f"profiles.{profile_name}[{index}].pytest_dirs",
                f"pytest directory {directory!r} has no tests for "
                f"{image.target}",
                "empty-pytest-directory",
            )
            for directory in pytest_dirs
            if directory != "all" and directory not in seen_directories
        )
        selected_cases = tuple(
            case for case in facts.integration
            if _integration_case_selected(integration_cases, case)
        )
        integration_facts = tuple(
            case for case in selected_cases if case.device == device
        )
        issues.extend(
            _issue(
                f"profiles.{profile_name}[{index}].integration_cases."
                f"{case.suite}/{case.case_id}",
                f"case device {case.device!r} does not match {image.target!r}",
                "integration-device-mismatch",
            )
            for case in selected_cases
            if case.device != device and "all" not in integration_cases
        )
        issues.extend(
            _issue(
                f"profiles.{profile_name}[{index}]"
                f".integration_cases.{case_id}",
                f"unknown integration case {case_id!r}",
                "unknown-case",
            )
            for case_id in integration_cases
            if case_id != "all" and case_id not in known_cases
        )
        if pytest_facts or integration_facts:
            selections.append(_Selection(
                image,
                device,
                pytest_facts,
                tuple(integration_facts),
            ))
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
        issues.append(_issue(
            "image_filter",
            f"profile {profile_name!r} does not select {options.image_filter!r}",
            "unused-image-filter",
        ))
    return tuple(selections), tuple(issues)


def _resolve_plan_images(
    config: CiConfig,
    options: PlanOptions,
    selections: tuple[_Selection, ...],
) -> tuple[dict[str, ResolvedImage], tuple[Diagnostic, ...]]:
    refs = dict(options.image_bindings)
    issues = [
        _issue(image_id, "unknown image", "unknown-image")
        for image_id in sorted(set(refs) - set(config.runtime_images))
    ]
    issues.extend(
        _issue(
            f"runtime_images.{image_id}.ref",
            "must be repository@sha256:<64 lowercase hex>",
            "invalid-image",
        )
        for image_id, ref in sorted(refs.items())
        if image_id in config.runtime_images
        and config.runtime_images[image_id].kind == "container"
        and not _DIGEST_REF.fullmatch(ref)
    )
    if issues:
        return {}, tuple(issues)
    selected = {
        selection.image.image_id: selection.image for selection in selections
    }
    for image_id, image in sorted(selected.items()):
        ref = refs.get(image_id) or image.ref
        if image.kind == "container" and not _DIGEST_REF.fullmatch(ref):
            try:
                refs[image_id] = resolve_image(repository_root(), image_id).ref
            except (ImageError, RegistryError) as exc:
                return {}, (_issue(
                    f"runtime_images.{image_id}.ref",
                    str(exc),
                    "image-resolution",
                ),)
    images = {
        image_id: ResolvedImage(
            image.image_id,
            image.target,
            image.kind,
            refs.get(image_id) or image.ref,
        )
        for image_id, image in sorted(selected.items())
    }
    return images, ()


def _pytest_directory_selected(
    selected: tuple[str, ...],
    directory: str | None,
) -> bool:
    return "all" in selected or directory is not None and directory in selected


def _integration_case_selected(
    selected: tuple[str, ...],
    case: IntegrationFact,
) -> bool:
    return "all" in selected or f"{case.suite}/{case.case_id}" in selected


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
    for key in override_keys:
        override = policy.overrides.get(key)
        if override is not None and override.timeout_minutes is not None:
            timeout = max(timeout, override.timeout_minutes)
    return timeout


def _job(
    config: CiConfig,
    job_ids: set[str],
    *,
    base: str,
    kind: str,
    device: str,
    target: str,
    ranks: int,
    image: ResolvedImage,
    venv_name: str,
    task_defs: tuple[tuple[str, PytestSpec | IntegrationSpec], ...],
    timeout: int | None,
) -> Job:
    runner_label, runner_name = _runner_choice(
        config.platforms[target].runner,
        target,
        ranks,
    )
    if timeout is None:
        raise PlanError([_issue(
            f"tests.{kind}.timeout_minutes.{device}",
            f"missing {kind} timeout",
            "missing-timeout",
        )])
    job_id = _claim_job_id(slugify(base), job_ids, runner_name)
    venv = config.venvs[venv_name]
    return Job(
        id=job_id,
        kind=kind,
        timeout_minutes=timeout,
        runtime=Runtime(
            device,
            target,
            ranks,
            runner_label,
            "--user root",
            image,
            VenvSpec(
                venv_name,
                tuple(venv.requirements),
                tuple(venv.overrides),
                None,
            ),
        ),
        tasks=tuple(
            TestTask(f"{job_id}/{task_id}", spec)
            for task_id, spec in task_defs
        ),
    )


def _pytest_job(
    config: CiConfig,
    group: _PytestGroup,
    job_ids: set[str],
    issues: list[Diagnostic],
) -> Job | None:
    timeout = _timeout(
        config,
        "pytest",
        group.device,
        group.entries,
    )
    by_directory: dict[str, list[PytestFact]] = {}
    for fact in group.entries.values():
        by_directory.setdefault(_task_group_directory(fact), []).append(fact)
    task_defs = tuple(
        (
            f"{slugify(directory)}-{slugify(group.device)}",
            PytestSpec(
                directory=directory,
                device_marker=_marker(group.device),
                test_files=tuple(sorted(fact.path for fact in facts)),
            ),
        )
        for directory, facts in sorted(by_directory.items())
    )
    try:
        return _job(
            config,
            job_ids,
            base=f"pytest-{group.device}-{group.image.image_id}-{group.venv_name}",
            kind="pytest",
            device=group.device,
            target=group.target,
            ranks=group.max_ranks,
            image=group.image,
            venv_name=group.venv_name,
            task_defs=task_defs,
            timeout=timeout,
        )
    except PlanError as exc:
        issues.extend(exc.issues)
        return None


def _pytest_jobs(
    config: CiConfig,
    selections: tuple[_Selection, ...],
    images: Mapping[str, ResolvedImage],
) -> tuple[tuple[Job, ...], tuple[Diagnostic, ...]]:
    issues: list[Diagnostic] = []
    job_ids: set[str] = set()
    groups: dict[tuple[str, str, str, str], _PytestGroup] = {}
    for selection in selections:
        image = images[selection.image.image_id]
        for fact in selection.pytest:
            venv_name = _resolve_venv_name(
                config,
                config.tests.pytest.overrides.get(fact.path),
                fact.model_type,
                fact.framework,
            )
            key = (
                selection.device,
                image.target,
                image.image_id,
                venv_name,
            )
            group = groups.setdefault(
                key,
                _PytestGroup(
                    selection.device,
                    image.target,
                    image,
                    venv_name,
                ),
            )
            group.entries.setdefault(fact.path, fact)
            group.max_ranks = max(
                group.max_ranks,
                fact.ranks_by_device[selection.device],
            )
    jobs: list[Job] = []
    for key in sorted(groups):
        job = _pytest_job(config, groups[key], job_ids, issues)
        if job is not None:
            jobs.append(job)
    return tuple(jobs), tuple(issues)


def _integration_jobs(
    config: CiConfig,
    selections: tuple[_Selection, ...],
    images: Mapping[str, ResolvedImage],
) -> tuple[tuple[Job, ...], tuple[Diagnostic, ...]]:
    issues: list[Diagnostic] = []
    job_ids: set[str] = set()
    jobs: list[Job] = []
    seen: set[tuple[str, str, str, str]] = set()
    for selection in selections:
        image = images[selection.image.image_id]
        target = image.target
        for case in selection.integration:
            dedupe = (case.suite, case.case_id, target, image.image_id)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            try:
                jobs.append(_job(
                    config,
                    job_ids,
                    base=f"integration-{case.suite}-{case.case_id}",
                    kind="integration",
                    device=case.device,
                    target=target,
                    ranks=case.ranks,
                    image=image,
                    venv_name=_resolve_venv_name(
                        config,
                        config.tests.integration.overrides.get(case.case_id),
                        case.model_type,
                        case.framework,
                    ),
                    task_defs=((
                        "run",
                        IntegrationSpec(
                            suite=case.suite,
                            case_id=case.case_id,
                            framework=case.framework,
                            runner_script=(
                                "tests/integration_tests/scripts/run_tests.py"
                            ),
                        ),
                    ),),
                    timeout=_timeout(
                        config,
                        "integration",
                        case.device,
                        (case.case_id,),
                    ),
                ))
            except PlanError as exc:
                issues.extend(exc.issues)
    return tuple(jobs), tuple(issues)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def resolve_git_source(
    root: Path,
    *,
    repository: str = "",
    ref: str = "",
    sha: str = "",
) -> GitSource:
    return GitSource(
        repository or _git(root, "config", "--get", "remote.origin.url"),
        ref or _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        sha or _git(root, "rev-parse", "HEAD"),
    )


def _build_jobs(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> tuple[tuple[Job, ...], tuple[Diagnostic, ...]]:
    selections, issues = _select_profile(config, facts, options)
    if issues:
        return (), issues
    images, issues = _resolve_plan_images(config, options, selections)
    if issues:
        return (), issues
    pytest_jobs, pytest_issues = _pytest_jobs(config, selections, images)
    integration_jobs, integration_issues = _integration_jobs(
        config,
        selections,
        images,
    )
    jobs = sorted(
        (*pytest_jobs, *integration_jobs),
        key=lambda job: job.id,
    )
    return tuple(jobs), (*pytest_issues, *integration_issues)


def build_plan(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> ExecutionPlan:
    jobs, issues = _build_jobs(config, facts, options)
    if issues:
        raise PlanError(issues)
    plan = ExecutionPlan(
        plan_id="",
        ci_type=options.ci_type,
        git_source=options.git_source,
        jobs=jobs,
    )
    return replace(plan, plan_id=plan_digest(plan))
