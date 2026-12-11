"""Compile CI configuration and test facts into an execution plan."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple

from ... import repository_root
from ...contracts.base import (
    PROFILE_NAMES,
    ContractError,
    Diagnostic,
    DiagnosticError,
    GitSource,
    SCHEMA_VERSION,
)
from ...contracts.image_contract import ResolvedImage
from ...contracts.planner_contract import (
    CHANGE_MODES,
    ExecutionPlan,
    IntegrationSpec,
    Job,
    PlannerOutput,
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
    CiConfigError,
    OverrideConfig,
    PlatformConfig,
    ProfileSelection,
    RunnerConfig,
    bind_image_refs,
)
from .facts import CiFacts, IntegrationFact, PytestFact

FRAMEWORK_ALIASES = {
    "llamafactory_v0": "lf",
    "llamafactory": "lf",
    "lf": "lf",
    "msswift": "swift",
    "swift": "swift",
}


class PlanError(DiagnosticError):
    """Raised when selected work cannot be compiled into a valid plan."""


@dataclass(frozen=True)
class PlanOptions:
    """Invocation options that select and shape one execution plan."""

    ci_type: str
    git_source: GitSource
    change_mode: str = "code"
    image_filter: str = ""
    target_filter: str = ""
    image_bindings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ci_type not in PROFILE_NAMES:
            raise ValueError(f"unknown ci_type {self.ci_type!r}")


@dataclass(frozen=True)
class _Selection:
    """One profile row resolved to an image and its test selectors."""

    index: int
    image: ResolvedImage
    pytest_dirs: tuple[str, ...]
    integration_cases: tuple[str, ...]

    @property
    def has_tests(self) -> bool:
        return bool(self.pytest_dirs or self.integration_cases)


class _ResolvedScope(NamedTuple):
    selections: tuple[_Selection, ...]


class _RunnerChoice(NamedTuple):
    target: str
    capacity: int
    label: str

    @property
    def name(self) -> str:
        return f"{self.target}/{self.capacity}"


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


def _profile(config: CiConfig, name: str) -> list[ProfileSelection]:
    profile = config.profiles.get(name)
    if profile is None:
        raise PlanError([_issue(
            f"profiles.{name}",
            f"unknown profile {name!r}",
            "unknown-profile",
        )])
    return profile


def _platform(config: CiConfig, target: str) -> PlatformConfig:
    platform = config.platforms.get(target)
    if platform is None:
        raise PlanError([_issue(
            target,
            f"unknown target {target!r}",
            "unknown-target",
        )])
    return platform


def _runner_choice(
    runner: RunnerConfig,
    target: str,
    ranks: int,
) -> _RunnerChoice:
    capacities = sorted(
        capacity for capacity in set(runner.capacities)
        if capacity >= ranks
    )
    if not capacities:
        raise PlanError([_issue(
            f"platforms.{target}.runner.capacities",
            f"no runner capacity >= {ranks}",
            "missing-runner",
        )])
    capacity = capacities[0]
    return _RunnerChoice(
        target,
        capacity,
        runner.label or f"{runner.label_prefix}-{capacity}",
    )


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
    if combo in config.venvs:
        return combo
    if framework in config.venvs:
        return framework
    return model_type if model_type in config.venvs else "default"


def _venv_spec(config: CiConfig, name: str) -> VenvSpec:
    venv = config.venvs[name]
    return VenvSpec(
        name=name,
        requirements=tuple(venv.requirements),
        overrides=tuple(venv.overrides),
        extends=None,
    )


def _integration_venv(
    config: CiConfig,
    case: IntegrationFact,
) -> str:
    override = config.tests.integration.overrides.get(case.case_id)
    return _resolve_venv_name(
        config,
        override,
        case.model_type,
        case.framework,
    )


def _profile_entries(
    config: CiConfig,
    profile: list[ProfileSelection],
    profile_name: str,
    image_filter: str,
    target_filter: str,
) -> tuple[ProfileSelection, ...]:
    if image_filter and image_filter not in config.runtime_images:
        raise PlanError([_issue(
            "image_filter",
            f"unknown image {image_filter!r}",
            "unknown-image",
        )])
    targets = set(_values(target_filter))
    selected: list[ProfileSelection] = []
    for index, entry in enumerate(profile):
        if image_filter and entry.image != image_filter:
            continue
        image = config.runtime_images.get(entry.image)
        if image is None:
            raise PlanError([_issue(
                f"profiles.{profile_name}[{index}].image",
                f"unknown image {entry.image!r}",
                "unknown-image",
            )])
        if not targets or image.target in targets:
            selected.append(entry)
    unknown = sorted(targets - {
        config.runtime_images[entry.image].target for entry in selected
    })
    if unknown:
        raise PlanError([
            _issue(
                target,
                f"target {target!r} is not selected by profile {profile_name!r}",
                "unknown-target",
            )
            for target in unknown
        ])
    if image_filter and not selected:
        raise PlanError([_issue(
            "image_filter",
            f"profile {profile_name!r} does not select {image_filter!r}",
            "unused-image-filter",
        )])
    return tuple(selected)


def _resolve_image(image: RuntimeImage) -> ResolvedImage:
    try:
        return ResolvedImage(
            image_id=image.image_id,
            target=image.target,
            kind=image.kind,
            ref=image.ref,
        )
    except ContractError as exc:
        raise PlanError([_issue(
            f"runtime_images.{image.image_id}.ref",
            str(exc),
            "invalid-image",
        )]) from exc


def _select_profile_images(
    config: CiConfig,
    profile: list[ProfileSelection],
    profile_name: str,
    image_filter: str,
    target_filter: str,
) -> tuple[_Selection, ...]:
    entries = _profile_entries(
        config, profile, profile_name, image_filter, target_filter
    )
    selected = [
        _Selection(
            index=index,
            image=_resolve_image(config.runtime_images[entry.image]),
            pytest_dirs=tuple(entry.pytest_dirs or ()),
            integration_cases=tuple(entry.integration_cases or ()),
        )
        for index, entry in ((profile.index(item), item) for item in entries)
    ]
    return tuple(selection for selection in selected if selection.has_tests)


def _resolve_scope(
    config: CiConfig,
    profile: list[ProfileSelection],
    options: PlanOptions,
) -> _ResolvedScope:
    return _ResolvedScope(_select_profile_images(
        config,
        profile,
        options.ci_type,
        options.image_filter,
        options.target_filter,
    ))


def _required_container_images(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> tuple[str, ...]:
    if options.change_mode != "code":
        return ()
    entries = _profile_entries(
        config,
        _profile(config, options.ci_type),
        options.ci_type,
        options.image_filter,
        options.target_filter,
    )
    required: set[str] = set()
    for entry in entries:
        image = config.runtime_images[entry.image]
        if image.kind != "container" or not (
            entry.pytest_dirs or entry.integration_cases
        ):
            continue
        device = _platform(config, image.target).device
        has_pytest = any(
            _pytest_directory_selected(entry.pytest_dirs, fact.directory)
            and device in fact.ranks_by_device
            for fact in facts.pytest
        )
        has_integration = any(
            _integration_case_selected(entry.integration_cases, case)
            and case.device == device
            for case in facts.integration
        )
        if has_pytest or has_integration:
            required.add(image.image_id)
    return tuple(sorted(required))


def _bind_required_images(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> CiConfig:
    required_ids = set(_required_container_images(config, facts, options))
    bindings = dict(options.image_bindings)
    for image_id in sorted(required_ids):
        image = config.runtime_images[image_id]
        ref = bindings.get(image_id) or image.ref
        if "@sha256:" in ref:
            continue
        try:
            bindings[image_id] = resolve_image(repository_root(), image_id).ref
        except (ImageError, RegistryError) as exc:
            raise PlanError([_issue(
                f"runtime_images.{image_id}.ref",
                str(exc),
                "image-resolution",
            )]) from exc
    try:
        return bind_image_refs(config, bindings, required_ids)
    except CiConfigError as exc:
        raise PlanError(exc.issues) from exc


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
    if base not in seen:
        seen.add(base)
        return base
    candidate = slugify(f"{base}-{suffix}")
    index = 2
    while candidate in seen:
        candidate = slugify(f"{base}-{suffix}-{index}")
        index += 1
    seen.add(candidate)
    return candidate


def _runtime(
    config: CiConfig,
    device: str,
    target: str,
    ranks: int,
    image: ResolvedImage,
    venv_name: str,
    runner: _RunnerChoice,
) -> Runtime:
    return Runtime(
        device=device,
        target=target,
        ranks=ranks,
        runner_label=runner.label,
        container_options="--user root",
        image=image,
        venv=_venv_spec(config, venv_name),
    )


def _pytest_job(
    config: CiConfig,
    group: _PytestGroup,
    job_ids: set[str],
    issues: list[Diagnostic],
) -> Job | None:
    try:
        runner = _runner_choice(
            _platform(config, group.target).runner,
            group.target,
            group.max_ranks,
        )
    except PlanError as exc:
        issues.extend(exc.issues)
        return None
    timeout = config.tests.pytest.timeout_minutes.get(group.device)
    if timeout is None:
        issues.append(_issue(
            f"tests.pytest.timeout_minutes.{group.device}",
            "missing pytest timeout",
            "missing-timeout",
        ))
        return None
    for fact in group.entries.values():
        override = config.tests.pytest.overrides.get(fact.path)
        if override is not None and override.timeout_minutes is not None:
            timeout = max(timeout, override.timeout_minutes)
    job_id = _claim_job_id(
        slugify(f"pytest-{group.device}-{group.image.image_id}-{group.venv_name}"),
        job_ids,
        runner.name,
    )
    by_directory: dict[str, list[PytestFact]] = {}
    for fact in group.entries.values():
        by_directory.setdefault(_task_group_directory(fact), []).append(fact)
    tasks = tuple(
        TestTask(
            id=f"{job_id}/{slugify(directory)}-{slugify(group.device)}",
            spec=PytestSpec(
                directory=directory,
                device_marker=_marker(group.device),
                test_files=tuple(sorted(fact.path for fact in facts)),
            ),
        )
        for directory, facts in sorted(by_directory.items())
    )
    return Job(
        id=job_id,
        kind="pytest",
        timeout_minutes=timeout,
        runtime=_runtime(
            config,
            group.device,
            group.target,
            group.max_ranks,
            group.image,
            group.venv_name,
            runner,
        ),
        tasks=tasks,
    )


def _pytest_jobs(
    config: CiConfig,
    facts: CiFacts,
    selections: tuple[_Selection, ...],
    profile_name: str,
    issues: list[Diagnostic],
) -> list[Job]:
    groups: dict[tuple[str, str, str, str], _PytestGroup] = {}
    for selection in selections:
        device = _platform(config, selection.image.target).device
        matched = [
            fact for fact in facts.pytest
            if _pytest_directory_selected(selection.pytest_dirs, fact.directory)
            and device in fact.ranks_by_device
        ]
        for fact in matched:
            venv_name = _resolve_venv_name(
                config,
                config.tests.pytest.overrides.get(fact.path),
                fact.model_type,
                fact.framework,
            )
            key = (
                device,
                selection.image.target,
                selection.image.image_id,
                venv_name,
            )
            group = groups.setdefault(
                key,
                _PytestGroup(
                    device,
                    selection.image.target,
                    selection.image,
                    venv_name,
                ),
            )
            group.entries.setdefault(fact.path, fact)
            group.max_ranks = max(
                group.max_ranks,
                fact.ranks_by_device[device],
            )
        seen_directories = {_task_group_directory(fact) for fact in matched}
        for directory in selection.pytest_dirs:
            if directory != "all" and directory not in seen_directories:
                issues.append(_issue(
                    f"profiles.{profile_name}[{selection.index}].pytest_dirs",
                    f"pytest directory {directory!r} has no tests for "
                    f"{selection.image.target}",
                    "empty-pytest-directory",
                ))
    jobs: list[Job] = []
    job_ids: set[str] = set()
    for key in sorted(groups):
        job = _pytest_job(config, groups[key], job_ids, issues)
        if job is not None:
            jobs.append(job)
    return jobs


def _integration_jobs(
    config: CiConfig,
    facts: CiFacts,
    selections: tuple[_Selection, ...],
    profile_name: str,
    issues: list[Diagnostic],
) -> list[Job]:
    jobs: list[Job] = []
    job_ids: set[str] = set()
    seen: set[tuple[str, str, str, str]] = set()
    known_cases = {f"{case.suite}/{case.case_id}" for case in facts.integration}
    for selection in selections:
        target = selection.image.target
        device = _platform(config, target).device
        for case in facts.integration:
            if not _integration_case_selected(selection.integration_cases, case):
                continue
            case_key = f"{case.suite}/{case.case_id}"
            if "all" not in selection.integration_cases and case.device != device:
                issues.append(_issue(
                    f"profiles.{profile_name}[{selection.index}]"
                    f".integration_cases.{case_key}",
                    f"case device {case.device!r} does not match {target!r}",
                    "integration-device-mismatch",
                ))
                continue
            if case.device != device:
                continue
            dedupe = (case.suite, case.case_id, target, selection.image.image_id)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            try:
                runner = _runner_choice(
                    _platform(config, target).runner,
                    target,
                    case.ranks,
                )
            except PlanError as exc:
                issues.extend(exc.issues)
                continue
            policy = config.tests.integration
            timeout = policy.timeout_minutes.get(case.device)
            if timeout is None:
                issues.append(_issue(
                    f"tests.integration.timeout_minutes.{case.device}",
                    "missing integration timeout",
                    "missing-timeout",
                ))
                continue
            override = policy.overrides.get(case.case_id)
            if override is not None and override.timeout_minutes is not None:
                timeout = max(timeout, override.timeout_minutes)
            job_id = _claim_job_id(
                slugify(f"integration-{case.suite}-{case.case_id}"),
                job_ids,
                f"{target}-{selection.image.image_id}-{runner.name}",
            )
            jobs.append(Job(
                id=job_id,
                kind="integration",
                timeout_minutes=timeout,
                runtime=_runtime(
                    config,
                    case.device,
                    target,
                    case.ranks,
                    selection.image,
                    _integration_venv(config, case),
                    runner,
                ),
                tasks=(TestTask(
                    id=f"{job_id}/run",
                    spec=IntegrationSpec(
                        suite=case.suite,
                        case_id=case.case_id,
                        framework=case.framework,
                        runner_script="tests/integration_tests/scripts/run_tests.py",
                    ),
                ),),
            ))
        for case_id in selection.integration_cases:
            if case_id != "all" and case_id not in known_cases:
                issues.append(_issue(
                    f"profiles.{profile_name}[{selection.index}]"
                    f".integration_cases.{case_id}",
                    f"unknown integration case {case_id!r}",
                    "unknown-case",
                ))
    return jobs


def _create_test_jobs(
    config: CiConfig,
    selections: tuple[_Selection, ...],
    facts: CiFacts,
    profile_name: str,
) -> tuple[Job, ...]:
    issues: list[Diagnostic] = []
    jobs = [
        *_pytest_jobs(config, facts, selections, profile_name, issues),
        *_integration_jobs(config, facts, selections, profile_name, issues),
    ]
    if issues:
        raise PlanError(issues)
    return tuple(sorted(jobs, key=lambda job: job.id))


def build_execution_plan(
    *,
    ci_type: str,
    change_mode: str,
    git_source: GitSource,
    jobs: Iterable[Job],
) -> ExecutionPlan:
    plan = ExecutionPlan(
        plan_id="",
        ci_type=ci_type,
        change_mode=change_mode,
        git_source=git_source,
        jobs=tuple(jobs),
    )
    return replace(plan, plan_id=plan_digest(plan))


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


def build_plan(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> ExecutionPlan:
    if options.change_mode not in CHANGE_MODES:
        raise ValueError(f"unknown change mode {options.change_mode!r}")
    if options.change_mode != "code":
        return build_execution_plan(
            ci_type=options.ci_type,
            change_mode=options.change_mode,
            git_source=options.git_source,
            jobs=(),
        )
    bound = _bind_required_images(config, facts, options)
    selections = _select_profile_images(
        bound,
        _profile(config, options.ci_type),
        options.ci_type,
        options.image_filter,
        options.target_filter,
    )
    return build_execution_plan(
        ci_type=options.ci_type,
        change_mode=options.change_mode,
        git_source=options.git_source,
        jobs=_create_test_jobs(bound, selections, facts, options.ci_type),
    )


def build_planner_output(
    *,
    errors: Iterable[Diagnostic] = (),
    plan: ExecutionPlan | None = None,
) -> PlannerOutput:
    values = tuple(errors)
    if plan is None and not values:
        values = (_issue("planner", "planner produced no plan", "missing-plan"),)
    return PlannerOutput(
        schema_version=SCHEMA_VERSION,
        errors=values,
        plan=plan,
        status="ready" if plan is not None and not values else "failed",
    )


def planner_output_for(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
    *,
    issues: Iterable[Diagnostic] = (),
) -> PlannerOutput:
    values = tuple(issues)
    if values:
        return build_planner_output(errors=values)
    try:
        return build_planner_output(plan=build_plan(config, facts, options))
    except PlanError as exc:
        return build_planner_output(errors=exc.issues)
