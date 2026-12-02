#!/usr/bin/env python3
"""Compile CI configuration and test facts into an execution plan."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from ...contracts.base import (
    PROFILE_NAMES,
    SUITES,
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
    plan_digest,
)
from ...image.image_config import RuntimeImage
from .config import (
    CiConfig,
    CiRunner,
    IntegrationSuite,
    ProfileSelection,
    PytestSuite,
)
from .facts import (
    INTEGRATION_RUNNER_SCRIPT,
    IntegrationFact,
    PytestFact,
    TestFacts,
    test_parts,
)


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
    job_filter: str = ""

    def __post_init__(self) -> None:
        if self.ci_type not in PROFILE_NAMES:
            raise ValueError(f"unknown ci_type {self.ci_type!r}")


@dataclass(frozen=True)
class ProfileImageSelection:
    index: int
    image: RuntimeImage
    test_areas: tuple[str, ...] | None


@dataclass(frozen=True)
class _ResolvedScopeSelection:
    index: int
    image: ResolvedImage
    test_areas: tuple[str, ...] | None


@dataclass(frozen=True)
class _ResolvedTestScope:
    selections: tuple[_ResolvedScopeSelection, ...]


@dataclass
class _PytestGroup:
    suite: str
    device: str
    target: str
    image: ResolvedImage
    venv_name: str
    entries: dict[str, PytestFact] = field(default_factory=dict)
    max_ranks: int = 1


def _issue(path: str, message: str, code: str = "invalid-plan") -> Diagnostic:
    """Create a planner diagnostic without raising."""
    return Diagnostic(code=code, location=path, message=message)


def _device(config: CiConfig, target: str) -> str:
    device = config.targets.get(target)
    if device is None:
        raise PlanError([_issue(
            target, f"unknown target {target!r}", "unknown-target"
        )])
    return device


def _runner(config: CiConfig, target: str, ranks: int) -> CiRunner:
    candidates = [
        runner for runner in config.runners
        if runner.target == target and runner.rank_capacity >= ranks
    ]
    if not candidates:
        raise PlanError([_issue(
            target,
            f"target {target!r} has no runner with rank_capacity >= {ranks}",
            "missing-runner",
        )])
    return min(candidates, key=lambda runner: runner.rank_capacity)


def _profile(config: CiConfig, name: str) -> list[ProfileSelection]:
    profile = config.test_profiles.get(name)
    if profile is None:
        raise PlanError([_issue(
            name, f"unknown test profile {name!r}", "unknown-profile"
        )])
    return profile


def _suite(config: CiConfig, name: str) -> IntegrationSuite:
    suite = config.test_config.integration.get(name)
    if suite is None:
        raise PlanError([_issue(
            name, f"unknown integration suite {name!r}", "unknown-suite"
        )])
    return suite


def slugify(value: str) -> str:
    """Return a lowercase identifier safe for Job IDs."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "job"


def is_test_area_selected(
    test_areas: tuple[str, ...] | None,
    area_id: str,
) -> bool:
    """Return whether a profile selects one test area."""
    if test_areas is None:
        return True
    group = area_id.split("/", 1)[0]
    return area_id in test_areas or f"{group}/all" in test_areas


def _marker(device: str) -> str:
    """Return the pytest marker expression for one device lane."""
    if device == "cpu":
        return "cpu or (not npu and not multi_npu and not gpu and not multi_gpu)"
    return f"{device} or multi_{device}"


def _task_group(fact: PytestFact) -> str:
    """Group test files that should execute in the same test task."""
    if fact.model_families:
        return f"family:{fact.model_families[0]}"

    parts = test_parts(fact.path)
    if parts[:1] == ("models",) and len(parts) == 2:
        return "layer:tests/models"
    return f"layer:{'/'.join(Path(fact.path).parts[:-1])}"


def _claim_job_id(base: str, seen: set[str], suffix: str) -> str:
    """Return a unique, stable Job ID within one plan."""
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


def _values(value: str) -> tuple[str, ...]:
    """Split a comma/space-separated filter without duplicating values."""
    return tuple(dict.fromkeys(
        part for part in re.split(r"[,\s]+", value.strip()) if part
    ))


def _git(root: Path, *args: str) -> str:
    """Run a read-only git command and return empty text on failure."""
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def source_for(
    root: Path, *, repository: str = "", ref: str = "", sha: str = ""
) -> GitSource:
    """Resolve the source identity used by Plan metadata."""
    return GitSource(
        repository=repository or _git(root, "config", "--get", "remote.origin.url"),
        git_ref=ref or _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        commit_sha=sha or _git(root, "rev-parse", "HEAD"),
    )


def _select_profile_image_selections(
    config: CiConfig,
    profile: list[ProfileSelection],
    profile_name: str,
    image_filter: str,
    target_filter: str,
) -> tuple[ProfileImageSelection, ...]:
    """Select profile image entries after applying image and target filters."""
    if image_filter and image_filter not in config.images:
        raise PlanError([_issue(
            "image_filter", f"unknown image {image_filter!r}", "unknown-image"
        )])
    image_selections: list[ProfileImageSelection] = []
    for index, selection in enumerate(profile):
        if image_filter and selection.image != image_filter:
            continue
        configured = config.images[selection.image]
        image_selections.append(
            ProfileImageSelection(index, configured, selection.test_areas)
        )
    if image_filter and not image_selections:
        raise PlanError([_issue(
            "image_filter",
            f"test profile {profile_name!r} does not select image {image_filter!r}",
            "unused-image-filter",
        )])
    target_values = set(_values(target_filter))
    available_targets = {selection.image.target for selection in image_selections}
    unknown_targets = sorted(target_values - available_targets)
    if unknown_targets:
        raise PlanError([
            _issue(
                target,
                f"target {target!r} is not selected by the test profile",
                "unknown-target",
            )
            for target in unknown_targets
        ])
    return tuple(
        selection for selection in image_selections
        if not target_values or selection.image.target in target_values
    )


def _resolve_profile_image_selections(
    config: CiConfig,
    profile: list[ProfileSelection],
    profile_name: str,
    image_filter: str,
    target_filter: str,
) -> tuple[_ResolvedScopeSelection, ...]:
    """Resolve the test profile's executable image selections."""
    image_selections = _select_profile_image_selections(
        config,
        profile,
        profile_name,
        image_filter,
        target_filter,
    )
    resolved: list[_ResolvedScopeSelection] = []
    for selection in image_selections:
        if selection.test_areas == ():
            continue
        image = selection.image
        try:
            resolved_image = ResolvedImage(
                image_id=image.image_id,
                target=image.target,
                kind=image.kind,
                ref=image.ref,
            )
        except ContractError as exc:
            raise PlanError([_issue(
                f"resources.images.{image.image_id}.ref",
                f"missing ResolvedImage for image: {exc}",
                "missing-resolved-image",
            )]) from exc
        resolved.append(_ResolvedScopeSelection(
            index=selection.index,
            image=resolved_image,
            test_areas=selection.test_areas,
        ))
    return tuple(resolved)


def _resolve_test_scope(
    config: CiConfig,
    profile: list[ProfileSelection],
    options: PlanOptions,
) -> _ResolvedTestScope:
    """Resolve one test profile into an executable scope."""
    selections = _resolve_profile_image_selections(
        config,
        profile,
        options.ci_type,
        options.image_filter,
        options.target_filter,
    )
    return _ResolvedTestScope(
        selections=selections,
    )


def _required_container_images(
    config: CiConfig,
    options: PlanOptions,
) -> tuple[str, ...]:
    """Return container images needed before the final plan is built."""
    if options.change_mode != "code":
        return ()
    test_profile = _profile(config, options.ci_type)
    selections = _select_profile_image_selections(
        config,
        test_profile,
        options.ci_type,
        options.image_filter,
        options.target_filter,
    )
    return tuple(sorted({
        selection.image.image_id
        for selection in selections
        if selection.test_areas != () and selection.image.kind == "container"
    }))


def _runtime(
    config: CiConfig,
    device: str,
    target: str,
    ranks: int,
    image: ResolvedImage,
    venv_name: str,
    runner: CiRunner,
) -> Runtime:
    """Expand configuration references into the runtime contract."""
    return Runtime(
        device=device,
        target=target,
        ranks=ranks,
        runner_label=runner.runner,
        container_options=runner.container_options,
        image=image,
        venv=config.venvs[venv_name],
    )


def _pytest_job(
    config: CiConfig,
    group: _PytestGroup,
    job_ids: set[str],
    issues: list[Diagnostic],
) -> Job | None:
    """Build one pytest Job or record why it cannot be built."""
    try:
        runner = _runner(config, group.target, group.max_ranks)
    except PlanError as exc:
        issues.extend(exc.issues)
        return None
    job_timeout = config.test_config.pytest.job_timeout_minutes.get(group.device)
    for entry in group.entries.values():
        override = config.test_config.pytest.overrides.get(entry.path)
        if override is not None and override.job_timeout_minutes is not None:
            job_timeout = max(
                job_timeout or 0,
                override.job_timeout_minutes,
            )
    if job_timeout is None:
        issues.append(_issue(
            f"test_config.pytest.job_timeout_minutes.{group.device}",
            "missing pytest timeout for selected device",
        ))
        return None
    job_id = _claim_job_id(
        slugify(
            f"pytest-{group.suite}-{group.device}-"
            f"{group.image.image_id}-{group.venv_name}"
        ),
        job_ids,
        runner.name,
    )
    tasks_by_key: dict[tuple[str, str], list[PytestFact]] = {}
    for entry in group.entries.values():
        key = (_task_group(entry), _marker(group.device))
        tasks_by_key.setdefault(key, []).append(entry)
    label = "cpu" if group.device == "cpu" else f"{group.device}-or-multi-{group.device}"
    tasks = [
        TestTask(
            id=f"{job_id}/{slugify(task_group)}-{slugify(label)}",
            spec=PytestSpec(
                suite=group.suite, device_marker=marker,
                test_files=tuple(sorted({entry.path for entry in entries})),
            ),
        )
        for (task_group, marker), entries in sorted(tasks_by_key.items())
    ]
    return Job(
        id=job_id, kind="pytest", allowed_skip_reasons=(),
        timeout_minutes=job_timeout,
        runtime=_runtime(
            config, group.device, group.target, group.max_ranks,
            group.image, group.venv_name, runner,
        ),
        tasks=tuple(tasks),
    )


def _pytest_jobs(
    config: CiConfig,
    facts: TestFacts,
    test_scope: _ResolvedTestScope,
    issues: list[Diagnostic],
) -> list[Job]:
    """Build pytest Jobs from the selected Facts."""
    groups: dict[tuple[str, ...], _PytestGroup] = {}
    selected_suites = {
        suite for suite in SUITES
        if any(
            is_test_area_selected(s.test_areas, f"pytest/{suite}")
            for s in test_scope.selections
        )
    }
    suites_with_files = {
        fact.suite for fact in facts.pytest if fact.suite in selected_suites
    }
    venvs: dict[str, str] = {}
    for selection in test_scope.selections:
        target = selection.image.target
        device = _device(config, target)
        for fact in facts.pytest:
            if not is_test_area_selected(
                selection.test_areas,
                f"pytest/{fact.suite}",
            ):
                continue
            if device not in fact.devices:
                continue
            if fact.path not in venvs:
                venv_name, venv_issues = _resolve_pytest_venv(
                    config.test_config.pytest,
                    fact.path,
                    fact.model_families,
                    fact.frameworks,
                )
                issues.extend(venv_issues)
                venvs[fact.path] = venv_name
            venv_name = venvs[fact.path]
            if not venv_name:
                continue
            key = (fact.suite, device, target,
                   selection.image.image_id, venv_name)
            group = groups.setdefault(
                key,
                _PytestGroup(
                    suite=fact.suite, device=device, target=target,
                    image=selection.image, venv_name=venv_name,
                ),
            )
            group.entries.setdefault(fact.path, fact)
            group.max_ranks = max(
                group.max_ranks, fact.ranks_by_device.get(device, 1)
            )

    jobs: list[Job] = []
    job_ids: set[str] = set()
    for key in sorted(groups):
        job = _pytest_job(config, groups[key], job_ids, issues)
        if job is not None:
            jobs.append(job)
    for suite in selected_suites - suites_with_files:
        issues.append(_issue(
            f"test_scope.pytest.{suite}.test_areas",
            "selected suite contains no tests",
            "empty-suite",
        ))
    return jobs


def _resolve_pytest_venv(
    suite: PytestSuite,
    path: str,
    families: Iterable[str],
    frameworks: Iterable[str],
) -> tuple[str, list[Diagnostic]]:
    """Resolve the venv selected by a pytest file's facts."""
    override = suite.overrides.get(path)
    if override is not None and override.venv is not None:
        return override.venv, []
    family_set = set(families)
    framework_set = set(frameworks)
    if len(framework_set) > 1:
        return "", [_issue(
            path,
            "a multi-framework test needs an explicit override",
            "multi-framework-venv",
        )]
    family_venvs = {
        suite.model_venvs.get(family, "default")
        for family in family_set
    }
    if len(family_venvs) > 1:
        return "", [_issue(
            path,
            "a test cannot use multiple model-family venvs",
            "multi-family-venv",
        )]
    family_venv = next(iter(family_venvs), "default")
    framework = next(iter(framework_set), "")
    if family_set and framework and family_venv != "default":
        family = next(iter(family_set))
        combo = suite.combo_venvs.get(f"{family}+{framework}")
        if combo is None:
            return "", [_issue(
                path,
                f"no venv for family={family} framework={framework}",
                "missing-combo-venv",
            )]
        return combo, []
    if framework:
        venv = suite.framework_venvs.get(framework)
        if venv is None:
            return "", [_issue(
                path,
                f"no venv for framework={framework}",
                "missing-framework-venv",
            )]
        return venv, []
    return family_venv, []


def _integration_venv(
    suite: IntegrationSuite,
    case: IntegrationFact,
) -> str | None:
    override = suite.overrides.get(case.case_id)
    if override is not None and override.venv is not None:
        return override.venv
    return suite.framework_venvs.get(case.framework)


def _integration_resources(
    config: CiConfig, case: IntegrationFact, issues: list[Diagnostic]
) -> IntegrationSuite | None:
    """Validate the suite and CI resources a selected case resolves to."""
    where = f"integration/{case.suite}/{case.case_id}"
    valid = True
    if case.device not in config.targets.values():
        issues.append(_issue(
            f"{where}.device", f"no CI target for device {case.device!r}",
            "missing-integration-target",
        ))
        valid = False
    try:
        suite = _suite(config, case.suite)
    except PlanError as exc:
        issues.extend(exc.issues)
        return None
    if _integration_venv(suite, case) is None:
        issues.append(_issue(
            f"test_config.integration.{case.suite}"
            f".framework_venvs.{case.framework}",
            f"framework {case.framework!r} has no venv mapping",
            "missing-framework-venv",
        ))
        valid = False
    return suite if valid else None


def _selected_integration_cases(
    config: CiConfig,
    facts: TestFacts,
    test_scope: _ResolvedTestScope,
    issues: list[Diagnostic],
) -> list[tuple[_ResolvedScopeSelection, IntegrationFact]]:
    """Return integration cases selected by the active image selections."""
    cases = {(case.suite, case.case_id): case for case in facts.integration}
    selected: list[tuple[_ResolvedScopeSelection, IntegrationFact]] = []
    for selection in test_scope.selections:
        if selection.test_areas is None or "integration/all" in selection.test_areas:
            selected.extend((selection, case) for case in facts.integration)
            continue
        for area_id in selection.test_areas:
            if not area_id.startswith("integration/"):
                continue
            parts = area_id.split("/", 2)
            case = cases.get((parts[1], parts[2])) if len(parts) == 3 else None
            if case is None:
                issues.append(_issue(
                    f"test_scope.selections[{selection.index}]"
                    ".scope.integration",
                    f"unknown integration case in TestArea {area_id!r}",
                    "unknown-case",
                ))
            else:
                selected.append((selection, case))

    available_suites = {case.suite for case in facts.integration}
    if any(
        selection.test_areas is None or "integration/all" in selection.test_areas
        for selection in test_scope.selections
    ):
        for suite_name in config.test_config.integration:
            if suite_name not in available_suites:
                issues.append(_issue(
                    f"test_scope.integration.{suite_name}",
                    f"suite {suite_name!r} contains no integration cases",
                    "empty-case-suite",
                ))
    return selected


def _integration_job(
    config: CiConfig,
    selection: _ResolvedScopeSelection,
    case: IntegrationFact,
    suite: IntegrationSuite,
    job_ids: set[str],
    issues: list[Diagnostic],
) -> Job | None:
    """Build one integration Job or record why it cannot be built."""
    target = selection.image.target
    try:
        runner = _runner(config, target, case.ranks)
    except PlanError as exc:
        issues.extend(exc.issues)
        return None
    try:
        job_timeout = suite.timeout(case.device, case.case_id)
    except KeyError:
        issues.append(_issue(
            f"test_config.integration.{case.suite}"
            f".job_timeout_minutes.{case.device}",
            "missing integration timeout for selected device",
            "missing-timeout",
        ))
        return None
    venv_name = _integration_venv(suite, case)
    if venv_name is None:
        return None
    job_id = _claim_job_id(
        slugify(f"integration-{case.suite}-{case.case_id}"),
        job_ids,
        f"{target}-{selection.image.image_id}-{runner.name}",
    )
    return Job(
        id=job_id, kind="integration", allowed_skip_reasons=(),
        timeout_minutes=job_timeout,
        runtime=_runtime(
            config, case.device, target, case.ranks,
            selection.image, venv_name, runner,
        ),
        tasks=(TestTask(
            id=f"{job_id}/run",
            spec=IntegrationSpec(
                suite=case.suite, case_id=case.case_id,
                framework=case.framework,
                runner_script=INTEGRATION_RUNNER_SCRIPT,
            ),
        ),),
    )


def _integration_jobs(
    config: CiConfig,
    facts: TestFacts,
    test_scope: _ResolvedTestScope,
    issues: list[Diagnostic],
) -> list[Job]:
    """Build integration Jobs from the selected Facts."""
    resources: dict[tuple[str, str], IntegrationSuite | None] = {}
    seen: set[tuple[str, str, str, str]] = set()
    job_ids: set[str] = set()
    jobs: list[Job] = []
    selected_cases = _selected_integration_cases(
        config,
        facts,
        test_scope,
        issues,
    )
    for selection, case in selected_cases:
        target = selection.image.target
        if case.device != _device(config, target):
            continue
        key = (case.suite, case.case_id, target, selection.image.image_id)
        if key in seen:
            continue
        seen.add(key)

        case_key = (case.suite, case.case_id)
        if case_key not in resources:
            resources[case_key] = _integration_resources(config, case, issues)
        suite = resources[case_key]
        if suite is None:
            continue

        job = _integration_job(
            config,
            selection,
            case,
            suite,
            job_ids,
            issues,
        )
        if job is not None:
            jobs.append(job)
    return jobs


def _create_test_jobs(
    config: CiConfig,
    test_scope: _ResolvedTestScope,
    facts: TestFacts,
) -> tuple[Job, ...]:
    """Create sorted Jobs from one resolved test scope and its facts."""
    issues: list[Diagnostic] = []
    pytest_jobs = _pytest_jobs(
        config,
        facts,
        test_scope,
        issues,
    )
    integration_jobs = _integration_jobs(
        config,
        facts,
        test_scope,
        issues,
    )
    jobs = tuple(sorted(
        (*pytest_jobs, *integration_jobs),
        key=lambda job: job.id,
    ))
    if issues:
        raise PlanError(issues)
    return jobs


def build_execution_plan(
    *,
    ci_type: str,
    change_mode: str,
    git_source: GitSource,
    jobs: Iterable[Job],
) -> ExecutionPlan:
    """Build an execution plan and bind its content-addressed ID."""
    plan = ExecutionPlan(
        plan_id="", ci_type=ci_type, change_mode=change_mode,
        git_source=git_source, jobs=tuple(jobs),
    )
    return replace(plan, plan_id=plan_digest(plan))


def _apply_final_job_filter(
    jobs: Iterable[Job], job_filter: str
) -> tuple[Job, ...]:
    """Apply the final job ID filter to a Job sequence."""
    source_jobs = tuple(jobs)
    job_values = _values(job_filter)
    if not job_values:
        return source_jobs
    wanted = set(job_values)
    unknown = sorted(wanted - {job.id for job in source_jobs})
    if unknown:
        raise PlanError([
            _issue(
                value,
                f"job {value!r} is not in the full plan",
                "unknown-job",
            )
            for value in unknown
        ])
    return tuple(job for job in source_jobs if job.id in wanted)


def build_plan(
    config: CiConfig,
    facts: TestFacts,
    options: PlanOptions,
) -> ExecutionPlan:
    """Build a ready plan or raise PlanError with structured issues."""
    if options.change_mode not in CHANGE_MODES:
        raise ValueError(f"unknown change mode {options.change_mode!r}")

    test_profile = _profile(config, options.ci_type)

    if options.change_mode != "code":
        return build_execution_plan(
            ci_type=options.ci_type,
            change_mode=options.change_mode,
            git_source=options.git_source,
            jobs=(),
        )

    test_scope = _resolve_test_scope(config, test_profile, options)
    jobs = _create_test_jobs(config, test_scope, facts)

    return build_execution_plan(
        ci_type=options.ci_type,
        change_mode=options.change_mode,
        git_source=options.git_source,
        jobs=_apply_final_job_filter(jobs, options.job_filter),
    )


def build_planner_output(
    *,
    errors: Iterable[Diagnostic] = (),
    plan: ExecutionPlan | None = None,
) -> PlannerOutput:
    """Build portable planner output for success or failure."""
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
    facts: TestFacts,
    options: PlanOptions,
    *,
    issues: Iterable[Diagnostic] = (),
) -> PlannerOutput:
    """Return portable planner output; convert PlanError into diagnostics."""
    values = tuple(issues)
    if values:
        return build_planner_output(errors=values)
    try:
        plan = build_plan(config, facts, options)
    except PlanError as exc:
        return build_planner_output(errors=exc.issues)
    return build_planner_output(plan=plan)
