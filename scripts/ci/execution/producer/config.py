#!/usr/bin/env python3
"""Load CI configuration and validate configuration-local references."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

from ...contracts.base import (
    CI_CONFIG_PATH,
    DEVICES,
    PROFILE_NAMES,
    SUITES,
    Diagnostic,
    DiagnosticError,
)
from ...contracts.planner_contract import VenvSpec
from ...image.image_config import ImageError, RuntimeImage, load_runtime_images

class CiConfigError(DiagnosticError):
    """Raised when CI configuration or a cross-reference is invalid."""


@dataclass(frozen=True)
class CiRunner:
    target: str
    rank_capacity: int
    runner: str
    container_options: str = "--user root"

    @property
    def name(self) -> str:
        return f"{self.target}/{self.rank_capacity}"


@dataclass(frozen=True)
class CiOverride:
    venv: str | None = None
    job_timeout_minutes: int | None = None


@dataclass(frozen=True)
class PytestSuite:
    job_timeout_minutes: dict[str, int]
    model_venvs: dict[str, str] = field(default_factory=dict)
    framework_venvs: dict[str, str] = field(default_factory=dict)
    combo_venvs: dict[str, str] = field(default_factory=dict)
    overrides: dict[str, CiOverride] = field(default_factory=dict)


@dataclass(frozen=True)
class IntegrationSuite:
    job_timeout_minutes: dict[str, int]
    framework_venvs: dict[str, str] = field(default_factory=dict)
    overrides: dict[str, CiOverride] = field(default_factory=dict)

    def timeout(self, device: str, case_id: str) -> int:
        override = self.overrides.get(case_id)
        if override is not None and override.job_timeout_minutes is not None:
            return override.job_timeout_minutes
        return self.job_timeout_minutes[device]


@dataclass(frozen=True)
class RunnerConfig:
    capacities: list[int]
    label: str | None = None
    label_prefix: str | None = None
    container_options: str = "--user root"


@dataclass(frozen=True)
class VenvConfig:
    requirements: list[str] = field(default_factory=list)
    overrides: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScopeConfig:
    pytest: list[str] | None = None
    integration: list[str] | None = None


@dataclass(frozen=True)
class ProfileSelection:
    image: str
    scope: ScopeConfig

    @property
    def test_areas(self) -> tuple[str, ...]:
        return tuple(
            f"{group}/{value}"
            for group, values in (
                ("pytest", self.scope.pytest),
                ("integration", self.scope.integration),
            )
            for value in values or ()
        )


@dataclass(frozen=True)
class ResourcesConfig:
    devices: dict[str, list[str]]
    python: str
    images: dict[str, dict[str, Any]]
    runners: dict[str, RunnerConfig]
    venvs: dict[str, VenvConfig]


@dataclass(frozen=True)
class TestConfig:
    pytest: PytestSuite
    integration: dict[str, IntegrationSuite]


@dataclass(frozen=True)
class CiConfig:
    resources: ResourcesConfig
    test_config: TestConfig
    test_profiles: dict[str, list[ProfileSelection]]
    images: dict[str, RuntimeImage] = field(default_factory=dict)

    @property
    def targets(self) -> dict[str, str]:
        return {
            target: device
            for device, targets in self.resources.devices.items()
            for target in targets
        }

    @property
    def venvs(self) -> dict[str, VenvSpec]:
        return {
            name: VenvSpec(
                name,
                self.resources.python,
                tuple(value.requirements),
                tuple(value.overrides),
                None,
            )
            for name, value in self.resources.venvs.items()
        }

    @property
    def runners(self) -> tuple[CiRunner, ...]:
        return tuple(sorted(
            (
                CiRunner(
                    target,
                    capacity,
                    value.label or f"{value.label_prefix}-{capacity}",
                    value.container_options,
                )
                for target, value in self.resources.runners.items()
                for capacity in sorted(set(value.capacities))
            ),
            key=lambda runner: (runner.target, runner.rank_capacity),
        ))


def _issue(path: str, message: str, code: str = "invalid-ci-config") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


def _error_location(exc: Exception) -> str:
    key = getattr(exc, "full_key", None)
    if key:
        return str(key)
    mark = getattr(exc, "problem_mark", None)
    if mark is not None:
        return f"{CI_CONFIG_PATH.as_posix()}:{mark.line + 1}"
    return CI_CONFIG_PATH.as_posix()


def _load_document(path: Path) -> CiConfig:
    try:
        raw = OmegaConf.load(path)
        merged = OmegaConf.merge(OmegaConf.structured(CiConfig), raw)
        return OmegaConf.to_object(merged)
    except (OSError, ValueError, YAMLError, OmegaConfBaseException) as exc:
        message = str(exc).splitlines()[0] or type(exc).__name__
        raise CiConfigError([_issue(_error_location(exc), message)]) from exc


def _validate_timeouts(
    values: dict[str, int],
    path: str,
    issues: list[Diagnostic],
) -> None:
    for device, timeout in values.items():
        if device not in DEVICES:
            issues.append(_issue(f"{path}.{device}", "unknown device"))
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
            issues.append(_issue(
                f"{path}.{device}", "must be an integer >= 1"
            ))


def _validate_venvs(
    values: dict[str, str],
    path: str,
    venvs: dict[str, VenvConfig],
    issues: list[Diagnostic],
) -> None:
    for name, venv in values.items():
        if venv not in venvs:
            issues.append(_issue(
                f"{path}.{name}", f"unknown venv {venv!r}"
            ))


def _validate_override(
    override: CiOverride,
    path: str,
    venvs: dict[str, VenvConfig],
    issues: list[Diagnostic],
) -> None:
    if override.venv is not None and override.venv not in venvs:
        issues.append(_issue(
            f"{path}.venv", f"unknown venv {override.venv!r}"
        ))
    timeout = override.job_timeout_minutes
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1
    ):
        issues.append(_issue(
            f"{path}.job_timeout_minutes", "must be an integer >= 1"
        ))


def _validate_scope(
    values: list[str] | None,
    path: str,
    group: str,
    suites: set[str],
    issues: list[Diagnostic],
) -> None:
    if values is None:
        issues.append(_issue(path, "must be explicit: use [all] or []"))
        return
    if "all" in values and len(values) != 1:
        issues.append(_issue(path, "[all] cannot be combined with TestAreas"))
    for value in values:
        if value == "all":
            continue
        if group == "pytest" and value not in SUITES:
            issues.append(_issue(path, f"unknown TestArea {value!r}"))
        elif group == "integration":
            suite, separator, case = value.partition("/")
            if not separator or not case or suite not in suites:
                issues.append(_issue(path, f"unknown TestArea {value!r}"))


def _validate(
    config: CiConfig,
    root: Path,
    images: dict[str, RuntimeImage],
    images_valid: bool,
    issues: list[Diagnostic],
) -> None:
    resources = config.resources
    targets: dict[str, str] = {}
    for device, names in resources.devices.items():
        path = f"resources.devices.{device}"
        if device not in DEVICES:
            issues.append(_issue(path, "unknown device"))
        if not names:
            issues.append(_issue(path, "must be a non-empty target list"))
        for name in names:
            target = name.strip()
            if not target:
                issues.append(_issue(path, "target name must not be empty"))
            elif target in targets:
                issues.append(_issue(path, f"duplicate target {target!r}"))
            else:
                targets[target] = device

    if not resources.python:
        issues.append(_issue("resources.python", "python version is required"))
    for name, venv in resources.venvs.items():
        for relative in venv.requirements:
            if not (root / relative).is_file():
                issues.append(_issue(
                    f"resources.venvs.{name}", f"missing file {relative!r}"
                ))
    if "default" not in resources.venvs:
        issues.append(_issue("resources.venvs", "default venv is required"))

    for target, runner in resources.runners.items():
        path = f"resources.runners.{target}"
        if target not in targets:
            issues.append(_issue(path, f"unknown target {target!r}"))
            continue
        capacities = set(runner.capacities)
        if not capacities or any(
            isinstance(capacity, bool)
            or not isinstance(capacity, int)
            or capacity < 1
            for capacity in capacities
        ):
            issues.append(_issue(
                f"{path}.capacities", "must contain integers >= 1"
            ))
        if bool(runner.label) == bool(runner.label_prefix):
            issues.append(_issue(
                path, "set exactly one of label or label_prefix"
            ))
        elif runner.label and len(capacities) != 1:
            issues.append(_issue(
                f"{path}.label", "requires exactly one capacity"
            ))

    pytest_suite = config.test_config.pytest
    pytest_path = "test_config.pytest"
    _validate_timeouts(
        pytest_suite.job_timeout_minutes,
        f"{pytest_path}.job_timeout_minutes",
        issues,
    )
    for field_name, values in (
        ("model_venvs", pytest_suite.model_venvs),
        ("framework_venvs", pytest_suite.framework_venvs),
        ("combo_venvs", pytest_suite.combo_venvs),
    ):
        _validate_venvs(values, f"{pytest_path}.{field_name}", resources.venvs, issues)
    for test_path, override in pytest_suite.overrides.items():
        _validate_override(
            override,
            f"{pytest_path}.overrides.{test_path}",
            resources.venvs,
            issues,
        )

    suites = set(config.test_config.integration)
    for name, suite in config.test_config.integration.items():
        path = f"test_config.integration.{name}"
        _validate_timeouts(
            suite.job_timeout_minutes,
            f"{path}.job_timeout_minutes",
            issues,
        )
        _validate_venvs(
            suite.framework_venvs,
            f"{path}.framework_venvs",
            resources.venvs,
            issues,
        )
        for case_id, override in suite.overrides.items():
            _validate_override(
                override,
                f"{path}.overrides.{case_id}",
                resources.venvs,
                issues,
            )

    for profile_name, selections in config.test_profiles.items():
        path = f"test_profiles.{profile_name}"
        if not selections:
            issues.append(_issue(path, "at least one selection is required"))
        seen: set[str] = set()
        for index, selection in enumerate(selections):
            where = f"{path}[{index}]"
            if images_valid and selection.image not in images:
                issues.append(_issue(f"{where}.image", "unknown image"))
            if selection.image in seen:
                issues.append(_issue(where, "duplicate image selection"))
            seen.add(selection.image)
            _validate_scope(
                selection.scope.pytest,
                f"{where}.scope.pytest",
                "pytest",
                suites,
                issues,
            )
            _validate_scope(
                selection.scope.integration,
                f"{where}.scope.integration",
                "integration",
                suites,
                issues,
            )
    for name in PROFILE_NAMES:
        if name not in config.test_profiles:
            issues.append(_issue(
                "test_profiles", f"required test profile {name!r} is missing"
            ))


def bind_image_refs(config: CiConfig, refs: dict[str, str]) -> CiConfig:
    """Return a config with runtime image refs replaced by pinned values."""
    issues = [
        _issue(f"resources.images.{name}", "no image definition")
        for name in sorted(set(refs) - set(config.images))
    ]
    images: dict[str, RuntimeImage] = {}
    for name, image in config.images.items():
        ref = refs.get(name) or image.ref
        if image.kind == "container" and not ref.rpartition("@")[2].startswith(
            "sha256:"
        ):
            issues.append(_issue(
                f"resources.images.{name}.ref", "must be digest-pinned"
            ))
        images[name] = replace(image, ref=ref)
    if issues:
        raise CiConfigError(issues)
    return replace(config, images=images)


def load_config(root: Path) -> CiConfig:
    """Load ci.yml and validate all configuration-local cross references."""
    config = _load_document(root / CI_CONFIG_PATH)
    issues: list[Diagnostic] = []
    try:
        images = load_runtime_images(root)
        images_valid = True
    except ImageError as exc:
        issues.append(_issue("resources.images", str(exc)))
        images = {}
        images_valid = False
    _validate(config, root, images, images_valid, issues)
    if issues:
        raise CiConfigError(issues)
    return replace(config, images=images)
