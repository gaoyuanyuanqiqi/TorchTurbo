from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.ci.execution.producer.config import (
    CiConfig,
    CiConfigError,
    CiRunner,
    ProfileSelection,
    RunnerConfig,
    ScopeConfig,
    _validate,
    _load_document,
    bind_image_refs,
)
from scripts.ci.execution.producer.facts import TestFacts
from scripts.ci.execution.producer.planner import (
    PlanError,
    _device,
    _profile,
    _resolve_pytest_venv,
    _runner,
    is_test_area_selected,
)
from scripts.ci.image.image_config import RuntimeImage

DIGEST_REF = "registry.example/team/image@sha256:" + "a" * 64
MINIMAL_CONFIG = """
resources:
  devices: {cpu: [cpu]}
  python: "3.11"
  images: {}
  runners: {}
  venvs: {}
test_config:
  pytest:
    job_timeout_minutes: {cpu: 1}
  integration:
    base_suite:
      job_timeout_minutes: {cpu: 1}
test_profiles:
  pull_request:
    - image: cpu-default
      scope: {pytest: [], integration: []}
  nightly:
    - image: cpu-default
      scope: {pytest: [], integration: []}
"""


def _profile_issues(config: CiConfig, root: Path, profiles):
    issues = []
    _validate(
        replace(config, test_profiles=profiles),
        root,
        config.images,
        True,
        issues,
    )
    return issues


def test_structured_schema_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "ci.yml"
    path.write_text(
        f"{MINIMAL_CONFIG}\nunexpected: true\n",
        encoding="utf-8",
    )

    with pytest.raises(CiConfigError, match="unexpected"):
        _load_document(path)


def test_structured_schema_rejects_invalid_field_types(tmp_path: Path) -> None:
    path = tmp_path / "ci.yml"
    path.write_text(
        MINIMAL_CONFIG.replace("{cpu: [cpu]}", "{cpu: cpu}"),
        encoding="utf-8",
    )

    with pytest.raises(CiConfigError, match="incompatible"):
        _load_document(path)


def test_config_resources(config: CiConfig) -> None:
    assert config.resources.python == "3.11"
    assert config.targets["cpu"] == "cpu"
    assert config.targets["npu-a3"] == "npu"
    assert set(config.images) == {"cpu-default", "npu-a3-cann90"}
    assert config.images["cpu-default"].kind == "host"
    assert config.images["cpu-default"].ref == "python:3.11"
    assert config.images["npu-a3-cann90"].kind == "container"
    assert config.images["npu-a3-cann90"].ref.startswith(
        "test.invalid/npu-a3-cann90@sha256:"
    )
    assert set(config.venvs) == {
        "default",
        "qwen4_exp",
        "lf",
        "swift",
        "qwen4_exp_swift",
    }
    assert config.test_config.pytest.job_timeout_minutes == {
        "cpu": 40, "npu": 90, "gpu": 90,
    }
    suite = config.test_config.integration["base_suite"]
    assert suite.job_timeout_minutes == {"cpu": 40, "npu": 60, "gpu": 60}
    override = suite.overrides["bailing_v3/sft_16npu"]
    assert override.job_timeout_minutes is not None
    assert suite.timeout(
        "npu", "bailing_v3/sft_16npu"
    ) == override.job_timeout_minutes
    assert suite.timeout("npu", "qwen3_5_moe/sft_2npu") == 60


def test_runner_selection_uses_the_smallest_enough_capacity(config: CiConfig) -> None:
    assert _runner(config, "npu-a3", 1).name == "npu-a3/2"
    assert _runner(config, "npu-a3", 2).name == "npu-a3/2"
    assert _runner(config, "npu-a3", 3).name == "npu-a3/4"
    assert _runner(config, "npu-a3", 5).name == "npu-a3/6"
    assert _runner(config, "npu-a3", 7).name == "npu-a3/8"
    assert _runner(config, "npu-a3", 9).name == "npu-a3/16"
    assert _runner(config, "cpu", 8).name == "cpu/8"
    with pytest.raises(PlanError, match="no runner"):
        _runner(config, "cpu", 9)


def test_profile_selects_test_areas_and_images(config: CiConfig) -> None:
    pr = _profile(config, "pull_request")
    assert pr == [
        ProfileSelection(
            image="cpu-default",
            scope=ScopeConfig(
                pytest=["core", "adapter"],
                integration=["base_suite/qwen3_5_moe/sft_2cpu"],
            ),
        ),
        ProfileSelection(
            image="npu-a3-cann90",
            scope=ScopeConfig(
                pytest=["core"],
                integration=["base_suite/qwen3_5_moe/sft_2npu"],
            ),
        ),
    ]

    nightly = _profile(config, "nightly")
    assert nightly[0].test_areas == ("pytest/all", "integration/all")
    assert nightly[1].image == "npu-a3-cann90"


def test_profile_cross_references_are_checked(
    config: CiConfig, repo_root: Path
) -> None:
    issues = _profile_issues(
        config,
        repo_root,
        {
            "pull_request": [
                ProfileSelection(image="cpu-default", scope=ScopeConfig(
                    pytest=["all"], integration=["all"]
                )),
                ProfileSelection(image="missing", scope=ScopeConfig(
                    pytest=["all"], integration=["all"]
                )),
                ProfileSelection(image="cpu-default", scope=ScopeConfig(
                    pytest=["all"], integration=["all"]
                )),
            ],
            "nightly": [ProfileSelection(
                image="cpu-default",
                scope=ScopeConfig(pytest=["all"], integration=["all"]),
            )],
        },
    )

    messages = [issue.message for issue in issues]
    assert "unknown image" in messages
    assert "duplicate image selection" in messages


def test_profile_test_areas_are_validated(
    config: CiConfig, repo_root: Path
) -> None:
    issues = _profile_issues(
        config,
        repo_root,
        {
            "pull_request": [ProfileSelection(
                image="cpu-default",
                scope=ScopeConfig(
                    pytest=["core", "missing"],
                    integration=["missing_suite/case"],
                ),
            )],
            "nightly": [ProfileSelection(
                image="cpu-default",
                scope=ScopeConfig(pytest=[], integration=[]),
            )],
        },
    )

    messages = [issue.message for issue in issues]
    assert "unknown TestArea 'missing'" in messages
    assert "unknown TestArea 'missing_suite/case'" in messages
    assert "must be explicit: use [all] or []" not in messages


def test_empty_test_areas_disables_selection(
    config: CiConfig, repo_root: Path
) -> None:
    profiles = {
        "pull_request": [ProfileSelection(
            image="cpu-default",
            scope=ScopeConfig(pytest=[], integration=[]),
        )],
        "nightly": [ProfileSelection(
            image="cpu-default",
            scope=ScopeConfig(pytest=["all"], integration=["all"]),
        )],
    }
    issues = _profile_issues(config, repo_root, profiles)

    assert not issues
    assert profiles["pull_request"][0].test_areas == ()
    assert profiles["nightly"][0].test_areas == (
        "pytest/all", "integration/all"
    )


def test_test_areas_must_be_explicit(
    config: CiConfig, repo_root: Path
) -> None:
    issues = _profile_issues(
        config,
        repo_root,
        {
            "pull_request": [ProfileSelection(
                image="cpu-default",
                scope=ScopeConfig(),
            )],
            "nightly": [ProfileSelection(
                image="cpu-default",
                scope=ScopeConfig(
                    pytest=["all", "core"],
                    integration=["all"],
                ),
            )],
        },
    )

    messages = [issue.message for issue in issues]
    assert "must be explicit: use [all] or []" in messages
    assert "[all] cannot be combined with TestAreas" in messages


def test_unknown_target_fails_closed(config: CiConfig) -> None:
    with pytest.raises(PlanError, match="unknown target"):
        _device(config, "npu-a5")


def test_a5_extends_by_target_image_runner_and_profile(config: CiConfig) -> None:
    target = "npu-a5"
    device = "npu"
    image = RuntimeImage(
        image_id="npu-a5-cann90",
        target=target,
        kind="container",
        ref="",
    )
    runner = CiRunner(
        target=target,
        rank_capacity=2,
        runner="linux-aarch64-a5-800i-2",
    )
    pr = _profile(config, "pull_request")
    profile = [
        *pr,
        ProfileSelection(
            image=image.image_id,
            scope=ScopeConfig(
                pytest=["core"],
                integration=["base_suite/qwen3_5_moe/sft_2npu"],
            ),
        ),
    ]
    resources = replace(
        config.resources,
        devices={**config.resources.devices, device: [
            *config.resources.devices[device],
            target,
        ]},
        runners={
            **config.resources.runners,
            target: RunnerConfig(capacities=[2], label=runner.runner),
        },
    )
    candidate = replace(
        config,
        resources=resources,
        images={**config.images, image.image_id: image},
        test_profiles={**config.test_profiles, "pull_request": profile},
    )

    assert _profile(candidate, "pull_request")[-1].image == "npu-a5-cann90"
    assert _runner(candidate, "npu-a5", 2) == runner


def test_venv_inheritance_is_explicit(config: CiConfig) -> None:
    venv = config.venvs["qwen4_exp_swift"]
    assert venv.extends is None
    assert venv.requirements == ("scripts/ci/config/envs/swift.txt",)
    assert venv.overrides == ("datasets==5.0.1",)


def test_area_selection_semantics(config: CiConfig) -> None:
    pr = _profile(config, "pull_request")
    nightly = _profile(config, "nightly")
    assert is_test_area_selected(pr[0].test_areas, "pytest/adapter")
    assert not is_test_area_selected(pr[1].test_areas, "pytest/adapter")
    assert is_test_area_selected(nightly[0].test_areas, "pytest/model")
    assert not is_test_area_selected(
        nightly[1].test_areas,
        "pytest/adapter",
    )
    assert is_test_area_selected(
        nightly[1].test_areas,
        "integration/base_suite/bailing_v3/sft_16npu",
    )
    assert not is_test_area_selected((), "pytest/core")


def test_pytest_venv_resolution(config: CiConfig) -> None:
    venv, issues = _resolve_pytest_venv(
        config.test_config.pytest,
        "tests/unit_tests/models/qwen4_exp/test_model.py",
        ("qwen4_exp",),
        (),
    )
    assert (venv, issues) == ("qwen4_exp", [])
    venv, issues = _resolve_pytest_venv(
        config.test_config.pytest,
        "tests/unit_tests/models/qwen4_exp/test_swift.py",
        ("qwen4_exp",),
        ("swift",),
    )
    assert (venv, issues) == ("qwen4_exp_swift", [])
    venv, issues = _resolve_pytest_venv(
        config.test_config.pytest,
        "tests/unit_tests/models/bailing_moe_v3_vl/test_lf_image_parity.py",
        ("bailing_moe_v3_vl",),
        ("lf",),
    )
    assert (venv, issues) == ("lf", [])


def test_unknown_profile_is_rejected(config: CiConfig) -> None:
    with pytest.raises(PlanError, match="unknown test profile"):
        _profile(config, "missing")


def test_image_overrides_must_reference_defined_digest_pinned_images(config: CiConfig) -> None:
    with pytest.raises(CiConfigError, match="no image definition"):
        bind_image_refs(config, {"missing": DIGEST_REF})
    with pytest.raises(CiConfigError, match="digest-pinned"):
        bind_image_refs(config, {"npu-a3-cann90": "registry.example/team/image:tag"})


def test_facts_snapshot(facts: TestFacts) -> None:
    assert Counter(fact.suite for fact in facts.pytest) | Counter(
        {"total": len(facts.pytest), "integration": len(facts.integration)}
    ) == {
        "core": 94,
        "model": 56,
        "adapter": 12,
        "total": 162,
        "integration": 3,
    }
    assert [case.case_id for case in facts.integration] == [
        "bailing_v3/sft_16npu",
        "qwen3_5_moe/sft_2cpu",
        "qwen3_5_moe/sft_2npu",
    ]


def test_model_venv_distribution(config: CiConfig, facts: TestFacts) -> None:
    distribution = Counter()
    for fact in facts.pytest:
        if fact.suite != "model":
            continue
        venv, issues = _resolve_pytest_venv(
            config.test_config.pytest,
            fact.path,
            fact.model_families,
            fact.frameworks,
        )
        assert not issues
        distribution[venv] += 1
    assert distribution == {
        "default": 36,
        "qwen4_exp": 16,
        "lf": 3,
        "swift": 1,
    }
