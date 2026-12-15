from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from ci.contracts.base import DiagnosticError
from ci.contracts.image_contract import ResolvedImage
from ci.contracts.planner_contract import (
    ExecutionPlan,
    IntegrationSpec,
    PytestSpec,
)
from ci.cli import main
from ci.execution.producer import planner
from ci.execution.producer.config import (
    CiConfig,
)
from ci.execution.producer.matrix import matrix_outputs
from ci.execution.producer.planner import (
    PlanOptions,
    _resolve_venv_name,
    _select_profile,
    build_plan,
)
from ci.image.registry import RegistryError

REF = "registry.example/team/image@sha256:" + "b" * 64


def _build_plan(config, ci_type="pull_request", **options):
    return build_plan(config, PlanOptions(ci_type=ci_type, **options))


def test_pull_request_profile(
    config: CiConfig,
    pr_plan: ExecutionPlan,
) -> None:
    assert Counter(job.kind for job in pr_plan.jobs) == {
        "pytest": 3,
        "integration": 3,
    }
    assert [job.id for job in pr_plan.jobs] == [
        "integration-base-suite-bailing-v3-sft-16npu",
        "integration-base-suite-qwen3-5-moe-sft-2cpu",
        "integration-base-suite-qwen3-5-moe-sft-2npu",
        "pytest-adapters-llamafactory-v0",
        "pytest-adapters-msswift",
        "pytest-engine",
    ]
    bailing = next(job for job in pr_plan.jobs if job.id == "integration-base-suite-bailing-v3-sft-16npu")
    assert bailing.runtime.ranks == 16
    assert bailing.runtime.runner_label == "linux-aarch64-a3-800i-16"
    for job in pr_plan.jobs:
        if job.runtime.image.kind == "container":
            assert "@sha256:" in job.runtime.image.ref
        if job.kind == "pytest":
            assert job.runtime.device == "npu"
            assert job.runtime.image.image_id == "npu-a3-cann90"
            assert all(isinstance(task.spec, PytestSpec) for task in job.tasks)
        if job.runtime.device == "cpu":
            assert job.runtime.runner_label == "ubuntu-22.04-arm"
        else:
            assert job.runtime.runner_label.startswith("linux-aarch64-a3-800i-")


def test_pytest_jobs_expand_static_definitions(
    pr_plan: ExecutionPlan,
) -> None:
    jobs = {job.id: job for job in pr_plan.jobs if job.kind == "pytest"}
    assert [
        (
            job.id,
            job.timeout_minutes,
            job.runtime.venv.name,
            job.runtime.ranks,
            job.tasks[0].spec.paths,
        )
        for job in sorted(jobs.values(), key=lambda item: item.id)
    ] == [
        (
            "pytest-adapters-llamafactory-v0",
            60,
            "llamafactory_v0",
            1,
            ("tests/unit_tests/adapters/llamafactory_v0",),
        ),
        (
            "pytest-adapters-msswift",
            60,
            "msswift",
            1,
            ("tests/unit_tests/adapters/msswift",),
        ),
        (
            "pytest-engine",
            60,
            "default",
            2,
            ("tests/unit_tests/engine",),
        ),
    ]


def test_profile_pytest_dirs_select_static_jobs(
    config: CiConfig,
) -> None:
    profile = config.profiles["pull_request"]
    for pytest_dirs, expected in (
        (["engine"], ["pytest-engine"]),
        (
            ["adapters"],
            [
                "pytest-adapters-llamafactory-v0",
                "pytest-adapters-msswift",
            ],
        ),
        (
            ["all"],
            [
                "pytest-adapters-llamafactory-v0",
                "pytest-adapters-msswift",
                "pytest-engine",
            ],
        ),
    ):
        candidate = replace(
            config,
            profiles={
                **config.profiles,
                "pull_request": [
                    profile[0],
                    replace(profile[1], pytest_dirs=pytest_dirs),
                ],
            },
        )
        plan = _build_plan(candidate)
        assert [job.id for job in plan.jobs if job.kind == "pytest"] == expected


def test_integration_device_mismatch_is_reported(config: CiConfig) -> None:
    profile = config.profiles["pull_request"]
    candidate = replace(
        config,
        profiles={
            **config.profiles,
            "pull_request": [
                replace(profile[0], integration_cases=["base_suite/bailing_v3/sft_16npu"]),
                profile[1],
            ],
        },
    )

    with pytest.raises(DiagnosticError, match="case device 'npu' does not match 'cpu'"):
        _build_plan(candidate)


def test_venv_resolution_order(config: CiConfig) -> None:
    assert (
        _resolve_venv_name(
            config,
            "qwen4_exp",
            "msswift",
        )
        == "msswift"
    )
    assert (
        _resolve_venv_name(
            config,
            "bailing_v3",
            "llamafactory",
        )
        == "llamafactory_v0"
    )
    assert (
        _resolve_venv_name(
            config,
            "qwen4_exp",
            None,
        )
        == "default"
    )
    assert (
        _resolve_venv_name(
            config,
            "unknown",
            None,
        )
        == "default"
    )

    case = next(item for item in config.tests.integration.cases if item.case_id == "qwen3_5_moe/sft_2npu")
    assert (
        _resolve_venv_name(
            config,
            case.model_type,
            case.framework,
        )
        == "llamafactory_v0"
    )


def test_plan_options_reject_unknown_ci_type() -> None:
    with pytest.raises(DiagnosticError, match="unknown ci_type") as error:
        PlanOptions(ci_type="unknown")
    assert error.value.issues[0].code == "invalid-ci-type"


def test_cli_rejects_unknown_ci_type(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["plan", "--ci-type", "unknown"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_nightly_profile(
    config: CiConfig,
    nightly_plan: ExecutionPlan,
) -> None:
    assert Counter(job.kind for job in nightly_plan.jobs) == {
        "pytest": 3,
    }
    pytest_jobs = {job.id for job in nightly_plan.jobs if job.kind == "pytest"}
    assert {
        "pytest-adapters-llamafactory-v0",
        "pytest-adapters-msswift",
        "pytest-engine",
    } == pytest_jobs
    integration_cases = {
        (task.spec.suite, task.spec.case_id)
        for job in nightly_plan.jobs
        if job.kind == "integration"
        for task in job.tasks
        if isinstance(task.spec, IntegrationSpec)
    }
    assert integration_cases == set()


def test_target_filter_slices_profile(
    config: CiConfig,
) -> None:
    cpu = _build_plan(config, target_filter="cpu")
    assert {job.runtime.device for job in cpu.jobs} == {"cpu"}
    assert all(job.runtime.image.image_id == "cpu-default" for job in cpu.jobs)
    npu = _build_plan(config, target_filter="npu-a3")
    assert {job.runtime.device for job in npu.jobs} == {"npu"}
    assert all(job.runtime.image.image_id == "npu-a3-cann90" for job in npu.jobs)


def test_internal_scope_selects_images_and_targets(
    config: CiConfig,
) -> None:
    options = PlanOptions(ci_type="pull_request")
    selections, issues = _select_profile(
        config,
        options,
    )
    assert issues == ()
    assert [item.image.image_id for item in selections] == [
        "cpu-default",
        "npu-a3-cann90",
    ]
    cpu_selections, cpu_issues = _select_profile(
        config,
        replace(options, target_filter="cpu"),
    )
    assert cpu_issues == ()
    assert [item.image.image_id for item in cpu_selections] == ["cpu-default"]


def test_required_images_support_unbound_containers(
    config: CiConfig,
) -> None:
    image = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={
            **config.runtime_images,
            image.image_id: image,
        },
    )
    plan = _build_plan(
        unbound,
        image_bindings={"npu-a3-cann90": REF},
    )
    assert next(job.runtime.image.ref for job in plan.jobs if job.runtime.image.image_id == "npu-a3-cann90") == REF


def test_missing_container_binding_fails(
    config: CiConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={
            **config.runtime_images,
            image.image_id: image,
        },
    )

    def fail_resolution(*args, **kwargs):
        raise RegistryError("registry unavailable")

    monkeypatch.setattr(planner, "resolve_image", fail_resolution)
    with pytest.raises(DiagnosticError, match="registry unavailable"):
        _build_plan(unbound)


def test_cpu_plan_does_not_resolve_unused_npu_container(
    config: CiConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={**config.runtime_images, image.image_id: image},
    )

    def fail_resolution(*args, **kwargs):
        raise AssertionError("unused NPU image must not be resolved")

    monkeypatch.setattr(planner, "resolve_image", fail_resolution)
    plan = _build_plan(unbound, target_filter="cpu")

    assert {job.runtime.device for job in plan.jobs} == {"cpu"}


def test_image_binding_requires_full_digest(
    config: CiConfig,
) -> None:
    with pytest.raises(DiagnosticError, match="repository@sha256"):
        _build_plan(
            config,
            image_bindings={"npu-a3-cann90": "registry.example/image@sha256:bad"},
        )


def test_build_plan_resolves_required_image(
    config: CiConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={**config.runtime_images, image.image_id: image},
    )
    monkeypatch.setattr(
        planner,
        "resolve_image",
        lambda spec: ResolvedImage(image.image_id, "npu-a3", "container", REF),
    )

    plan = _build_plan(unbound)
    job = next(job for job in plan.jobs if job.runtime.device == "npu")

    assert job.runtime.image.ref == REF


def test_matrix_container_jobs_use_image_kind(
    config: CiConfig,
) -> None:
    plan = _build_plan(config)
    matrices = matrix_outputs(plan, config)
    assert all(item["image_ref"] for item in matrices["container_jobs"])
    assert all(item["display_name"] == item["job_id"] for item in matrices["container_jobs"])
    assert any(job.runtime.device == "npu" for job in plan.jobs)
