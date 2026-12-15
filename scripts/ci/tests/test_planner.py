from __future__ import annotations

import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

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
    OverrideConfig,
)
from ci.execution.producer.facts import CiFacts
from ci.execution.producer.matrix import matrix_outputs
from ci.execution.producer.planner import (
    PlanError,
    PlanOptions,
    _marker,
    _resolve_venv_name,
    _select_profile,
    _task_group_directory,
    build_plan,
)
from ci.image.registry import RegistryError

REF = "registry.example/team/image@sha256:" + "b" * 64


def _build_plan(config, facts, ci_type="pull_request", **options):
    return build_plan(
        config,
        facts,
        PlanOptions(ci_type=ci_type, **options),
    )


def test_cpu_marker_selects_unmarked_tests(tmp_path: Path) -> None:
    assert _marker("cpu") == (
        "cpu or (not npu and not multi_npu and not gpu and not multi_gpu)"
    )
    assert _marker("npu") == "npu or multi_npu"
    probe = tmp_path / "test_marker_probe.py"
    probe.write_text(
        "import pytest\n\n"
        "def test_unmarked():\n    pass\n\n"
        "@pytest.mark.cpu\n"
        "def test_cpu():\n    pass\n\n"
        "@pytest.mark.npu\n"
        "def test_npu():\n    pass\n\n"
        "@pytest.mark.multi_npu\n"
        "def test_multi_npu():\n    pass\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            _marker("cpu"),
            str(probe),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed, 2 deselected" in result.stdout


def test_task_group_uses_fact_directory(facts: CiFacts) -> None:
    by_path = {fact.path: fact for fact in facts.pytest}
    assert _task_group_directory(
        by_path["tests/unit_tests/engine/test_core.py"]
    ) == "engine"
    assert _task_group_directory(
        by_path["tests/unit_tests/models/qwen3_5/test_mtp.py"]
    ) == "models"


def test_pull_request_profile(
    config: CiConfig,
    facts: CiFacts,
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
        "pytest-npu-npu-a3-cann90-default",
        "pytest-npu-npu-a3-cann90-llamafactory-v0",
        "pytest-npu-npu-a3-cann90-msswift",
    ]
    bailing = next(
        job for job in pr_plan.jobs
        if job.id == "integration-base-suite-bailing-v3-sft-16npu"
    )
    assert bailing.runtime.ranks == 16
    assert bailing.runtime.runner_label == "linux-aarch64-a3-800i-16"
    for job in pr_plan.jobs:
        if job.runtime.image.kind == "container":
            assert "@sha256:" in job.runtime.image.ref
        if job.kind == "pytest":
            assert job.runtime.device == "npu"
            assert job.runtime.image.image_id == "npu-a3-cann90"
            assert all(
                isinstance(task.spec, PytestSpec) and task.spec.device_marker == ""
                for task in job.tasks
            )
        if job.runtime.device == "cpu":
            assert job.runtime.runner_label == "ubuntu-22.04-arm"
        else:
            assert job.runtime.runner_label.startswith(
                "linux-aarch64-a3-800i-"
            )


def test_pytest_jobs_aggregate_by_device_target_image_and_venv(
    pr_plan: ExecutionPlan,
) -> None:
    jobs = [job for job in pr_plan.jobs if job.kind == "pytest"]
    keys = {
        (
            job.runtime.device,
            job.runtime.target,
            job.runtime.image.image_id,
            job.runtime.venv.name,
        )
        for job in jobs
    }
    assert len(keys) == len(jobs)
    npu_default = next(
        job for job in jobs if job.id == "pytest-npu-npu-a3-cann90-default"
    )
    assert "engine" in {task.spec.directory for task in npu_default.tasks}


def test_pytest_timeout_override(
    config: CiConfig,
    facts: CiFacts,
    pr_plan: ExecutionPlan,
) -> None:
    job = next(item for item in pr_plan.jobs if item.kind == "pytest")
    spec = next(
        task.spec for task in job.tasks if isinstance(task.spec, PytestSpec)
    )
    path = spec.test_files[0]
    override = config.tests.pytest.overrides.get(path, OverrideConfig())
    pytest_config = replace(
        config.tests.pytest,
        overrides={
            **config.tests.pytest.overrides,
            path: replace(
                override,
                timeout_minutes=job.timeout_minutes + 10,
            ),
        },
    )
    candidate = replace(
        config,
        tests=replace(config.tests, pytest=pytest_config),
    )

    plan = _build_plan(candidate, facts)
    planned_job = next(item for item in plan.jobs if item.id == job.id)
    assert planned_job.timeout_minutes == job.timeout_minutes + 10


def test_integration_case_override_selects_venv(
    config: CiConfig,
    facts: CiFacts,
    pr_plan: ExecutionPlan,
) -> None:
    job = next(item for item in pr_plan.jobs if item.kind == "integration")
    spec = next(
        task.spec for task in job.tasks if isinstance(task.spec, IntegrationSpec)
    )
    integration = replace(
        config.tests.integration,
        overrides={
            **config.tests.integration.overrides,
            spec.case_id: OverrideConfig(venv="llamafactory_v0"),
        },
    )
    candidate = replace(
        config,
        tests=replace(config.tests, integration=integration),
    )

    plan = _build_plan(candidate, facts)
    planned_job = next(item for item in plan.jobs if item.id == job.id)
    assert planned_job.runtime.venv.name == "llamafactory_v0"


def test_venv_resolution_order(config: CiConfig, facts: CiFacts) -> None:
    assert _resolve_venv_name(
        config,
        None,
        "qwen4_exp",
        "msswift",
    ) == "msswift"
    assert _resolve_venv_name(
        config,
        None,
        "bailing_v3",
        "llamafactory",
    ) == "llamafactory_v0"
    assert _resolve_venv_name(
        config,
        None,
        "qwen4_exp",
        None,
    ) == "default"
    assert _resolve_venv_name(
        config,
        None,
        "unknown",
        None,
    ) == "default"
    assert _resolve_venv_name(
        config,
        OverrideConfig(venv="llamafactory_v0"),
        "qwen4_exp",
        "swift",
    ) == "llamafactory_v0"

    case = next(
        item for item in facts.integration
        if item.case_id == "qwen3_5_moe/sft_2npu"
    )
    assert _resolve_venv_name(
        config,
        config.tests.integration.overrides.get(case.case_id),
        case.model_type,
        case.framework,
    ) == "llamafactory_v0"


def test_plan_options_reject_unknown_ci_type() -> None:
    with pytest.raises(PlanError, match="unknown ci_type") as error:
        PlanOptions(ci_type="unknown")
    assert error.value.issues[0].code == "invalid-ci-type"


def test_cli_rejects_unknown_ci_type(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["plan", "--ci-type", "unknown"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_nightly_profile(
    config: CiConfig,
    facts: CiFacts,
    nightly_plan: ExecutionPlan,
) -> None:
    assert Counter(job.kind for job in nightly_plan.jobs) == {
        "pytest": 3,
        "integration": 3,
    }
    pytest_dirs = {
        task.spec.directory
        for job in nightly_plan.jobs
        if job.kind == "pytest"
        for task in job.tasks
        if isinstance(task.spec, PytestSpec)
    }
    assert {
        "adapters",
        "detector",
        "engine",
        "integration",
        "models",
        "ops",
        "parallel",
        "registry",
        "runtime",
        "scripts",
        "unit_tests",
        "utils",
    } == pytest_dirs
    integration_cases = {
        (task.spec.suite, task.spec.case_id)
        for job in nightly_plan.jobs
        if job.kind == "integration"
        for task in job.tasks
        if isinstance(task.spec, IntegrationSpec)
    }
    assert integration_cases == {
        ("base_suite", "bailing_v3/sft_16npu"),
        ("base_suite", "qwen3_5_moe/sft_2cpu"),
        ("base_suite", "qwen3_5_moe/sft_2npu"),
    }


def test_target_filter_slices_profile(
    config: CiConfig,
    facts: CiFacts,
) -> None:
    cpu = _build_plan(config, facts, target_filter="cpu")
    assert {job.runtime.device for job in cpu.jobs} == {"cpu"}
    assert all(
        job.runtime.image.image_id == "cpu-default"
        for job in cpu.jobs
    )
    npu = _build_plan(config, facts, target_filter="npu-a3")
    assert {job.runtime.device for job in npu.jobs} == {"npu"}
    assert all(
        job.runtime.image.image_id == "npu-a3-cann90"
        for job in npu.jobs
    )


def test_internal_scope_selects_images_and_targets(
    config: CiConfig,
    facts: CiFacts,
) -> None:
    options = PlanOptions(ci_type="pull_request")
    selections, issues = _select_profile(
        config,
        facts,
        options,
    )
    assert issues == ()
    assert [item.image.image_id for item in selections] == [
        "cpu-default",
        "npu-a3-cann90",
    ]
    cpu_selections, cpu_issues = _select_profile(
        config,
        facts,
        replace(options, target_filter="cpu"),
    )
    assert cpu_issues == ()
    assert [item.image.image_id for item in cpu_selections] == [
        "cpu-default"
    ]


def test_required_images_support_unbound_containers(
    config: CiConfig,
    facts: CiFacts,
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
        facts,
        image_bindings={"npu-a3-cann90": REF},
    )
    assert next(
        job.runtime.image.ref
        for job in plan.jobs
        if job.runtime.image.image_id == "npu-a3-cann90"
    ) == REF


def test_missing_container_binding_fails(
    config: CiConfig,
    facts: CiFacts,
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
    with pytest.raises(PlanError, match="registry unavailable"):
        _build_plan(unbound, facts)


def test_cpu_plan_does_not_resolve_unused_npu_container(
    config: CiConfig,
    facts: CiFacts,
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
    plan = _build_plan(unbound, facts, target_filter="cpu")

    assert {job.runtime.device for job in plan.jobs} == {"cpu"}


def test_image_binding_requires_full_digest(
    config: CiConfig,
    facts: CiFacts,
) -> None:
    with pytest.raises(PlanError, match="repository@sha256"):
        _build_plan(
            config,
            facts,
            image_bindings={"npu-a3-cann90": "registry.example/image@sha256:bad"},
        )


def test_build_plan_resolves_required_image(
    config: CiConfig,
    facts: CiFacts,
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
        lambda spec: ResolvedImage(
            image.image_id, "npu-a3", "container", REF
        ),
    )

    plan = _build_plan(unbound, facts)
    job = next(job for job in plan.jobs if job.runtime.device == "npu")

    assert job.runtime.image.ref == REF


def test_matrix_container_jobs_use_image_kind(
    config: CiConfig,
    facts: CiFacts,
) -> None:
    plan = _build_plan(config, facts)
    matrices = matrix_outputs(plan, config)
    assert all(
        item["image_ref"]
        for item in matrices["container_jobs"]
    )
    assert any(
        job.runtime.device == "npu"
        for job in plan.jobs
    )
