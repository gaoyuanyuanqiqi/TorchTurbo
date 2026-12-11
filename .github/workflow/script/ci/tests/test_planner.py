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
    bind_image_refs,
)
from ci.execution.producer.facts import CiFacts
from ci.execution.producer.matrix import matrix_outputs
from ci.execution.producer.planner import (
    PlanError,
    PlanOptions,
    _integration_venv,
    _marker,
    _profile,
    _required_container_images,
    _resolve_scope,
    _resolve_venv_name,
    _task_group_directory,
    build_plan,
    planner_output_for,
)
from ci.image.image_config import ImageError

REF = "registry.example/team/image@sha256:" + "b" * 64


def _build_plan(config, facts, source, ci_type="pull_request", **options):
    return build_plan(
        config,
        facts,
        PlanOptions(ci_type=ci_type, git_source=source, **options),
    )


def _planner_output(
    config, facts, source, *, issues=(), ci_type="pull_request", **options
):
    return planner_output_for(
        config,
        facts,
        PlanOptions(ci_type=ci_type, git_source=source, **options),
        issues=issues,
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
        "pytest": 4,
        "integration": 2,
    }
    assert [job.id for job in pr_plan.jobs] == [
        "integration-base-suite-qwen3-5-moe-sft-2cpu",
        "integration-base-suite-qwen3-5-moe-sft-2npu",
        "pytest-cpu-cpu-default-default",
        "pytest-cpu-cpu-default-lf",
        "pytest-cpu-cpu-default-swift",
        "pytest-npu-npu-a3-cann90-default",
    ]
    for job in pr_plan.jobs:
        if job.runtime.image.kind == "container":
            assert "@sha256:" in job.runtime.image.ref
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
    cpu_default = next(
        job for job in jobs if job.id == "pytest-cpu-cpu-default-default"
    )
    assert {task.spec.directory for task in cpu_default.tasks} == {"engine"}


def test_pytest_timeout_override(
    config: CiConfig,
    facts: CiFacts,
    source,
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

    plan = _build_plan(candidate, facts, source)
    planned_job = next(item for item in plan.jobs if item.id == job.id)
    assert planned_job.timeout_minutes == job.timeout_minutes + 10


def test_integration_case_override_selects_venv(
    config: CiConfig,
    facts: CiFacts,
    source,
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
            spec.case_id: OverrideConfig(venv="qwen4_exp"),
        },
    )
    candidate = replace(
        config,
        tests=replace(config.tests, integration=integration),
    )

    plan = _build_plan(candidate, facts, source)
    planned_job = next(item for item in plan.jobs if item.id == job.id)
    assert planned_job.runtime.venv.name == "qwen4_exp"


def test_venv_resolution_order(config: CiConfig, facts: CiFacts) -> None:
    assert _resolve_venv_name(
        config,
        None,
        "qwen4_exp",
        "msswift",
    ) == "qwen4_exp_swift"
    assert _resolve_venv_name(
        config,
        None,
        "bailing_v3",
        "llamafactory",
    ) == "lf"
    assert _resolve_venv_name(
        config,
        None,
        "qwen4_exp",
        None,
    ) == "qwen4_exp"
    assert _resolve_venv_name(
        config,
        None,
        "unknown",
        None,
    ) == "default"
    assert _resolve_venv_name(
        config,
        OverrideConfig(venv="lf"),
        "qwen4_exp",
        "swift",
    ) == "lf"

    case = next(
        item for item in facts.integration
        if item.case_id == "qwen3_5_moe/sft_2npu"
    )
    assert _integration_venv(config, case) == "lf"
def test_docs_only_profile_has_no_jobs(
    config: CiConfig,
    facts: CiFacts,
    source,
) -> None:
    plan = _build_plan(config, facts, source, change_mode="docs_only")
    assert plan.jobs == ()
    assert {key: len(value) for key, value in matrix_outputs(plan, config).items()} == {
        "cpu_jobs": 0,
        "npu_jobs": 0,
        "gpu_jobs": 0,
        "container_jobs": 0,
    }


@pytest.mark.parametrize("change_mode", ["image"])
def test_non_code_change_modes_have_no_jobs(
    config: CiConfig,
    facts: CiFacts,
    source,
    change_mode: str,
) -> None:
    assert _build_plan(
        config,
        facts,
        source,
        change_mode=change_mode,
    ).jobs == ()


def test_plan_options_reject_unknown_ci_type(source) -> None:
    with pytest.raises(ValueError, match="unknown ci_type"):
        PlanOptions(ci_type="unknown", git_source=source)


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
        "pytest": 6,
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
    source,
) -> None:
    cpu = _build_plan(config, facts, source, target_filter="cpu")
    assert {job.runtime.device for job in cpu.jobs} == {"cpu"}
    assert all(
        job.runtime.image.image_id == "cpu-default"
        for job in cpu.jobs
    )
    npu = _build_plan(config, facts, source, target_filter="npu-a3")
    assert {job.runtime.device for job in npu.jobs} == {"npu"}
    assert all(
        job.runtime.image.image_id == "npu-a3-cann90"
        for job in npu.jobs
    )


def test_internal_scope_selects_images_and_targets(
    config: CiConfig,
    source,
) -> None:
    options = PlanOptions(ci_type="pull_request", git_source=source)
    scope = _resolve_scope(
        config,
        _profile(config, "pull_request"),
        options,
    )
    assert [item.image.image_id for item in scope.selections] == [
        "cpu-default",
        "npu-a3-cann90",
    ]
    cpu_scope = _resolve_scope(
        config,
        _profile(config, "pull_request"),
        replace(options, target_filter="cpu"),
    )
    assert [item.image.image_id for item in cpu_scope.selections] == [
        "cpu-default"
    ]


def test_required_images_support_unbound_containers(
    config: CiConfig,
    facts: CiFacts,
    source,
) -> None:
    image = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={
            **config.runtime_images,
            image.image_id: image,
        },
    )
    options = PlanOptions(ci_type="pull_request", git_source=source)

    assert _required_container_images(unbound, facts, options) == ("npu-a3-cann90",)
    bound = bind_image_refs(unbound, {"npu-a3-cann90": REF})
    scope = _resolve_scope(
        bound,
        _profile(bound, "pull_request"),
        options,
    )
    assert next(
        item.image.ref
        for item in scope.selections
        if item.image.image_id == "npu-a3-cann90"
    ) == REF


def test_missing_container_binding_fails(
    config: CiConfig,
    facts: CiFacts,
    source,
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
        raise ImageError("registry unavailable")

    monkeypatch.setattr(planner, "resolve_image", fail_resolution)
    with pytest.raises(PlanError, match="registry unavailable"):
        _build_plan(unbound, facts, source)


def test_build_plan_resolves_required_image(
    config: CiConfig,
    facts: CiFacts,
    source,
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
        lambda root, image_id: ResolvedImage(
            image_id, "npu-a3", "container", REF
        ),
    )

    plan = _build_plan(unbound, facts, source)
    job = next(job for job in plan.jobs if job.runtime.device == "npu")

    assert job.runtime.image.ref == REF


def test_matrix_container_jobs_use_image_kind(
    config: CiConfig,
    facts: CiFacts,
    source,
) -> None:
    plan = _build_plan(config, facts, source)
    matrices = matrix_outputs(plan, config)
    assert all(
        item["image_ref"]
        for item in matrices["container_jobs"]
    )
    assert any(
        job.runtime.device == "npu"
        for job in plan.jobs
    )
