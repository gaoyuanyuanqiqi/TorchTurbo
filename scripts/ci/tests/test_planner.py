from __future__ import annotations

import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.ci.contracts.base import Diagnostic
from scripts.ci.contracts.image_contract import ResolvedImage
from scripts.ci.contracts.planner_contract import (
    ExecutionPlan,
    IntegrationSpec,
    PytestSpec,
    load_planner_output,
    plan_digest,
)
from scripts.ci.execution.producer.cli import main
from scripts.ci.execution.producer import cli as producer_cli
from scripts.ci.execution.producer.config import (
    CiConfig,
    CiRunner,
    CiOverride as ConfigTestOverride,
    ProfileSelection,
    RunnerConfig,
    ScopeConfig,
    bind_image_refs,
)
from scripts.ci.execution.producer.facts import TestFacts
from scripts.ci.execution.producer.planner import (
    PlanError,
    PlanOptions,
    _profile,
    _required_container_images,
    _resolve_test_scope,
    _marker,
    _task_group,
    build_plan,
    planner_output_for,
)
from scripts.ci.execution.producer.matrix import matrix_outputs
from scripts.ci.image.image_config import RuntimeImage
from scripts.ci.tools.json_io import write_json

DIGEST = "sha256:" + "b" * 64
REF = f"registry.example/team/image@{DIGEST}"


def _test_selection(test_areas: tuple[str, ...]) -> ScopeConfig:
    return ScopeConfig(
        pytest=[
            area.split("/", 1)[1]
            for area in test_areas
            if area.startswith("pytest/")
        ],
        integration=[
            area.split("/", 1)[1]
            for area in test_areas
            if area.startswith("integration/")
        ],
    )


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


def _with_plan_id(plan: ExecutionPlan) -> ExecutionPlan:
    return replace(plan, plan_id=plan_digest(plan))


def test_cpu_marker_includes_unmarked_tests() -> None:
    assert _marker("cpu") == (
        "cpu or (not npu and not multi_npu and not gpu and not multi_gpu)"
    )
    assert _marker("npu") == "npu or multi_npu"


def test_cpu_marker_selects_unmarked_tests(tmp_path: Path) -> None:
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


def test_task_group_is_derived_from_fact(facts: TestFacts) -> None:
    by_path = {fact.path: fact for fact in facts.pytest}
    assert _task_group(
        by_path["tests/unit_tests/engine/test_core.py"]
    ) == "layer:tests/unit_tests/engine"
    assert _task_group(
        by_path["tests/unit_tests/engine/test_engine_config_loading.py"]
    ) == "layer:tests/unit_tests/engine"
    assert _task_group(
        by_path["tests/unit_tests/models/qwen3_5/test_mtp.py"]
    ) == "family:qwen3_5"


def _assert_matches(
    plan: ExecutionPlan, config: CiConfig, facts: TestFacts, **selection
) -> None:
    output = _planner_output(
        config,
        facts,
        plan.git_source,
        ci_type=plan.ci_type,
        change_mode=plan.change_mode,
        **selection,
    )
    assert output.status == "ready"
    assert output.plan is not None
    assert output.plan.to_dict() == plan.to_dict()


def test_pull_request_profile(
    config: CiConfig, facts: TestFacts, pr_plan: ExecutionPlan
) -> None:
    assert Counter(job.kind for job in pr_plan.jobs) == {
        "pytest": 4,
        "integration": 2,
    }
    assert pr_plan.ci_type == "pull_request"
    assert pr_plan.change_mode == "code"
    _assert_matches(pr_plan, config, facts)
    assert [job.id for job in pr_plan.jobs] == [
        "integration-base-suite-qwen3-5-moe-sft-2cpu",
        "integration-base-suite-qwen3-5-moe-sft-2npu",
        "pytest-adapter-cpu-cpu-default-lf",
        "pytest-adapter-cpu-cpu-default-swift",
        "pytest-core-cpu-cpu-default-default",
        "pytest-core-npu-npu-a3-cann90-default",
    ]
    for job in pr_plan.jobs:
        assert job.runtime.image.ref
        if job.runtime.image.kind == "container":
            image_digest = job.runtime.image.ref.rpartition("@")[2]
            assert image_digest.startswith("sha256:")
        if job.runtime.device == "cpu":
            assert job.runtime.runner_label == "ubuntu-22.04-arm"
        else:
            assert job.runtime.runner_label == "linux-aarch64-a3-800i-2"
        if job.kind == "integration":
            assert len(job.tasks) == 1
            assert isinstance(job.tasks[0].spec, IntegrationSpec)


def test_pytest_file_override_extends_job_timeout(
    config: CiConfig, facts: TestFacts, source, pr_plan: ExecutionPlan
) -> None:
    job = next(item for item in pr_plan.jobs if item.kind == "pytest")
    spec = next(task.spec for task in job.tasks if isinstance(task.spec, PytestSpec))
    path = spec.test_files[0]
    override = config.test_config.pytest.overrides.get(
        path, ConfigTestOverride()
    )
    pytest_suite = replace(
        config.test_config.pytest,
        overrides={
            **config.test_config.pytest.overrides,
            path: replace(
                override,
                job_timeout_minutes=job.timeout_minutes + 10,
            ),
        },
    )
    candidate = replace(
        config,
        test_config=replace(config.test_config, pytest=pytest_suite),
    )

    plan = _build_plan(candidate, facts, source)
    planned_job = next(item for item in plan.jobs if item.id == job.id)
    assert planned_job.timeout_minutes == job.timeout_minutes + 10


def test_integration_case_override_selects_venv(
    config: CiConfig, facts: TestFacts, source, pr_plan: ExecutionPlan
) -> None:
    job = next(item for item in pr_plan.jobs if item.kind == "integration")
    spec = next(
        task.spec for task in job.tasks if isinstance(task.spec, IntegrationSpec)
    )
    suite = config.test_config.integration[spec.suite]
    integration = replace(
        config.test_config,
        integration={
            **config.test_config.integration,
            spec.suite: replace(
                suite,
                overrides={
                    **suite.overrides,
                    spec.case_id: ConfigTestOverride(venv="qwen4_exp"),
                },
            ),
        },
    )
    candidate = replace(
        config,
        test_config=integration,
    )

    plan = _build_plan(candidate, facts, source)
    planned_job = next(item for item in plan.jobs if item.id == job.id)
    assert planned_job.runtime.venv.name == "qwen4_exp"


def test_docs_only_profile_has_no_jobs(
    config: CiConfig, facts: TestFacts, source
) -> None:
    plan = _build_plan(config, facts, source, change_mode="docs_only")
    assert plan.jobs == ()
    assert plan.change_mode == "docs_only"
    _assert_matches(plan, config, facts)
    matrices = matrix_outputs(plan, config)
    assert {key: len(value) for key, value in matrices.items()} == {
        "cpu_jobs": 0,
        "npu_jobs": 0,
        "gpu_jobs": 0,
        "container_jobs": 0,
    }


@pytest.mark.parametrize("change_mode", ["image_only", "mixed"])
def test_non_code_change_modes_have_no_jobs(
    config: CiConfig, facts: TestFacts, source, change_mode: str
) -> None:
    plan = _build_plan(config, facts, source, change_mode=change_mode)
    assert plan.jobs == ()
    assert plan.change_mode == change_mode
    _assert_matches(plan, config, facts)


def test_plan_options_reject_unknown_ci_type(source) -> None:
    with pytest.raises(ValueError, match="unknown ci_type"):
        PlanOptions(ci_type="unknown", git_source=source)


def test_cli_rejects_unknown_ci_type(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["plan", "--ci-type", "unknown"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_nightly_profile(
    config: CiConfig, facts: TestFacts, nightly_plan: ExecutionPlan
) -> None:
    assert Counter(job.kind for job in nightly_plan.jobs) == {
        "pytest": 10,
        "integration": 3,
    }
    pytest_suites = {
        task.spec.suite
        for job in nightly_plan.jobs
        if job.kind == "pytest"
        for task in job.tasks
        if isinstance(task.spec, PytestSpec)
    }
    assert pytest_suites == {"core", "model", "adapter"}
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
    _assert_matches(nightly_plan, config, facts)


def test_cpu_target_slice_runs_pr_cpu_jobs(
    config: CiConfig, facts: TestFacts, source
) -> None:
    output = _planner_output(
        config,
        facts,
        source,
        target_filter="cpu",
    )
    assert output.status == "ready"
    assert output.plan is not None
    plan = output.plan
    assert [job.id for job in plan.jobs] == [
        "integration-base-suite-qwen3-5-moe-sft-2cpu",
        "pytest-adapter-cpu-cpu-default-lf",
        "pytest-adapter-cpu-cpu-default-swift",
        "pytest-core-cpu-cpu-default-default",
    ]
    assert [item["display_name"] for item in matrix_outputs(plan, config)["cpu_jobs"]] == [
        "integration-base-suite-qwen3-5-moe-sft-2cpu",
        "pytest-adapter-cpu-lf",
        "pytest-adapter-cpu-swift",
        "pytest-core-cpu-default",
    ]
    assert {job.runtime.device for job in plan.jobs} == {"cpu"}
    _assert_matches(plan, config, facts, target_filter="cpu")


def test_cpu_target_slice_ignores_unbound_other_targets(
    config: CiConfig, facts: TestFacts, source
) -> None:
    image = replace(config.images["npu-a3-cann90"], ref="")
    unbound = replace(config, images={**config.images, image.image_id: image})

    output = _planner_output(
        unbound,
        facts,
        source,
        target_filter="cpu",
    )

    assert output.status == "ready"
    assert output.plan is not None
    assert {job.runtime.device for job in output.plan.jobs} == {"cpu"}


def test_npu_target_slice_runs_pr_npu_jobs(
    config: CiConfig, facts: TestFacts, source
) -> None:
    output = _planner_output(
        config,
        facts,
        source,
        target_filter="npu-a3",
    )
    assert output.plan is not None
    plan = output.plan
    assert [job.id for job in plan.jobs] == [
        "integration-base-suite-qwen3-5-moe-sft-2npu",
        "pytest-core-npu-npu-a3-cann90-default",
    ]
    assert {job.runtime.device for job in plan.jobs} == {"npu"}
    assert all(
        job.runtime.runner_label == "linux-aarch64-a3-800i-2"
        for job in plan.jobs
    )
    _assert_matches(plan, config, facts, target_filter="npu-a3")


def test_job_filter_selects_one_job(
    config: CiConfig, facts: TestFacts, source
) -> None:
    job_id = "pytest-core-cpu-cpu-default-default"
    plan = _build_plan(config, facts, source, job_filter=job_id)
    assert [job.id for job in plan.jobs] == [job_id]
    _assert_matches(plan, config, facts, job_filter=job_id)


def test_target_and_job_filters_are_composed(
    config: CiConfig, facts: TestFacts, source
) -> None:
    job_id = "pytest-core-cpu-cpu-default-default"
    plan = _build_plan(
        config,
        facts,
        source,
        target_filter="cpu",
        job_filter=job_id,
    )
    assert [job.id for job in plan.jobs] == [job_id]
    _assert_matches(
        plan,
        config,
        facts,
        target_filter="cpu",
        job_filter=job_id,
    )


def test_internal_scope_selects_images_and_targets(
    config: CiConfig, source
) -> None:
    options = PlanOptions(ci_type="pull_request", git_source=source)
    profile = _profile(config, "pull_request")
    scope = _resolve_test_scope(config, profile, options)
    assert [selection.image.image_id for selection in scope.selections] == [
        "cpu-default",
        "npu-a3-cann90",
    ]

    cpu_scope = _resolve_test_scope(
        config,
        profile,
        replace(options, target_filter="cpu"),
    )
    assert [selection.image.image_id for selection in cpu_scope.selections] == [
        "cpu-default",
    ]

    npu_scope = _resolve_test_scope(
        config,
        profile,
        replace(options, image_filter="npu-a3-cann90"),
    )
    assert [selection.image.image_id for selection in npu_scope.selections] == [
        "npu-a3-cann90",
    ]


def test_required_images_support_unbound_container_refs(
    config: CiConfig, source
) -> None:
    image = replace(config.images["npu-a3-cann90"], ref="")
    unbound = replace(config, images={**config.images, image.image_id: image})
    options = PlanOptions(ci_type="pull_request", git_source=source)

    assert _required_container_images(unbound, options) == ("npu-a3-cann90",)
    bound = bind_image_refs(unbound, {"npu-a3-cann90": REF})
    scope = _resolve_test_scope(
        bound,
        _profile(bound, "pull_request"),
        options,
    )
    assert next(
        selection.image.ref
        for selection in scope.selections
        if selection.image.image_id == "npu-a3-cann90"
    ) == REF


def test_non_code_plan_does_not_require_images(
    config: CiConfig, facts: TestFacts, source
) -> None:
    image = replace(config.images["npu-a3-cann90"], ref="")
    unbound = replace(config, images={**config.images, image.image_id: image})
    options = PlanOptions(
        ci_type="pull_request",
        git_source=source,
        change_mode="docs_only",
    )

    assert _required_container_images(unbound, options) == ()
    plan = _build_plan(unbound, facts, source, change_mode="docs_only")
    assert plan.jobs == ()


def test_missing_container_binding_fails(
    config: CiConfig, facts: TestFacts, source
) -> None:
    image = replace(config.images["npu-a3-cann90"], ref="")
    unbound = replace(config, images={**config.images, image.image_id: image})
    with pytest.raises(PlanError, match="missing ResolvedImage"):
        _build_plan(unbound, facts, source)


def _add_target(
    config: CiConfig,
    *,
    target: str,
    device: str,
    image: RuntimeImage,
    runner: CiRunner,
    test_areas: tuple[str, ...],
) -> CiConfig:
    profile = [
        *_profile(config, "pull_request"),
        ProfileSelection(
            image=image.image_id,
            scope=_test_selection(test_areas),
        ),
    ]
    resources = replace(
        config.resources,
        devices={**config.resources.devices, device: [
            *config.resources.devices.get(device, []),
            target,
        ]},
        runners={
            **config.resources.runners,
            target: RunnerConfig(
                capacities=[runner.rank_capacity],
                label=runner.runner,
                container_options=runner.container_options,
            ),
        },
    )
    return replace(
        config,
        resources=resources,
        images={**config.images, image.image_id: image},
        test_profiles={**config.test_profiles, "pull_request": profile},
    )


def test_a5_extends_target_image_runner_and_profile(
    config: CiConfig, facts: TestFacts, source
) -> None:
    target = "npu-a5"
    device = "npu"
    image = RuntimeImage(
        image_id="npu-a5-cann90",
        target=target,
        kind="container",
        ref=REF,
    )
    runner = CiRunner(
        target=target,
        rank_capacity=2,
        runner="linux-aarch64-a5-800i-2",
    )
    candidate = _add_target(
        config,
        target=target,
        device=device,
        image=image,
        runner=runner,
        test_areas=(
            "pytest/core",
            "integration/base_suite/qwen3_5_moe/sft_2npu",
        ),
    )
    current = _profile(candidate, "pull_request")
    candidate = replace(
        candidate,
        test_profiles={
            **candidate.test_profiles,
            "pull_request": [
                current[0],
                replace(
                    current[1],
                    scope=_test_selection(("pytest/core",)),
                ),
                current[2],
            ],
        },
    )
    plan = _build_plan(candidate, facts, source)
    job = next(
        item for item in plan.jobs
        if item.id == "integration-base-suite-qwen3-5-moe-sft-2npu"
    )
    assert job.runtime.target == "npu-a5"
    assert job.runtime.image.image_id == "npu-a5-cann90"
    assert job.runtime.runner_label == "linux-aarch64-a5-800i-2"
    _assert_matches(plan, candidate, facts)


def test_gpu_target_routes_to_the_container_matrix(
    config: CiConfig, facts: TestFacts, source
) -> None:
    target = "gpu-h100"
    device = "gpu"
    image = RuntimeImage(
        image_id="gpu-h100-default",
        target=target,
        kind="container",
        ref=REF,
    )
    runner = CiRunner(
        target=target,
        rank_capacity=1,
        runner="linux-x86_64-h100-1",
        container_options="--user root --gpus all",
    )
    candidate = _add_target(
        config,
        target=target,
        device=device,
        image=image,
        runner=runner,
        test_areas=("pytest/core",),
    )

    plan = _build_plan(candidate, facts, source)
    gpu_jobs = [job for job in plan.jobs if job.runtime.device == "gpu"]
    assert gpu_jobs
    assert all(job.runtime.target == "gpu-h100" for job in gpu_jobs)
    matrices = matrix_outputs(plan, candidate)
    assert any(item["device"] == "gpu" for item in matrices["container_jobs"])
    _assert_matches(plan, candidate, facts)
    assert matrices["gpu_jobs"][0]["container_options"] == (
        "--user root --gpus all"
    )


def test_image_filter_selects_only_the_profile_image(
    config: CiConfig, facts: TestFacts, source
) -> None:
    candidate_image = replace(
        config.images["npu-a3-cann90"],
        image_id="npu-a3-cann92",
        ref=REF,
    )
    candidate = replace(
        config,
        images={**config.images, candidate_image.image_id: candidate_image},
    )
    pr_profile = _profile(config, "pull_request")
    candidate = replace(
        candidate,
        test_profiles={
            **candidate.test_profiles,
            "pull_request": [
                *pr_profile,
                ProfileSelection(
                    image=candidate_image.image_id,
                    scope=_test_selection(("pytest/core",)),
                ),
            ],
        },
    )

    plan = _build_plan(
        candidate, facts, source, image_filter=candidate_image.image_id
    )
    unit_jobs = [job for job in plan.jobs if job.kind == "pytest"]
    assert unit_jobs
    assert all(
        job.runtime.image.image_id == candidate_image.image_id
        for job in unit_jobs
    )
    _assert_matches(
        plan,
        candidate,
        facts,
        image_filter=candidate_image.image_id,
    )


def test_image_filter_requires_a_profile_selection(
    config: CiConfig, facts: TestFacts, source
) -> None:
    candidate = replace(
        config.images["npu-a3-cann90"],
        image_id="npu-a3-cann92",
        ref=REF,
    )
    unselected = replace(
        config,
        images={**config.images, candidate.image_id: candidate},
    )

    with pytest.raises(PlanError, match="does not select image"):
        _build_plan(unselected, facts, source, image_filter=candidate.image_id)


def test_two_images_on_the_same_target_are_separate_jobs(
    config: CiConfig, facts: TestFacts, source
) -> None:
    target = "npu-a3"
    alternative = RuntimeImage(
        image_id="npu-a3-cann92",
        target=target,
        kind="container",
        ref=REF,
    )
    profile = [
        *_profile(config, "pull_request"),
        ProfileSelection(
            image=alternative.image_id,
            scope=_test_selection(("pytest/core",)),
        ),
    ]
    candidate = replace(
        config,
        images={**config.images, alternative.image_id: alternative},
        test_profiles={**config.test_profiles, "pull_request": profile},
    )

    plan = _build_plan(candidate, facts, source)
    npu_core = [
        job for job in plan.jobs
        if job.kind == "pytest" and job.runtime.target == target
    ]
    assert {job.runtime.image.image_id for job in npu_core} == {
        "npu-a3-cann90", "npu-a3-cann92"
    }
    assert len({job.id for job in npu_core}) == 2
    _assert_matches(plan, candidate, facts)


def test_empty_test_areas_skips_the_selection(
    config: CiConfig, facts: TestFacts, source
) -> None:
    profile = _profile(config, "pull_request")
    candidate = replace(
        config,
        test_profiles={
            **config.test_profiles,
            "pull_request": [
                profile[0],
                replace(profile[1], scope=_test_selection(())),
            ],
        },
    )

    plan = _build_plan(candidate, facts, source)
    assert {job.runtime.device for job in plan.jobs} == {"cpu"}
    options = PlanOptions(ci_type="pull_request", git_source=source)
    scope = _resolve_test_scope(
        candidate,
        _profile(candidate, "pull_request"),
        options,
    )
    assert [selection.image.image_id for selection in scope.selections] == [
        "cpu-default",
    ]


def test_matrix_exposes_runner_fields(
    config: CiConfig, facts: TestFacts, source
) -> None:
    output = _planner_output(
        config,
        facts,
        source,
    )
    assert output.plan is not None
    matrices = matrix_outputs(output.plan, config)
    assert matrices["cpu_jobs"][0]["display_name"] == (
        "integration-base-suite-qwen3-5-moe-sft-2cpu"
    )
    assert matrices["npu_jobs"][0]["display_name"] == (
        "integration-base-suite-qwen3-5-moe-sft-2npu"
    )
    assert "linux-aarch64-a3-800i-2" in {
        job.runtime.runner_label for job in output.plan.jobs
    }


def test_explicit_unknown_integration_case_is_rejected(
    config: CiConfig, facts: TestFacts, source
) -> None:
    profile = _profile(config, "pull_request")
    broken_profile = [
        replace(
            profile[0],
            scope=_test_selection((
                "integration/base_suite/missing/case",
            )),
        ),
        *profile[1:],
    ]
    broken = replace(
        config,
        test_profiles={**config.test_profiles, "pull_request": broken_profile},
    )
    with pytest.raises(PlanError, match="unknown integration case"):
        _build_plan(broken, facts, source)


def test_planner_failure_output_round_trip(
    tmp_path: Path, config: CiConfig, facts: TestFacts, source
) -> None:
    output = _planner_output(
        config,
        facts,
        source,
        issues=(Diagnostic(
            code="missing-facts",
            location="tests",
            message="facts missing",
        ),),
    )
    assert output.status == "failed"
    assert output.plan is None

    path = tmp_path / "planner-output.json"
    write_json(path, output.to_dict())
    loaded = load_planner_output(path)
    assert loaded.to_dict() == output.to_dict()


def test_ready_output_round_trip(
    tmp_path: Path, config: CiConfig, facts: TestFacts, source
) -> None:
    output = _planner_output(
        config,
        facts,
        source,
    )
    assert output.status == "ready"
    assert output.plan is not None

    path = tmp_path / "planner-output.json"
    write_json(path, output.to_dict())
    loaded = load_planner_output(path)
    assert loaded.status == "ready"
    assert loaded.plan is not None
    assert loaded.plan.to_dict() == output.plan.to_dict()


def test_missing_job_is_rejected(
    config: CiConfig, facts: TestFacts, pr_plan: ExecutionPlan
) -> None:
    missing = "pytest-core-npu-npu-a3-cann90-default"
    broken = _with_plan_id(replace(
        pr_plan,
        jobs=tuple(job for job in pr_plan.jobs if job.id != missing),
    ))
    assert broken.to_dict() != _build_plan(
        config, facts, pr_plan.git_source
    ).to_dict()


def test_tampered_integration_spec_is_rejected(
    config: CiConfig, facts: TestFacts, pr_plan: ExecutionPlan
) -> None:
    job = next(job for job in pr_plan.jobs if job.kind == "integration")
    spec = job.tasks[0].spec
    assert isinstance(spec, IntegrationSpec)
    bad_spec = replace(spec, case_id="tampered")
    bad_job = replace(job, tasks=(replace(job.tasks[0], spec=bad_spec),))
    broken = _with_plan_id(replace(
        pr_plan,
        jobs=tuple(bad_job if item.id == job.id else item for item in pr_plan.jobs),
    ))
    assert broken.to_dict() != _build_plan(
        config, facts, pr_plan.git_source
    ).to_dict()


def test_integration_case_requires_framework_venv(
    config: CiConfig, facts: TestFacts, source
) -> None:
    broken = replace(
        facts,
        integration=tuple(
            replace(case, framework="missing")
            if case.case_id == "qwen3_5_moe/sft_2cpu" else case
            for case in facts.integration
        ),
    )

    with pytest.raises(PlanError, match="has no venv mapping"):
        _build_plan(config, broken, source)


def test_tampered_change_mode_is_rejected(
    config: CiConfig, facts: TestFacts, pr_plan: ExecutionPlan
) -> None:
    broken = _with_plan_id(replace(pr_plan, change_mode="docs_only"))
    expected = _build_plan(
        config, facts, pr_plan.git_source, change_mode="docs_only"
    )
    assert broken.to_dict() != expected.to_dict()


def test_cli_uses_override_and_writes_matrix(
    tmp_path: Path, config: CiConfig, repo_root: Path, monkeypatch
) -> None:
    output = tmp_path / "plan.json"
    matrix = tmp_path / "matrix.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(matrix))
    assert main([
        "plan",
        "--root", str(repo_root),
        "--ci-type", "pull_request",
        "--image-filter", "npu-a3-cann90",
        "--image-ref", f"npu-a3-cann90={REF}",
        "--output", str(output),
    ]) == 0
    loaded_output = load_planner_output(output)
    assert loaded_output.plan is not None
    npu_jobs = [
        job for job in loaded_output.plan.jobs
        if job.runtime.target == "npu-a3"
    ]
    assert npu_jobs
    assert all(
        job.runtime.image.image_id == "npu-a3-cann90" for job in npu_jobs
    )
    assert "cpu_job_count=0" in matrix.read_text(encoding="utf-8")
    assert "npu_job_count=2" in matrix.read_text(encoding="utf-8")
    assert "container_job_count=2" in matrix.read_text(encoding="utf-8")


def test_cli_resolves_container_images_inside_plan(
    tmp_path: Path, repo_root: Path, monkeypatch
) -> None:
    output = tmp_path / "plan.json"
    calls: list[str] = []

    def resolve(root, image_id):
        calls.append(image_id)
        return ResolvedImage(
            image_id=image_id,
            target="npu-a3",
            kind="container",
            ref=REF,
        )

    monkeypatch.setattr(producer_cli, "resolve_image", resolve)
    assert main([
        "plan",
        "--root", str(repo_root),
        "--ci-type", "pull_request",
        "--target-filter", "npu-a3",
        "--output", str(output),
    ]) == 0
    loaded_output = load_planner_output(output)
    assert loaded_output.plan is not None
    assert calls == ["npu-a3-cann90"]
    assert {job.runtime.image.ref for job in loaded_output.plan.jobs} == {REF}
