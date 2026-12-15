from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _workflow_path(root: Path, name: str) -> Path:
    return root / ".github/workflows" / name


def _workflow(root: Path, name: str) -> dict[str, Any]:
    return yaml.safe_load(_workflow_path(root, name).read_text(encoding="utf-8"))


def _triggers(document: dict[str, Any]) -> dict[str, Any]:
    return document.get(True, document.get("on", {}))


def _run_text(document: dict[str, Any]) -> str:
    return "\n".join(
        step["run"]
        for job in document["jobs"].values()
        for step in job.get("steps", [])
        if "run" in step
    )


def test_v2_pr_entries_have_disjoint_triggers(repo_root: Path) -> None:
    code = _workflow(repo_root, "ci-pr.yml")
    image = _workflow(repo_root, "ci-image-pr.yml")
    image_trigger = _triggers(image)["pull_request_target"]

    assert _triggers(code)["pull_request"]["paths-ignore"] == ["docker/**/Dockerfile*"]
    assert "workflow_dispatch" not in _triggers(code)
    assert "pull_request" not in _triggers(image)
    assert image_trigger["paths"] == ["docker/**/Dockerfile*"]
    assert image_trigger["branches"] == [
        "main",
        "ci/pr-replay-baseline",
    ]
    assert image_trigger["types"] == [
        "opened",
        "synchronize",
        "reopened",
        "ready_for_review",
        "labeled",
    ]
    assert code["concurrency"]["group"] == (
        "ci-pr-${{ github.event.pull_request.number }}"
    )
    assert image["concurrency"]["group"] == (
        "ci-image-pr-${{ github.event.pull_request.number }}"
    )


def test_pr_target_checkouts_allow_fork_pull_request_refs(
    repo_root: Path,
) -> None:
    image_pr = _workflow(repo_root, "ci-image-pr.yml")
    dispatch_checkout = next(
        step
        for step in image_pr["jobs"]["dispatch"]["steps"]
        if step.get("uses") == "actions/checkout@v4"
    )
    assert dispatch_checkout["with"]["allow-unsafe-pr-checkout"] is True

    for name in ("ci-image-pipeline.yml", "ci-test-pipeline.yml"):
        document = _workflow(repo_root, name)
        for job in document["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses") != "actions/checkout@v4":
                    continue
                if "checkout_ref" not in str(step.get("with", {}).get("ref", "")):
                    continue
                assert step["with"]["allow-unsafe-pr-checkout"] == (
                    "${{ startsWith(inputs.checkout_ref, 'refs/pull/') }}"
                )


def test_ci_routes_the_actual_change_mode_and_reports_one_gate(
    repo_root: Path,
) -> None:
    document = _workflow(repo_root, "ci-pr.yml")
    jobs = document["jobs"]

    assert jobs["dispatch"]["outputs"]["change_mode"] == (
        "${{ steps.route.outputs.change_mode }}"
    )
    assert jobs["test-pipeline"]["if"] == (
        "needs.dispatch.outputs.change_mode == 'code'"
    )
    assert jobs["test-pipeline"]["with"] == {
        "ci_type": "${{ needs.dispatch.outputs.ci_type }}",
        "artifact_prefix": "ci",
    }
    assert jobs["ci-gate"]["name"] == "ci-gate"
    assert jobs["ci-gate"]["needs"] == ["dispatch", "test-pipeline"]
    assert jobs["ci-gate"]["if"] == "always()"
    gate_env = jobs["ci-gate"]["steps"][0]["env"]
    assert gate_env["CHANGE_MODE"] == "${{ needs.dispatch.outputs.change_mode }}"
    assert "skipped" in jobs["ci-gate"]["steps"][0]["run"]


def test_image_pr_owns_build_and_candidate_tests(
    repo_root: Path,
) -> None:
    document = _workflow(repo_root, "ci-image-pr.yml")
    jobs = document["jobs"]

    assert jobs["dispatch"]["outputs"]["test_targets"] == (
        "${{ steps.images.outputs.test_targets || '' }}"
    )
    assert "cpu-precheck" not in jobs
    assert jobs["image-build"]["needs"] == "dispatch"
    assert jobs["image-build"]["uses"] == ("./.github/workflows/ci-image-pipeline.yml")
    assert jobs["image-build"]["strategy"]["matrix"]["include"] == (
        "${{ fromJSON(needs.dispatch.outputs.image_jobs) }}"
    )
    assert jobs["candidate-tests"]["needs"] == ["dispatch", "image-build"]
    assert jobs["candidate-tests"]["uses"] == (
        "./.github/workflows/ci-test-pipeline.yml"
    )
    assert "strategy" not in jobs["candidate-tests"]
    assert jobs["candidate-tests"]["with"] == {
        "checkout_ref": "refs/pull/${{ github.event.pull_request.number }}/head",
        "target_filter": "${{ needs.dispatch.outputs.test_targets }}",
        "image_results_pattern": "ci-image-result-*",
        "artifact_prefix": "image-tests",
    }
    assert jobs["image-gate"]["name"] == "image-gate"
    assert jobs["image-gate"]["needs"] == [
        "approval",
        "dispatch",
        "image-build",
        "candidate-tests",
    ]
    gate_env = jobs["image-gate"]["steps"][0]["env"]
    assert gate_env["IMAGE_RESULT"] == "${{ needs.image-build.result }}"
    assert gate_env["CANDIDATE_RESULT"] == "${{ needs.candidate-tests.result }}"
    assert "CPU_RESULT" not in gate_env
    gate = jobs["image-gate"]["steps"][0]["run"]
    assert 'fail() { echo "::error::$*"; exit 1; }' in gate
    assert gate.index("APPROVAL_RESULT") < gate.index("IMAGE_COUNT")
    assert gate.index("DISPATCH_RESULT") < gate.index("IMAGE_COUNT")
    assert 'fail "candidate tests finished with result' in gate


def test_image_build_result_feeds_candidate_tests(repo_root: Path) -> None:
    pipeline = _workflow(repo_root, "ci-image-pipeline.yml")
    test_pipeline = _workflow(repo_root, "ci-test-pipeline.yml")

    assert set(pipeline["jobs"]) == {"build", "tests", "promote"}
    assert pipeline["jobs"]["build"]["outputs"]["image_id"] == (
        "${{ steps.image.outputs.image_id }}"
    )
    assert pipeline["jobs"]["build"]["outputs"]["digest"] == (
        "${{ steps.image.outputs.digest }}"
    )
    assert pipeline["jobs"]["build"]["outputs"]["built"] == (
        "${{ steps.image.outputs.built }}"
    )
    upload = next(
        step
        for step in pipeline["jobs"]["build"]["steps"]
        if step.get("name") == "Upload image result"
    )
    assert upload["with"]["name"] == (
        "ci-image-result-${{ steps.image.outputs.image_id }}"
    )
    assert upload["with"]["path"] == "${{ runner.temp }}/image-result.json"
    assert upload["with"]["if-no-files-found"] == "error"

    tests = pipeline["jobs"]["tests"]
    assert tests["needs"] == "build"
    assert tests["if"] == (
        "github.event_name == 'workflow_dispatch' && "
        "needs.build.outputs.built == 'true'"
    )
    assert tests["uses"] == "./.github/workflows/ci-test-pipeline.yml"
    assert tests["with"] == {
        "checkout_ref": "${{ inputs.checkout_ref }}",
        "image_filter": "${{ needs.build.outputs.image_id }}",
        "image_results_pattern": (
            "ci-image-result-${{ needs.build.outputs.image_id }}"
        ),
        "artifact_prefix": "image-${{ needs.build.outputs.image_id }}",
    }

    inputs = test_pipeline[True]["workflow_call"]["inputs"]
    assert "image_binding" not in inputs
    assert "image_results_pattern" in inputs
    assert "change_mode" not in inputs
    plan = test_pipeline["jobs"]["plan"]
    download = next(
        step for step in plan["steps"] if step.get("name") == "Download image results"
    )
    assert download["if"] == "${{ inputs.image_results_pattern != '' }}"
    assert download["with"]["pattern"] == "${{ inputs.image_results_pattern }}"
    generate = next(step for step in plan["steps"] if step.get("id") == "plan")
    assert "for result in" in generate["run"]
    assert "json.load" in generate["run"]
    assert 'args+=(--image-binding "$image_binding")' in generate["run"]


def test_image_pipeline_uses_only_the_image_runner_override(repo_root: Path) -> None:
    pipeline = _workflow(repo_root, "ci-image-pipeline.yml")
    image_pr = _workflow(repo_root, "ci-image-pr.yml")
    inputs = pipeline[True]["workflow_call"]["inputs"]
    manual = pipeline[True]["workflow_dispatch"]["inputs"]

    assert pipeline["jobs"]["build"]["runs-on"] == (
        "${{ vars.CI_IMAGE_RUNNER || 'ubuntu-22.04-arm' }}"
    )
    assert set(manual) == {"dockerfile", "force"}
    assert manual["dockerfile"]["required"] is True
    assert manual["force"]["default"] is False
    assert "runner" not in inputs
    assert "target" not in inputs
    assert inputs["force"]["default"] is False
    assert "use_cache" not in inputs
    assert pipeline["jobs"]["build"]["concurrency"]["group"] == (
        "ci-image-build-${{ inputs.image_id || inputs.dockerfile }}-"
        "${{ inputs.checkout_ref || github.sha }}"
    )
    candidate_with = image_pr["jobs"]["candidate-tests"]["with"]
    assert candidate_with["target_filter"] == (
        "${{ needs.dispatch.outputs.test_targets }}"
    )
    assert "image_filter" not in candidate_with
    assert "ci_type" not in candidate_with
    build = next(
        step
        for step in pipeline["jobs"]["build"]["steps"]
        if step.get("name") == "Build or reuse"
    )
    assert build["env"]["DOCKERFILE"] == "${{ inputs.dockerfile }}"
    assert build["env"]["MAX_JOBS"] == "${{ inputs.max_jobs || 'auto' }}"
    assert 'args+=(--dockerfile "$DOCKERFILE")' in build["run"]
    assert 'args+=(--image "$IMAGE_ID")' in build["run"]
    assert all(
        step.get("name") != "Promote manual image"
        for step in pipeline["jobs"]["build"]["steps"]
    )
    promote = pipeline["jobs"]["promote"]
    assert promote["needs"] == ["build", "tests"]
    assert "always()" in promote["if"]
    assert "github.event_name == 'workflow_dispatch'" in promote["if"]
    assert "needs.build.result == 'success'" in promote["if"]
    assert "needs.tests.result == 'success'" in promote["if"]
    assert "needs.tests.result == 'skipped'" in promote["if"]
    assert promote["uses"] == "./.github/workflows/ci-image-promote.yml"
    assert promote["with"] == {
        "image_id": "${{ needs.build.outputs.image_id }}",
        "digest": "${{ needs.build.outputs.digest }}",
    }
    assert promote["secrets"] == {
        "SWR_USERNAME": "${{ secrets.SWR_USERNAME }}",
        "SWR_PASSWORD": "${{ secrets.SWR_PASSWORD }}",
    }
    checkouts = [
        step
        for step in pipeline["jobs"]["build"]["steps"]
        if step.get("uses") == "actions/checkout@v4"
    ]
    assert len(checkouts) == 1
    assert checkouts[0]["with"]["ref"] == ("${{ inputs.checkout_ref || github.sha }}")
    assert "args+=(--force)" in build["run"]


def test_image_promote_is_a_lightweight_manual_workflow(repo_root: Path) -> None:
    document = _workflow(repo_root, "ci-image-promote.yml")
    triggers = _triggers(document)
    trigger = triggers["workflow_dispatch"]
    runs = _run_text(document)

    assert set(trigger["inputs"]) == {"image_id", "digest"}
    assert set(triggers["workflow_call"]["inputs"]) == {"image_id", "digest"}
    assert "python3 -m ci image promote" in runs
    assert "python3 -m ci image build" not in runs
    assert document["jobs"]["promote"]["timeout-minutes"] == 15


def test_test_pipeline_uses_only_the_unified_cli(repo_root: Path) -> None:
    runs = _run_text(_workflow(repo_root, "ci-test-pipeline.yml"))

    assert "python3 -m ci plan" in runs
    assert "python3 -m ci execute" in runs
    assert "python3 -m ci gate" in runs
    assert "ci.execution.producer.cli" not in runs
    assert "ci.execution.consumer.executor" not in runs
    assert "ci.execution.finalization.gate" not in runs


def test_ci_pipeline_does_not_install_uv(repo_root: Path) -> None:
    document = _workflow(repo_root, "ci-test-pipeline.yml")
    steps = document["jobs"]["accelerator"]["steps"]
    requirements = (repo_root / "scripts/ci/config/requirements-ci.txt").read_text(
        encoding="utf-8"
    )

    assert all(step.get("name") != "Install uv" for step in steps)
    assert all("uv" not in step.get("run", "") for step in steps)
    assert not any(line.strip().startswith("uv") for line in requirements.splitlines())


def test_accelerator_adds_ci_tooling_to_pythonpath(repo_root: Path) -> None:
    steps = _workflow(repo_root, "ci-test-pipeline.yml")["jobs"]["accelerator"]["steps"]
    execute = next(step for step in steps if step.get("name") == "Execute")

    assert (
        'export PYTHONPATH="$GITHUB_WORKSPACE/scripts${PYTHONPATH:+:$PYTHONPATH}"'
        in execute["run"]
    )


def test_image_workflows_use_the_unified_cli(repo_root: Path) -> None:
    runs = "\n".join(
        _run_text(_workflow(repo_root, name))
        for name in (
            "ci-image-pr.yml",
            "ci-image-pipeline.yml",
            "ci-nightly.yml",
        )
    )

    assert "python3 -m ci classify" in runs
    assert "python3 -m ci image plan" in runs
    assert "python3 -m ci image build" in runs
    assert "ci.tools.changed_files" not in runs
    assert "ci.image.cli" not in runs


def test_ci_checks_preserve_the_original_title_and_ruff_behavior(
    repo_root: Path,
) -> None:
    document = _workflow(repo_root, "ci-checks-pr.yml")
    triggers = _triggers(document)
    title = document["jobs"]["check-title"]
    ruff_job = document["jobs"]["ruff"]
    steps = ruff_job["steps"]
    checkout = next(step for step in steps if step.get("uses") == "actions/checkout@v4")
    collect = next(step for step in steps if step.get("id") == "changed")
    run = next(
        step for step in steps if step.get("name") == "Run ruff lint and format check"
    )

    assert triggers["pull_request"]["types"] == [
        "opened",
        "edited",
        "reopened",
        "synchronize",
    ]
    assert triggers["push"]["branches"] == ["main"]
    assert "workflow_dispatch" in triggers
    assert title["if"] == "github.event_name == 'pull_request'"
    assert title["runs-on"] == "ubuntu-latest"
    title_script = title["steps"][0]["with"]["script"]
    assert "allowedTypes" in title_script
    assert "'fix', 'feat', 'docs', 'style', 'refactor', 'enhance'" in title_script
    assert ruff_job["if"] == (
        "github.event_name != 'pull_request' || github.event.action != 'edited'"
    )
    assert ruff_job["runs-on"] == "ubuntu-latest"
    assert "ref" not in checkout["with"]
    assert "--diff-filter=ACM" in collect["run"]
    assert (
        'range=("${{ github.event.pull_request.base.sha }}" "${{ github.sha }}")'
        in collect["run"]
    )
    assert 'echo "$FILES" | xargs ruff check' in run["run"]
    assert 'echo "$FILES" | xargs ruff format --check' in run["run"]
