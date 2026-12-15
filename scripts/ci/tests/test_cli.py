from __future__ import annotations

import json
from pathlib import Path

import pytest
from ci import cli
from ci.contracts.base import DiagnosticError


def test_unified_cli_dispatches_classify(
    tmp_path: Path,
    capsys,
) -> None:
    changed = tmp_path / "changed.txt"
    changed.write_text("docs/design.md\nREADME.md\n", encoding="utf-8")

    assert cli.main(["classify", "--changed-files", str(changed)]) == 0
    assert capsys.readouterr().out.strip() == "docs_only"


def test_unified_cli_help_lists_commands(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "classify" in output
    assert "image" in output


def test_image_bindings_parse_as_id_to_digest_ref() -> None:
    assert cli._parse_image_bindings(
        [
            "npu-a3-cann90=registry/image@sha256:abc",
        ]
    ) == {
        "npu-a3-cann90": "registry/image@sha256:abc",
    }


def test_invalid_image_binding_fails() -> None:
    with pytest.raises(DiagnosticError, match="IMAGE_ID=DIGEST_REF") as error:
        cli._parse_image_bindings(["npu-a3-cann90"])
    assert error.value.issues[0].code == "invalid-image-binding"


def test_image_build_resolves_dockerfile_selector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    from ci.contracts.image_contract import ImageBuildResult, ResolvedImage
    from ci.execution.producer.config import load_config
    from ci.image import build_image

    spec = load_config(Path(__file__).resolve().parents[3]).image_specs["npu-a3-cann90"]
    image = ResolvedImage(
        spec.image_id,
        spec.target,
        "container",
        f"{spec.repository}@sha256:{'a' * 64}",
    )
    result = ImageBuildResult(image, spec.content_hash, built=False)
    selected = []

    def reuse(selected_spec, root, **kwargs):
        selected.append(selected_spec)
        return result

    monkeypatch.setattr(build_image, "get_or_build_image", reuse)
    github_output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))

    assert (
        cli.main(
            [
                "image",
                "build",
                "--dockerfile",
                "./docker/npu/Dockerfile_aarch64",
                "--output",
                str(tmp_path / "image-result.json"),
            ]
        )
        == 0
    )
    assert selected[0].image_id == "npu-a3-cann90"
    assert "image_id=npu-a3-cann90" in github_output.read_text(encoding="utf-8")

    assert (
        cli.main(
            [
                "image",
                "build",
                "--dockerfile",
                "docker/npu/missing",
            ]
        )
        == 2
    )
    assert "unknown Dockerfile" in capsys.readouterr().err


def test_image_promote_resolves_content_tag_and_supports_dry_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    from ci.contracts.image_contract import ImageBuildResult, ResolvedImage
    from ci.image import build_image

    digest = "sha256:" + "a" * 64
    image = ResolvedImage(
        "npu-a3-cann90",
        "npu-a3",
        "container",
        f"registry.example/team/image@{digest}",
    )
    result = ImageBuildResult(
        image,
        "sha256:" + "b" * 64,
        built=False,
        alias="cann9.0.0-a3-base",
    )
    promoted = []

    monkeypatch.setattr(cli, "repository_root", lambda: Path(__file__).parents[3])
    monkeypatch.setattr(build_image, "resolve_image", lambda spec: image)
    monkeypatch.setattr(
        build_image,
        "promote_image",
        lambda spec, digest: promoted.append((spec.image_id, digest)) or result,
    )

    assert (
        cli.main(
            [
                "image",
                "promote",
                "--image",
                "npu-a3-cann90",
                "--dry-run",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == digest
    assert promoted == []

    assert cli.main(["image", "promote", "--image", "npu-a3-cann90"]) == 0
    assert promoted == [("npu-a3-cann90", digest)]


def test_image_promote_fails_when_content_tag_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    from ci.image import build_image

    def fail(spec):
        raise build_image.RegistryError("content image is missing")

    monkeypatch.setattr(cli, "repository_root", lambda: Path(__file__).parents[3])
    monkeypatch.setattr(build_image, "resolve_image", fail)

    assert (
        cli.main(
            [
                "image",
                "promote",
                "--image",
                "npu-a3-cann90",
                "--dry-run",
            ]
        )
        == 2
    )
    assert "content image is missing" in capsys.readouterr().err


def test_plan_cli_reports_internal_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    from ci.execution.producer import planner

    def fail(*args, **kwargs):
        raise RuntimeError("internal boom")

    monkeypatch.setattr(planner, "_build_jobs", fail)
    output = tmp_path / "plan.json"

    assert cli.main(["plan", "--output", str(output)]) == 1
    assert "::error::internal boom" in capsys.readouterr().err
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["plan"] is None
    assert payload["errors"] == [
        {
            "code": "plan-failed",
            "location": "plan",
            "message": "internal boom",
        }
    ]
