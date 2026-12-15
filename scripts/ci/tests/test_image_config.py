from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ci import cli
from ci.contracts.base import DiagnosticError
from ci.execution.producer.config import load_config
from ci.image.changed_images import select_changed_images
from ci.image.image_config import (
    ImageError,
    RuntimeImage,
    split_reference,
)


def _config() -> dict:
    return {
        "platforms": {
            "cpu": {
                "device": "cpu",
                "runner": {
                    "capacities": [8],
                    "label": "cpu",
                },
                "images": {
                    "cpu-default": {
                        "kind": "host",
                    },
                },
            },
            "npu-a3": {
                "device": "npu",
                "runner": {
                    "capacities": [2],
                    "label": "npu",
                },
                "images": {
                    "npu-a3-cann90": {
                        "kind": "container",
                        "build": {
                            "dockerfile": "docker/npu/Dockerfile_aarch64",
                            "platform": "linux/arm64",
                            "ci_build_args": {
                                "GIT_HTTP_USER_AGENT": "git/2.56.1",
                            },
                        },
                        "publish": {
                            "ref": "registry.example/team/image:cann9.0.0-a3-base",
                        },
                    },
                },
            },
        },
        "venvs": {
            "default": {
                "requirements": [],
            },
        },
        "tests": {
            "pytest": {"timeout_minutes": 40},
            "integration": {"timeout_minutes": {"cpu": 40}},
        },
        "profiles": {
            "pull_request": [
                {
                    "image": "npu-a3-cann90",
                    "pytest_dirs": [],
                    "integration_cases": [],
                }
            ],
            "nightly": [
                {
                    "image": "npu-a3-cann90",
                    "pytest_dirs": [],
                    "integration_cases": [],
                }
            ],
        },
    }


def _write_repo(root: Path) -> Path:
    config = root / "scripts/ci/config/ci_config.yml"
    config.parent.mkdir(parents=True)
    config.write_text(
        yaml.safe_dump(_config(), sort_keys=False),
        encoding="utf-8",
    )
    context = root / "docker/npu"
    context.mkdir(parents=True)
    (context / "Dockerfile_aarch64").write_text("FROM base:one\n", encoding="utf-8")
    return config


def test_runtime_images_expose_host_and_unresolved_container(tmp_path: Path) -> None:
    _write_repo(tmp_path)

    runtime = load_config(tmp_path).runtime_images

    assert runtime["cpu-default"] == RuntimeImage(
        image_id="cpu-default",
        target="cpu",
        kind="host",
        ref="",
    )
    assert runtime["npu-a3-cann90"] == RuntimeImage(
        image_id="npu-a3-cann90",
        target="npu-a3",
        kind="container",
    )


def test_build_hash_tracks_only_dockerfile_and_platform(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    first = load_config(tmp_path).image_specs["npu-a3-cann90"]

    (tmp_path / "docker/npu/setup.sh").write_text("echo ignored\n", encoding="utf-8")
    assert load_config(tmp_path).image_specs["npu-a3-cann90"].content_hash == first.content_hash

    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    image = document["platforms"]["npu-a3"]["images"]["npu-a3-cann90"]
    image["build"]["ci_build_args"]["PIP_INDEX_URL"] = "https://example.invalid"
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    assert load_config(tmp_path).image_specs["npu-a3-cann90"].content_hash == first.content_hash

    image["build"]["platform"] = "linux/amd64"
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    platform_change = load_config(tmp_path).image_specs["npu-a3-cann90"]
    assert platform_change.content_hash != first.content_hash

    (tmp_path / "docker/npu/Dockerfile_aarch64").write_text("FROM base:two\n", encoding="utf-8")
    assert load_config(tmp_path).image_specs["npu-a3-cann90"].content_hash != (platform_change.content_hash)


def test_build_hash_is_a_full_sha256_and_context_is_derived(tmp_path: Path) -> None:
    _write_repo(tmp_path)
    spec = load_config(tmp_path).image_specs["npu-a3-cann90"]

    assert spec.content_hash.startswith("sha256:")
    assert len(spec.content_hash) == len("sha256:") + 64
    assert spec.context == "docker/npu"
    assert spec.content_tag.startswith("cann9.0.0-a3-")
    assert spec.content_ref.startswith("registry.example/team/image:cann9.0.0-a3-")


def test_publish_alias_does_not_change_the_build_hash(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    first = load_config(tmp_path).image_specs["npu-a3-cann90"]
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["platforms"]["npu-a3"]["images"]["npu-a3-cann90"]["publish"]["ref"] = (
        "registry.example/team/image:cann9.0.0-a3-next"
    )
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    changed = load_config(tmp_path).image_specs["npu-a3-cann90"]
    assert changed.content_hash == first.content_hash
    assert changed.content_ref != first.content_ref


def test_one_dockerfile_cannot_map_to_two_images(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["platforms"]["npu-a3"]["images"]["npu-a3-cann92"] = {
        "kind": "container",
        "build": {
            "dockerfile": "docker/npu/Dockerfile_aarch64",
            "platform": "linux/arm64",
        },
        "publish": {
            "ref": "registry.example/team/image:cann9.2.0-a3-base",
        },
    }
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(DiagnosticError, match="maps to both"):
        load_config(tmp_path)


def test_duplicate_image_id_is_rejected(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["platforms"]["cpu"]["images"]["npu-a3-cann90"] = {"kind": "host"}
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(DiagnosticError, match="duplicate image ID"):
        load_config(tmp_path)


def test_image_specs_do_not_contain_unknown_id(tmp_path: Path) -> None:
    _write_repo(tmp_path)

    assert "missing" not in load_config(tmp_path).image_specs


def test_dockerfile_must_stay_under_the_image_trigger_root(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["platforms"]["npu-a3"]["images"]["npu-a3-cann90"]["build"]["dockerfile"] = "scripts/Dockerfile_bad"
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(DiagnosticError, match="docker/\\*\\*/Dockerfile"):
        load_config(tmp_path)


def test_unknown_container_recipe_fields_are_ignored(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["platforms"]["npu-a3"]["images"]["npu-a3-cann90"]["build"]["context"] = "docker/npu"
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    spec = load_config(tmp_path).image_specs["npu-a3-cann90"]

    assert spec.context == "docker/npu"


def test_changed_image_selection_and_cli_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_repo(tmp_path)
    dockerfile = "docker/npu/Dockerfile_aarch64"
    specs = select_changed_images(
        load_config(tmp_path).image_specs.values(),
        changed_files=[dockerfile],
    )
    assert [spec.image_id for spec in specs] == ["npu-a3-cann90"]

    changed = tmp_path / "changed.txt"
    changed.write_text(f"{dockerfile}\n", encoding="utf-8")
    output = tmp_path / "matrix.json"
    github_output = tmp_path / "github-output"
    monkeypatch.setattr(cli, "repository_root", lambda: tmp_path)
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    assert (
        cli.main(
            [
                "image",
                "plan",
                "--changed-files",
                str(changed),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    matrix = output.read_text(encoding="utf-8")
    assert '"image_id": "npu-a3-cann90"' in matrix
    assert '"target"' not in matrix
    evidence = github_output.read_text(encoding="utf-8")
    assert "image_count=1" in evidence
    assert "change_scope=image_only" in evidence

    changed.write_text(f"{dockerfile}\ncli.py\n", encoding="utf-8")
    assert (
        cli.main(
            [
                "image",
                "plan",
                "--changed-files",
                str(changed),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert "change_scope=image_with_code" in github_output.read_text(encoding="utf-8")


def test_split_reference_supports_registry_ports() -> None:
    assert split_reference("registry.example:5000/team/image:tag") == (
        "registry.example:5000/team/image",
        "tag",
    )
    with pytest.raises(ImageError, match="explicit tag"):
        split_reference("registry.example/team/image")


def test_profile_rejects_unknown_integration_case(tmp_path: Path) -> None:
    config = _write_repo(tmp_path)
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["profiles"]["pull_request"][0]["integration_cases"] = ["missing/case"]
    config.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(DiagnosticError, match="unknown integration case"):
        load_config(tmp_path)
