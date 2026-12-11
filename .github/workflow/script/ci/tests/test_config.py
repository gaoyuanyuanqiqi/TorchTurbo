from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ci.contracts.image_contract import IMAGE_KINDS
from ci.execution.producer.config import (
    CiConfig,
    CiConfigError,
    ConfigReader,
    ImageConfig,
    bind_image_refs,
)

DIGEST_REF = "registry.example/team/image@sha256:" + "a" * 64


def test_config_models_current_yaml(config: CiConfig) -> None:
    assert config.platforms["cpu"].device == "cpu"
    assert config.platforms["npu-a3"].device == "npu"
    assert set(config.runtime_images) == {"cpu-default", "npu-a3-cann90"}


def test_runtime_images_use_target_variant_ids(config: CiConfig) -> None:
    assert config.runtime_images["cpu-default"].target == "cpu"
    assert config.runtime_images["cpu-default"].kind == "host"
    assert config.runtime_images["npu-a3-cann90"].target == "npu-a3"
    assert config.runtime_images["npu-a3-cann90"].kind == "container"
    assert config.runtime_images["npu-a3-cann90"].ref.startswith(
        "test.invalid/npu-a3-cann90@sha256:"
    )


def test_venv_definitions_use_adapter_requirement_files(config: CiConfig) -> None:
    assert set(config.venvs) == {
        "default",
        "qwen4_exp",
        "llamafactory_v0",
        "msswift",
        "qwen4_exp_msswift",
    }
    assert config.venvs["llamafactory_v0"].requirements == [
        ".github/workflow/script/ci/config/envs/llamafactory_v0.txt"
    ]
    assert config.venvs["msswift"].requirements == [
        ".github/workflow/script/ci/config/envs/msswift.txt"
    ]
    assert config.venvs["qwen4_exp_msswift"].requirements == [
        ".github/workflow/script/ci/config/envs/msswift.txt"
    ]


def test_tests_only_declare_timeouts_and_exceptions(config: CiConfig) -> None:
    assert config.tests.pytest.timeout_minutes == {
        "cpu": 40,
        "npu": 60,
        "gpu": 60,
    }
    assert config.tests.integration.timeout_minutes == {
        "cpu": 40,
        "npu": 60,
        "gpu": 60,
    }
    assert config.tests.pytest.overrides[
        "tests/unit_tests/models/bailing_moe_v3_vl/test_lf_image_parity.py"
    ].venv == "llamafactory_v0"
    assert config.tests.integration.overrides == {}


def test_profiles_select_directories_and_cases(config: CiConfig) -> None:
    pr = config.profiles["pull_request"]
    assert pr[0].image == "cpu-default"
    assert pr[0].pytest_dirs == ["engine", "adapters"]
    assert pr[0].integration_cases == [
        "base_suite/qwen3_5_moe/sft_2cpu"
    ]
    assert pr[1].image == "npu-a3-cann90"
    assert pr[1].pytest_dirs == ["engine"]
    assert pr[1].integration_cases == [
        "base_suite/qwen3_5_moe/sft_2npu"
    ]
    assert all(
        selection.pytest_dirs == ["all"]
        and selection.integration_cases == ["all"]
        for selection in config.profiles["nightly"]
    )


def test_bind_image_refs_requires_known_images(config: CiConfig) -> None:
    with pytest.raises(CiConfigError, match="no image definition"):
        bind_image_refs(config, {"missing": DIGEST_REF})


def test_bind_image_refs_requires_digest_for_containers(
    config: CiConfig,
) -> None:
    with pytest.raises(CiConfigError, match="digest-pinned"):
        bind_image_refs(config, {
            "npu-a3-cann90": "registry.example/team/image:tag"
        })


def test_bind_image_refs_skips_unrequired_containers(config: CiConfig) -> None:
    npu = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={**config.runtime_images, npu.image_id: npu},
    )

    bound = bind_image_refs(unbound, {}, required_ids=set())

    assert bound.runtime_images["npu-a3-cann90"].ref == ""


def test_runtime_images_reject_unknown_kind(config: CiConfig) -> None:
    platform = replace(
        config.platforms["cpu"],
        images={"default": ImageConfig(kind="unknown")},
    )
    candidate = replace(
        config,
        platforms={**config.platforms, "cpu": platform},
        runtime_images={},
    )
    reader = ConfigReader(Path("."))

    reader._runtime_images(candidate)

    assert sorted(IMAGE_KINDS) == ["container", "host"]
    assert any(
        issue.location == "platforms.cpu.images.default.kind"
        for issue in reader.issues
    )
