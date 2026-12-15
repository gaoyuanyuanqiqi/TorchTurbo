from __future__ import annotations

from dataclasses import replace

import pytest

from ci.contracts.base import DiagnosticError
from ci.execution.producer.config import (
    CiConfig,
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
    assert config.runtime_images["npu-a3-cann90"].ref.startswith("test.invalid/npu-a3-cann90@sha256:")


def test_venv_definitions_use_adapter_requirement_files(config: CiConfig) -> None:
    assert set(config.venvs) == {
        "default",
        "llamafactory_v0",
        "msswift",
    }
    assert config.venvs["llamafactory_v0"].requirements == ["scripts/ci/config/envs/llamafactory_v0.txt"]
    assert config.venvs["msswift"].requirements == ["scripts/ci/config/envs/msswift.txt"]


def test_tests_declare_pytest_jobs_and_suite_settings(config: CiConfig) -> None:
    assert config.tests.pytest.timeout_minutes == 60
    integration = config.tests.integration
    assert integration.timeout_minutes == {
        "cpu": 40,
        "npu": 60,
        "gpu": 60,
    }
    assert [case.selector for case in integration.cases] == [
        "base_suite/bailing_v3/sft_16npu",
        "base_suite/qwen3_5_moe/sft_2npu",
        "base_suite/qwen3_5_moe/sft_2cpu",
    ]
    assert [(case.framework, case.device, case.ranks) for case in integration.cases] == [
        ("swift", "npu", 16),
        ("llamafactory", "npu", 2),
        ("swift", "cpu", 2),
    ]
    assert [(job.id, job.venv, job.ranks, job.paths) for job in config.tests.pytest.dirs["engine"]] == [
        ("pytest-engine", "default", 2, ["tests/unit_tests/engine"])
    ]
    assert [(job.id, job.venv, job.ranks, job.paths) for job in config.tests.pytest.dirs["adapters"]] == [
        (
            "pytest-adapters-llamafactory-v0",
            "llamafactory_v0",
            1,
            ["tests/unit_tests/adapters/llamafactory_v0"],
        ),
        (
            "pytest-adapters-msswift",
            "msswift",
            1,
            ["tests/unit_tests/adapters/msswift"],
        ),
    ]


def test_profiles_select_directories_and_cases(config: CiConfig) -> None:
    pr = config.profiles["pull_request"]
    assert pr[0].image == "cpu-default"
    assert pr[0].pytest_dirs is None
    assert pr[0].integration_cases == ["base_suite/qwen3_5_moe/sft_2cpu"]
    assert pr[1].image == "npu-a3-cann90"
    assert pr[1].pytest_dirs == ["engine", "adapters"]
    assert pr[1].integration_cases == ["base_suite/bailing_v3/sft_16npu", "base_suite/qwen3_5_moe/sft_2npu"]
    nightly = config.profiles["nightly"]
    assert [selection.image for selection in nightly] == ["npu-a3-cann90"]
    assert nightly[0].pytest_dirs == ["engine", "adapters"]
    assert nightly[0].integration_cases is None


def test_bind_image_refs_requires_known_images(config: CiConfig) -> None:
    with pytest.raises(DiagnosticError, match="no image definition"):
        bind_image_refs(config, {"missing": DIGEST_REF})


def test_bind_image_refs_requires_digest_for_containers(
    config: CiConfig,
) -> None:
    with pytest.raises(DiagnosticError, match="digest-pinned"):
        bind_image_refs(config, {"npu-a3-cann90": "registry.example/team/image:tag"})


def test_bind_image_refs_skips_unrequired_containers(config: CiConfig) -> None:
    npu = replace(config.runtime_images["npu-a3-cann90"], ref="")
    unbound = replace(
        config,
        runtime_images={**config.runtime_images, npu.image_id: npu},
    )

    bound = bind_image_refs(unbound, {}, required_ids=set())

    assert bound.runtime_images["npu-a3-cann90"].ref == ""
