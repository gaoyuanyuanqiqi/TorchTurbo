from __future__ import annotations

import json
from pathlib import Path

from ci.execution.producer.facts import (
    INTEGRATION_RUNNER_SCRIPT,
    INTEGRATION_SUITE_DIRECTORY,
    _collect_pytest_path_metadata,
    _collect_integration_facts,
    _collect_pytest_facts,
)


def _scan(tmp_path: Path, source: str):
    return _scan_path(
        tmp_path,
        "tests/unit_tests/ops/test_example.py",
        source,
    )


def _scan_path(tmp_path: Path, relative: str, source: str):
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    facts, errors = _collect_pytest_facts(tmp_path)
    return facts[0], errors


def test_path_classification_uses_unit_test_directories() -> None:
    cases = {
        "tests/unit_tests/test_plugins.py": (None, None, None),
        "tests/unit_tests/engine/test_example.py": ("engine", None, None),
        "tests/unit_tests/adapters/msswift/test_example.py": (
            "adapters", "msswift", None
        ),
        "tests/unit_tests/models/qwen3_5/test_example.py": (
            "models", None, "qwen3_5"
        ),
        "tests/unit_tests/models/modules/attention/test_example.py": (
            "models", None, "modules"
        ),
    }

    for path, expected in cases.items():
        assert _collect_pytest_path_metadata(path) == expected


def test_unmarked_test_defaults_to_cpu(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "def test_plain():\n    assert 1 + 1 == 2\n",
    )

    assert errors == []
    assert tuple(fact.ranks_by_device) == ("cpu",)
    assert fact.ranks_by_device == {"cpu": 1}


def test_explicit_multi_marker_sets_device_and_minimum_rank(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "import pytest\n\n@pytest.mark.multi_npu\n"
        "def test_npu():\n    pass\n",
    )

    assert errors == []
    assert tuple(fact.ranks_by_device) == ("npu",)
    assert fact.ranks_by_device == {"npu": 2}


def test_unmarked_cpu_multiprocess_rank_is_detected(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "def test_plain():\n    mp.spawn(worker, nprocs=4)\n",
    )

    assert errors == []
    assert tuple(fact.ranks_by_device) == ("cpu",)
    assert fact.ranks_by_device == {"cpu": 4}


def test_unused_helper_does_not_change_device_rank(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "def helper():\n"
        "    mp.spawn(worker, nprocs=8)\n\n"
        "def test_plain():\n"
        "    pass\n",
    )

    assert errors == []
    assert fact.ranks_by_device == {"cpu": 1}


def test_module_marker_list_sets_devices_and_ranks(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "import pytest\n\n"
        "pytestmark = [pytest.mark.cpu, pytest.mark.npu]\n\n"
        "def test_npu():\n    pass\n",
    )

    assert errors == []
    assert tuple(fact.ranks_by_device) == ("cpu", "npu")
    assert fact.ranks_by_device == {"cpu": 1, "npu": 1}


def test_parametrized_world_size_sets_rank(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "import pytest\n\n"
        "@pytest.mark.parametrize('world_size', [2, 4])\n"
        "def test_distributed(world_size):\n    pass\n",
    )

    assert errors == []
    assert tuple(fact.ranks_by_device) == ("cpu",)
    assert fact.ranks_by_device == {"cpu": 4}


def test_mixed_marked_and_unmarked_tests(tmp_path: Path) -> None:
    fact, errors = _scan(
        tmp_path,
        "import pytest\n\n"
        "def test_cpu():\n    pass\n\n"
        "@pytest.mark.multi_npu\n"
        "def test_npu():\n    pass\n",
    )

    assert errors == []
    assert tuple(fact.ranks_by_device) == ("cpu", "npu")
    assert fact.ranks_by_device == {"cpu": 1, "npu": 2}


def test_model_path_sets_directory_and_model_type_without_import(tmp_path: Path) -> None:
    fact, errors = _scan_path(
        tmp_path,
        "tests/unit_tests/models/qwen3_5/test_example.py",
        "def test_plain():\n    pass\n",
    )

    assert errors == []
    assert fact.directory == "models"
    assert fact.model_type == "qwen3_5"
    assert fact.framework is None


def test_engine_model_import_does_not_set_family(tmp_path: Path) -> None:
    fact, errors = _scan_path(
        tmp_path,
        "tests/unit_tests/engine/test_example.py",
        "from torchturbo.models.qwen3_5 import model\n\n"
        "def test_plain():\n    pass\n",
    )

    assert errors == []
    assert fact.directory == "engine"
    assert fact.model_type is None


def test_adapter_path_sets_framework_without_import(tmp_path: Path) -> None:
    swift, errors = _scan_path(
        tmp_path,
        "tests/unit_tests/adapters/msswift/test_example.py",
        "def test_plain():\n    pass\n",
    )

    assert errors == []
    assert swift.directory == "adapters"
    assert swift.framework == "msswift"


def test_adapter_path_takes_precedence_over_import(tmp_path: Path) -> None:
    fact, errors = _scan_path(
        tmp_path,
        "tests/unit_tests/adapters/msswift/test_example.py",
        "import llamafactory\n\n"
        "def test_plain():\n    pass\n",
    )

    assert errors == []
    assert fact.directory == "adapters"
    assert fact.framework == "msswift"


def test_model_import_does_not_set_framework(tmp_path: Path) -> None:
    fact, errors = _scan_path(
        tmp_path,
        "tests/unit_tests/models/qwen3_5/test_example.py",
        "from llamafactory.data import loader\n\n"
        "def test_plain():\n    pass\n",
    )

    assert errors == []
    assert fact.directory == "models"
    assert fact.framework is None


def _write_integration_fixture(root: Path, case_catalog: dict) -> None:
    suite = root / INTEGRATION_SUITE_DIRECTORY / "base_suite.py"
    suite.parent.mkdir(parents=True)
    suite.write_text("TEST_CASES = []\n", encoding="utf-8")
    runner = root / INTEGRATION_RUNNER_SCRIPT
    runner.parent.mkdir(parents=True)
    runner.write_text(
        f"print({json.dumps(case_catalog)!r})\n",
        encoding="utf-8",
    )


def test_missing_integration_runner_is_diagnostic(tmp_path: Path) -> None:
    suite = tmp_path / INTEGRATION_SUITE_DIRECTORY / "base_suite.py"
    suite.parent.mkdir(parents=True)
    suite.write_text("TEST_CASES = []\n", encoding="utf-8")

    facts, issues = _collect_integration_facts(tmp_path)

    assert facts == []
    assert len(issues) == 1
    assert "case catalog failed" in issues[0].message


def test_compare_false_does_not_require_golden(tmp_path: Path) -> None:
    _write_integration_fixture(tmp_path, {
        "schema_version": 1,
        "suite": "base_suite",
        "cases": [{
            "case_id": "case",
            "model_type": "tiny_model",
            "framework": "swift",
            "device": "cpu",
            "ranks": 1,
            "compare": False,
            "update_golden": False,
            "config": "config.yaml",
        }],
    })
    (tmp_path / "config.yaml").write_text("value: 1\n", encoding="utf-8")

    facts, issues = _collect_integration_facts(tmp_path)

    assert [issue.message for issue in issues] == [
        "CI integration cases must compare"
    ]
    assert [fact.case_id for fact in facts] == ["case"]


def test_compare_requires_existing_golden(tmp_path: Path) -> None:
    _write_integration_fixture(tmp_path, {
        "schema_version": 1,
        "suite": "base_suite",
        "cases": [{
            "case_id": "case",
            "model_type": "tiny_model",
            "framework": "swift",
            "device": "cpu",
            "ranks": 1,
            "compare": True,
            "update_golden": False,
            "config": "config.yaml",
            "golden": "golden.yaml",
        }],
    })

    _, issues = _collect_integration_facts(tmp_path)

    assert [issue.message for issue in issues] == ["golden file is missing"]
