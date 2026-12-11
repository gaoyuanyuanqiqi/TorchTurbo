from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
CI_SCRIPT_ROOT = ROOT / ".github/workflow/script"
if str(CI_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(CI_SCRIPT_ROOT))

from ci.contracts.base import GitSource  # noqa: E402
from ci.execution.producer.config import (  # noqa: E402
    CiConfig,
    ProfileSelection,
    bind_image_refs,
    load_config,
)
from ci.execution.producer.facts import (  # noqa: E402
    CiFacts,
    load_facts,
)
from ci.execution.producer.planner import (  # noqa: E402
    PlanOptions,
    _profile,
    build_plan,
    resolve_git_source,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def config() -> CiConfig:
    unbound = load_config(ROOT)
    bindings = {
        name: f"test.invalid/{name}@sha256:{hashlib.sha256(name.encode()).hexdigest()}"
        for name, image in unbound.runtime_images.items()
        if image.kind == "container"
    }
    return bind_image_refs(unbound, bindings)


@pytest.fixture(scope="session")
def facts() -> CiFacts:
    return load_facts(ROOT)


@pytest.fixture(scope="session")
def source(repo_root: Path) -> GitSource:
    return resolve_git_source(
        repo_root,
        repository="example/torchturbo",
        ref="refs/pull/123/head",
        sha="0123456789abcdef0123456789abcdef01234567",
    )


@pytest.fixture(scope="session")
def pr_profile(config: CiConfig) -> list[ProfileSelection]:
    return _profile(config, "pull_request")


@pytest.fixture(scope="session")
def nightly_profile(config: CiConfig) -> list[ProfileSelection]:
    return _profile(config, "nightly")


@pytest.fixture(scope="session")
def pr_plan(config: CiConfig, facts: CiFacts, source: GitSource):
    return build_plan(
        config, facts, PlanOptions(ci_type="pull_request", git_source=source)
    )


@pytest.fixture(scope="session")
def nightly_plan(config: CiConfig, facts: CiFacts, source: GitSource):
    return build_plan(
        config, facts, PlanOptions(ci_type="nightly", git_source=source)
    )
