from __future__ import annotations

import sys
from pathlib import Path

from ci.contracts.planner_contract import VenvSpec
from ci.execution.consumer.runtime import venv_manager


class RecordingManager(venv_manager.VenvManager):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.commands: list[list[str]] = []

    def _run(
        self,
        command: list[str],
        cwd: Path,
        environment: dict[str, str],
    ) -> None:
        self.commands.append(command)
        if command[:3] == [sys.executable, "-m", "venv"]:
            Path(command[-1]).mkdir(parents=True)

    def _constraints(
        self,
        venv: venv_manager.Venv,
        environment: dict[str, str],
    ) -> str:
        return "torch==2.10.0\n"


def _spec(name: str = "default") -> VenvSpec:
    return VenvSpec(
        name=name,
        requirements=("requirements.txt",),
        overrides=("datasets==5.0.1",),
    )


def test_cpu_venv_uses_isolated_pip_environment(tmp_path: Path) -> None:
    target = tmp_path / "venvs" / "default"
    target.mkdir(parents=True)
    (target / "stale").write_text("old", encoding="utf-8")
    manager = RecordingManager(
        tmp_path,
        tmp_path / "venvs",
        "cpu",
        tmp_path / "turbo.log",
        _spec(),
    )

    venv = manager.ensure()

    assert venv.path == target
    assert not (target / "stale").exists()
    assert manager.commands[0][:3] == [sys.executable, "-m", "venv"]
    assert "--system-site-packages" not in manager.commands[0]
    pip_commands = [
        command
        for command in manager.commands
        if command[1:5] == ["-m", "pip", "install", "--disable-pip-version-check"]
    ]
    assert pip_commands
    assert all(command.count("install") == 1 for command in pip_commands)
    assert all("--no-cache-dir" not in command for command in pip_commands)
    assert any(
        f"torch=={venv_manager.CPU_TORCH_VERSION}" in command
        for command in pip_commands
    )


def test_npu_venv_uses_pip_and_keeps_system_packages(tmp_path: Path) -> None:
    manager = RecordingManager(
        tmp_path,
        tmp_path / "venvs",
        "npu",
        tmp_path / "turbo.log",
        _spec("msswift"),
    )

    manager.ensure()

    assert manager.commands[0][:3] == [sys.executable, "-m", "venv"]
    assert "--system-site-packages" in manager.commands[0]
    assert not any(
        f"torch=={venv_manager.CPU_TORCH_VERSION}" in command
        for command in manager.commands
    )
