from __future__ import annotations

from pathlib import Path

from scripts.ci import cli


def test_unified_cli_dispatches_classify(
    tmp_path: Path,
    capsys,
) -> None:
    changed = tmp_path / "changed.txt"
    changed.write_text("docs/design.md\nREADME.md\n", encoding="utf-8")

    assert cli.main(["classify", "--changed-files", str(changed)]) == 0
    assert capsys.readouterr().out.strip() == "docs_only"


def test_unified_cli_dispatches_plan(monkeypatch) -> None:
    from scripts.ci.execution.producer import cli as producer_cli

    observed: list[list[str]] = []
    monkeypatch.setattr(
        producer_cli,
        "main",
        lambda argv: observed.append(argv) or 7,
    )

    assert cli.main(["plan", "--ci-type", "nightly"]) == 7
    assert observed == [["--ci-type", "nightly"]]


def test_unified_cli_dispatches_image_subcommands(monkeypatch) -> None:
    from scripts.ci.image import cli as image_cli

    observed: list[list[str]] = []
    monkeypatch.setattr(
        image_cli,
        "main",
        lambda argv: observed.append(argv) or 9,
    )

    assert cli.main(["image", "build", "--image", "npu-a3-cann90"]) == 9
    assert observed == [["build", "--image", "npu-a3-cann90"]]
