from __future__ import annotations

from pathlib import Path

import pytest

from ci import cli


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
    assert cli._parse_image_bindings([
        "npu-a3-cann90=registry/image@sha256:abc",
    ]) == {
        "npu-a3-cann90": "registry/image@sha256:abc",
    }


def test_invalid_image_binding_fails() -> None:
    with pytest.raises(ValueError, match="IMAGE_ID=DIGEST_REF"):
        cli._parse_image_bindings(["npu-a3-cann90"])
