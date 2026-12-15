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
    assert cli._parse_image_bindings([
        "npu-a3-cann90=registry/image@sha256:abc",
    ]) == {
        "npu-a3-cann90": "registry/image@sha256:abc",
    }


def test_invalid_image_binding_fails() -> None:
    with pytest.raises(DiagnosticError, match="IMAGE_ID=DIGEST_REF") as error:
        cli._parse_image_bindings(["npu-a3-cann90"])
    assert error.value.issues[0].code == "invalid-image-binding"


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
    assert payload["errors"] == [{
        "code": "plan-failed",
        "location": "plan",
        "message": "internal boom",
    }]
