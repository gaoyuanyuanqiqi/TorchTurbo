"""Unified command-line interface for TorchTurbo CI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from . import repository_root
from .contracts.base import PROFILE_NAMES, Diagnostic, GitSource
from .contracts.planner_contract import CHANGE_MODES
from .tools.cli import (
    append_github_output,
    read_lines,
    write_json_output,
)
from .tools.json_io import canonical_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m ci",
        description=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    classify = commands.add_parser("classify", help="Classify changed files.")
    classify.add_argument("--changed-files", default="-")

    plan = commands.add_parser("plan", help="Build an execution plan.")
    plan.add_argument("--change-mode", choices=CHANGE_MODES, default="code")
    plan.add_argument("--ci-type", choices=PROFILE_NAMES, default="pull_request")
    plan.add_argument("--image-binding", action="append", default=[], metavar="IMAGE_ID=DIGEST_REF")
    plan.add_argument("--image-filter", default="")
    plan.add_argument("--target-filter", default="")
    _common(plan)

    commands.add_parser("execute", help="Execute one planned job.", add_help=False)
    commands.add_parser("gate", help="Evaluate a plan and its job results.", add_help=False)

    image = commands.add_parser("image", help="Manage runtime images.")
    image_commands = image.add_subparsers(dest="image_command", required=True)
    image_plan = image_commands.add_parser("plan", help="Select changed images.")
    image_plan.add_argument("--changed-files", required=True)
    _common(image_plan)

    image_build = image_commands.add_parser("build", help="Build or reuse an image.")
    image_build.add_argument("--image", required=True)
    image_build.add_argument("--max-jobs", default="auto")
    image_build.add_argument("--no-cache", action="store_true")
    _common(image_build)
    return parser


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", default="")


def _diagnostics(issues: Iterable[Diagnostic]) -> None:
    for issue in issues:
        print(f"{issue.location}: {issue.message}", file=sys.stderr)


def _resolve_git_source(root: Path) -> GitSource:
    from .execution.producer.planner import resolve_git_source

    return resolve_git_source(
        root,
        repository=os.environ.get("GITHUB_REPOSITORY", ""),
        ref=os.environ.get("CI_SOURCE_REF") or os.environ.get("GITHUB_REF", ""),
        sha=os.environ.get("CI_SOURCE_SHA", ""),
    )


def _parse_image_bindings(values: list[str]) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for value in values:
        image_id, separator, digest_ref = value.partition("=")
        if not separator or not image_id or not digest_ref:
            raise ValueError(
                f"bad --image-binding {value!r}; expected IMAGE_ID=DIGEST_REF"
            )
        bindings[image_id] = digest_ref
    return bindings


def _run_classify(args: argparse.Namespace) -> int:
    from .tools.changed_files import classify_changes

    try:
        paths = read_lines(args.changed_files)
    except OSError as exc:
        print(f"cannot read changed-file list: {exc}", file=sys.stderr)
        return 2
    print(classify_changes(paths).value)
    return 0


def _run_plan(args: argparse.Namespace) -> int:
    from .execution.producer.config import CiConfigError, bind_image_refs, load_config
    from .execution.producer.facts import FactsError, load_facts
    from .execution.producer.matrix import github_outputs
    from .execution.producer.planner import (
        PlanError,
        PlanOptions,
        _required_container_images,
        build_planner_output,
        planner_output_for,
    )
    from .image.build_image import resolve_image
    from .image.image_config import ImageError
    from .image.registry import RegistryError

    root = repository_root()
    try:
        options = PlanOptions(
            ci_type=args.ci_type,
            git_source=_resolve_git_source(root),
            change_mode=args.change_mode,
            image_filter=args.image_filter,
            target_filter=args.target_filter,
            image_bindings=_parse_image_bindings(args.image_binding),
        )
        config = load_config(root)
        facts = load_facts(root)

        required_ids: set[str] = set()
        if args.change_mode == "code":
            required_ids = set(_required_container_images(config, options))
            bindings = dict(options.image_bindings)
            for image_id in required_ids:
                if image_id not in bindings:
                    bindings[image_id] = resolve_image(root, image_id).ref
            options = replace(options, image_bindings=bindings)
        config = bind_image_refs(config, dict(options.image_bindings), required_ids)
        output = planner_output_for(config, facts, options)
    except (CiConfigError, FactsError, PlanError, ImageError, RegistryError, ValueError) as exc:
        issues = exc.issues if hasattr(exc, "issues") else [
            Diagnostic(code="invalid-cli", location="plan", message=str(exc))
        ]
        output = build_planner_output(errors=issues)
        write_json_output(args.output, output.to_dict(), emit_stdout=False)
        _diagnostics(output.errors)
        return 1
    write_json_output(args.output, output.to_dict(), emit_stdout=False)
    if output.status != "ready" or output.plan is None:
        _diagnostics(output.errors)
        return 1
    append_github_output(github_outputs(output.plan, config))
    if not args.output and not os.environ.get("GITHUB_OUTPUT"):
        print(canonical_json(output.plan.to_dict()))
    return 0


def _run_image_plan(args: argparse.Namespace) -> int:
    from .image.select_images import select_images

    changed = read_lines(args.changed_files)
    specs = select_images(
        repository_root(),
        changed_files=changed,
    )
    matrix = {"include": [{"image_id": spec.image_id, "target": spec.target}
                          for spec in specs]}
    write_json_output(args.output, matrix)
    append_github_output({
        "image_jobs": json.dumps(matrix, separators=(",", ":")),
        "image_count": len(specs),
        "images": ",".join(spec.image_id for spec in specs),
    })
    return 0


def _run_image_build(args: argparse.Namespace) -> int:
    from .image.build_image import get_or_build_image

    result = get_or_build_image(
        repository_root(),
        args.image,
        use_cache=not args.no_cache,
        jobs=args.max_jobs,
    )
    image = result.image
    write_json_output(args.output, result.to_dict())
    append_github_output({
        "ref": image.ref,
        "digest": image.digest,
        "built": str(result.built).lower(),
        "cache_hit": str(not result.built).lower(),
        "elapsed_seconds": result.elapsed_seconds,
        "image_id": image.image_id,
        "content_hash": result.content_hash,
    })
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch one CI command."""
    args, rest = _parser().parse_known_args(argv)
    if args.command == "classify":
        return _run_classify(args)
    if args.command == "plan":
        return _run_plan(args)
    if args.command == "execute":
        from .execution.consumer.executor import main as execute
        return execute(rest)
    if args.command == "gate":
        from .execution.finalization.gate import main as gate
        return gate(rest)
    handlers = {
        "plan": _run_image_plan,
        "build": _run_image_build,
    }
    try:
        return handlers[args.image_command](args)
    except Exception as exc:  # noqa: BLE001 - CLI maps domain errors to exit 2
        print(f"::error::{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
