"""Unified command-line interface for TorchTurbo CI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

Handler = Callable[[list[str]], int]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.ci",
        description=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "classify",
        help="Classify changed files.",
        add_help=False,
    )
    commands.add_parser(
        "plan",
        help="Build an execution plan.",
        add_help=False,
    )
    commands.add_parser(
        "execute",
        help="Execute one planned job.",
        add_help=False,
    )
    commands.add_parser(
        "gate",
        help="Evaluate a plan and its job results.",
        add_help=False,
    )
    commands.add_parser(
        "timing",
        help="Write workflow timing information.",
    )

    image = commands.add_parser("image", help="Manage runtime images.")
    image_commands = image.add_subparsers(dest="image_command", required=True)
    for name, help_text in (
        ("plan", "Select images affected by changed files."),
        ("build", "Build or reuse one image."),
        ("promote", "Promote one image alias."),
        ("sync-aliases", "Synchronize image aliases."),
    ):
        image_commands.add_parser(name, help=help_text, add_help=False)
    return parser


def _run_classify(argv: list[str]) -> int:
    from .tools.changed_files import main

    return main(argv)


def _run_plan(argv: list[str]) -> int:
    from .execution.producer.cli import main

    return main(argv)


def _run_execute(argv: list[str]) -> int:
    from .execution.consumer.executor import main

    return main(argv)


def _run_gate(argv: list[str]) -> int:
    from .execution.finalization.gate import main

    return main(argv)


def _run_timing(argv: list[str]) -> int:
    if argv:
        print("timing does not accept arguments", file=sys.stderr)
        return 2
    from .execution.finalization.timing import timing

    return timing()


def _run_image(command: str, argv: list[str]) -> int:
    from .image.cli import main

    return main([command, *argv])


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one CI command to its domain implementation."""
    args, rest = _parser().parse_known_args(
        list(argv) if argv is not None else sys.argv[1:]
    )
    handlers: dict[str, Handler] = {
        "classify": _run_classify,
        "plan": _run_plan,
        "execute": _run_execute,
        "gate": _run_gate,
        "timing": _run_timing,
    }
    if args.command == "image":
        return _run_image(args.image_command, rest)
    return handlers[args.command](rest)


if __name__ == "__main__":
    sys.exit(main())
