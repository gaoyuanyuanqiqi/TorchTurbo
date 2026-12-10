"""Load and validate image definitions from CI configuration."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..contracts.base import CI_CONFIG_PATH
from ..tools.changed_files import is_dockerfile_path, normalize_repo_path
from ..tools.json_io import content_digest

_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_CONTAINER_KEYS = {"kind", "ref", "build", "publish"}
_HOST_KEYS = {"kind", "ref"}
_BUILD_KEYS = {"dockerfile", "platform", "revision", "ci_build_args"}
_PUBLISH_KEYS = {"ref"}


class ImageError(ValueError):
    """Raised when image configuration is invalid."""


@dataclass(frozen=True)
class RuntimeImage:
    image_id: str
    target: str
    kind: str
    ref: str = ""


@dataclass(frozen=True)
class ImageSpec:
    image_id: str
    target: str
    repository: str
    alias: str
    dockerfile: str
    platform: str
    content_hash: str
    revision: int = 1
    ci_build_args: Mapping[str, str] = field(default_factory=dict)

    @property
    def context(self) -> str:
        return Path(self.dockerfile).parent.as_posix()

    @property
    def content_tag(self) -> str:
        prefix = self.alias.removesuffix("-base")
        return f"{prefix}-{self.content_hash.removeprefix('sha256:')[:12]}"

    @property
    def content_ref(self) -> str:
        return f"{self.repository}:{self.content_tag}"


def split_reference(ref: str) -> tuple[str, str]:
    if "@" in ref:
        raise ImageError("image reference must be a tag reference, not a digest")
    slash, colon = ref.rfind("/"), ref.rfind(":")
    if colon <= slash:
        raise ImageError(f"image reference needs an explicit tag: {ref!r}")
    repository, alias = ref[:colon], ref[colon + 1 :]
    if not repository or not alias or not _TAG.fullmatch(alias):
        raise ImageError(f"invalid image reference: {ref!r}")
    return repository, alias


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ImageError(f"{where} must be a mapping")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ImageError(f"{where} must be a non-empty string")
    return value


def _unknown(value: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(value) - allowed)
    if extra:
        raise ImageError(f"{where} has unknown field(s): {', '.join(extra)}")


def _container_spec(
    root: Path, image_id: str, target: str, where: str, raw: Mapping[str, Any]
) -> ImageSpec:
    _unknown(raw, _CONTAINER_KEYS, where)
    build = _mapping(raw.get("build"), f"{where}.build")
    publish = _mapping(raw.get("publish"), f"{where}.publish")
    _unknown(build, _BUILD_KEYS, f"{where}.build")
    _unknown(publish, _PUBLISH_KEYS, f"{where}.publish")
    if raw.get("ref"):
        raise ImageError(f"{where}.ref is only valid for host images")
    repository, alias = split_reference(_text(publish.get("ref"), f"{where}.publish.ref"))
    dockerfile = normalize_repo_path(
        _text(build.get("dockerfile"), f"{where}.build.dockerfile")
    )
    if not is_dockerfile_path(dockerfile):
        raise ImageError(f"{where}.build.dockerfile must be docker/**/Dockerfile*")
    try:
        source = (root / dockerfile).read_text(encoding="utf-8")
    except OSError as exc:
        raise ImageError(f"cannot read dockerfile {dockerfile}: {exc}") from exc
    revision = build.get("revision", 1)
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ImageError(f"{where}.build.revision must be a positive integer")
    platform = _text(build.get("platform"), f"{where}.build.platform")
    build_args = _mapping(build.get("ci_build_args") or {}, f"{where}.build.ci_build_args")
    return ImageSpec(
        image_id=image_id,
        target=target,
        repository=repository,
        alias=alias,
        dockerfile=dockerfile,
        platform=platform,
        revision=revision,
        content_hash=content_digest(
            {"dockerfile": source, "platform": platform, "revision": revision}
        ),
        ci_build_args={str(key): str(value) for key, value in build_args.items()},
    )


def _load_entries(root: Path) -> list[tuple[RuntimeImage, ImageSpec | None]]:
    try:
        document = yaml.safe_load((root / CI_CONFIG_PATH).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ImageError(f"cannot read {CI_CONFIG_PATH}: {exc}") from exc
    platforms = _mapping(_mapping(document, "ci").get("platforms"), "platforms")
    entries: list[tuple[RuntimeImage, ImageSpec | None]] = []
    dockerfiles: dict[str, str] = {}
    seen: set[str] = set()
    for target, raw_platform in platforms.items():
        target = _text(target, "platforms target")
        images = _mapping(
            _mapping(raw_platform, f"platforms.{target}").get("images"),
            f"platforms.{target}.images",
        )
        for variant, raw_image in images.items():
            variant = _text(variant, f"platforms.{target}.images variant")
            image_id = f"{target}-{variant}"
            where = f"platforms.{target}.images.{variant}"
            if image_id in seen:
                raise ImageError(f"duplicate image ID {image_id!r}")
            seen.add(image_id)
            image = _mapping(raw_image, where)
            if image.get("kind") == "host":
                _unknown(image, _HOST_KEYS, where)
                entries.append(
                    (RuntimeImage(image_id, target, "host", str(image.get("ref") or "")), None)
                )
                continue
            if image.get("kind") != "container":
                raise ImageError(f"{where}.kind must be host or container")
            spec = _container_spec(root, image_id, target, where, image)
            if spec.dockerfile in dockerfiles:
                raise ImageError(
                    f"dockerfile {spec.dockerfile!r} maps to both "
                    f"{dockerfiles[spec.dockerfile]!r} and {image_id!r}"
                )
            dockerfiles[spec.dockerfile] = image_id
            entries.append((RuntimeImage(image_id, target, "container"), spec))
    return entries


def load_specs(root: Path) -> list[ImageSpec]:
    return sorted(
        (spec for _, spec in _load_entries(root) if spec is not None),
        key=lambda item: item.image_id,
    )


def load_runtime_images(root: Path) -> dict[str, RuntimeImage]:
    return {runtime.image_id: runtime for runtime, _ in _load_entries(root)}


def load_image(root: Path, image_id: str) -> ImageSpec:
    image = {spec.image_id: spec for spec in load_specs(root)}.get(image_id)
    if image is None:
        raise ImageError(f"unknown image ID: {image_id!r}")
    return image
