"""Select container images affected by CI changes."""

from __future__ import annotations

from collections.abc import Iterable

from ..tools.changed_files import is_dockerfile_path, normalize_repo_path
from .image_config import ImageError, ImageSpec


def select_changed_images(
    specs: Iterable[ImageSpec],
    *,
    changed_files: Iterable[str],
) -> list[ImageSpec]:
    """Return configured images whose Dockerfile changed."""
    specs = tuple(specs)
    changed = {normalize_repo_path(value) for value in changed_files}
    changed.discard("")
    by_dockerfile = {spec.dockerfile: spec for spec in specs}
    unmatched = sorted(path for path in changed if is_dockerfile_path(path) and path not in by_dockerfile)
    if unmatched:
        raise ImageError(
            "changed Dockerfiles are not mapped to "
            "platforms.*.images.*.build.dockerfile "
            "in scripts/ci/config/ci_config.yml: " + ", ".join(unmatched)
        )
    selected = {by_dockerfile[path].image_id: by_dockerfile[path] for path in changed if path in by_dockerfile}
    return sorted(selected.values(), key=lambda spec: spec.image_id)
