"""Select container images affected by CI changes."""

from __future__ import annotations

from typing import Iterable

from ..tools.changed_files import is_dockerfile_path, normalize_repo_path
from .image_config import ImageError, ImageSpec


class ImageSelectionError(ImageError):
    """Raised when an image selection request is invalid."""


def select_images(
    specs: Iterable[ImageSpec],
    *,
    changed_files: Iterable[str],
) -> list[ImageSpec]:
    """Select container images from added/modified Dockerfile paths."""
    specs = tuple(specs)
    changed = {normalize_repo_path(value) for value in changed_files}
    changed.discard("")
    by_dockerfile = {spec.dockerfile: spec for spec in specs}
    unmatched = sorted(path for path in changed
                       if is_dockerfile_path(path) and path not in by_dockerfile)
    if unmatched:
        raise ImageSelectionError(
            "changed Dockerfiles are not mapped to "
            "platforms.*.images.*.build.dockerfile "
            "in .github/workflow/script/ci/config/ci_config.yml: "
            + ", ".join(unmatched)
        )
    selected = {by_dockerfile[path].image_id: by_dockerfile[path]
                for path in changed if path in by_dockerfile}
    return sorted(selected.values(), key=lambda spec: spec.image_id)
