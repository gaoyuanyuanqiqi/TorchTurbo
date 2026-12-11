"""Resolve model and dataset inputs for an integration case."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

CI_ROOT_ENV = "CI_ASSET_ROOT"
DOWNLOAD_ENV = "CI_MODEL_DATASET_DOWNLOAD"
SOURCES = {"local", "ci", "huggingface", "modelscope"}
_TRUE_VALUES = {"1", "true", "yes", "on"}
_MODEL_WEIGHTS = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


class ModelDatasetError(ValueError):
    """Raised when a model, tokenizer, or dataset cannot be resolved."""


def allow_download_from_env(environ: Mapping[str, str] | None = None) -> bool:
    values = os.environ if environ is None else environ
    override = values.get(DOWNLOAD_ENV)
    if override is not None:
        return override.strip().lower() in _TRUE_VALUES
    return values.get("GITHUB_EVENT_NAME") in {"schedule", "workflow_dispatch"}


def resolve_model_dataset_args(
    args: Mapping[str, Any],
    *,
    framework: str,
    root: Path,
    allow_download: bool = False,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], tuple[dict[str, str], ...]]:
    """Return a copy of ``args`` with model and dataset paths made local."""
    if framework not in {"swift", "llamafactory"}:
        raise ModelDatasetError(f"unsupported integration framework {framework!r}")
    env = os.environ if environ is None else environ
    resolved = copy.deepcopy(dict(args))
    evidence: list[dict[str, str]] = []
    fields = (
        ("model" if framework == "swift" else "model_name_or_path", "model"),
        ("tokenizer", "tokenizer"),
        ("dataset" if framework == "swift" else "dataset_dir", "dataset"),
    )
    for field, role in fields:
        if field not in resolved:
            continue
        resolved[field] = _resolve_value(
            resolved[field],
            field=field,
            role=role,
            root=root,
            allow_download=allow_download,
            env=env,
            evidence=evidence,
        )
    return resolved, tuple(evidence)


def _resolve_value(
    value: Any,
    *,
    field: str,
    role: str,
    root: Path,
    allow_download: bool,
    env: Mapping[str, str],
    evidence: list[dict[str, str]],
) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        candidates = _candidates(value, field)
        errors: list[str] = []
        for index, candidate in enumerate(candidates):
            try:
                path, source, revision = _resolve_spec(
                    candidate,
                    field=field,
                    role=role,
                    root=root,
                    allow_download=allow_download,
                    env=env,
                )
                _validate(path, role=role, spec=candidate, field=field)
            except ModelDatasetError as exc:
                errors.append(str(exc))
                continue
            item = {"field": field, "source": source, "path": str(path)}
            if revision:
                item["revision"] = revision
            if index:
                item["fallback"] = "true"
            evidence.append(item)
            return str(path)
        raise ModelDatasetError(
            f"{field}: all configured sources failed: " + " | ".join(errors)
        )
    if isinstance(value, list):
        return [
            _resolve_value(
                item,
                field=f"{field}[{index}]",
                role=role,
                root=root,
                allow_download=allow_download,
                env=env,
                evidence=evidence,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        path = _local_path(value, root=root, field=field)
        _validate(path, role=role, spec={}, field=field)
        evidence.append({"field": field, "source": "local", "path": str(path)})
        return str(path)
    raise ModelDatasetError(
        f"{field}: expected a path, null, mapping, or list; got {type(value).__name__}"
    )


def _candidates(spec: Mapping[str, Any], field: str) -> list[Mapping[str, Any]]:
    primary = dict(spec)
    fallback = primary.pop("fallback", None)
    if fallback is None:
        return [primary]
    if not isinstance(fallback, Mapping):
        raise ModelDatasetError(f"{field}.fallback must be a mapping")
    if "fallback" in fallback:
        raise ModelDatasetError(f"{field}.fallback cannot contain another fallback")
    return [primary, dict(fallback)]


def _resolve_spec(
    spec: Mapping[str, Any],
    *,
    field: str,
    role: str,
    root: Path,
    allow_download: bool,
    env: Mapping[str, str],
) -> tuple[Path, str, str | None]:
    source = spec.get("source")
    if not isinstance(source, str) or not source:
        raise ModelDatasetError(f"{field}.source is required")
    source = source.lower()
    if source not in SOURCES:
        raise ModelDatasetError(
            f"{field}.source must be one of {sorted(SOURCES)}; got {source!r}"
        )
    if source == "local":
        raw = spec.get("path")
        if not isinstance(raw, str) or not raw:
            raise ModelDatasetError(f"{field}.path is required for source=local")
        return _local_path(raw, root=root, field=field), source, None
    if source == "ci":
        raw_root = env.get(CI_ROOT_ENV)
        if not raw_root:
            raise ModelDatasetError(f"{field}: {CI_ROOT_ENV} is required for source=ci")
        name = spec.get("name")
        if not isinstance(name, str) or not name:
            raise ModelDatasetError(f"{field}.name is required for source=ci")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ModelDatasetError(f"{field}.name must stay below {CI_ROOT_ENV}")
        return _local_path(str(Path(raw_root).expanduser().resolve() / relative),
                           root=root, field=field), source, _revision(spec, field)
    repo, revision, filename = _remote_args(spec, field)
    if source == "huggingface":
        path = _huggingface(
            repo,
            revision,
            filename,
            role=role,
            allow_download=allow_download,
            env=env,
        )
    else:
        path = _modelscope(
            repo,
            revision,
            filename,
            role=role,
            allow_download=allow_download,
            env=env,
        )
    return path, source, revision


def _local_path(value: str, *, root: Path, field: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    try:
        return path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ModelDatasetError(f"{field}: path does not exist: {path}") from exc


def _revision(spec: Mapping[str, Any], field: str) -> str | None:
    value = spec.get("revision")
    if value is not None and (not isinstance(value, str) or not value):
        raise ModelDatasetError(f"{field}.revision must be a non-empty string")
    return value


def _remote_args(
    spec: Mapping[str, Any], field: str
) -> tuple[str, str, str | None]:
    repo = spec.get("repo")
    if not isinstance(repo, str) or not repo:
        raise ModelDatasetError(f"{field}.repo is required")
    revision = _revision(spec, field)
    if revision is None:
        raise ModelDatasetError(f"{field}.revision is required for a remote source")
    filename = spec.get("file")
    if filename is not None and (not isinstance(filename, str) or not filename):
        raise ModelDatasetError(f"{field}.file must be a non-empty string")
    return repo, revision, filename


def _huggingface(
    repo: str,
    revision: str,
    filename: str | None,
    *,
    role: str,
    allow_download: bool,
    env: Mapping[str, str],
) -> Path:
    repo_type = "dataset" if role == "dataset" else "model"
    try:
        from huggingface_hub import snapshot_download

        result = Path(snapshot_download(
            repo_id=repo,
            repo_type=repo_type,
            revision=revision,
            cache_dir=env.get("HF_HUB_CACHE") or None,
            allow_patterns=[filename] if filename else None,
            local_files_only=not allow_download,
        ))
    except Exception as exc:  # noqa: BLE001 - add provider context
        raise ModelDatasetError(
            f"cannot resolve Hugging Face {repo!r}@{revision}: {exc}"
        ) from exc
    return _remote_file(result, filename, repo)


def _modelscope(
    repo: str,
    revision: str,
    filename: str | None,
    *,
    role: str,
    allow_download: bool,
    env: Mapping[str, str],
) -> Path:
    kwargs: dict[str, Any] = {
        "model_id": repo,
        "revision": revision,
        "local_files_only": not allow_download,
    }
    if env.get("MODELSCOPE_CACHE"):
        kwargs["cache_dir"] = env["MODELSCOPE_CACHE"]
    if role == "dataset":
        kwargs["repo_type"] = "dataset"
    if filename:
        kwargs["allow_file_pattern"] = filename
    try:
        from modelscope import snapshot_download

        result = Path(snapshot_download(**kwargs))
    except Exception as exc:  # noqa: BLE001 - add provider context
        raise ModelDatasetError(
            f"cannot resolve ModelScope {repo!r}@{revision}: {exc}"
        ) from exc
    return _remote_file(result, filename, repo)


def _remote_file(result: Path, filename: str | None, repo: str) -> Path:
    if filename is None:
        return result
    candidate = result / filename
    if candidate.is_file():
        return candidate
    if result.is_file():
        return result
    raise ModelDatasetError(f"file {filename!r} is absent from {repo!r}")


def _validate(path: Path, *, role: str, spec: Mapping[str, Any], field: str) -> None:
    if role == "dataset":
        if not path.exists():
            raise ModelDatasetError(f"{field}: dataset does not exist: {path}")
        return
    if role == "tokenizer":
        if not path.is_dir():
            raise ModelDatasetError(f"{field}: tokenizer must be a directory: {path}")
        return
    if not path.is_dir():
        raise ModelDatasetError(f"{field}: model must be a directory: {path}")
    required = spec.get("required_files")
    if required is not None:
        names = [required] if isinstance(required, str) else required
        if not isinstance(names, list) or not all(isinstance(item, str) and item
                                                   for item in names):
            raise ModelDatasetError(f"{field}.required_files must be a list of paths")
        missing = [path / name for name in names if not (path / name).is_file()]
        if missing:
            raise ModelDatasetError(
                f"{field}: required model file is missing: {missing[0]}"
            )
        return
    if not (path / "config.json").is_file():
        raise ModelDatasetError(f"{field}: config.json is missing from {path}")
    if any((path / name).is_file() for name in _MODEL_WEIGHTS):
        return
    if any(path.glob("*.safetensors")) or any(path.glob("*.bin")):
        return
    raise ModelDatasetError(f"{field}: no model weights found in {path}")
