"""Helpers for persisting inference results to disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .pipeline import VisionResult


def write_result_files(
    result: VisionResult,
    base_path: str | Path,
    *,
    output_root: str | Path | None = None,
    save_arrays: bool = True,
    save_annotated: bool = True,
) -> dict[str, str]:
    """Write ``<base>.json``, optional ``.annotated.png`` and ``.npz`` files.

    ``base_path`` is a path without suffix (for example ``out/dog``). The
    returned artifacts (and ``result.artifacts``) are relative to
    ``output_root`` when given, otherwise just their path strings.
    """

    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    root = Path(output_root).resolve() if output_root is not None else None

    def relative(path: Path) -> str:
        if root is not None:
            try:
                return path.resolve().relative_to(root).as_posix()
            except ValueError:
                pass
        return path.as_posix()

    annotated_path: Path | None = None
    if save_annotated and result.annotated is not None:
        annotated_path = base.with_name(base.name + ".annotated.png")
    arrays_path: Path | None = None
    if save_arrays and result.arrays:
        arrays_path = base.with_name(base.name + ".npz")
    json_path = base.with_name(base.name + ".json")

    artifacts: dict[str, str] = {}
    if annotated_path is not None:
        artifacts["annotated"] = relative(annotated_path)
    if arrays_path is not None:
        artifacts["arrays"] = relative(arrays_path)
    artifacts["json"] = relative(json_path)
    result.artifacts = dict(artifacts)

    if annotated_path is not None and result.annotated is not None:
        result.annotated.save(annotated_path)
    if arrays_path is not None:
        np.savez_compressed(arrays_path, **result.arrays)
    json_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return artifacts
