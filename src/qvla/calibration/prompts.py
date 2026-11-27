"""Prompt lists for synthetic calibration (no npz required)."""

from __future__ import annotations

import importlib
from pathlib import Path


def load_prompt_list(name: str) -> list[str]:
    """Load ``PROMPTS`` from ``qvla.calibration.prompt_sets.<name>``.

    ``name`` may be a short id (``calvin_abc_d``) or a path-like string whose
    stem is used (``.../calvin_abc_d.py`` → ``calvin_abc_d``).
    """
    key = Path(name).stem
    try:
        module = importlib.import_module(f"qvla.calibration.prompt_sets.{key}")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Unknown calibration prompt set {name!r}; "
            f"expected a module qvla.calibration.prompt_sets.{key}."
        ) from exc
    if not hasattr(module, "PROMPTS"):
        raise ValueError(f"Prompt set {key!r} must define PROMPTS.")
    prompts = [str(p) for p in module.PROMPTS]
    if not prompts:
        raise ValueError(f"Prompt set {key!r} has empty PROMPTS.")
    return prompts
