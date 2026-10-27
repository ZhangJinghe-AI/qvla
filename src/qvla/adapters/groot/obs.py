"""Observation dict → GR00T-N1.7 request preprocessing."""

from __future__ import annotations

import numpy as np
import torch


_BATCH_KEYS = (
    "input_ids",
    "attention_mask",
    "state",
    "embodiment_id",
    "action_mask",
)


def _require_obs_keys(item: dict, *, index: int) -> None:
    missing = [key for key in ("video", "state", "language") if key not in item]
    if missing:
        raise ValueError(
            f"GR00T observation[{index}] missing keys {missing}; "
            f"got {sorted(item)}."
        )
    for field in ("video", "state", "language"):
        if not isinstance(item[field], dict) or not item[field]:
            raise ValueError(
                f"GR00T observation[{index}].{field} must be a non-empty dict."
            )


def _merge_groot_observations(obs_list: list[dict]) -> dict:
    """Stack per-sample GR00T obs dicts into one batched observation.

    Every sample must carry the same modality keys. Shape mismatches outside
    the batch axis raise immediately.
    """
    if not obs_list:
        raise ValueError("Cannot merge an empty GR00T observation list.")
    for index, item in enumerate(obs_list):
        _require_obs_keys(item, index=index)

    first = obs_list[0]
    video_keys = list(first["video"])
    state_keys = list(first["state"])
    language_keys = list(first["language"])
    for index, item in enumerate(obs_list[1:], start=1):
        if list(item["video"]) != video_keys:
            raise ValueError(
                f"GR00T observation[{index}] video keys {list(item['video'])} "
                f"!= {video_keys}."
            )
        if list(item["state"]) != state_keys:
            raise ValueError(
                f"GR00T observation[{index}] state keys {list(item['state'])} "
                f"!= {state_keys}."
            )
        if list(item["language"]) != language_keys:
            raise ValueError(
                f"GR00T observation[{index}] language keys "
                f"{list(item['language'])} != {language_keys}."
            )

    video: dict[str, np.ndarray] = {}
    for key in video_keys:
        chunks = [np.asarray(item["video"][key]) for item in obs_list]
        ref = chunks[0].shape[1:]
        for index, chunk in enumerate(chunks):
            if chunk.ndim < 1:
                raise ValueError(f"video {key!r}[{index}] must be at least 1-D.")
            if tuple(chunk.shape[1:]) != tuple(ref):
                raise ValueError(
                    f"video {key!r}[{index}] shape {tuple(chunk.shape)} is not "
                    f"compatible with {tuple(chunks[0].shape)} on the batch axis."
                )
        video[key] = np.concatenate(chunks, axis=0)

    state: dict[str, np.ndarray] = {}
    for key in state_keys:
        chunks = [np.asarray(item["state"][key], dtype=np.float32) for item in obs_list]
        ref = chunks[0].shape[1:]
        for index, chunk in enumerate(chunks):
            if chunk.ndim < 1:
                raise ValueError(f"state {key!r}[{index}] must be at least 1-D.")
            if tuple(chunk.shape[1:]) != tuple(ref):
                raise ValueError(
                    f"state {key!r}[{index}] shape {tuple(chunk.shape)} is not "
                    f"compatible with {tuple(chunks[0].shape)} on the batch axis."
                )
        state[key] = np.concatenate(chunks, axis=0)

    language: dict[str, list[list[str]]] = {}
    for key in language_keys:
        merged: list[list[str]] = []
        for index, item in enumerate(obs_list):
            rows = item["language"][key]
            if not isinstance(rows, list) or not rows:
                raise ValueError(
                    f"language {key!r}[{index}] must be a non-empty list[list[str]]."
                )
            for row_index, row in enumerate(rows):
                if not isinstance(row, list) or not all(
                    isinstance(text, str) for text in row
                ):
                    raise ValueError(
                        f"language {key!r}[{index}][{row_index}] must be list[str]."
                    )
            merged.extend(rows)
        if len(merged) != len(obs_list):
            raise ValueError(
                f"language {key!r} merged length {len(merged)} != "
                f"num observations {len(obs_list)}. Each observation must "
                "contribute exactly one language row."
            )
        language[key] = merged

    return {"video": video, "state": state, "language": language}


def build_groot_request(processor, obs: dict | list[dict], *, device: str = "cuda"):
    """Build a GR00TN17Request from one observation dict or a list (batch).

    Each observation dict should have:
      - video: dict[str, np.ndarray] shaped (B, T, H, W, 3) uint8
      - state: dict[str, np.ndarray] shaped (B, T, D) float32
      - language: dict[str, list[list[str]]] shaped (B, T)

    A list is always merged and processed once. The processor pads variable
    prompt lengths; there is no per-sample tokenize-then-cat path.
    """
    from phyai.models.gr00t_n17.scheduler_ws1_gr00t_n17 import GR00TN17Request
    from phyai_utils_tools.models.gr00t import GR00TObservation

    if isinstance(obs, dict):
        obs_list = [obs]
    else:
        obs_list = list(obs)

    if not obs_list:
        raise ValueError("build_groot_request() requires a non-empty observation list.")

    merged = _merge_groot_observations(obs_list)
    prepared = processor.process_observation(
        GR00TObservation(
            video=merged["video"],
            state=merged["state"],
            language=merged["language"],
        )
    )
    tensors = {
        key: value.to(device=device) if isinstance(value, torch.Tensor) else value
        for key, value in prepared.tensors.items()
    }
    missing = [key for key in _BATCH_KEYS if key not in tensors]
    if missing:
        raise RuntimeError(
            f"GR00T processor output missing required tensors {missing}; "
            f"got {sorted(tensors)}."
        )
    batch_size = len(obs_list)
    for key in _BATCH_KEYS:
        value = tensors[key]
        if not isinstance(value, torch.Tensor) or value.ndim < 1:
            raise RuntimeError(
                f"GR00T tensor {key!r} must be a rank>=1 Tensor, got {type(value)}."
            )
        if int(value.shape[0]) != batch_size:
            raise RuntimeError(
                f"Batched GR00T tensor {key!r} has batch {int(value.shape[0])}, "
                f"expected {batch_size}."
            )
    return GR00TN17Request(tensors=tensors)
