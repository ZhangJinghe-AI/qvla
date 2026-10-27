"""PI05 :class:`ModelAdapter` implementation."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn

from qvla.adapters.base import ModelAdapter
from qvla.adapters.pi05.calibration import iter_calibration_batches
from qvla.adapters.pi05.config import PI05AdapterConfig
from qvla.adapters.pi05.engine import build_pi05_engine, dit_step_count
from qvla.adapters.pi05.obs import build_pi05_request
from qvla.adapters.pi05.processor import create_pi05_processor
from qvla.adapters.pi05.step_hook import find_expert_runner, patched_one_step
from qvla.config import QVLAConfig


logger = logging.getLogger(__name__)


class PI05Adapter(ModelAdapter):
    """phyai pi0.5 adapter — see :mod:`qvla.adapters.pi05`."""

    model_kind: str = "pi05"

    def __init__(self, config: PI05AdapterConfig) -> None:
        self.cfg = config

        self._engine = None
        self._processor = None

    # Expose common knobs for tests / scripts --------------------------------

    @property
    def checkpoint_path(self):
        return self.cfg.checkpoint_path

    @property
    def calibration_source(self):
        return self.cfg.calibration_source

    @property
    def device(self):
        return self.cfg.device

    # ModelAdapter -----------------------------------------------------------

    def build_model(self) -> nn.Module:
        self._engine = build_pi05_engine(self.cfg)
        return self._engine.entry.model

    def warmup_for_calibration(self, model: nn.Module) -> None:
        del model
        if self._engine is None:
            raise RuntimeError("warmup_for_calibration() requires build_model() first.")
        self._ensure_processor()
        n_cams = int(self.cfg.num_real_cameras)
        dummy_obs = {
            "images": {
                f"camera_{index}": np.zeros((256, 256, 3), dtype=np.uint8)
                for index in range(n_cams)
            },
            "states": np.zeros(self.cfg.state_dim, dtype=np.float32),
            "task_description": "pad " * self.cfg.tokenizer_max_length,
        }
        request = build_pi05_request(self._processor, dummy_obs, state_dim=self.cfg.state_dim)
        logger.info("PI05Adapter: FlashInfer warmup (max-length prompt, 3 steps) ...")
        with torch.inference_mode():
            for _ in range(3):
                _ = self._engine.step(request)
            torch.cuda.synchronize()
        logger.info("PI05Adapter: FlashInfer warmup complete.")

    def iter_calibration_batches(self, num_samples: int):
        yield from iter_calibration_batches(
            self.cfg, num_samples, state_dim=self.cfg.state_dim
        )

    def calibration_outlier_token_keep_mask(
        self,
        batch: dict,
        *,
        token_scope: str,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Keep image (and optionally lang_pad) tokens for adaptive tip-clip fit."""
        if token_scope not in ("all", "image", "image_lang_pad"):
            raise ValueError(
                "token_scope must be 'all', 'image' or 'image_lang_pad', "
                f"got {token_scope!r}."
            )
        self._ensure_processor()
        assert self._engine is not None
        sched = self._engine.entry.scheduler
        n_img = int(sched.image_token_count)
        request = build_pi05_request(
            self._processor, batch, state_dim=self.cfg.state_dim
        )
        if int(request.lang_lens.numel()) != 1:
            raise RuntimeError(
                "adaptive outlier token mask expects batch size 1, got "
                f"lang_lens shape {tuple(request.lang_lens.shape)}."
            )
        lang_len = int(request.lang_lens[0].item())
        n_ps = int(sched._bucket_n_per_sample(lang_len))
        if n_ps < n_img:
            raise RuntimeError(f"n_per_sample={n_ps} < n_img={n_img}.")
        if lang_len < 0 or lang_len > n_ps - n_img:
            raise RuntimeError(
                f"lang_len={lang_len} incompatible with n_img={n_img}, "
                f"n_per_sample={n_ps}."
            )
        if token_scope == "all":
            return torch.ones(n_ps, dtype=torch.bool)
        # Layout: [image | language | lang_pad]. ``image`` returns (tip, rest)
        # so pad is ignored; otherwise rest is the complement of tip.
        tip = torch.zeros(n_ps, dtype=torch.bool)
        tip[:n_img] = True
        if token_scope == "image_lang_pad":
            tip[n_img + lang_len : n_ps] = True
            return tip
        rest = torch.zeros(n_ps, dtype=torch.bool)
        rest[n_img : n_img + lang_len] = True
        return tip, rest

    def forward_for_calibration(
        self,
        model: nn.Module,
        batch: dict,
        *,
        step_callback,
        sample_index: int | None = None,
        noise_index: int = 0,
    ) -> None:
        del model
        self._ensure_processor()
        assert self._engine is not None
        request = build_pi05_request(self._processor, batch, state_dim=self.cfg.state_dim)
        from qvla.build.calibration_noise import calibration_noise_for_sample_if_enabled

        noise = calibration_noise_for_sample_if_enabled(
            self, sample_index, noise_index=noise_index
        )
        if noise is not None:
            request = replace(request, noise=noise)
        runner = find_expert_runner(self._engine)
        with patched_one_step(runner, step_callback):
            step_callback(None)
            _ = self._engine.step(request)

    def forward_differentiable(
        self,
        batch: list[dict],
        *,
        sample_indices: list[int] | None = None,
        noise_index: int = 0,
    ) -> torch.Tensor:
        from qvla.adapters.pi05.differentiable_forward import (
            differentiable_step,
            reset_differentiable_state,
        )
        from qvla.build.calibration_noise import calibration_noise_for_sample_if_enabled
        from qvla.runtime.step_context import reset_step_counters

        self._ensure_processor()
        assert self._engine is not None
        sched = getattr(self._engine.entry, "scheduler", None)
        if sched is None:
            raise RuntimeError("pi05 scheduler not built; call build_model() first.")

        obs_list = list(batch)
        if not obs_list:
            raise ValueError("forward_differentiable() got an empty batch list.")
        if sample_indices is not None:
            indices: list[int | None] = list(sample_indices)
        else:
            indices = [None] * len(obs_list)

        if len(indices) != len(obs_list):
            raise ValueError(
                f"sample_indices length {len(indices)} != batch size {len(obs_list)}."
            )
        max_B = int(sched.max_batch_size)
        if len(obs_list) > max_B:
            raise RuntimeError(
                f"Fisher/differentiable batch size {len(obs_list)} exceeds engine "
                f"max_batch_size={max_B}. Rebuild with a larger max_batch_size "
                "(pack build sets this from fisher_batch_size)."
            )

        reset_differentiable_state(sched)
        reset_step_counters(self._engine.entry.model)
        request = build_pi05_request(
            self._processor, obs_list, state_dim=self.cfg.state_dim
        )
        request.pixel_values = request.pixel_values.detach()

        noises = [
            calibration_noise_for_sample_if_enabled(
                self, idx, noise_index=noise_index
            )
            for idx in indices
        ]
        if any(n is not None for n in noises):
            if any(n is None for n in noises):
                raise RuntimeError(
                    "Calibration noise is installed but some sample_indices values "
                    "in the batch are None; pass sample_indices for every slot."
                )
            request = replace(request, noise=torch.cat(noises, dim=0))
        return differentiable_step(sched, request)

    @contextmanager
    def fisher_forward_context(self, set_step):
        from qvla.adapters.pi05.differentiable_forward import (
            differentiable_inference_context,
            force_eager_runners,
        )

        if self._engine is None:
            raise RuntimeError("fisher_forward_context() requires build_model() first.")
        sched = self._engine.entry.scheduler
        force_eager_runners(sched)
        with differentiable_inference_context(sched):
            with patched_one_step(find_expert_runner(self._engine), set_step):
                yield

    @property
    def engine(self):
        return self._engine

    @property
    def model(self) -> nn.Module | None:
        if self._engine is None:
            return None
        return self._engine.entry.model

    @contextmanager
    def engine_batch_size(self, max_batch_size: int):
        """Size the pi0.5 scheduler for ``max_batch_size``, then restore it.

        Drops the current scheduler before building the next one, so only one
        KV cache is resident. The loaded model object is unchanged.
        """
        if self._engine is None or self._engine.entry.model is None:
            raise RuntimeError("engine_batch_size() requires build_model() first.")
        if self._engine.entry.scheduler is None:
            raise RuntimeError("engine_batch_size() requires a live pi05 scheduler.")
        requested = int(max_batch_size)
        if requested < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {requested}.")
        old = self._engine.entry.scheduler
        current = int(old.max_batch_size)
        if current == requested:
            yield
            return
        spec = (
            self._engine.entry.model,
            int(old.num_images),
            old.device,
            bool(old.vision_runner.use_cuda_graph),
        )
        try:
            self._swap_scheduler(spec, requested)
            yield
        finally:
            sched = self._engine.entry.scheduler
            if sched is None or int(sched.max_batch_size) != current:
                self._swap_scheduler(spec, current)

    def _swap_scheduler(self, spec: tuple, max_batch_size: int) -> None:
        from phyai.models.pi05.scheduler_ws1_pi05 import PI05WS1Scheduler

        model, num_images, device, use_cuda_graph = spec
        entry = self._engine.entry
        if entry.model is not model:
            raise RuntimeError(
                "pi05 entry model changed; refusing to rebuild the scheduler."
            )
        old = entry.scheduler
        if old is not None:
            old.close()
            entry.scheduler = None
            del old
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        scheduler = PI05WS1Scheduler(
            model,
            max_batch_size=int(max_batch_size),
            num_images=int(num_images),
            device=device,
            use_cuda_graph=bool(use_cuda_graph),
        )
        scheduler.setup()
        if int(scheduler.max_batch_size) != int(max_batch_size):
            raise RuntimeError(
                f"pi05 scheduler max_batch_size={scheduler.max_batch_size}, "
                f"expected {max_batch_size}."
            )
        if entry.model is not model:
            raise RuntimeError("pi05 scheduler setup replaced the loaded model.")
        entry.scheduler = scheduler
        self.warmup_for_calibration(model)

    def calibration_noise_spec(self):
        from qvla.build.calibration_noise import CalibrationNoiseSpec

        if self._engine is None:
            raise RuntimeError("calibration_noise_spec() requires build_model() first.")
        sched = self._engine.entry.scheduler
        cfg = sched.cfg
        return CalibrationNoiseSpec(
            chunk_size=int(cfg.chunk_size),
            action_dim=int(cfg.max_action_dim),
            device=torch.device(sched.device),
            dtype=sched.params_dtype,
        )

    def dit_step_count(self, config: QVLAConfig) -> int:
        if self._engine is None:
            raise RuntimeError("dit_step_count() requires build_model() first.")
        return dit_step_count(self._engine, fallback=config.dit.num_steps)

    # Internal ---------------------------------------------------------------

    def _ensure_processor(self) -> None:
        if self._processor is not None:
            return
        self._processor = create_pi05_processor(self.cfg)
