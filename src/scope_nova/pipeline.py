"""NOVA text-to-video pipeline implementation.

Wraps :class:`diffnext.pipelines.NOVAPipeline`. Each ``__call__`` synthesizes
a short clip from the current prompt and returns it as a frame batch that
Scope's pipeline processor splits into individual video packets.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from scope.core.config import get_model_file_path
from scope.core.pipelines.interface import Pipeline

from .schema import NOVA_HF_REPO_ID, NOVA_LOCAL_DIR_NAME, NovaConfig

if TYPE_CHECKING:
    from scope.core.pipelines.base_schema import BasePipelineConfig

logger = logging.getLogger(__name__)


def _pick_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    """Choose the best available backend for NOVA.

    Order of preference: CUDA → Apple MPS → CPU. fp16 is fine on CUDA, but
    MPS still has gaps for fp16 on a few attention/normalization ops, so we
    use fp32 there. On CPU there's no fp16 speedup either, so we likewise
    stay in fp32 to avoid silent up-casts and accuracy noise.
    """
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def _resolve_prompts(prompts: Any) -> str:
    """Pick a single text string from whatever the runtime hands us.

    Scope passes prompts in several shapes (string, list of dicts with a
    ``text`` field, list of strings). Anything we can't make sense of
    falls back to an empty prompt so generation still produces output
    rather than crashing.
    """
    if isinstance(prompts, str):
        return prompts
    if isinstance(prompts, list) and prompts:
        head = prompts[0]
        if isinstance(head, str):
            return head
        if isinstance(head, dict):
            for key in ("text", "prompt", "value"):
                value = head.get(key)
                if isinstance(value, str):
                    return value
    return ""


class NovaPipeline(Pipeline):
    """Text-to-video pipeline backed by BAAI/NOVA."""

    @classmethod
    def get_config_class(cls) -> type[BasePipelineConfig]:
        return NovaConfig

    def __init__(
        self,
        height: int = 480,
        width: int = 768,
        max_latent_length: int = 9,
        num_inference_steps: int = 64,
        num_diffusion_steps: int = 25,
        guidance_scale: float = 5.0,
        motion_flow: float = 5.0,
        base_seed: int = 42,
        frame_rate: int = 12,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **_kwargs,
    ):
        self.height = height
        self.width = width
        self.max_latent_length = max_latent_length
        self.num_inference_steps = num_inference_steps
        self.num_diffusion_steps = num_diffusion_steps
        self.guidance_scale = guidance_scale
        self.motion_flow = motion_flow
        self.base_seed = base_seed
        self.frame_rate = frame_rate

        auto_device, auto_dtype = _pick_device_and_dtype()
        self.device = device or auto_device
        self.dtype = dtype or auto_dtype

        if self.device.type == "cuda":
            # Help the allocator on smaller-VRAM cards. No-op elsewhere.
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        elif self.device.type == "mps":
            # diffnext / diffusers occasionally hit ops that aren't yet
            # implemented for MPS. Allow PyTorch to fall those back to CPU
            # rather than aborting mid-generation.
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        from diffnext.pipelines import NOVAPipeline as _NOVAPipeline

        # Load from the artifact path managed by Scope's downloader. We avoid
        # passing the HF repo id directly because that would silently trigger
        # an on-demand download to the HuggingFace cache when files are
        # missing, bypassing Scope's progress tracking and offline guarantees.
        model_path = get_model_file_path(NOVA_LOCAL_DIR_NAME)
        if not (model_path / "model_index.json").is_file():
            raise RuntimeError(
                f"NOVA weights not found at {model_path}. Download them via "
                f"Scope's model manager (artifact: {NOVA_HF_REPO_ID})."
            )
        logger.info(
            "Loading NOVA pipeline from %s on %s (%s)",
            model_path,
            self.device,
            self.dtype,
        )
        self._pipe = _NOVAPipeline.from_pretrained(
            str(model_path),
            torch_dtype=self.dtype,
            trust_remote_code=True,
            local_files_only=True,
        )
        self._pipe = self._pipe.to(self.device)
        logger.info("NOVA pipeline ready on %s (%s)", self.device, self.dtype)

    def prepare(self, **kwargs):
        # Text-only — no input frames to gather.
        return None

    def __call__(self, **kwargs) -> dict:
        prompt = _resolve_prompts(kwargs.get("prompts"))
        if not prompt:
            # Without a prompt the upstream model hangs on empty conditioning;
            # fall back to a neutral default so the stream keeps producing.
            prompt = "an abstract animated scene"

        seed = int(kwargs.get("base_seed", self.base_seed))
        # diffnext uses the generator directly against model-device tensors
        # (e.g. ``noise.normal_(generator=...)`` and
        # ``empty_like(self.mask).uniform_(generator=...)``), and PyTorch
        # requires the generator's device to match the tensor's. So pin the
        # generator to the pipeline's device — CUDA/MPS/CPU all support a
        # device-bound torch.Generator on modern PyTorch.
        generator = torch.Generator(device=self.device).manual_seed(seed)

        max_latent_length = int(kwargs.get("max_latent_length", self.max_latent_length))
        num_inference_steps = int(
            kwargs.get("num_inference_steps", self.num_inference_steps)
        )
        num_diffusion_steps = int(
            kwargs.get("num_diffusion_steps", self.num_diffusion_steps)
        )
        guidance_scale = float(kwargs.get("guidance_scale", self.guidance_scale))
        motion_flow = float(kwargs.get("motion_flow", self.motion_flow))

        with torch.inference_mode():
            output = self._pipe(
                prompt,
                max_latent_length=max_latent_length,
                num_inference_steps=num_inference_steps,
                num_diffusion_steps=num_diffusion_steps,
                guidance_scale=guidance_scale,
                motion_flow=motion_flow,
                generator=generator,
                disable_progress_bar=True,
            )

        frames = output.frames[0]  # (T, H, W, C), uint8 or float per output_type
        tensor = self._frames_to_tensor(frames)
        return {"video": tensor, "frame_rate": self.frame_rate}

    def _frames_to_tensor(self, frames: Any) -> torch.Tensor:
        """Coerce NOVA output into a (T, H, W, C) float tensor in [0, 1]."""
        if isinstance(frames, torch.Tensor):
            tensor = frames.detach()
        elif isinstance(frames, np.ndarray):
            tensor = torch.from_numpy(frames)
        elif isinstance(frames, list):
            # List of PIL images. Avoid forcing a Pillow import path here —
            # numpy round-trip works for both PIL and ndarray entries.
            tensor = torch.from_numpy(np.stack([np.asarray(f) for f in frames]))
        else:
            raise TypeError(f"Unexpected NOVA frames type: {type(frames)!r}")

        if tensor.dtype != torch.float32:
            if tensor.dtype == torch.uint8:
                tensor = tensor.float() / 255.0
            else:
                tensor = tensor.float()
                if tensor.max() > 1.5:
                    tensor = tensor / 255.0

        if (
            tensor.dim() == 4
            and tensor.shape[1] in (1, 3)
            and tensor.shape[-1]
            not in (
                1,
                3,
            )
        ):
            # (T, C, H, W) -> (T, H, W, C)
            tensor = tensor.permute(0, 2, 3, 1).contiguous()

        return tensor.clamp(0.0, 1.0)
