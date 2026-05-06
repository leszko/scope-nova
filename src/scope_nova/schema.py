"""Pydantic config for the NOVA text-to-video pipeline."""

from pydantic import Field

from scope.core.pipelines.artifacts import HuggingfaceRepoArtifact
from scope.core.pipelines.base_schema import (
    BasePipelineConfig,
    ModeDefaults,
    ui_field_config,
)

# HF repo id for the NOVA checkpoint. Kept as a module constant so the
# pipeline implementation can reference the same repo name when resolving
# the local install path under the Scope models directory.
NOVA_HF_REPO_ID = "BAAI/nova-d48w1024-osp480"
NOVA_LOCAL_DIR_NAME = NOVA_HF_REPO_ID.split("/")[-1]


class NovaConfig(BasePipelineConfig):
    pipeline_id = "nova"
    pipeline_name = "NOVA"
    pipeline_description = (
        "BAAI NOVA — non-quantized autoregressive text-to-video diffusion. "
        "Each call generates a short clip from the current prompt."
    )
    pipeline_version = "0.1.0"
    docs_url = "https://github.com/baaivision/NOVA"
    estimated_vram_gb = 10.0
    # NOVA loads as a multi-component diffusers pipeline. List the
    # ``model_index.json`` plus each subfolder so Scope's downloader stages
    # the full repo under ``<models_dir>/nova-d48w1024-osp480`` before the
    # pipeline is instantiated, instead of HF-Hub fetching on first call.
    artifacts = [
        HuggingfaceRepoArtifact(
            repo_id=NOVA_HF_REPO_ID,
            files=[
                "model_index.json",
                "scheduler",
                "text_encoder",
                "tokenizer",
                "transformer",
                "vae",
            ],
        ),
    ]

    inputs: list[str] = []
    outputs: list[str] = ["video"]

    modes = {"text": ModeDefaults(default=True)}

    height: int = Field(
        default=480,
        ge=64,
        description="Output height in pixels (must match model's training resolution).",
        json_schema_extra=ui_field_config(
            order=1, component="resolution", is_load_param=True
        ),
    )
    width: int = Field(
        default=768,
        ge=64,
        description="Output width in pixels (must match model's training resolution).",
        json_schema_extra=ui_field_config(
            order=1, component="resolution", is_load_param=True
        ),
    )

    max_latent_length: int = Field(
        default=9,
        ge=1,
        le=12,
        description=(
            "Number of latent frames to generate per call. ~33 video frames at "
            "max_latent_length=9 (the value used in the upstream README)."
        ),
        json_schema_extra=ui_field_config(order=2),
    )
    num_inference_steps: int = Field(
        default=64,
        ge=1,
        le=256,
        description="Number of autoregressive sampling steps.",
        json_schema_extra=ui_field_config(order=3),
    )
    num_diffusion_steps: int = Field(
        default=25,
        ge=1,
        le=128,
        description="Number of diffusion denoising steps per AR step.",
        json_schema_extra=ui_field_config(order=4),
    )
    guidance_scale: float = Field(
        default=5.0,
        ge=0.0,
        le=20.0,
        description="Classifier-free guidance scale.",
        json_schema_extra=ui_field_config(order=5),
    )
    motion_flow: float = Field(
        default=5.0,
        ge=0.0,
        le=20.0,
        description="Motion flow conditioning value.",
        json_schema_extra=ui_field_config(order=6),
    )
    base_seed: int = Field(
        default=42,
        ge=0,
        description="Random seed.",
        json_schema_extra=ui_field_config(order=7, is_load_param=True),
    )
    frame_rate: int = Field(
        default=12,
        ge=1,
        le=60,
        description="Native playback frame rate of generated clips.",
        json_schema_extra=ui_field_config(order=8, is_load_param=True),
    )
