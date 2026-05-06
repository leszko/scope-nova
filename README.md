# scope-nova

NOVA (Non-Quantized Video Autoregressive) text-to-video pipeline plugin for [Daydream Scope](https://github.com/daydreamlive/scope).

Wraps [BAAI/NOVA](https://github.com/baaivision/NOVA) — an ICLR 2025 autoregressive
diffusion model that generates short clips from a text prompt.

- Default model: `BAAI/nova-d48w1024-osp480` (480x768, ~33 frames per call).
- Mode: text-to-video.
- No audio output.

## Install

```bash
# editable, from this directory
uv pip install -e /home/user/scope-nova
# then restart Scope; the plugin auto-registers via the scope entry point
```

Or via Scope's plugin manager UI: paste `git+https://github.com/<your-fork>/scope-nova` once published.

## Try it

A ready-to-import workflow lives at:

- `examples/nova-text-to-video.scope-workflow.json`

Open Scope → Workflow Builder → Import → pick that file → Run.

## Status

- **CUDA (NVIDIA):** verified end-to-end on an RTX 5090. Load → start session
  → frames flow at ~1 chunk per 30 s. A captured frame for the prompt
  "Many spotted jellyfish pulsating under water" matches the prompt content.
- **Apple Silicon (M-series):** the plugin auto-selects MPS when CUDA is
  unavailable and falls back to CPU otherwise. fp32 is used in both cases
  (MPS still has gaps for fp16 on a few ops). `PYTORCH_ENABLE_MPS_FALLBACK=1`
  is set automatically so any unimplemented MPS ops fall back to CPU instead
  of aborting. **Untested upstream — expect minutes-per-clip on M1, faster on
  M3 Pro/Max.** If you hit a hard "op not implemented" error on MPS, set
  `device=cpu` on the pipeline (still works, just slower).
- **CPU only:** technically works (NOVA-T2V at 0.6B fits comfortably in
  unified memory). Useable for "let me try the model once" rather than
  iteration.
