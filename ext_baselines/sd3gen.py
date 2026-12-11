"""Frozen SD 3.5 Large generation helper shared by the external arms.

This reproduces ``lsda_gca/trajectory_backend.py:TrajectorySD3Backend`` step by
step (dtype, SDPA backend, latent init from a CPU generator, sampling
arguments) and adds nothing to the method: external arms must differ from
FULL only in the variable they study (guidance mechanism / prompt text).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Mapping

from .common import sha256_file


def _configure_sdpa(config: Mapping[str, Any]) -> None:
    import torch

    # Parity with the frozen runs: attention backend is SDPA and, when
    # ``fast_attn`` is false, only the math kernel stays enabled.
    if config.get("fast_attn", True):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    else:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def load_pipeline(
    config: Mapping[str, Any],
    *,
    pag: bool = False,
    pag_applied_layers: str | list[str] | None = None,
):
    """Load SD 3.5 Large (fp16) either as the plain or the PAG pipeline.

    ``pag_applied_layers`` selects which MMDiT blocks receive the
    perturbed-attention processors.  The diffusers SD3-PAG reference example
    uses ``["blocks.13"]`` with ``pag_scale=0.7``; the pipeline's own default
    (``blocks.1``) perturbs the first block only and destroys SD3.5 content in
    our smoke tests, so we never rely on that default.
    """
    import torch

    _configure_sdpa(config)
    if pag:
        try:
            from diffusers import StableDiffusion3PAGPipeline as pipeline_class
        except ImportError as exc:  # pragma: no cover - environment guard
            raise SystemExit(
                "StableDiffusion3PAGPipeline is unavailable in this diffusers build "
                "(expected >= 0.36: diffusers/pipelines/pag/pipeline_pag_sd_3.py)"
            ) from exc
    else:
        from diffusers import StableDiffusion3Pipeline as pipeline_class

    model_dir = str(config["model_dir"])
    if not Path(model_dir).is_dir():
        raise SystemExit(f"model_dir does not exist: {model_dir}")
    kwargs: dict[str, object] = {
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    if pag and pag_applied_layers is not None:
        kwargs["pag_applied_layers"] = pag_applied_layers
    pipe = pipeline_class.from_pretrained(model_dir, **kwargs)
    device = f"cuda:{int(config.get('gpu', 0))}"
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def make_latents(pipe, config: Mapping[str, Any], seed: int):
    """Latent tensor exactly as in the frozen backend (CPU generator, fp16 cast)."""
    import torch

    size = int(config["resolution"])
    scale = int(pipe.vae_scale_factor)
    channels = int(pipe.transformer.config.in_channels)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    latents = torch.randn(
        (1, channels, size // scale, size // scale),
        generator=generator,
        dtype=torch.float32,
    )
    return latents.to(pipe._execution_device, dtype=torch.float16)


def _call_signature(pipe) -> tuple[set[str], bool]:
    parameters = inspect.signature(pipe.__call__).parameters
    names = set(parameters)
    has_var_kw = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    return names, has_var_kw


def generate_image(
    pipe,
    prompt: str,
    config: Mapping[str, Any],
    *,
    seed: int,
    image_path: str | Path,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one deterministic sampling pass and write one PNG.

    ``extra`` carries arm-specific kwargs (e.g. ``pag_scale`` /
    ``pag_adaptive`` for PAG); kwargs the installed pipeline does not accept
    are reported instead of silently changing the protocol.
    """
    import torch

    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": int(config["resolution"]),
        "width": int(config["resolution"]),
        "latents": make_latents(pipe, config, seed),
        "num_inference_steps": int(config["steps"]),
        "guidance_scale": float(config["guidance"]),
        "max_sequence_length": int(config["max_sequence_length"]),
    }
    extras = dict(extra or {})
    names, has_var_kw = _call_signature(pipe)
    dropped: list[str] = []
    if not has_var_kw:
        for key in list(extras):
            if key not in names:
                dropped.append(key)
                extras.pop(key)
        kwargs.update(extras)
        with torch.inference_mode():
            result = pipe(**kwargs)
    else:  # pragma: no cover - defensive: newer pipelines may accept **kwargs
        kwargs.update(extras)
        try:
            with torch.inference_mode():
                result = pipe(**kwargs)
        except TypeError as exc:
            raise SystemExit(
                f"pipeline rejected sampling kwargs ({exc}); rerun "
                "`python -m ext_baselines.run_pag --probe` and inspect the signature"
            ) from exc
    image = result.images[0]
    image.save(image_path)
    return {
        "image_path": str(image_path),
        "image_sha256": sha256_file(image_path),
        "size": [int(image.width), int(image.height)],
        "dropped_kwargs": dropped,
        "accepted_call_params": sorted(names) if not has_var_kw else ["**kwargs"],
    }


def pag_processors(pipe) -> list[str]:
    """Class names of the attention processors currently installed."""
    processors = getattr(pipe.transformer, "attn_processors", {}) or {}
    return sorted({type(processor).__name__ for processor in processors.values()})


def probe(pipe) -> dict[str, Any]:
    """Cheap API introspection used before spending GPU hours."""
    names, has_var_kw = _call_signature(pipe)
    pag_attrs = sorted(name for name in dir(pipe) if "pag" in name.lower())
    processors = pag_processors(pipe)
    return {
        "pipeline_class": type(pipe).__name__,
        "call_params": sorted(names) if not has_var_kw else ["**kwargs"],
        "pag_related_attributes": pag_attrs,
        "attention_processors_after_load": processors,
        "pag_processor_loaded": any("pag" in name.lower() for name in processors),
    }
