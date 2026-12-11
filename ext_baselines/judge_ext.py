"""Judge the external baseline arms with the *frozen* offline evaluator.

``offline_eval`` only knows the six published arms; its manifest parser calls
``normalize_arm`` which raises on unknown names.  This wrapper registers the
three external arms (labels only, no scoring change) and then hands the argv
straight to the frozen CLI, so the observer prompt, config sha, cache key and
statistics stay byte-identical to the published runs.

Examples
--------
    python -m ext_baselines.judge_ext judge \
        --manifest output/external_baselines/pag/images_manifest.jsonl \
                 output/external_baselines/prompt_enhancer/images_manifest.jsonl \
                 output/external_baselines/visual_prompter/images_manifest.jsonl \
        --checklist /path/to/checklist_frozen_v1.json \
        --out output/external_baselines/judge --workers 64

    # inspect / aggregate with the same wrapper
    python -m ext_baselines.judge_ext score --judge ... --checklist ... --out ...
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path


def _ensure_import_path() -> None:
    """Make ``offline_eval`` and ``ext_baselines`` importable from any cwd."""
    repo = Path(__file__).resolve().parents[1]  # lsda-max
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def _install_jpeg_display_condition(quality: int = 95) -> None:
    """Swap the judge's display encoding from PNG to JPEG-1024.

    Network audit (2026-11-14): the link to the GLM endpoint collapsed to
    ~25 KB/s per connection mid-run, so 1024-px PNG payloads (~1.6 MB) took
    60-160 s per call even though inference needs ~10 s.  JPEG q=95 at the
    same 1024 px is ~0.24 MB (7x smaller) and keeps the visual evidence the
    observer prompt asks about (colours, materials, patterns, components).
    The frozen observer *prompt*, checklist, model, temperature, max_tokens
    and k are untouched; only the display encoding changes, and the
    deviation is recorded in ``judge_config.json`` (``image_format: jpeg``)
    plus an explicit ``--display-condition jpeg1024``.

    Enabled with ``EXT_JUDGE_JPEG=1``; the default stays byte-identical to
    the published PNG-1024 protocol.
    """
    from offline_eval import config as eval_config
    from offline_eval import observer as eval_observer

    base_cls = eval_config.ObserverConfig

    class JpegObserverConfig(base_cls):  # type: ignore[misc, valid-type]
        def __init__(self, **kwargs: object) -> None:
            kwargs.setdefault("image_format", "jpeg")
            super().__init__(**kwargs)

    eval_config.ObserverConfig = JpegObserverConfig  # type: ignore[assignment]
    eval_observer.ObserverConfig = JpegObserverConfig  # type: ignore[assignment]

    prepared_passthrough = os.environ.get(
        "EXT_JUDGE_PREPARED", ""
    ).strip() not in ("", "0", "false", "False")

    def prepare_image(source, config):  # type: ignore[no-untyped-def]
        from PIL import Image

        if isinstance(source, (bytes, bytearray)):
            data = bytes(source)
        else:
            data = Path(source).read_bytes()
        if prepared_passthrough:
            # The image was already encoded by the *same* Pillow path on the
            # machine that produced the cached entries (see
            # server_missing_pack.py).  Re-encoding it would change the bytes
            # and therefore the cache key, so keep it verbatim; the recorded
            # sha is the sha of the shipped file.
            with Image.open(io.BytesIO(data)) as image:
                source_format = (image.format or "").upper()
                width, height = image.size
            return eval_observer.PreparedImage(
                data,
                hashlib.sha256(data).hexdigest(),
                config.display_condition,
                width=width,
                height=height,
                converted=True,
                source_format=source_format or "JPEG",
            )
        with Image.open(io.BytesIO(data)) as image:
            source_format = (image.format or "").upper()
            rgb = image.convert("RGB")
            side = int(config.image_max_side or 1024)
            if max(rgb.size) > side:
                rgb.thumbnail((side, side))
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=quality, subsampling=0)
            out = buffer.getvalue()
        return eval_observer.PreparedImage(
            out,
            hashlib.sha256(out).hexdigest(),
            config.display_condition,
            width=rgb.size[0],
            height=rgb.size[1],
            converted=True,
            source_format=source_format or "PNG",
        )

    eval_observer.prepare_image = prepare_image  # type: ignore[assignment]


def main(argv: list[str] | None = None) -> int:
    _ensure_import_path()
    from ext_baselines.common import register_ext_arms

    register_ext_arms()
    if os.environ.get("EXT_JUDGE_JPEG", "").strip() not in ("", "0", "false", "False"):
        quality = int(os.environ.get("EXT_JUDGE_JPEG_QUALITY", "95"))
        _install_jpeg_display_condition(quality)
        print(f"[judge_ext] jpeg display condition enabled (quality={quality})")
    from offline_eval.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
