"""FLUX.1-dev backend with per-step latent trajectory recording and regional repair.

Drop-in companion of ``trajectory_backend.TrajectorySD3Backend`` (same method
names and return records), re-expressed for FLUX's packed-token layout:

* a 1024px latent is ``(1, 16, 128, 128)``; FLUX packs 2x2 latent patches into
  ``(1, 4096, 64)`` tokens, so the ownership grid is 64x64 tokens;
* FLUX.1-dev is guidance-distilled -- there is no negative-prompt CFG, the
  guidance scale enters the transformer as an embedding.  Every expert is one
  batch-1 forward, exactly like the reference handoff implementation;
* trajectories are stored on CPU in the native ``bfloat16`` dtype (bit-exact
  round-trip), and repair moves one state to the accelerator per step.

Regional repair keeps the GCAG semantics untouched: cached groups read the
parent trajectory verbatim (``replay.replay`` composes ``M_C * zbar_{k+1}``),
active groups are re-denoised from the shared canvas with their edited group
prompts, and the per-group contributions are composed under the one-hot owner
masks.  No approximation is used: the FLUX FlowMatch scheduler is deterministic
(Euler), so the replay is reproducible step by step.
"""
import copy
import hashlib
import json
from pathlib import Path

import torch

from .io_utils import digest, file_hash
from .runtime import memory_snapshot
from .replay import Trajectory, check_schedule, expand_owner_mask, require_branch_step


DEFAULT_STEPS = 50
DEFAULT_GUIDANCE = 3.5
DEFAULT_RESOLUTION = 1024
TOKENS_PER_LATENT = 2  # FLUX packs a 2x2 latent patch into one token
# Same relative position as SD3.5's 7/14/21/28 on a 28-step schedule
# (25/50/75/100 %), expressed as 1-based 50-step iterations.
DEFAULT_CAPTURE_STEPS = (13, 25, 38, 50)
DEFAULT_CAPTURE_LAYERS = (0, 9)
CAPTURE_CHUNK = 512


def to_cpu_bf16(tensor):
    """Copy one recorded state to CPU bfloat16 (bit-exact, native FLUX dtype)."""
    return tensor.detach().to("cpu", dtype=torch.bfloat16, copy=True)


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096,
                    base_shift=0.5, max_shift=1.15):
    """Default FLUX schedule shift (same formula as diffusers)."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def set_schedule(scheduler, steps, device, seq_len):
    """Install the native FLUX sigmas on ``scheduler`` and return its timesteps.

    The pipeline passes ``sigmas=linspace(1, 1/steps, steps)`` and the dynamic
    shift ``mu``; doing the same here keeps the parent trajectory's recorded
    timesteps and the repair schedulers on the pipeline's native schedule.
    """
    import numpy as np
    sigmas = np.linspace(1.0, 1.0 / steps, steps)
    config = getattr(scheduler, "config", {}) or {}
    kwargs = {"sigmas": sigmas}
    if seq_len:
        kwargs["mu"] = calculate_shift(
            seq_len,
            config.get("base_image_seq_len", 256),
            config.get("max_image_seq_len", 4096),
            config.get("base_shift", 0.5),
            config.get("max_shift", 1.15))
    try:
        scheduler.set_timesteps(steps, device=device, **kwargs)
    except TypeError:
        # Older diffusers: no mu kwarg. Dynamic shifting is off there anyway.
        scheduler.set_timesteps(steps, device=device, sigmas=sigmas)
    return scheduler.timesteps


def expert_scheduler(pipe, steps, seq_len, branch_step, device):
    """Fresh scheduler aligned to the native schedule, positioned at k0."""
    scheduler = copy.deepcopy(pipe.scheduler)
    set_schedule(scheduler, steps, device, seq_len)
    # Positional state, never inferred: the parent's recorded timesteps stay
    # authoritative and replay.check_schedule verifies the alignment.
    scheduler._begin_index = branch_step
    scheduler._step_index = branch_step
    return scheduler


def _guidance_tensor(guidance, batch, device):
    if torch.is_tensor(guidance):
        return guidance.to(device=device).reshape(-1)
    return torch.full((batch,), float(guidance), device=device, dtype=torch.float32)


def flux_forward(pipe, tokens, img_ids, timestep, prompt_embeds, pooled,
                 txt_ids, guidance):
    """One FLUX transformer forward on packed tokens.

    Guidance is per-row (distilled guidance embedding); the timestep is scaled
    by 1000 as in the FLUX pipeline / reference handoff.
    """
    batch = tokens.shape[0]
    if timestep.numel() == 1:
        ts = timestep.expand(batch)
    elif timestep.numel() == batch:
        ts = timestep
    else:
        raise ValueError("timestep rows %r != batch %d"
                         % (tuple(timestep.shape), batch))
    ts = ts.to(tokens.dtype) / 1000.0
    guidance = _guidance_tensor(guidance, batch, tokens.device)
    return pipe.transformer(
        hidden_states=tokens,
        timestep=ts,
        guidance=guidance,
        pooled_projections=pooled,
        encoder_hidden_states=prompt_embeds,
        txt_ids=txt_ids,
        img_ids=img_ids,
        return_dict=False,
    )[0]


def group_velocities(pipe, shared, img_ids, timestep, conditions, guidance,
                     on_group=None):
    """Per-group FLUX velocity, one batch-1 forward per active group.

    Serial per-group forwards keep the peak at the single-candidate size; the
    composition below is a per-cell sum, which is exactly Eq.(gca_replay).
    ``on_group(index)`` is called right before each forward for memory auditing.
    """
    velocities = []
    for index, (embeds, pooled, txt_ids) in enumerate(conditions):
        if on_group is not None:
            on_group(index)
        noise = flux_forward(pipe, shared, img_ids, timestep, embeds, pooled,
                             txt_ids, guidance)
        velocities.append(noise.float())
    return velocities


def encode_conditions(pipe, prompts, max_sequence_length):
    """Encode one prompt per active group; returns (embeds, pooled, txt_ids)."""
    conditions = []
    for prompt in prompts:
        embeds, pooled, txt_ids = pipe.encode_prompt(
            prompt, max_sequence_length=max_sequence_length)
        conditions.append((embeds, pooled, txt_ids))
    return conditions


def _load_attention_helpers():
    """Lazy import of the diffusers internals used for exact QK recomputation."""
    try:
        from diffusers.models.embeddings import apply_rotary_emb
        from diffusers.models.transformers.transformer_flux import (
            _get_qkv_projections)
    except Exception as error:  # pragma: no cover - covered by the real smoke
        raise RuntimeError(
            "FLUX attention capture needs diffusers joint-attention internals "
            "(>=0.39): %s" % error)
    return apply_rotary_emb, _get_qkv_projections


def segment_token_indices(prompt, spans, tokenizer):
    """Map every prompt segment to its T5 token positions in the text stream."""
    from .tokenization import token_spans
    mapping = token_spans(prompt, spans, tokenizer)
    return {sid: sorted(set(int(i) for i in indices))
            for sid, indices in mapping.items() if indices}


class FluxCapture:
    """Image-query -> text-key attention maps for FLUX's joint blocks.

    Mirrors ``attention_capture.Capture`` (SD3): one map per segment lives on the
    64x64 packed-token grid and is averaged over heads, over the segment's own
    text tokens, and over every captured (layer, step).  Only the text-key
    columns of the joint softmax are read; the normaliser still spans all joint
    keys, exactly like SD3's ``softmax_keys: all_joint_keys``.

    Memory: image queries are processed in chunks, so the largest live score
    block is ``heads * chunk * (text+image)``; per-segment maps are the only
    accumulated state (~4k float64 per segment).
    """

    def __init__(self, segment_indices, steps, text_len, grid, layers,
                 chunk_size=CAPTURE_CHUNK):
        self.steps = set(int(s) for s in steps)
        self.layers = tuple(int(i) for i in layers)
        self.text_len = int(text_len)
        if len(grid) != 2:
            raise ValueError("capture grid must have two axes")
        self.grid = (int(grid[0]), int(grid[1]))
        self.chunk_size = int(chunk_size)
        self.segment_indices = {
            sid: [int(i) for i in ids if 0 <= int(i) < self.text_len]
            for sid, ids in segment_indices.items()}
        self.segment_indices = {sid: ids for sid, ids in
                                self.segment_indices.items() if ids}
        self.step = 0
        self.count = 0
        self.maps = {
            sid: torch.zeros(self.grid[0] * self.grid[1], dtype=torch.float64)
            for sid in self.segment_indices}

    def active(self, step, layer):
        return bool(self.segment_indices and int(step) in self.steps
                    and int(layer) in self.layers)

    def add(self, probs, rows):
        """Accumulate text-key probabilities for one image-query chunk.

        ``probs`` is ``(heads, len(rows), keys)`` over the joint keys; only the
        first ``text_len`` key columns (the text stream) are read.  The value
        for a segment is the mean over its text tokens and over heads.
        """
        for sid, indices in self.segment_indices.items():
            block = probs[:, :, indices].mean(dim=-1).mean(dim=0)
            self.maps[sid][rows] += block.detach().double().cpu()

    def record(self, attn, hidden_states, encoder_hidden_states,
               image_rotary_emb=None):
        if encoder_hidden_states is None:
            raise ValueError("FLUX attention capture needs the text stream")
        heads = int(attn.heads)
        with torch.no_grad():
            if getattr(attn, "fused_projections", False):
                _, get_qkv = _load_attention_helpers()
                query, key, _, enc_query, enc_key, _ = get_qkv(
                    attn, hidden_states, encoder_hidden_states)
            else:
                query = attn.to_q(hidden_states)
                key = attn.to_k(hidden_states)
                enc_query = attn.add_q_proj(encoder_hidden_states)
                enc_key = attn.add_k_proj(encoder_hidden_states)
            if enc_query is None or enc_key is None:
                raise ValueError("FLUX double-stream attention lacks added QK")
            query = query.unflatten(-1, (heads, -1))
            key = key.unflatten(-1, (heads, -1))
            enc_query = enc_query.unflatten(-1, (heads, -1))
            enc_key = enc_key.unflatten(-1, (heads, -1))

            def norm(module, value):
                return module(value) if module is not None else value

            query = norm(getattr(attn, "norm_q", None), query)
            key = norm(getattr(attn, "norm_k", None), key)
            enc_query = norm(getattr(attn, "norm_added_q", None), enc_query)
            enc_key = norm(getattr(attn, "norm_added_k", None), enc_key)
            # Joint sequence order is [text, image] in FluxAttnProcessor.
            q = torch.cat([enc_query, query], dim=1)
            k = torch.cat([enc_key, key], dim=1)
            if image_rotary_emb is not None:
                apply_rotary_emb, _ = _load_attention_helpers()
                q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
                k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
            q = q.transpose(1, 2)  # (1, heads, text+image, dim)
            k = k.transpose(1, 2)
            scale = q.shape[-1] ** -0.5
            seq = q.shape[2]
            n_image = seq - self.text_len
            if n_image != self.maps[next(iter(self.maps))].numel():
                raise ValueError("capture image tokens do not match the grid")
            for start in range(0, n_image, self.chunk_size):
                stop = min(start + self.chunk_size, n_image)
                rows = torch.arange(start, stop, device=q.device)
                keys = k[0].transpose(-1, -2)  # (heads, dim, joint tokens)
                scores = q[0][:, self.text_len + rows] @ keys
                probs = (scores.float() * scale).softmax(dim=-1)
                self.add(probs, slice(start, stop))
        self.count += 1

    def serializable(self):
        if self.segment_indices and not self.count:
            raise ValueError("No attention collected at configured steps")
        maps = {sid: (values / self.count).tolist()
                for sid, values in self.maps.items()}
        if maps and any(len(v) != self.grid[0] * self.grid[1]
                        for v in maps.values()):
            raise ValueError("Image token grid mismatch")
        return {"grid": list(self.grid), "segment_maps": maps,
                "samples": self.count, "steps": sorted(self.steps),
                "layers": list(self.layers),
                "direction": "image_query_to_text_key",
                "softmax_keys": "all_joint_keys", "encoder": "T5",
                "backend": "flux"}


class FluxRecordingProcessor:
    """Read-only capture wrapper; the original processor still runs the model."""

    def __init__(self, original, capture, layer):
        self.original = original
        self.capture = capture
        self.layer = int(layer)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None, **kwargs):
        if (encoder_hidden_states is not None
                and self.capture.active(self.capture.step, self.layer)):
            if attention_mask is not None:
                raise ValueError(
                    "Masked joint attention needs explicit mask-aware recording")
            self.capture.record(attn, hidden_states, encoder_hidden_states,
                                image_rotary_emb)
        return self.original(
            attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask, image_rotary_emb=image_rotary_emb,
            **kwargs)


class FluxTrajectoryBackend:
    """FLUX.1-dev trajectory backend (interface-compatible with SD3.5 GCA)."""

    def __init__(self, model_dir, config, *, allow_generation=False, pipe=None):
        self.config = dict(config or {})
        self.config.setdefault("model_type", "flux")
        self.config["model_dir"] = str(model_dir)
        self.config.setdefault("resolution", DEFAULT_RESOLUTION)
        self.config.setdefault("steps", DEFAULT_STEPS)
        guidance = self.config.get("guidance_scale", self.config.get("guidance",
                                                                     DEFAULT_GUIDANCE))
        self.config["guidance_scale"] = float(guidance)
        # batch_runner._run_repair also reads config["guidance"]; both bases
        # expose the distilled guidance scale there for a uniform provenance.
        self.config["guidance"] = float(guidance)
        self.config.setdefault("max_sequence_length", 512)
        self.config.setdefault("capture_steps", [])
        self.capture_steps = [int(s) for s in
                              (self.config.get("capture_steps") or [])]
        self.capture_layers = [int(i) for i in
                               (self.config.get("capture_layers")
                                or DEFAULT_CAPTURE_LAYERS)]
        # Attention capture is opt-in: the draft writes observations, the
        # repair does not need them and stays capture-free like SD3.
        self.attention_available = bool(self.capture_steps)
        self.config.setdefault("seed", 201)
        steps = int(self.config["steps"])
        if steps < 2:
            raise ValueError("FLUX steps must be >= 2, got %d" % steps)
        self.config["branch_step"] = int(self.config.get("branch_step",
                                                         steps // 2))
        self.allow_generation = bool(allow_generation)
        self.device = torch.device(self.config.get("device") or
                                   ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pipe = pipe if pipe is not None else self._load_pipe(str(model_dir))
        scale = int(self.pipe.vae_scale_factor)
        latent_side = int(self.config["resolution"]) // scale
        token_side = latent_side // TOKENS_PER_LATENT
        # batch_runner.latent_grid() consults this attribute: ownership masks
        # live on FLUX's packed 64x64 token grid, not on the 128x128 latent grid.
        self.latent_grid_hw = (token_side, token_side)
        self._latent_side = latent_side
        self._pixel_side = int(self.config["resolution"])
        self._seq_len = token_side * token_side
        self._dtype = torch.bfloat16
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)

    # ------------------------------------------------------------------ setup
    def _load_pipe(self, model_dir):
        from diffusers import FluxPipeline
        pipe = FluxPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                            local_files_only=True)
        pipe.to(self.device)
        return pipe

    def _require_generation(self):
        if not self.allow_generation:
            raise RuntimeError("generation disabled: allow_generation=False")

    def _text_encoders_to(self, device):
        """Park FLUX's CLIP+T5 encoders (encoded per prompt, not per step)."""
        for name in ("text_encoder", "text_encoder_2"):
            module = getattr(self.pipe, name, None)
            if module is not None:
                module.to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _encode(self, prompt):
        self._text_encoders_to(self.device)
        try:
            embeds, pooled, txt_ids = self.pipe.encode_prompt(
                prompt, max_sequence_length=self.config["max_sequence_length"])
        finally:
            self._text_encoders_to("cpu")
        return embeds, pooled, txt_ids

    def _length_allowed(self, prompt):
        tokenizer = getattr(self.pipe, "tokenizer_2", None)
        if tokenizer is None:
            tokenizer = getattr(self.pipe, "tokenizer", None)
        if tokenizer is None:
            return True
        ids = tokenizer(prompt, truncation=False)["input_ids"]
        return len(ids) <= int(self.config["max_sequence_length"])

    def _prepare_initial(self, seed):
        channels = int(self.pipe.transformer.config.in_channels) // 4
        height = width = self._latent_side
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latents = torch.randn((1, channels, height, width), generator=generator,
                              dtype=torch.float32).to(self.device, dtype=self._dtype)
        packed = self.pipe._pack_latents(latents, 1, channels, height, width)
        img_ids = self.pipe._prepare_latent_image_ids(
            1, height // TOKENS_PER_LATENT, width // TOKENS_PER_LATENT,
            self.device, self._dtype)
        return packed, img_ids

    # -------------------------------------------------------------- generation
    def _run(self, prompt, seed, record, spans=None):
        """Native FLUX denoising; optionally records every 4-D latent state.

        With ``spans`` and non-empty ``capture_steps`` the double-stream joint
        attention is read at the configured layers/steps; the processors are
        restored in ``finally`` so generation itself is untouched.
        """
        self._require_generation()
        token_audit = {"allowed": self._length_allowed(prompt),
                       "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
        if not token_audit["allowed"]:
            return None, None, None, token_audit, None
        embeds, pooled, txt_ids = self._encode(prompt)
        packed, img_ids = self._prepare_initial(seed)
        capture = None
        originals = {}
        if self.attention_available and spans:
            mapping = segment_token_indices(prompt, spans, self.pipe.tokenizer_2)
            capture = FluxCapture(mapping, self.capture_steps,
                                  embeds.shape[1], self.latent_grid_hw,
                                  self.capture_layers)
            blocks = self.pipe.transformer.transformer_blocks
            for layer in self.capture_layers:
                if not 0 <= layer < len(blocks):
                    raise ValueError("capture layer %d outside 0..%d"
                                     % (layer, len(blocks) - 1))
                attn = blocks[layer].attn
                originals[layer] = attn.processor
                attn.set_processor(
                    FluxRecordingProcessor(originals[layer], capture, layer))
        scheduler = copy.deepcopy(self.pipe.scheduler)
        timesteps = set_schedule(scheduler, int(self.config["steps"]),
                                 self.device, self._seq_len)
        states = []
        if record:
            states.append(to_cpu_bf16(self.pipe._unpack_latents(
                packed, self._pixel_side, self._pixel_side,
                self.pipe.vae_scale_factor)))
        try:
            with torch.inference_mode():
                for index, timestep in enumerate(timesteps):
                    if capture is not None:
                        capture.step = index + 1
                    noise = flux_forward(self.pipe, packed, img_ids, timestep,
                                         embeds, pooled, txt_ids,
                                         self.config["guidance_scale"])
                    packed = scheduler.step(noise, timestep, packed,
                                            return_dict=False)[0].to(self._dtype)
                    if record:
                        states.append(to_cpu_bf16(self.pipe._unpack_latents(
                            packed, self._pixel_side, self._pixel_side,
                            self.pipe.vae_scale_factor)))
        finally:
            if originals:
                blocks = self.pipe.transformer.transformer_blocks
                for layer, original in originals.items():
                    blocks[layer].attn.set_processor(original)
        return (packed, states, [float(t) for t in timesteps], token_audit,
                capture)

    def _write_attention(self, out, capture, prompt, seed, image_sha256):
        records = capture.serializable()
        records.update(prompt_hash=digest(prompt), seed=int(seed),
                       image_sha256=image_sha256,
                       config_hash=digest(self.config))
        path = Path(out) / "attention.json"
        path.write_text(json.dumps(records, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        return str(path)

    def generate_fast(self, prompt, spans, seed, out_dir, *, capture=False):
        """Direct generation (baseline / FULL / full_image arm)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        packed, _, _, audit, capture_obj = self._run(
            prompt, seed, record=False, spans=spans if capture else None)
        (out / "token-audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        if packed is None:
            return {"ok": False, "status": "length_blocked_full"}
        image = self.decode(packed)
        image_path = out / "image.png"
        image.save(image_path)
        attention_path = None
        if capture and capture_obj is not None and capture_obj.count:
            attention_path = self._write_attention(
                out, capture_obj, prompt, seed, file_hash(image_path))
        return {"ok": True, "image_path": str(image_path),
                "image_sha256": file_hash(image_path), "seed": seed,
                "attention_path": attention_path,
                "attention_available": attention_path is not None}

    def generate_with_trajectory(self, prompt, spans, seed, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        packed, states, timesteps, audit, capture_obj = self._run(
            prompt, seed, record=True, spans=spans)
        (out / "token-audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        if packed is None:
            return {"ok": False, "status": "length_blocked_full"}
        image = self.decode(packed)
        image_path = out / "image.png"
        image.save(image_path)
        image_sha = file_hash(image_path)
        attention_path = None
        if capture_obj is not None and capture_obj.count:
            attention_path = self._write_attention(
                out, capture_obj, prompt, seed, image_sha)
        metadata = {
            "model": self.config["model_dir"],
            "scheduler": type(self.pipe.scheduler).__name__,
            "timesteps": timesteps,
            "seed": seed,
            "initial_hash": _tensor_sha256(states[0]),
            "layout_hash": digest({"prompt": prompt, "spans": spans}),
            "owners_hash": None,
            "conditions_hash": digest({"prompt": prompt}),
            "resolution": int(self.config["resolution"]),
            "steps": int(self.config["steps"]),
            "guidance": float(self.config["guidance_scale"]),
            "backend": "flux",
        }
        trajectory = Trajectory(
            "traj_%s" % digest({"prompt": prompt})[:16], metadata,
            states).validate()
        return {"ok": True, "image_path": str(image_path),
                "attention_path": attention_path,
                "attention_available": attention_path is not None,
                "image_sha256": image_sha, "trajectory": trajectory,
                "timesteps": timesteps, "mu": None, "seed": seed,
                "condition_hash": metadata["conditions_hash"]}

    def decode(self, latent):
        """Decode a packed (B,S,C) or dense (B,C,H,W) FLUX latent to a PIL image."""
        pipe = self.pipe
        with torch.inference_mode():
            if latent.ndim == 3:
                dense = pipe._unpack_latents(latent, self._pixel_side,
                                             self._pixel_side,
                                             pipe.vae_scale_factor)
            else:
                dense = latent
            dense = dense.to(self.device, dtype=pipe.vae.dtype)
            scaled = dense / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
            decoded = pipe.vae.decode(scaled, return_dict=False)[0]
            return pipe.image_processor.postprocess(decoded, output_type="pil")[0]

    # ----------------------------------------------------------------- repair
    def repair_with_trajectory(self, scene, state, parent, owners, branch_step,
                               out_dir, active_group_ids, group_prompts):
        """Regional repair on FLUX (Eq.(gca_replay), packed-token experts).

        Cached groups read the parent trajectory verbatim; active groups are
        re-denoised from the shared canvas under their edited group prompts and
        their scheduler candidate is committed inside the group's one-hot owner
        mask.  Bytes: per-group forward is batch 1 (FLUX has no CFG batch), so
        the peak is one candidate, not 2*|active|.
        """
        from .replay import replay
        pipe = self.pipe
        self._require_generation()
        parent.validate()
        if parent.states[0].device.type != "cpu":
            raise ValueError(
                "parent trajectory must live on CPU (memory contract); "
                "repair moves one state to the device per step")
        n = len(parent.states) - 1
        bs = require_branch_step(branch_step, n)
        active = [g for g in active_group_ids if g in owners]
        missing = [g for g in active_group_ids if g not in owners]
        if missing:
            raise ValueError("Active group(s) absent from ownership masks: %r"
                             % (missing,))
        if not active:
            raise ValueError("No active group inside owners")
        unknown = [g for g in active if g not in group_prompts]
        if unknown:
            raise ValueError("Missing group condition for %r" % (unknown,))
        device = self.device
        cpu = parent.states[0].device
        dtype = parent.states[0].dtype
        own_dtype = dtype
        channels = int(pipe.transformer.config.in_channels) // 4
        height = width = self._latent_side
        timesteps = set_schedule(copy.deepcopy(pipe.scheduler), n, device,
                                 self._seq_len)
        check_schedule(parent.metadata["timesteps"], timesteps)
        schedulers = {g: expert_scheduler(pipe, n, self._seq_len, bs, device)
                      for g in active}
        prompts = [group_prompts[g] for g in active]
        self._text_encoders_to(device)
        conditions = encode_conditions(pipe, prompts,
                                       self.config["max_sequence_length"])
        self._text_encoders_to("cpu")
        img_ids = pipe._prepare_latent_image_ids(
            1, height // TOKENS_PER_LATENT, width // TOKENS_PER_LATENT,
            device, self._dtype)
        owners_cpu = {gid: expand_owner_mask(mask.to(cpu, dtype=own_dtype),
                                             parent.states[0])
                      for gid, mask in owners.items()}
        masks = {g: owners_cpu[g].to(device) for g in active}
        active_union = torch.zeros_like(owners_cpu[active[0]])
        for g in active:
            active_union = torch.clamp(active_union + owners_cpu[g], 0, 1)
        audit = []
        memory = []
        guidance = self.config["guidance_scale"]

        def sample_group(index):
            alloc, peak = memory_snapshot()
            memory.append({"group": active[index], "alloc": alloc, "peak": peak})

        with torch.inference_mode():
            def update(k, current, ids):
                shared = current.to(device, dtype=self._dtype)
                packed = pipe._pack_latents(shared, 1, channels, height, width)
                timestep = timesteps[k]
                velocities = group_velocities(
                    pipe, packed, img_ids, timestep, conditions, guidance,
                    on_group=sample_group)
                canvas = shared
                for g, noise in zip(active, velocities):
                    candidate = schedulers[g].step(
                        noise.to(canvas.dtype), timestep, packed,
                        return_dict=False)[0]
                    candidate = pipe._unpack_latents(
                        candidate, self._pixel_side, self._pixel_side,
                        pipe.vae_scale_factor
                    ).to(canvas.dtype)
                    canvas = torch.where(masks[g] > 0, candidate, canvas)
                frozen_mask = 1 - active_union
                cached_cells = int(frozen_mask.sum())
                if cached_cells:
                    delta = canvas.to(cpu, dtype=own_dtype) - parent.states[k + 1]
                    prod = frozen_mask * delta
                    frozen = float(prod.abs().max())
                else:
                    frozen = 0.0
                audit.append({"step": k, "frozen_delta_max": frozen,
                              "active_latent_cells": int(active_union.sum()),
                              "cached_latent_cells": cached_cells})
                return canvas.to(cpu, dtype=own_dtype)

            mask_hash = hashlib.sha256(b"".join(
                to_cpu_bf16(owners_cpu[gid]).view(torch.uint8).numpy().tobytes()
                for gid in sorted(owners_cpu)
            )).hexdigest()
            meta = dict(parent.metadata)
            meta.update(
                conditions_hash=digest({"values": state["values"],
                                         "active_group_ids": list(active)}),
                mask_owners_hash=mask_hash,
                active_group_ids=list(active),
                active_group_prompts={g: prompts[i] for i, g in enumerate(active)},
                requested_scope="regional_reuse")
            candidate_id = "traj_child_%s_bs%d" % (
                digest({"parent": parent.id, "cond": meta["conditions_hash"],
                         "bs": bs})[:16], bs)
            trajectory = replay(parent, owners_cpu, active, update,
                                candidate_id=candidate_id, metadata=meta,
                                branch_step=bs)
        image = self.decode(trajectory.states[-1])
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        image.save(out / "image.png")
        step_audit = trajectory.metadata["step_audit"]
        coverage = {gid: float(m.to(torch.float32).mean())
                    for gid, m in owners_cpu.items()}
        cached = [g["id"] for g in scene["groups"] if g["id"] not in active]
        return {
            "ok": True, "mode": "regional_reuse",
            "image_path": str(out / "image.png"), "trajectory": trajectory,
            "branch_step": bs, "n_steps": n, "replayed_steps": n - bs,
            "n_steps_skipped": bs * len(active),
            "active_groups": list(active), "cached_groups": cached,
            "mask_coverage": coverage, "memory": memory,
            "audit": [{"step": a["step"], "active_groups": list(active),
                       "cached_max_error": a["cached_max_error"],
                       "frozen_delta_max": b["frozen_delta_max"],
                       "active_latent_cells": b["active_latent_cells"]}
                      for a, b in zip(step_audit, audit)],
            "attention_path": None, "attention_available": False,
            "image_sha256": file_hash(out / "image.png"),
            "condition_hash": meta["conditions_hash"],
            "trajectory_id": trajectory.id,
        }


def _tensor_sha256(tensor):
    data = tensor.detach().cpu().contiguous()
    if data.dtype == torch.bfloat16:
        data = data.view(torch.uint8)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()
