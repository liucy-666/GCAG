"""SD3 backend with per-step latent trajectory recording and regional repair.

SD3 generation, attention recording and regional replay live in this backend. z[0] is the initial noise; z[k+1] is the state after step k (matches
replay.Trajectory). Regional repair branches from a recorded parent trajectory:
cached groups read parent states at every step; active groups are re-denoised
by a group-prompt expert from branch_step onward. Pixel invariance of cached
regions is NOT claimed (VAE decode coupling); whole-scene review decides.
Repair runs one batch-2 transformer forward per active group so the peak stays
at the baseline CFG batch size instead of 2*|active|.
"""
import hashlib
import json
import os
from pathlib import Path

import torch

from .runtime import memory_snapshot
from .io_utils import digest, write_json, file_hash
from .tokenization import length_audit, token_spans
from .attention_capture import Capture, RecordingProcessor
from .replay import (Trajectory, check_schedule, expand_owner_mask,
                     require_branch_step)


def text_encoders_on_cpu():
    """Plan-B memory mode: keep the text encoders on CPU and pre-encode there.

    The denoising forwards never touch the encoders, so encoding on CPU removes
    their ~11 GB from the generation peak — that is what lets two SD3.5
    processes share one 80 GB card. Opt-in via GENLSDA_TE_CPU=1 so the default
    path stays exactly as before."""
    return os.environ.get("GENLSDA_TE_CPU", "0") == "1"


def attention_slicing_enabled():
    """Plan-B2 memory mode: slice attention in the transformer forward.

    Slicing trades a little speed for a much smaller activation peak, which is
    what decides whether two SD3.5 processes can share one 80 GB card. Opt-in via
    GENLSDA_ATTN_SLICE=1 so the default path stays exactly as before."""
    return os.environ.get("GENLSDA_ATTN_SLICE", "0") == "1"


def to_cpu_fp16(tensor):
    """Copy one recorded step to CPU float16.

    The draft trajectory is the memory-heavy part of GCA (a 1024px SD3.5 step is
    a few MB; 29 of them are kept). States live on CPU in float16 and
    ``repair_with_trajectory`` moves single states back per step, so the
    accelerator never holds the whole trajectory.
    """
    return tensor.detach().to("cpu", dtype=torch.float16, copy=True)


def prepare_schedule(pipe, latents, steps):
    from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import (
        calculate_shift, retrieve_timesteps)
    scheduler_kwargs = {}
    if pipe.scheduler.config.get("use_dynamic_shifting", None):
        _, _, height, width = latents.shape
        image_seq_len = (height // pipe.transformer.config.patch_size) * (
            width // pipe.transformer.config.patch_size)
        scheduler_kwargs["mu"] = calculate_shift(
            image_seq_len,
            pipe.scheduler.config.get("base_image_seq_len", 256),
            pipe.scheduler.config.get("max_image_seq_len", 4096),
            pipe.scheduler.config.get("base_shift", 0.5),
            pipe.scheduler.config.get("max_shift", 1.16))
    timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, pipe._execution_device,
                                      **scheduler_kwargs)
    return timesteps, scheduler_kwargs.get("mu")


def transformer_pair(pipe, latents, timestep, prompt_embeds, pooled_prompt_embeds,
                     *, expand_cfg=True):
    if expand_cfg:
        latent_input = torch.cat([latents, latents], dim=0)
    else:
        # Caller already built the CFG batch (serial repair passes two rows).
        latent_input = latents
    batch = latent_input.shape[0]
    # Expand a scalar timestep to the actual batch so the conditioning stays
    # aligned with the embeddings instead of assuming the two-row prompt case.
    if timestep.numel() == 1:
        timestep = timestep.expand(batch)
    elif timestep.numel() != batch:
        raise ValueError("timestep rows %r != CFG batch %d"
                         % (tuple(timestep.shape), batch))
    return pipe.transformer(
        hidden_states=latent_input,
        timestep=timestep,
        encoder_hidden_states=prompt_embeds,
        pooled_projections=pooled_prompt_embeds,
        joint_attention_kwargs=None,
        return_dict=False)[0]


def serial_group_velocities(pipe, shared, timestep, pairs, guidance, on_group=None):
    """Per-group CFG velocity, one batch-2 forward per active group.

    Repair used to batch every active group into one 2*|H|-row transformer call
    (p0001: batch 4 vs the baseline's 2, doubling the logits buffers and causing
    the OOM). Velocity is linear in the mask, ownership masks are one-hot and
    sum to one, so computing each group at batch 2 (its own prompt) and
    composing under that group's mask is mathematically identical -- Eq.
    (gca_replay) is a per-cell sum of M_g * Phi_k. ``on_group(index)`` is called
    right before each forward so the caller can record live memory.
    """
    velocities = []
    for index, (pair_embeds, pair_pooled) in enumerate(pairs):
        if on_group is not None:
            on_group(index)
        rows = transformer_pair(pipe, torch.cat([shared, shared], dim=0), timestep,
                                pair_embeds, pair_pooled, expand_cfg=False)
        uncond, cond = rows[0:1], rows[1:2]
        velocities.append(uncond + guidance * (cond - uncond))
    return velocities


def encode_group_prompts(pipe, prompts, max_sequence_length, device=None):
    positives, positive_pooled = [], []
    negative = negative_pooled = None
    encode_device = pipe._execution_device if device is None else device
    for index, prompt in enumerate(prompts):
        embed, neg, pooled, neg_pooled = pipe.encode_prompt(
            prompt=prompt, prompt_2=prompt, prompt_3=prompt, negative_prompt="",
            negative_prompt_2="", negative_prompt_3="", do_classifier_free_guidance=True,
            device=encode_device, num_images_per_prompt=1,
            max_sequence_length=max_sequence_length)
        positives.append(embed); positive_pooled.append(pooled)
        if index == 0:
            negative, negative_pooled = neg, neg_pooled
    target = pipe._execution_device
    return {"positive": torch.cat(positives, dim=0).to(target),
            "negative": None if negative is None else negative.to(target),
            "positive_pooled": torch.cat(positive_pooled, dim=0).to(target),
            "negative_pooled": None if negative_pooled is None else negative_pooled.to(target)}


def make_expert_scheduler(pipe, steps, mu, branch_step):
    """Fresh scheduler aligned to the native schedule, step index at branch_step.

    Consistency contract (tests/test_trajectory_replay.py): stepping this
    scheduler from branch_step must equal a native run's suffix, given identical
    inputs and model outputs."""
    import copy
    sched = copy.deepcopy(pipe.scheduler)
    sched.set_timesteps(steps, device=pipe._execution_device, **({"mu": mu} if mu is not None else {}))
    sched._begin_index = branch_step
    sched._step_index = branch_step
    return sched


class TrajectorySD3Backend:
    """The SD3 generation and group-repair backend."""

    def __init__(self,model_dir,config,*,allow_generation=False):
        if not allow_generation:raise PermissionError('Model loading and generation are disabled')
        import sys
        import torch
        sys.modules['apex.normalization']=None
        from diffusers import StableDiffusion3Pipeline
        self.config=config;self.device='cuda:'+str(config.get('gpu',0))
        torch.cuda.set_device(config.get('gpu',0))
        # fast_attn: flash/mem-efficient SDPA (A100 kernels) instead of the math kernel,
        # which materialises full attention matrices and is ~8-10x slower per step.
        # Attention *capture* does not depend on this switch: RecordingProcessor
        # recomputes QK itself, so capture stays available either way.
        if config.get('fast_attn',True):
            # flash/efficient where supported, math only as a fallback (T5 text-encoder
            # attention needs it on some torch builds). Disabling math outright raises
            # "RuntimeError: Invalid backend" inside transformers' sdpa path.
            torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(True);torch.backends.cuda.enable_math_sdp(True)
        else:
            torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
        self.pipe=StableDiffusion3Pipeline.from_pretrained(model_dir,torch_dtype=torch.float16,local_files_only=True).to(self.device)
        self.original=dict(self.pipe.transformer.attn_processors)


    def _text_encoders_to(self, device):
        """Park the text encoders on ``device`` (they hold ~11 GB in fp16).

        SD3.5 encoders are only needed while a prompt is encoded; the denoising
        forward does not touch them. Moving them to CPU for repair keeps their
        weights out of the repair peak, and the draft arms move them back before
        the pipeline call (which encodes its prompt internally)."""
        pipe = self.pipe
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            module = getattr(pipe, name, None)
            if module is not None:
                module.to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _encode_offload(self, prompt, limit):
        """Pre-encode ``prompt`` with the encoders on CPU (plan-B memory mode).

        Returns the four SD3 conditioning tensors already on the accelerator, so
        ``_run_pipe`` can call the pipeline through ``prompt_embeds`` and the
        encoders never enter the generation peak."""
        pipe = self.pipe
        self._text_encoders_to("cpu")
        still_cuda = []
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            module = getattr(pipe, name, None)
            if module is None:
                continue
            try:
                param = next(module.parameters())
            except StopIteration:
                continue
            if param.device.type != "cpu":
                still_cuda.append(name)
        if still_cuda:
            raise RuntimeError("te_cpu: still on accelerator: %s" % ",".join(still_cuda))
        with torch.no_grad():
            positive, negative, pooled, negative_pooled = pipe.encode_prompt(
                prompt=prompt, prompt_2=prompt, prompt_3=prompt, negative_prompt="",
                negative_prompt_2="", negative_prompt_3="",
                do_classifier_free_guidance=True, device="cpu",
                num_images_per_prompt=1, max_sequence_length=limit)
        dev = torch.device(self.device)
        dt = pipe.transformer.dtype
        return (positive.to(device=dev, dtype=dt), negative.to(device=dev, dtype=dt),
                pooled.to(device=dev, dtype=dt), negative_pooled.to(device=dev, dtype=dt))

    def _run_pipe(self, prompt, limit, size, latent, callback):
        """Denoise either with a live prompt or with pre-encoded embeddings."""
        cfg = self.config; pipe = self.pipe
        if attention_slicing_enabled() and not getattr(self, "_attn_sliced", False):
            try:
                pipe.enable_attention_slicing("auto")
                self._attn_sliced = True
                print(json.dumps({"attn_slicing": "auto"}), flush=True)
            except Exception as exc:
                print(json.dumps({"attn_slicing_failed": "%s: %s" % (type(exc).__name__, exc)}),
                      flush=True)
        if text_encoders_on_cpu():
            try:
                positive, negative, pooled, negative_pooled = self._encode_offload(prompt, limit)
                return pipe(prompt_embeds=positive, negative_prompt_embeds=negative,
                            pooled_prompt_embeds=pooled,
                            negative_pooled_prompt_embeds=negative_pooled,
                            height=size, width=size, latents=latent,
                            num_inference_steps=cfg["steps"],
                            guidance_scale=cfg["guidance"],
                            callback_on_step_end=callback)
            except Exception as exc:  # never stall the queue on plan-B regressions
                import json as _json
                print(_json.dumps({"te_cpu_fallback": "%s: %s" % (type(exc).__name__, exc)}),
                      flush=True)
                self._text_encoders_to(self.device)
        return pipe(prompt=prompt, height=size, width=size, latents=latent,
                    num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                    max_sequence_length=limit, callback_on_step_end=callback)

    def generate_fast(self, prompt, spans, seed, out_dir, *, capture=False):
        """Direct generation without attention capture (baseline / FULL arms).

        Length gate still enforced. With capture=False this skips the
        RecordingProcessor entirely (~3x faster); no attention.json is written."""
        cfg = self.config; pipe = self.pipe; limit = cfg["max_sequence_length"]
        audit = length_audit(prompt, pipe.tokenizer_3, limit, [pipe.tokenizer, pipe.tokenizer_2])
        write_json(Path(out_dir) / "token-audit.json", audit)
        if not audit["allowed"]:
            return {"ok": False, "status": "length_blocked_full"}
        if not text_encoders_on_cpu():
            self._text_encoders_to(self.device)
        if capture:
            mapping = token_spans(prompt, spans, pipe.tokenizer_3)
            clip_length = pipe.tokenizer.model_max_length
            joint = {sid: [clip_length + i for i in indices] for sid, indices in mapping.items()}
            capture_obj = Capture(joint, cfg["capture_steps"])
            pipe.transformer.set_attn_processor(
                {name: RecordingProcessor(proc, capture_obj) for name, proc in self.original.items()})
        try:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            size = cfg["resolution"]; scale = pipe.vae_scale_factor
            channels = pipe.transformer.config.in_channels
            latent = torch.randn((1, channels, size // scale, size // scale),
                                 generator=generator, dtype=torch.float32).to(
                self.device, dtype=torch.float16)
            image = self._run_pipe(prompt, limit, size, latent,
                                   (capture_obj.callback if capture else None)).images[0]
            out = Path(out_dir) / "image.png"; image.save(out)
            rec = {"ok": True, "image_path": str(out), "image_sha256": file_hash(out),
                   "seed": seed, "attention_path": None}
            if capture:
                patch = pipe.transformer.config.patch_size; grid = [size // scale // patch] * 2
                records = capture_obj.serializable(grid)
                records.update(prompt_hash=digest(prompt), seed=seed, image_sha256=file_hash(out),
                               config_hash=digest(cfg))
                write_json(Path(out_dir) / "attention.json", records)
                rec["attention_path"] = str(Path(out_dir) / "attention.json")
            return rec
        finally:
            pipe.transformer.set_attn_processor(dict(self.original))
            # The encoders were only needed for this prompt: park them so the
            # review/repair phase does not pay their ~11 GB.
            self._text_encoders_to("cpu")

    def generate_with_trajectory(self, prompt, spans, seed, out_dir):
        cfg = self.config; pipe = self.pipe; limit = cfg["max_sequence_length"]
        audit = length_audit(prompt, pipe.tokenizer_3, limit, [pipe.tokenizer, pipe.tokenizer_2])
        write_json(Path(out_dir) / "token-audit.json", audit)
        if not audit["allowed"]:
            return {"ok": False, "status": "length_blocked_full"}
        if not text_encoders_on_cpu():
            self._text_encoders_to(self.device)
        mapping = token_spans(prompt, spans, pipe.tokenizer_3)
        clip_length = pipe.tokenizer.model_max_length
        joint = {sid: [clip_length + i for i in indices] for sid, indices in mapping.items()}
        capture = Capture(joint, cfg["capture_steps"])
        pipe.transformer.set_attn_processor(
            {name: RecordingProcessor(proc, capture) for name, proc in self.original.items()})
        states = []
        try:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            size = cfg["resolution"]; scale = pipe.vae_scale_factor
            channels = pipe.transformer.config.in_channels
            latent = torch.randn((1, channels, size // scale, size // scale),
                                 generator=generator, dtype=torch.float32).to(
                self.device, dtype=torch.float16)
            states.append(to_cpu_fp16(latent))

            def record(pipe_, i, t, kw):
                kw = capture.callback(pipe_, i, t, kw)
                if "latents" in kw:
                    # store trajectory on CPU: 28 steps x 4MB must not sit on GPU
                    states.append(to_cpu_fp16(kw["latents"]))
                return kw

            image = self._run_pipe(prompt, limit, size, latent, record).images[0]
            out = Path(out_dir) / "image.png"; image.save(out)
            patch = pipe.transformer.config.patch_size; grid = [size // scale // patch] * 2
            records = capture.serializable(grid)
            records.update(prompt_hash=digest(prompt), seed=seed, image_sha256=file_hash(out),
                           config_hash=digest(cfg))
            write_json(Path(out_dir) / "attention.json", records)
            timesteps = [float(t) for t in pipe.scheduler.timesteps]
            trajectory = Trajectory(
                "traj_%s" % digest(prompt)[:16],
                {"model": cfg["model_dir"], "scheduler": type(pipe.scheduler).__name__,
                 "timesteps": timesteps, "seed": seed,
                 "initial_hash": hashlib.sha256(
                     states[0].detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                 "layout_hash": digest({"prompt": prompt, "spans": spans}),
                 "owners_hash": None, "conditions_hash": digest({"prompt": prompt}),
                 "resolution": size, "steps": cfg["steps"], "guidance": cfg["guidance"]},
                states).validate()
            return {"ok": True, "image_path": str(out),
                    "attention_path": str(Path(out_dir) / "attention.json"),
                    "image_sha256": file_hash(out), "trajectory": trajectory,
                    "timesteps": timesteps, "mu": None, "seed": seed,
                    "condition_hash": digest({"prompt": prompt})}
        finally:
            pipe.transformer.set_attn_processor(dict(self.original))
            # The encoders were only needed for this prompt: park them so the
            # review/repair phase does not pay their ~11 GB.
            self._text_encoders_to("cpu")

    def decode(self, latent):
        pipe = self.pipe
        # diffusers StableDiffusion3Pipeline exposes the shift/scaling values on
        # the VAE config (pipeline_stable_diffusion_3.py), not on the pipeline.
        with torch.no_grad():
            scaled = (latent / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
            image = pipe.vae.decode(scaled.to(dtype=pipe.vae.dtype), return_dict=False)[0]
            return pipe.image_processor.postprocess(image, output_type="pil")[0]

    def repair_with_trajectory(self, scene, state, parent, owners, branch_step, out_dir,
                               active_group_ids, group_prompts):
        """Regional repair, Eq.(gca_replay) of method.tex L35-42.

        z_{k+1} = M_C * zbar_{k+1} + sum_{g in H} M_g * Phi_k(z_k; f(d,K_g^+,R_g))

        Composition is delegated to replay.replay(), which is that formula
        literally and additionally enforces: owners binary/nonempty and
        partition the canvas exactly once, type(branch_step) is int, active ids
        are unique owner ids, trajectory provenance (model/scheduler/timesteps/
        seed/initial_hash/layout_hash/owners_hash) equals the parent's, and a
        non-empty conditions_hash. Cached groups read parent states verbatim and
        are never re-denoised. No fallback: invalid requests raise.

        All active groups read the SAME canvas z_k before committing through
        their disjoint ownership masks (method.tex L42).
        """
        from .replay import replay
        pipe = self.pipe
        parent.validate()
        if parent.states[0].device.type != "cpu":
            raise ValueError(
                "parent trajectory must live on CPU float16 (memory contract); "
                "repair moves one state to the device per step")
        n = len(parent.states) - 1
        bs = require_branch_step(branch_step, n)
        active = [g for g in active_group_ids if g in owners]
        missing = [g for g in active_group_ids if g not in owners]
        if missing:
            raise ValueError("Active group(s) absent from ownership masks: %r" % (missing,))
        if not active:
            raise ValueError("No active group inside owners")
        unknown = [g for g in active if g not in group_prompts]
        if unknown:
            raise ValueError("Missing group condition for %r" % (unknown,))
        device = self.device
        cpu = parent.states[0].device
        dtype = parent.states[0].dtype
        # The parent's recorded schedule is authoritative (method.tex L42: the
        # replay uses the parent's next state at the matching schedule index);
        # never infer scheduler history.
        timesteps, mu = prepare_schedule(pipe, parent.states[0].to(device, dtype), n)
        # The parent's recorded timesteps stay authoritative: the per-group
        # schedulers are positioned at k0 by index, so a scheduler that silently
        # restarted at step 0 would denoise at the wrong noise level and still
        # produce finite latents. check_schedule (replay.py) fails loudly instead.
        check_schedule(parent.metadata["timesteps"], timesteps)
        schedulers = {g: make_expert_scheduler(pipe, n, mu, bs) for g in active}
        prompts = [group_prompts[g] for g in active]
        # Encoding is the last use of the text encoders: move them back for it
        # and park them again before the denoising forwards (serial repair runs
        # one batch-2 transformer call per group, so their ~11 GB would dominate
        # the peak).
        te_cpu = text_encoders_on_cpu()
        if not te_cpu:
            self._text_encoders_to(device)
        with torch.no_grad():
            embeds = encode_group_prompts(pipe, prompts, self.config["max_sequence_length"],
                                          device="cpu" if te_cpu else None)
        if not te_cpu:
            self._text_encoders_to("cpu")
        # One CFG pair (uncond, group-g cond) per active group; each group gets
        # its own batch-2 forward in serial_group_velocities. Pooled projections
        # are 2-D (batch, dim) in diffusers 0.39.
        neg_pooled = embeds["negative_pooled"].reshape(1, -1)
        pairs = []
        for index in range(len(active)):
            pair_embeds = torch.cat([embeds["negative"],
                                     embeds["positive"][index:index + 1]], dim=0)
            pair_pooled = torch.cat([neg_pooled,
                                     embeds["positive_pooled"][index].reshape(1, -1)],
                                    dim=0)
            if pair_embeds.shape[0] != 2 or pair_pooled.shape[0] != 2:
                raise ValueError("CFG pair must have 2 rows for group %s" % (active[index],))
            pairs.append((pair_embeds, pair_pooled))
        # Token-grid masks -> dense latent grid; replay requires 11HW on the
        # trajectory device and an exact partition of the canvas.
        owners_cpu = {gid: expand_owner_mask(m.to(cpu, dtype=dtype), parent.states[0])
                      for gid, m in owners.items()}
        masks = {g: owners_cpu[g].to(device) for g in active}
        active_union = torch.zeros_like(masks[active[0]])
        for g in active:
            active_union = torch.clamp(active_union + masks[g], 0, 1)
        audit = []
        memory = []
        guidance = self.config["guidance"]

        def sample_group(index):
            alloc, peak = memory_snapshot()
            memory.append({"group": active[index], "alloc": alloc, "peak": peak})

        with torch.inference_mode():
            def update(k, current, ids):
                shared = current.to(device, dtype=dtype)  # ALL groups read this canvas
                timestep = timesteps[k:k + 1].to(device)
                # Serial repair: one batch-2 CFG forward per group. The old
                # batched 2*|H|-row call is what doubled the logits buffer and
                # OOM'd; velocity is linear in the one-hot masks, so summing
                # the per-group candidates below is the same Eq.(gca_replay).
                velocities = serial_group_velocities(
                    pipe, shared, timestep, pairs, guidance, on_group=sample_group)
                # The inner where is NOT a second copy of Eq.(gca_replay): it is
                # the sum over groups, i.e. which candidate each active cell
                # receives (M_g * Phi_k). Cells of cached groups are left holding
                # the shared canvas value, and replay.replay -- the normative
                # composition -- overwrites exactly those cells with
                # parent.states[k+1] (M_C * zbar_{k+1}). For active cells both
                # forms agree, so having the two here is not a redundancy that can
                # drift: replay owns the cached side, this loop owns the active side.
                canvas = shared.clone()
                for g, noise in zip(active, velocities):
                    candidate = schedulers[g].step(
                        noise.to(canvas.dtype), timesteps[k], shared,
                        return_dict=False)[0].to(canvas.dtype)
                    canvas = torch.where(masks[g] > 0, candidate, canvas)
                # What freezing actually discarded: full-image delta on cached
                # cells. If the active groups own every latent cell there is no
                # cached region (cached_cells == 0) and the delta is empty, which
                # is a valid partition (the method's single-group limit is worse).
                frozen_mask = 1 - active_union
                cached_cells = int(frozen_mask.sum())
                if cached_cells:
                    delta = canvas - parent.states[k + 1].to(device, dtype=dtype)
                    prod = frozen_mask * delta
                    if prod.numel() == 0:
                        raise ValueError(
                            "empty frozen delta at step %d: frozen=%r delta=%r "
                            "canvas=%r parent=%r active_union=%r"
                            % (k, tuple(frozen_mask.shape), tuple(delta.shape),
                               tuple(canvas.shape), tuple(parent.states[k + 1].shape),
                               tuple(active_union.shape)))
                    frozen = float(prod.abs().max())
                else:
                    frozen = 0.0
                audit.append({"step": k, "frozen_delta_max": frozen,
                              "active_latent_cells": int(active_union.sum()),
                              "cached_latent_cells": cached_cells})
                return canvas.to(cpu, dtype=dtype)
            mask_hash = hashlib.sha256(b"".join(
                owners_cpu[gid].numpy().tobytes() for gid in sorted(owners_cpu))).hexdigest()
            meta = dict(parent.metadata)
            meta.update(conditions_hash=digest({"values": state["values"],
                                                "active_group_ids": list(active)}),
                        mask_owners_hash=mask_hash,
                        active_group_ids=list(active),
                        active_group_prompts={g: prompts[i] for i, g in enumerate(active)},
                        requested_scope="regional_reuse")
            candidate_id = "traj_child_%s_bs%d" % (
                digest({"parent": parent.id, "cond": meta["conditions_hash"],
                        "bs": bs})[:16], bs)
            trajectory = replay(parent, owners_cpu, active, update,
                                candidate_id=candidate_id, metadata=meta, branch_step=bs)
        image = self.decode(trajectory.states[-1].to(device, dtype=dtype))
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        image.save(out / "image.png")
        step_audit = trajectory.metadata["step_audit"]
        coverage = {gid: float(m.to(torch.float32).mean()) for gid, m in owners_cpu.items()}
        cached = [g["id"] for g in scene["groups"] if g["id"] not in active]
        return {"ok": True, "mode": "regional_reuse",
                "image_path": str(out / "image.png"), "trajectory": trajectory,
                "branch_step": bs, "n_steps": n, "replayed_steps": n - bs,
                "n_steps_skipped": bs * len(active),
                "active_groups": list(active), "cached_groups": cached,
                "mask_coverage": coverage,
                "memory": memory,
                "audit": [{"step": a["step"], "active_groups": list(active),
                           "cached_max_error": a["cached_max_error"],
                           "frozen_delta_max": b["frozen_delta_max"],
                           "active_latent_cells": b["active_latent_cells"]}
                          for a, b in zip(step_audit, audit)],
                "attention_path": None, "attention_available": False,
                "image_sha256": file_hash(out / "image.png"),
                "condition_hash": meta["conditions_hash"],
                "trajectory_id": trajectory.id}
