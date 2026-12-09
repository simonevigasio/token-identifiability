"""Per-layer hidden states e^l_i of T5 encoders and ELF-B (paper notation, Sec. 2/4).

For every model we return, for one tokenized sentence of length n:

* ``tokens``  -- T5 input token embeddings x_i (n, d_tok). This is the discrete input
                 of both models; T5 has no absolute position embedding, so x_i is just
                 the row of the shared embedding table.
* ``hidden``  -- list of L+1 tensors (n, d). ``hidden[0]`` is the input of the first
                 transformer block (the paper's x_i for BERT), ``hidden[l]`` is the
                 output of block l.

T5  : hidden[0] = token embeddings, hidden[1..L] = encoder block outputs, exactly
      ``output_hidden_states`` of HF ``T5EncoderModel`` (the last one includes T5's
      final RMS layer norm, i.e. it is the encoder output ELF consumes).
ELF : tokens -> frozen T5-small encoder -> (h - mean)/std = z -> ELF-B.
      hidden[0] = text rows entering block 1 (after self-cond projection and the
      128-d bottleneck projection), hidden[l] = text rows after ELF block l.
      Prefix rows (time / CFG / mode tokens) are dropped.
ELF De-En (conditional, ``ELFCondExtractor``): the sequence is [prompt | target | </s> pad]
      (128 rows), as in upstream conditional generation. Only the *prompt* rows are
      returned: ``tokens`` = T5 embeddings of the prompt ids, ``hidden[l]`` = prompt rows.
ELF XSum (conditional, ``ELFTrajectoryExtractor``): prompt rows read during an actual
      upstream sampling run from noise (no reference target needed). The De-En checkpoint
      runs the same way on its own sampling trajectory (``--elf-weights deen``), also with
      untrained weights (``deen-random``) and with BERT-small in place of T5-small as the
      prompt encoder (``deen-bert``, ``BertLatent``).
"""

from dataclasses import dataclass, asdict
import importlib
from pathlib import Path
import sys

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ELF_SOURCE = ROOT / ".deps/elf-pytorch"
# Official PyTorch checkpoints, pinned. Architecture as in the matching training config.
ELF_WEIGHTS = {
    # train_owt_ELF-B.yml, unconditional
    "owt": dict(repo="embedded-language-flows/ELF-B-owt-torch", revision="146f84133c1389bfd4ef47f14ec7a955da22faa7",
                filename="checkpoint_95085", max_length=1024, conditional=False),
    # train_de-en_ELF-B.yml, WMT14 German prompt -> English target (eval: cond_sampling_configs.yml)
    "de-en": dict(repo="embedded-language-flows/ELF-B-de-en-torch", revision="93ce98315a2dec985cdefb8d8e62ab618e896ec4",
                  filename="checkpoint_880600", max_length=128, max_input_length=64, conditional=True),
    # train_xsum_ELF-B.yml, English article prompt -> one-sentence summary; probed on the
    # real sampling trajectory (ELFTrajectoryExtractor), so any prompt works
    "xsum": dict(repo="embedded-language-flows/ELF-B-xsum-torch", revision="aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1",
                 filename="checkpoint_39800", max_length=1088, max_input_length=1024, conditional=True,
                 trajectory=True),
}
# Control: the XSum architecture with *untrained* weights, drawn by ELF's own initializers
# (upstream modules/layers.py: xavier-uniform kernels, zero biases, N(0, 0.02) prefix tokens and
# time embedders, RMSNorm gains 1, zero-initialized output head), as at step 0 of training.
# Same T5-small encoder (pretrained: it defines the input latent and the target token
# embeddings), same prompts, noise and sampler as "xsum". The checkpoint is only read to
# check that the random model has exactly its parameter names and shapes.
ELF_WEIGHTS["xsum-random"] = {**ELF_WEIGHTS["xsum"], "random_init": True}
# The De-En checkpoint on its own real sampling trajectory (cond_sampling_configs.yml: the same
# 64-step ODE, CFG 2, self-cond. CFG 1 as XSum), prompts <= 64 tokens, no reference target.
# Its residual stream is large (|h| up to ~3.3e5 on multidoc64 prompts, above float16's 65504), so
# the query features are stored divided by hidden_scale = 2^6 (tokid.extract.extract_queries; one
# constant for every point and layer, so float16 keeps its relative precision).
ELF_WEIGHTS["deen"] = {**ELF_WEIGHTS["de-en"], "trajectory": True, "hidden_scale": 64.0}
# ... with untrained ELF-B weights (De-En architecture, same pretrained frozen T5-small) ...
ELF_WEIGHTS["deen-random"] = {**ELF_WEIGHTS["deen"], "random_init": True}
# ... and with BERT-small (512-d, BertLatent) as the prompt encoder instead of T5-small. ELF-B
# was trained on T5-small latents, so the BERT output is mapped per dimension to the mean and
# standard deviation of T5-small's output (statistics of the dev prompts, set_calibration).
ELF_WEIGHTS["deen-bert"] = {**ELF_WEIGHTS["deen"], "encoder": "bert-small"}
RANDOM_INIT_SEED = 0
# Flow times at which the trajectory extractor can read states. They are always inserted
# into the sampling schedule, so every variant follows the very same trajectory.
PROBE_TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)
ELF_REPO, ELF_REVISION, ELF_FILENAME = (ELF_WEIGHTS["owt"][k] for k in ("repo", "revision", "filename"))
ELF_ENCODER = "google-t5/t5-small"
T5_REVISIONS = {"google-t5/t5-small": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"}
# BERT-small (Turc et al., 2019; 4 layers, 512-d like T5-small's output), pinned. Its WordPiece
# vocabulary is bert-base-uncased's (tokid.data.BERT_TOKENIZER), checked when loading.
BERT_SMALL = ("google/bert_uncased_L-4_H-512_A-8", "606e4d55252882ac25ba1f1d1a182075830f5a90")


# --------------------------------------------------------------------------- T5

class T5Extractor:
    def __init__(self, encoder):
        self.encoder = encoder.eval().requires_grad_(False)

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, index: int = 0) -> dict:
        ids = ids.to(self.device)[None]
        out = self.encoder(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
        tokens = self.encoder.get_input_embeddings()(ids)[0]
        return {"tokens": tokens, "hidden": [h[0] for h in out.hidden_states]}


def load_t5(name: str, cache_dir=None, local_files_only=False, device="cpu"):
    from transformers import AutoTokenizer, T5EncoderModel

    revision = T5_REVISIONS.get(name)
    kw = dict(revision=revision, cache_dir=cache_dir, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(name, **kw)
    encoder = T5EncoderModel.from_pretrained(name, use_safetensors=True, **kw).to(device=device, dtype=torch.float32)
    meta = {"model": name, "revision": encoder.config._commit_hash, "num_layers": encoder.config.num_layers,
            "d_model": encoder.config.d_model}
    return T5Extractor(encoder), tokenizer, meta


class BertLatent(nn.Module):
    """BERT-small as ELF's prompt encoder, in place of T5-small.

    ``prompt_latent(ids)`` = BERT's last hidden state of the prompt alone (as T5 gives ELF's
    prompt rows: they attend only to the prompt), mapped per dimension d to T5's statistics:
    (h_d - mean_bert_d) / std_bert_d * std_t5_d + mean_t5_d. ELF then applies its own
    (h - 0) / 0.2. The statistics come from ``set_calibration`` (tokid.extract computes
    them on the dev prompts, never the test ones). ``get_input_embeddings()`` is BERT's
    word-embedding table: x_i = the WordPiece embedding of token i."""

    def __init__(self, bert):
        super().__init__()
        self.bert = bert.eval().requires_grad_(False)
        self.config = bert.config
        d = bert.config.hidden_size
        for k in ("bert_mean", "bert_std", "t5_mean", "t5_std"):
            self.register_buffer(k, torch.full((d,), float("nan")))

    def get_input_embeddings(self):
        return self.bert.get_input_embeddings()

    def set_calibration(self, stats: dict):
        for k, v in stats.items():
            getattr(self, k).copy_(torch.as_tensor(v, dtype=torch.float32))

    @property
    def calibrated(self):
        return bool(torch.isfinite(self.bert_mean).all())

    def raw(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (n,) -> BERT's last hidden state (n, d), no calibration."""
        ids = ids.to(self.bert_mean.device)[None]
        return self.bert(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]

    def prompt_latent(self, ids: torch.Tensor) -> torch.Tensor:
        if not self.calibrated:
            raise RuntimeError("BERT latent not calibrated to T5 (set_calibration)")
        return (self.raw(ids) - self.bert_mean) / self.bert_std * self.t5_std + self.t5_mean


def load_bert_small(cache_dir=None, local_files_only=False):
    """BertModel of BERT-small (no pooler), read with torch.load(weights_only=True): the repo
    has no safetensors, and this does not depend on transformers' .bin loading rules."""
    from huggingface_hub import hf_hub_download
    from transformers import BertConfig, BertModel

    kw = dict(revision=BERT_SMALL[1], cache_dir=cache_dir, local_files_only=local_files_only)
    config = BertConfig.from_json_file(hf_hub_download(BERT_SMALL[0], "config.json", **kw))
    config._attn_implementation = "eager"   # same with every transformers version (newer ones may pick SDPA)
    model = BertModel(config, add_pooling_layer=False)
    state = torch.load(hf_hub_download(BERT_SMALL[0], "pytorch_model.bin", **kw), map_location="cpu",
                       weights_only=True)
    renamed = {}
    for k, v in state.items():
        if not k.startswith("bert.") or k.startswith("bert.pooler."):
            continue  # pre-training heads (cls.*) and the pooler are not part of the encoder
        k = k.removeprefix("bert.").replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta",
                                                                                            "LayerNorm.bias")
        renamed[k] = v
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    if unexpected or any(m != "embeddings.position_ids" for m in missing):
        raise ValueError(f"BERT-small checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    vocab = Path(hf_hub_download(BERT_SMALL[0], "vocab.txt", **kw)).read_text(encoding="utf-8").splitlines()
    return model.eval(), vocab


# -------------------------------------------------------------------------- ELF

def import_elf(source: Path):
    src = Path(source).resolve() / "src"
    if not (src / "modules/model.py").is_file():
        raise FileNotFoundError(f"ELF source missing at {src}. Run: python scripts/prepare_elf.py")
    existing = sys.modules.get("modules.model")
    if existing is not None and Path(existing.__file__).resolve() != src / "modules/model.py":
        raise RuntimeError("Another `modules.model` is already imported; use a fresh Python process.")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))  # upstream uses absolute `modules.*` imports
    module = importlib.import_module("modules.model")
    if not hasattr(module.ELF, "forward"):
        raise ValueError("ELF source must be the pytorch_elf branch, not the JAX main branch.")
    return module


class VariableLengthRoPE(nn.Module):
    """Upstream precomputes RoPE tables for exactly prefix+1024 rows. Slice them to the
    actual length; prefix rows (cos=1, sin=0) and text positions 0..n-1 are unchanged."""

    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, x):
        n = x.shape[-2]
        if n > self.original.freqs_cos.shape[0]:
            raise ValueError("Sequence exceeds ELF's rotary-position capacity.")
        cos = self.original.freqs_cos[:n].to(x.dtype)
        sin = self.original.freqs_sin[:n].to(x.dtype)
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        return x * cos + rotated * sin


@dataclass(frozen=True)
class ELFObservation:
    t: float = 1.0               # flow time; 1 = clean data (ELF convention)
    mode: str = "denoiser"       # "denoiser" or "decoder" (model-mode tokens on)
    cfg_scale: float = 1.0       # self-conditioning CFG scale token
    latent_mean: float = 0.0     # train_owt_ELF-B.yml
    latent_std: float = 0.2      # train_owt_ELF-B.yml
    noise_scale: float = 2.0     # denoiser_noise_scale, used only if t < 1
    noise_seed: int = 0
    # Second half of the input. "zero": no self-conditioning (first sampling step, and the
    # decoder step). "pred": ELF's own x-prediction from a first forward pass with zero
    # self-conditioning, as in the later steps of sampling (_forward_sample_self_cond).
    self_cond: str = "zero"
    # Classifier-free guidance on the prompt (conditional checkpoint only). It only
    # changes x_pred: in sampling, the x-prediction fed back as self-conditioning is the
    # guided x_uncond + g * (x_cond - x_uncond). The probed states are always the
    # conditional pass.
    guidance: float = 1.0


def check_observation(obs: ELFObservation, conditional: bool):
    if obs.mode not in {"denoiser", "decoder"}:
        raise ValueError("mode must be 'denoiser' or 'decoder'")
    if not 0.0 <= obs.t <= 1.0:
        raise ValueError("t must be in [0, 1]")
    if obs.self_cond not in {"zero", "pred"}:
        raise ValueError("self_cond must be 'zero' or 'pred'")
    if obs.self_cond == "pred" and obs.mode == "decoder":
        raise ValueError("ELF's decoder step always uses zero self-conditioning")
    if obs.guidance != 1.0 and not (conditional and obs.self_cond == "pred"):
        raise ValueError("guidance only acts on the self-conditioning x_pred of a conditional checkpoint")


def encode_masked(encoder, input_ids, mask):
    """T5 encoder output with a per-row attention mask ``mask`` (B, S, S), 1 = may attend.

    transformers >= 4.48 only accepts 2D (padding) masks for the T5 encoder; older
    versions turned a 3D mask into the additive (1 - m) * finfo.min and added it to the
    relative-position bias of the first self-attention layer, which every later layer
    reuses. This does exactly that, through a hook on that layer, so the result is the
    same with every transformers version."""
    dtype = next(encoder.parameters()).dtype
    additive = (1.0 - mask[:, None].to(dtype)) * torch.finfo(dtype).min      # (B, 1, S, S)
    attn = encoder.encoder.block[0].layer[0].SelfAttention

    def inject(_module, args, kwargs):
        kwargs["mask"] = additive.to(args[0].device)
        return args, kwargs

    hook = attn.register_forward_pre_hook(inject, with_kwargs=True)
    try:
        return encoder(input_ids=input_ids).last_hidden_state
    finally:
        hook.remove()


def capture_rows(elf, rows: slice, armed=None) -> tuple[dict, list]:
    """Hooks storing ``rows`` of the block-1 input (key 0) and of every block output (1..L).

    With ``armed`` (a one-element list), only the first forward pass after
    ``armed[0] = True`` is stored; the hooks disarm themselves after the last block."""
    captured, depth = {}, len(elf.blocks)

    def store(l, x):
        if armed is None or armed[0]:
            captured[l] = x[0, rows].clone()
            if armed is not None and l == depth:
                armed[0] = False

    hooks = [elf.blocks[0].register_forward_pre_hook(lambda _m, args: store(0, args[0]))]
    for l, block in enumerate(elf.blocks, start=1):
        hooks.append(block.register_forward_hook(lambda _m, _i, out, l=l: store(l, out)))
    return captured, hooks


class ELFExtractor:
    def __init__(self, encoder, elf, observation=ELFObservation()):
        check_observation(observation, conditional=False)
        self.encoder = encoder.eval().requires_grad_(False)
        self.elf = elf.eval().requires_grad_(False)
        if not isinstance(self.elf.feat_rope, VariableLengthRoPE):
            self.elf.feat_rope = VariableLengthRoPE(self.elf.feat_rope)
        self.obs = observation

    @property
    def device(self):
        return next(self.elf.parameters()).device

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, index: int = 0) -> dict:
        obs, dev = self.obs, self.device
        ids = ids.to(dev)[None]
        n = ids.shape[1]
        if n > self.elf.max_length:
            raise ValueError(f"sequence of {n} tokens exceeds ELF max_length {self.elf.max_length}")
        mask = torch.ones_like(ids)
        tokens = self.encoder.get_input_embeddings()(ids)[0]
        encoded = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        z = (encoded - obs.latent_mean) / obs.latent_std
        if obs.t < 1.0:
            # utils/sampling_utils.add_noise: z_t = t*x0 + (1-t)*noise*scale
            gen = torch.Generator(device="cpu").manual_seed(obs.noise_seed * 1_000_003 + index)
            noise = torch.randn(z.shape, generator=gen).to(dev)
            z = obs.t * z + (1.0 - obs.t) * noise * obs.noise_scale
        t = torch.full((1,), obs.t, device=dev)
        cfg = torch.full((1,), obs.cfg_scale, device=dev)
        decoder = obs.mode == "decoder"
        inputs = torch.cat([z, torch.zeros_like(z)], dim=-1)  # zero self-conditioning
        if obs.self_cond == "pred":
            x_pred, _ = self.elf(inputs, t, attention_mask=mask, deterministic=True,
                                 self_cond_cfg_scale=cfg, decoder_step_active=decoder)
            inputs = torch.cat([z, x_pred], dim=-1)

        # The language rows are always the last n rows (prefix tokens are prepended).
        captured, hooks = capture_rows(self.elf, slice(-n, None))
        try:
            self.elf(inputs, t, attention_mask=mask, deterministic=True, self_cond_cfg_scale=cfg,
                     decoder_step_active=decoder)
        finally:
            for h in hooks:
                h.remove()
        hidden = [captured[l] for l in range(len(self.elf.blocks) + 1)]
        return {"tokens": tokens, "hidden": hidden}


class ELFCondExtractor:
    """Prompt rows of the conditional (translation) ELF-B, as in upstream conditional
    generation (generation.py: test_generation_cond, utils/generation_utils.py).

    Sequence (``max_length`` rows): [prompt (n <= max_input_length) | target | </s> pad].
    * T5 latent: prompt rows attend only to the prompt (so they are T5(prompt) alone);
      target and pad rows attend to every non-pad token (encoder_utils.build_self_attn_cond_masks).
    * Prompt rows are always the clean latent (add_noise / restore_cond keep them fixed);
      target and pad rows are z_t = t*x0 + (1-t)*2*eps, i.e. pure noise at t = 0.
    * Self-conditioning half: "zero" = zeros with the clean prompt restored, which is the
      first sampling step (restore_cond(zeros, cond_seq)); "pred" = the guided x-prediction
      of upstream _forward_sample at the same t, prompt rows restored.
    * Decoder (t = 1): [x0, zeros] with mode tokens on, as _dlm_decode_batch (whose
      self-conditioning half has no prompt restored).
    * Like upstream sampling, ELF itself gets no attention mask (all rows visible).
    The probed pass is the conditional one; with guidance the extra unconditional pass
    only enters through x_pred.
    """

    def __init__(self, encoder, elf, observation=ELFObservation(), max_length=128, max_input_length=64,
                 pad_id=1, t_eps=0.05):
        check_observation(observation, conditional=True)
        if elf.max_length != max_length:
            raise ValueError(f"ELF was built for {elf.max_length} rows, expected {max_length}")
        self.encoder = encoder.eval().requires_grad_(False)
        self.elf = elf.eval().requires_grad_(False)
        self.obs = observation
        self.max_length, self.max_input_length, self.pad_id = max_length, max_input_length, pad_id
        from types import SimpleNamespace
        import importlib

        self.sampling = importlib.import_module("utils.sampling_utils")  # upstream (import_elf put it on sys.path)
        self.sampler_config = SimpleNamespace(t_eps=t_eps, self_cond_prob=0.5,
                                              num_self_cond_cfg_tokens=elf.num_self_cond_cfg_tokens)

    @property
    def device(self):
        return next(self.elf.parameters()).device

    def sequence(self, ids: torch.Tensor, target_ids: torch.Tensor):
        """-> (input_ids (1, S), encoder mask (1, S, S), prompt mask (1, S, 1)), as upstream collate_fn."""
        n, S = ids.numel(), self.max_length
        if n > self.max_input_length:
            raise ValueError(f"prompt of {n} tokens exceeds max_input_length {self.max_input_length}")
        seq = torch.cat([ids, target_ids])[:S]
        valid = seq.numel()
        seq = torch.cat([seq, torch.full((S - valid,), self.pad_id, dtype=seq.dtype)])
        pos = torch.arange(S)
        is_cond, is_valid = pos < n, pos < valid
        enc_mask = (is_cond[:, None] & is_cond[None, :]) | (~is_cond[:, None] & is_valid[None, :])
        return seq[None], enc_mask[None].float(), is_cond[None, :, None].float()

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, index: int = 0, target_ids=None) -> dict:
        if target_ids is None:
            raise ValueError("the conditional checkpoint needs the target ids of every prompt")
        obs, dev = self.obs, self.device
        ids = ids.cpu()
        n = ids.numel()
        seq, enc_mask, m = (x.to(dev) for x in self.sequence(ids, torch.as_tensor(target_ids, dtype=ids.dtype)))
        tokens = self.encoder.get_input_embeddings()(ids.to(dev))
        x0 = encode_masked(self.encoder, seq, enc_mask)
        x0 = (x0 - obs.latent_mean) / obs.latent_std
        t = torch.full((1,), obs.t, device=dev)
        cfg = torch.full((1,), obs.cfg_scale, device=dev)
        decoder = obs.mode == "decoder"
        if decoder:
            inputs = torch.cat([x0, torch.zeros_like(x0)], dim=-1)
        else:
            gen = torch.Generator(device="cpu").manual_seed(obs.noise_seed * 1_000_003 + index)
            noise = torch.randn(x0.shape, generator=gen).to(dev)
            z = obs.t * x0 + (1.0 - obs.t) * noise * obs.noise_scale
            z = m * x0 + (1 - m) * z                 # add_noise(..., cond_seq_mask): prompt stays clean
            self_cond = m * x0                       # restore_cond(zeros, cond_seq, cond_seq_mask)
            if obs.self_cond == "pred":
                _, self_cond = self.sampling._forward_sample(
                    model=self.elf, z=z, t_batch=t, x_pred_prev=self_cond, config=self.sampler_config,
                    cfg_scale=obs.guidance, self_cond_cfg_scale=obs.cfg_scale, cond_seq=x0, cond_seq_mask=m[..., 0])
            inputs = torch.cat([z, self_cond], dim=-1)

        # Text rows are the last max_length rows; the prompt is their first n.
        S = self.max_length
        captured, hooks = capture_rows(self.elf, slice(-S, -S + n))
        try:
            self.elf(inputs, t, deterministic=True, self_cond_cfg_scale=cfg, decoder_step_active=decoder)
        finally:
            for h in hooks:
                h.remove()
        return {"tokens": tokens, "hidden": [captured[l] for l in range(len(self.elf.blocks) + 1)]}


class ELFTrajectoryExtractor:
    """Prompt rows of a conditional ELF read during a real upstream sampling run.

    Exactly upstream conditional generation (generation.py: test_generation_cond with
    cond_sampling_configs.yml), for one prompt:
    * sequence of ``max_length`` rows: [prompt | </s> pad]; prompt latent = T5(prompt)
      (prompt rows attend only to the prompt); the rest starts as 2 * N(0, 1) noise;
    * schedule: ``num_steps`` sorted logit-normal(-1.5, 0.8) times with 0 / 1 endpoints,
      plus PROBE_TIMES (and t) inserted, seeded per prompt;
    * Euler ODE steps with upstream ``_ode_step``: CFG ``guidance`` on the prompt,
      self-conditioning on the previous step's guided x-prediction (zeros, prompt
      restored, at the first step), self-cond. CFG token ``cfg_scale``;
    * final decoder step on [z, 0] at t = 1 (``_dlm_decode_batch``).
    Denoiser mode reads the *conditional* ELF pass of the step that starts at ``t``
    (t = 0 is the first step); decoder mode reads the final decoder step. No reference
    target is used: the generated rows hold ELF's own partial output.
    """

    def __init__(self, encoder, elf, observation=ELFObservation(), max_length=1088, max_input_length=1024,
                 pad_id=1, num_steps=64, guidance=2.0, p_mean=-1.5, p_std=0.8, t_eps=0.05,
                 probe_times=PROBE_TIMES):
        if observation.self_cond != "zero" or observation.guidance != 1.0:
            raise ValueError("the trajectory sets self-conditioning and guidance itself (official sampler)")
        if observation.mode == "decoder" and observation.t != 1.0:
            raise ValueError("the decoder step runs at t = 1")
        if not 0.0 <= observation.t <= 1.0:
            raise ValueError("t must be in [0, 1]")
        if observation.mode == "denoiser" and observation.t == 1.0:
            raise ValueError("the denoiser is never evaluated at t = 1 in sampling")
        if elf.max_length != max_length:
            raise ValueError(f"ELF was built for {elf.max_length} rows, expected {max_length}")
        self.encoder = encoder.eval().requires_grad_(False)
        self.elf = elf.eval().requires_grad_(False)
        self.obs = observation
        self.max_length, self.max_input_length, self.pad_id = max_length, max_input_length, pad_id
        self.num_steps, self.guidance, self.p_mean, self.p_std = num_steps, guidance, p_mean, p_std
        self.probe_times = tuple(sorted({*probe_times, *([observation.t] if 0 < observation.t < 1 else [])}))
        from types import SimpleNamespace
        import importlib

        self.sampling = importlib.import_module("utils.sampling_utils")  # upstream (import_elf put it on sys.path)
        self.sampler_config = SimpleNamespace(t_eps=t_eps, self_cond_prob=0.5,
                                              num_self_cond_cfg_tokens=elf.num_self_cond_cfg_tokens)

    @property
    def device(self):
        return next(self.elf.parameters()).device

    def schedule(self, gen: torch.Generator) -> torch.Tensor:
        """get_sampling_steps("logit_normal") with a seeded generator, plus the probe times."""
        steps = torch.sigmoid(torch.randn(self.num_steps - 1, generator=gen) * self.p_std + self.p_mean)
        t = torch.cat([torch.zeros(1), steps, torch.ones(1), torch.tensor(self.probe_times)])
        return torch.unique(t)  # sorted

    def __call__(self, ids: torch.Tensor, index: int = 0, target_ids=None) -> dict:
        point = "decoder" if self.obs.mode == "decoder" else f"t{self.obs.t:g}"
        return self.run_points(ids, index, [point])[point]

    @torch.no_grad()
    def run_points(self, ids: torch.Tensor, index: int = 0, points=None) -> dict:
        """One sampling run that reads several points of the trajectory at once.

        points: labels "t<t>" (denoiser, the conditional pass of the step that starts at
        t; t in {0} or the schedule's probe times) and "decoder"; default: all of them.
        -> {label: {"tokens", "hidden"}}. Every point equals a separate run with that
        observation, because the schedule, the noise and the steps do not depend on it."""
        obs, dev, S = self.obs, self.device, self.max_length
        points = list(points) if points is not None else self.all_points()
        ids = ids.cpu()
        n = ids.numel()
        if n > self.max_input_length:
            raise ValueError(f"prompt of {n} tokens exceeds max_input_length {self.max_input_length}")
        seq = torch.cat([ids, torch.full((S - n,), self.pad_id, dtype=ids.dtype)])[None].to(dev)
        is_cond = torch.arange(S, device=dev) < n
        enc_mask = (is_cond[:, None] & is_cond[None, :]) | (~is_cond[:, None] & is_cond[None, :])
        tokens = self.encoder.get_input_embeddings()(ids.to(dev))
        if isinstance(self.encoder, BertLatent):
            # Only the prompt rows of x0 are ever used (cond_seq = x0 * mask): they are the
            # prompt encoded alone, as with T5's masks.
            x0 = torch.zeros(1, S, self.encoder.config.hidden_size, device=dev)
            x0[0, :n] = self.encoder.prompt_latent(ids)
        else:
            x0 = encode_masked(self.encoder, seq, enc_mask[None].float())
        x0 = (x0 - obs.latent_mean) / obs.latent_std
        m = is_cond[None].float()                               # cond_seq_mask (1, S)
        cond_seq = x0 * m[..., None]

        gen = torch.Generator(device="cpu").manual_seed(obs.noise_seed * 1_000_003 + index)
        t_steps = self.schedule(gen).tolist()
        steps = {}                                              # step index -> label
        for p in points:
            if p == "decoder":
                continue
            t = float(p[1:])
            # the schedule is float32 (0.1 -> 0.10000000149), so match with a tolerance
            hit = [i for i, s in enumerate(t_steps[:-1]) if abs(s - t) < 1e-6]
            if not hit:
                raise ValueError(f"{p}: t is not a step of the schedule (probe times {self.probe_times})")
            steps[hit[0]] = p
        decoder = "decoder" in points
        last = len(t_steps) - 1 if decoder else max(steps) + 1
        z = (torch.randn(x0.shape, generator=gen) * obs.noise_scale).to(dev)
        restore = self.sampling.restore_cond
        z = restore(z, cond_seq, m)
        x_pred = restore(torch.zeros_like(z), cond_seq, m)

        armed, out = [False], {}
        captured, hooks = capture_rows(self.elf, slice(-S, -S + n), armed)

        def collect(label):
            out[label] = {"tokens": tokens, "hidden": [captured[l] for l in range(len(self.elf.blocks) + 1)]}
            captured.clear()

        try:
            for i in range(last):
                armed[0] = i in steps   # the first ELF call of a step is the conditional pass
                z, x_pred = self.sampling._ode_step(
                    model=self.elf, z=z, t=t_steps[i], t_next=t_steps[i + 1], x_pred_prev=x_pred,
                    config=self.sampler_config, cfg_scale=self.guidance, self_cond_cfg_scale=obs.cfg_scale,
                    cond_seq=cond_seq, cond_seq_mask=m)
                if i in steps:
                    collect(steps[i])
            if decoder:  # utils/generation_utils._dlm_decode_batch
                armed[0] = True
                self.elf(torch.cat([z, torch.zeros_like(z)], -1), torch.ones(1, device=dev), deterministic=True,
                         self_cond_cfg_scale=torch.full((1,), obs.cfg_scale, device=dev), decoder_step_active=True)
                collect("decoder")
        finally:
            for h in hooks:
                h.remove()
        return out

    def all_points(self):
        return ["t0", *(f"t{t:g}" for t in self.probe_times), "decoder"]


def load_elf(source=DEFAULT_ELF_SOURCE, observation=ELFObservation(), cache_dir=None,
             local_files_only=False, checkpoint=None, device="cpu", weights="owt"):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, T5EncoderModel

    spec = ELF_WEIGHTS[weights]
    module = import_elf(source)
    bert = spec.get("encoder", "t5-small") == "bert-small"
    if bert:
        from tokid.data import load_bert_tokenizer

        model, vocab = load_bert_small(cache_dir, local_files_only)
        tokenizer = load_bert_tokenizer(cache_dir)
        if [t for t, _ in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])] != vocab:
            raise ValueError("BERT-small's vocabulary differs from the bert-base-uncased tokenizer")
        encoder = BertLatent(model)
        if model.config.hidden_size != 512:
            raise ValueError("ELF-B expects a 512-d prompt latent")
    else:
        kw = dict(revision=T5_REVISIONS[ELF_ENCODER], cache_dir=cache_dir, local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(ELF_ENCODER, **kw)
        encoder = T5EncoderModel.from_pretrained(ELF_ENCODER, use_safetensors=True, **kw)
    official = checkpoint is None
    if official:
        checkpoint = hf_hub_download(spec["repo"], spec["filename"], revision=spec["revision"], cache_dir=cache_dir,
                                     local_files_only=local_files_only)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    key = "ema_params1" if payload.get("ema_params1") is not None else "params"
    random_init = bool(spec.get("random_init"))
    # Architecture of train_owt_ELF-B.yml / train_de-en_ELF-B.yml (identical except max_length).
    # Random init: seeded, without touching the global random state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(RANDOM_INIT_SEED)
        elf = module.ELF_B(text_encoder_dim=512, max_length=spec["max_length"], bottleneck_dim=128, num_time_tokens=4,
                           num_self_cond_cfg_tokens=4, num_model_mode_tokens=4,
                           vocab_size=payload[key]["unembed_bias"].numel())
    if random_init:
        mine = {k: tuple(v.shape) for k, v in elf.state_dict().items()}
        theirs = {k: tuple(v.shape) for k, v in payload[key].items()}
        if mine != theirs:
            raise ValueError("the randomly initialized ELF-B does not match the checkpoint's parameters")
    else:
        elf.load_state_dict(payload[key], strict=True)
    step = 0 if random_init else payload.get("step")
    del payload
    encoder = encoder.to(device=device, dtype=torch.float32)
    elf = elf.to(device=device, dtype=torch.float32)
    meta = {
        "model": "ELF-B" if weights == "owt" else f"ELF-B ({weights})", "weights": weights,
        "elf_repo": spec["repo"] if official else None,
        "elf_revision": spec["revision"] if official else None, "checkpoint": str(checkpoint),
        "checkpoint_step": int(step) if step is not None else None, "weights_key": key,
        "encoder": BERT_SMALL[0] if bert else ELF_ENCODER,
        "encoder_revision": BERT_SMALL[1] if bert else encoder.config._commit_hash,
        "num_layers": len(elf.blocks), "d_model": elf.hidden_size, "observation": asdict(observation),
        "init": "random" if random_init else "trained",
    }
    if random_init:
        meta.update(weights_key=None, init_seed=RANDOM_INIT_SEED,
                    init_note="upstream ELF initializers (untrained); checkpoint used only for the shapes")
    if spec.get("trajectory"):
        # pad rows: T5's </s> as upstream (train_*_ELF-B.yml); BERT: [PAD]. Their latent is never
        # used on the trajectory (they start as noise), only the prompt rows are.
        extractor = ELFTrajectoryExtractor(encoder, elf, observation, spec["max_length"], spec["max_input_length"],
                                           pad_id=tokenizer.pad_token_id if bert else tokenizer.eos_token_id)
        meta.update(rows="prompt", max_length=spec["max_length"], max_input_length=spec["max_input_length"],
                    trajectory=dict(sampler="ode", num_steps=extractor.num_steps, guidance=extractor.guidance,
                                    self_cond_cfg=observation.cfg_scale, time_schedule="logit_normal",
                                    p_mean=extractor.p_mean, p_std=extractor.p_std,
                                    probe_times=list(extractor.probe_times), precision="fp32"))
    elif spec["conditional"]:
        meta.update(rows="prompt", max_length=spec["max_length"], max_input_length=spec["max_input_length"])
        extractor = ELFCondExtractor(encoder, elf, observation, spec["max_length"], spec["max_input_length"],
                                     pad_id=tokenizer.eos_token_id)  # train_de-en_ELF-B.yml: pad_token eos
    else:
        extractor = ELFExtractor(encoder, elf, observation)
    return extractor, tokenizer, meta
