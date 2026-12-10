"""ELF-R (ELF-REG; Li et al., 2026, arXiv:2609.29102): token identity in the prompt rows of a
conditional ELF-B trained on GSM8K, on its real sampling trajectory.

ELF-R is the ELF architecture (tokid.models) with a different prompt encoder and two training-only
auxiliary losses. Prompt encoder: the frozen causal Qwen3-0.6B-Base, hidden state of layer 20
(1024-d), each token vector standardized over its features (upstream ``feature_standardize``);
tokenizer Qwen3-Embedding-0.6B (151,669 entries). Two official GSM8K checkpoints of the same
size (ELF-B: 12 blocks, 768-d), trained on the same data:

* ``reg`` (head ``elf-r-b``): ELF-REG-B, with REPA (block 4 aligned to Qwen3-1.7B-Base through a
  projector used only in training) and REG: one extra *row* in the sequence that carries a
  2048-d global state, noised and denoised together with the text;
* ``baseline`` (head ``elf-r-b-baseline``): the same ELF-B without REPA and REG.

Sampling (``ELFRTrajectoryExtractor``) is upstream's full-span conditional generation
(src/generation.py test_generation_cond -> utils/generation_utils._generate_samples_single_batch,
ODE): sequence of max_length = 1024 rows [prompt | pad], prompt rows = the clean latent of the
prompt encoded alone (causal Qwen3, so the pad rows never reach them), the rest 2 * N(0, 1)
noise (REG row too); 64 logit-normal(-1.5, 0.8) times with 0 / 1 endpoints, plus the probe times
(tokid.models.PROBE_TIMES), seeded per prompt; Euler steps with upstream ``_ode_step``: CFG 1 and
self-conditioning CFG 3 (the paper's GSM8K setting), self-conditioning on the previous step's
x-prediction; then the decoder step at t = 1 (``_dlm_decode_batch``). The paper's headline sampler
stops early (ratio 8: 63 of 511 steps, so t never passes ~0.1) and decodes the predicted clean
state; the full span is the repo's own evaluator (``scripts/launch.sh eval``) and has the same
points as the other ELF runs. EMA 0.9999 weights (the headline default), fp32.

Points: "t0", "t0.1" ... "t0.9" (the pass of the step starting at t; with CFG 1 each step is a
single ELF pass) and "decoder". Features per prompt: tokens = Qwen3-0.6B-Base input embeddings of
the prompt ids (the vocabulary-wide candidates are its first 151,669 rows, the tokenizer's
entries); hidden[0] = prompt rows entering ELF block 1, hidden[1..12] = prompt rows after each
block. The REG row and the prefix tokens are not text rows and are never returned.
"""

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from tokid.data import QWEN3_TOKENIZER, load_qwen3_tokenizer
from tokid.models import PROBE_TIMES, capture_rows

ROOT = Path(__file__).resolve().parents[1]
ELFR_CODE = "https://github.com/lizeyu090312/scaling_dLM.git"
ELFR_REVISION = "cbb0200861999a5c7d3f098243be9c362ae7c108"
DEFAULT_ELFR_SOURCE = ROOT / ".deps/elf-reg"
ELFR_REPO = ("zl310/elf-reg", "650f2f52838cca666e00c4952e99e349ddd1dff4")
QWEN3_ENCODER = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
ELFR_EMA = "0.9999"


@dataclass(frozen=True)
class ELFRSpec:
    checkpoint: str
    config: str
    head: str
    model: str


ELFR_WEIGHTS = {
    "reg": ELFRSpec("gsm8k/elf_b_repa_reg/checkpoint_56352", "gsm8k/elf_b_repa_reg/config.yml",
                    "elf-r-b", "ELF-R-B (GSM8K)"),
    "baseline": ELFRSpec("gsm8k/elf_b_baseline/checkpoint_84528", "gsm8k/elf_b_baseline/config.yml",
                         "elf-r-b-baseline", "ELF-R-B baseline (GSM8K, no REPA/REG)"),
}
ELFR_HEADS = {k: v.head for k, v in ELFR_WEIGHTS.items()}
# GSM8K headline sampling (README "Headline evaluation"): CFG 1, self-conditioning CFG 3, 64 steps.
ELFR_SAMPLER = dict(num_steps=64, cfg_scale=1.0, self_cond_cfg_scale=3.0)

_UPSTREAM_PACKAGES = ("modules", "utils", "configs")
_IMPORTED = {}


def _upstream_name(name):
    return name.split(".")[0] in _UPSTREAM_PACKAGES


def import_elfr(source=DEFAULT_ELFR_SOURCE):
    """The upstream modules from the pinned checkout (never modified).

    ELF-REG's src/ has the same top-level packages (modules, utils, configs) as the ELF code that
    tokid.models imports, so it is imported under its own copies, and whatever was in sys.modules
    before is put back: both can live in one process. The upstream modules used here import
    nothing lazily from those packages."""
    src = (Path(source) / "src").resolve()
    if src in _IMPORTED:
        return _IMPORTED[src]
    if not (src / "modules/model.py").is_file():
        raise FileNotFoundError(f"ELF-R source missing at {src.parent}. Run: python scripts/prepare_elfr.py")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if _upstream_name(k)}
    sys.path.insert(0, str(src))
    try:
        names = dict(model="modules.model", text_encoder="modules.text_encoder", sampling="utils.sampling_utils",
                     encoder="utils.encoder_utils", repa="utils.repa_utils", teacher="utils.teacher_utils",
                     config="configs.config")
        up = SimpleNamespace(source=src, **{k: importlib.import_module(v) for k, v in names.items()})
    finally:
        sys.path.remove(str(src))
        for k in [k for k in sys.modules if _upstream_name(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
    _IMPORTED[src] = up
    return up


def read_config(up, path):
    """upstream configs.config.load_config_from_yaml, without the training-time sampling configs
    (a path relative to the upstream repository, not needed here)."""
    import yaml

    with open(path) as f:
        values = yaml.safe_load(f) or {}
    config = up.config.Config()
    for key, value in values.items():
        if hasattr(config, key):
            setattr(config, key, value)
    config.sampling_configs_path = None
    return config


def build_elf(up, config, vocab_size):
    """scripts/headline_common.load_elf_model's constructor call."""
    return up.model.ELF_models[config.model](
        text_encoder_dim=int(config.encoder_dim), max_length=int(config.max_length),
        attn_drop=float(config.attn_dropout), proj_drop=float(config.proj_dropout),
        num_time_tokens=int(config.num_time_tokens), num_self_cond_cfg_tokens=int(config.num_self_cond_cfg_tokens),
        num_model_mode_tokens=int(config.num_model_mode_tokens), vocab_size=int(vocab_size),
        bottleneck_dim=int(config.bottleneck_dim), gradient_checkpointing=False,
        repa_target_dim=int(config.repa_teacher_dim) if bool(config.repa_enabled) else None,
        repa_projector_dim=int(config.repa_projector_dim), repa_projector_layers=int(config.repa_projector_layers),
        repa_projector_type=config.repa_projector_type, repa_adapter_layers=int(config.repa_adapter_layers),
        reg_target_dim=int(config.reg_teacher_dim) if bool(config.reg_enabled) else None,
        reg_projection_topology=config.reg_projection_topology, olt_enabled=bool(config.olt_enabled))


def build_encoder(up, model, model_name, config):
    """upstream headline_common.load_clean_encoder on an already loaded Qwen3 model: the frozen
    encoder view (encoder_dim, encoder_layer), truncated after that layer."""
    enc_config = up.text_encoder.TextEncoderConfig.from_hf_config(
        model_name, model.config, dtype=torch.float32, encoder_dim=config.encoder_dim,
        encoder_layer=config.encoder_layer)
    encoder = up.text_encoder.FrozenTextEncoder(enc_config, model=model)
    if enc_config.family == "qwen3":
        up.repa.truncate_qwen3_model_for_layers(encoder.model, [enc_config.encoder_layer])
    return encoder.eval().requires_grad_(False)


class ELFRTrajectoryExtractor:
    """Prompt rows of ELF-R read during upstream full-span conditional sampling (module docstring)."""

    def __init__(self, up, encoder, elf, config, *, pad_id, vocab_size, noise_seed=0, num_steps=64,
                 cfg_scale=1.0, self_cond_cfg_scale=3.0, probe_times=PROBE_TIMES):
        if elf.max_length != config.max_length:
            raise ValueError(f"ELF was built for {elf.max_length} rows, expected {config.max_length}")
        self.up, self.config = up, config
        self.encoder = encoder.eval().requires_grad_(False)
        self.elf = elf.eval().requires_grad_(False)
        self.max_length, self.max_input_length = int(config.max_length), int(config.max_input_length)
        self.pad_id, self.vocab_size, self.noise_seed = int(pad_id), int(vocab_size), int(noise_seed)
        self.num_steps, self.cfg_scale, self.self_cond_cfg_scale = num_steps, cfg_scale, self_cond_cfg_scale
        self.p_mean, self.p_std = float(config.denoiser_p_mean), float(config.denoiser_p_std)
        self.noise_scale = float(config.denoiser_noise_scale)
        self.probe_times = tuple(sorted(probe_times))
        self.reg_dim = elf.reg_target_dim
        self.sampler_config = SimpleNamespace(
            t_eps=float(config.t_eps), self_cond_prob=float(config.self_cond_prob),
            num_self_cond_cfg_tokens=int(config.num_self_cond_cfg_tokens), reg_enabled=self.reg_dim is not None)
        if self.sampler_config.num_self_cond_cfg_tokens <= 0 or self.sampler_config.self_cond_prob <= 0:
            raise ValueError("expected self-conditioning with self-cond. CFG tokens (the GSM8K configs)")
        if cfg_scale != 1.0:
            raise ValueError("ELF-R's GSM8K sampling uses CFG 1 (one ELF pass per step)")

    @property
    def device(self):
        return next(self.elf.parameters()).device

    @property
    def embedding(self):
        """Qwen3's input embeddings, restricted to the tokenizer's entries (the table has padding
        rows): the vocabulary-wide candidates (a view of the encoder's table, no copy)."""
        return torch.nn.Embedding.from_pretrained(
            self.encoder.model.get_input_embeddings().weight[:self.vocab_size].detach(), freeze=True)

    def all_points(self):
        return ["t0", *(f"t{t:g}" for t in self.probe_times), "decoder"]

    def schedule(self, gen: torch.Generator) -> torch.Tensor:
        """get_sampling_steps("logit_normal") with a seeded generator, plus the probe times."""
        steps = torch.sigmoid(torch.randn(self.num_steps - 1, generator=gen) * self.p_std + self.p_mean)
        t = torch.cat([torch.zeros(1), steps, torch.ones(1), torch.tensor(self.probe_times)])
        return torch.unique(t)  # sorted

    def sequence(self, ids):
        """-> input ids (1, S) and the encoder mask (1, S, S) of upstream collate_fn with no target:
        prompt rows attend to the prompt, the others to the prompt (Qwen3 adds causality)."""
        S, n = self.max_length, ids.numel()
        if n > self.max_input_length:
            raise ValueError(f"prompt of {n} tokens exceeds max_input_length {self.max_input_length}")
        seq = torch.cat([ids, torch.full((S - n,), self.pad_id, dtype=ids.dtype)])[None]
        is_cond = torch.arange(S) < n
        is_valid = is_cond
        enc_mask = (is_cond[:, None] & is_cond[None, :]) | (~is_cond[:, None] & is_valid[None, :])
        return seq, enc_mask[None].float(), is_cond[None].float()

    def encode(self, ids):
        """Clean latent (1, S, d): upstream encode_text (Qwen3 layer view, per-vector standardization), fp32."""
        dev = self.device
        seq, enc_mask, m = (x.to(dev) for x in self.sequence(ids.cpu()))
        x0 = self.up.encoder.encode_text(seq, enc_mask, self.encoder, self.config.latent_mean,
                                         self.config.latent_std, use_bf16=False)
        return x0.float(), m

    def __call__(self, ids, index=0):
        return self.run_points(ids, index)

    @torch.no_grad()
    def run_points(self, ids: torch.Tensor, index: int = 0, points=None, return_state=False) -> dict:
        """One sampling run that reads several points at once -> {label: {"tokens", "hidden"}}
        (with return_state: also "_final" = the latent z, REG state and decoder token ids)."""
        up, dev, S = self.up, self.device, self.max_length
        points = list(points) if points is not None else self.all_points()
        ids = ids.cpu().long()
        n = ids.numel()
        if int(ids.max()) >= self.vocab_size:
            raise ValueError("token id outside the tokenizer's vocabulary")
        tokens = self.encoder.model.get_input_embeddings()(ids.to(dev)).float()
        x0, m = self.encode(ids)
        restore = up.sampling.restore_cond

        gen = torch.Generator(device="cpu").manual_seed(self.noise_seed * 1_000_003 + index)
        t_steps = self.schedule(gen).tolist()
        steps = {}
        for p in points:
            if p == "decoder":
                continue
            t = float(p[1:])
            hit = [i for i, s in enumerate(t_steps[:-1]) if abs(s - t) < 1e-6]
            if not hit:
                raise ValueError(f"{p}: t is not a step of the schedule (probe times {self.probe_times})")
            steps[hit[0]] = p
        decoder = "decoder" in points or return_state
        last = len(t_steps) - 1 if decoder else max(steps) + 1
        z = (torch.randn(x0.shape, generator=gen) * self.noise_scale).to(dev)
        reg_z = None
        if self.reg_dim is not None:
            reg_z = (torch.randn((1, 1, self.reg_dim), generator=gen) * self.noise_scale).to(dev)
        # _generate_samples_single_batch: clean prompt rows, zero self-conditioning (prompt restored)
        z = restore(z, x0, m)
        x_pred = restore(torch.zeros_like(z), x0, m)
        reg_x = torch.zeros_like(reg_z) if reg_z is not None else None

        armed, out = [False], {}
        captured, hooks = capture_rows(self.elf, slice(-S, -S + n), armed)

        def collect(label):
            out[label] = {"tokens": tokens, "hidden": [captured[l] for l in range(len(self.elf.blocks) + 1)]}
            captured.clear()

        try:
            for i in range(last):
                armed[0] = i in steps   # CFG 1: the step's only ELF pass
                result = up.sampling._ode_step(
                    model=self.elf, z=z, t=t_steps[i], t_next=t_steps[i + 1], x_pred_prev=x_pred,
                    config=self.sampler_config, cfg_scale=self.cfg_scale,
                    self_cond_cfg_scale=self.self_cond_cfg_scale, cond_seq=x0, cond_seq_mask=m,
                    attention_mask=None, reg_z=reg_z, reg_x_pred_prev=reg_x)
                if reg_z is None:
                    z, x_pred = result
                else:
                    z, x_pred, reg_z, reg_x = result
                if i in steps:
                    collect(steps[i])
            if decoder:  # utils/generation_utils._dlm_decode_batch at t = 1
                armed[0] = "decoder" in points
                kw = {"reg_x": torch.cat([reg_z, torch.zeros_like(reg_z)], -1)} if reg_z is not None else {}
                result = self.elf(torch.cat([z, torch.zeros_like(z)], -1), torch.ones(1, device=dev),
                                  deterministic=True, decoder_step_active=True, attention_mask=None,
                                  self_cond_cfg_scale=torch.full((1,), float(self.self_cond_cfg_scale), device=dev),
                                  **kw)
                if "decoder" in points:
                    collect("decoder")
                if return_state:
                    out["_final"] = {"z": z, "reg_z": reg_z, "ids": result[1].argmax(-1), "t_steps": t_steps}
        finally:
            for h in hooks:
                h.remove()
        return out


def load_elfr(weights="reg", source=DEFAULT_ELFR_SOURCE, device="cpu", cache_dir=None, local_files_only=False,
              noise_seed=0):
    """-> (extractor, tokenizer, meta) for a pinned official GSM8K checkpoint (EMA 0.9999, fp32)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    spec = ELFR_WEIGHTS[weights]
    up = import_elfr(source)
    kw = dict(revision=ELFR_REPO[1], cache_dir=cache_dir, local_files_only=local_files_only)
    config = read_config(up, hf_hub_download(ELFR_REPO[0], spec.config, **kw))
    expected = dict(model="ELF-B", encoder_model_name=QWEN3_ENCODER[0], tokenizer_name=QWEN3_TOKENIZER[0],
                    pad_token="eos", use_model_attention_mask=False)
    wrong = {k: getattr(config, k) for k, v in expected.items() if getattr(config, k) != v}
    if wrong:
        raise ValueError(f"{spec.config}: unexpected settings {wrong}")
    tokenizer = load_qwen3_tokenizer(cache_dir, local_files_only)
    qkw = dict(revision=QWEN3_ENCODER[1], cache_dir=cache_dir, local_files_only=local_files_only)
    try:
        qwen = AutoModel.from_pretrained(QWEN3_ENCODER[0], torch_dtype=torch.float32, **qkw)
    except (KeyError, ValueError) as e:
        if "qwen3" in str(e).lower():
            raise RuntimeError("ELF-R needs transformers >= 4.51 (Qwen3)") from e
        raise
    encoder = build_encoder(up, qwen, QWEN3_ENCODER[0], config)
    # headline_common.load_clean_encoder: the stored token ids must mean the same for the encoder
    encoder_tokenizer = AutoTokenizer.from_pretrained(QWEN3_ENCODER[0], **qkw)
    compat = up.teacher.validate_tokenizer_compatibility(
        tokenizer, encoder_tokenizer, None, encoder, None, dataset_name=QWEN3_TOKENIZER[0],
        encoder_name=QWEN3_ENCODER[0], teacher_name=None, encoder_family=encoder.config.family, teacher_family=None)
    encoder.incompatible_dataset_token_ids = tuple(compat["dataset_encoder_incompatible_added_token_ids"])
    encoder.token_consumer_name = f"clean encoder {QWEN3_ENCODER[0]}"

    path = hf_hub_download(ELFR_REPO[0], spec.checkpoint, **kw)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    states = payload.get("ema_params1")
    key = format(float(ELFR_EMA), ".12g")
    if not isinstance(states, dict) or key not in states:
        raise ValueError(f"EMA {key} missing from {spec.checkpoint}")
    elf = build_elf(up, config, len(tokenizer))
    elf.load_state_dict(states[key], strict=True)
    epoch, step = payload.get("epoch"), payload.get("step")
    del payload, states
    elf = elf.to(device=device, dtype=torch.float32)
    encoder = encoder.to(device=device, dtype=torch.float32)
    extractor = ELFRTrajectoryExtractor(up, encoder, elf, config, pad_id=tokenizer.eos_token_id,
                                        vocab_size=len(tokenizer), noise_seed=noise_seed, **ELFR_SAMPLER)
    meta = {
        "model": spec.model, "weights": weights, "init": "trained", "repo": ELFR_REPO[0], "revision": ELFR_REPO[1],
        "checkpoint": spec.checkpoint, "checkpoint_epoch": None if epoch is None else float(epoch),
        "checkpoint_step": None if step is None else int(step), "ema": ELFR_EMA, "code_revision": ELFR_REVISION,
        "encoder": QWEN3_ENCODER[0], "encoder_revision": QWEN3_ENCODER[1], "encoder_layer": int(config.encoder_layer),
        "tokenizer_repo": QWEN3_TOKENIZER[0], "tokenizer_revision": QWEN3_TOKENIZER[1],
        "repa": bool(config.repa_enabled), "reg": bool(config.reg_enabled),
        "num_layers": len(elf.blocks), "d_model": elf.hidden_size, "rows": "prompt",
        "max_length": extractor.max_length, "max_input_length": extractor.max_input_length,
        "trajectory": dict(sampler="ode (full span)", num_steps=extractor.num_steps, guidance=extractor.cfg_scale,
                           self_cond_cfg=extractor.self_cond_cfg_scale, time_schedule="logit_normal",
                           p_mean=extractor.p_mean, p_std=extractor.p_std, probe_times=list(extractor.probe_times),
                           noise_seed=noise_seed, precision="fp32"),
        "observation": {"noise_seed": noise_seed},
    }
    return extractor, tokenizer, meta
