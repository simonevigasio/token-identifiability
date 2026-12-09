"""DiffuSeq (Gong et al., ICLR 2023): source rows read on its real sampling trajectory.

DiffuSeq is a sequence-to-sequence diffusion model in a learned 128-d word-embedding space:
a BERT-base-sized transformer (12 layers, 768-d) denoises the sequence
``[source | </sep> | target | pad]`` (128 rows) while the source rows are kept clean
("partial noising"). This is the analogue of ELF's prompt rows, so the probes recover the
source tokens from the source rows exactly as for ELF:

* x_i = DiffuSeq's own word embedding of source token i (128-d, ``model.word_embedding``,
  the space the diffusion runs in; its rows are also the vocabulary-wide candidates).
* hidden[0] = the rows entering block 1 (up-projection + position + time embedding,
  LayerNorm); hidden[l] = output of BERT block l (l = 1..12). Only the source rows of the
  prompt (``[CLS] ... [SEP]``) are kept; DiffuSeq's extra separator row is not.

Sampling is upstream's decoding (``sample_seq2seq.py`` with ``scripts/run_decode.py``
defaults: ``--step 2000`` = every diffusion step, ancestral ``p_sample``, rounding of the
x_0 prediction to the nearest word embedding at every step (clamp_step 0), no clipping,
no top-p), with the upstream ``SpacedDiffusion`` and model code imported from a pinned
checkout. No reference target: the target and pad rows start as N(0, 1) noise, as in
upstream decoding (where the reference only sets the number of rows, which is 128 anyway).
The noise is drawn per prompt (seeded by its index), so a batch of prompts gives the same
states as each prompt alone.

Points (DiffuSeq time t = 1 - i / T for diffusion step i, T = 2000, so t = 1 is clean,
as in ELF): ``t0`` = the first step (i = T - 1, pure noise), ``t<τ>`` = the step
i = round(T (1 - τ)) for τ in PROBE_TIMES, ``t1`` = the last step (i = 0).
"""

import hashlib
import importlib
import json
from functools import partial
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
DIFFUSEQ_REPO = "https://github.com/Shark-NLP/DiffuSeq.git"
DIFFUSEQ_REVISION = "f78945d79de5783a4329695c0adb1e11adde31bf"
DEFAULT_DIFFUSEQ_SOURCE = ROOT / ".deps/diffuseq"
DEFAULT_DIFFUSEQ_CHECKPOINTS = ROOT / ".deps/diffuseq-checkpoints"
# Official checkpoints (README of the repository: Google Drive), pinned by SHA-256.
DIFFUSEQ_CHECKPOINTS = {
    # "checkpoint and sampling results of 10 seeds for QQP" (README, update 28 Nov 2022)
    "qqp": dict(drive_id="1gj9OpGlM9OzbbrCIOfia8Ve6GMDd2Vxa",
                zip_sha256="42197fcfe0e36fb6f5c12b336d0913aab8ec5ad67aa7acab7c9d4b90330ccb12",
                folder="diffuseq_qqp_h128_lr0.0001_t2000_sqrt_lossaware_seed102_test_ori20221113-20:27:29",
                file="ema_0.9999_050000.pt",
                sha256="f49b686a28dbb035de00aa987c28278058a04f3bee89f4ae13bcba3f4a5d7bb1"),
}
DIFFUSEQ_HEADS = {"qqp": "diffuseq-qqp"}
PROBE_TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_path(name="qqp", root=DEFAULT_DIFFUSEQ_CHECKPOINTS) -> Path:
    spec = DIFFUSEQ_CHECKPOINTS[name]
    return Path(root) / spec["folder"] / spec["file"]


def fetch_checkpoint(name="qqp", root=DEFAULT_DIFFUSEQ_CHECKPOINTS) -> Path:
    """Download (gdown, needs internet) and unpack an official checkpoint, verified by SHA-256."""
    import zipfile

    spec, root = DIFFUSEQ_CHECKPOINTS[name], Path(root)
    target = checkpoint_path(name, root)
    if target.is_file() and sha256(target) == spec["sha256"]:
        return target
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{name}.zip"
    if not (archive.is_file() and sha256(archive) == spec["zip_sha256"]):
        import gdown

        gdown.download(id=spec["drive_id"], output=str(archive), quiet=False)
        if sha256(archive) != spec["zip_sha256"]:
            raise ValueError(f"{archive}: unexpected SHA-256 (not the official {name} checkpoint)")
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    if sha256(target) != spec["sha256"]:
        raise ValueError(f"{target}: unexpected SHA-256")
    archive.unlink()
    return target


def import_diffuseq(source=DEFAULT_DIFFUSEQ_SOURCE):
    """Upstream modules from the pinned checkout (never modified)."""
    source = Path(source).resolve()
    if not (source / "diffuseq/transformer_model.py").is_file():
        raise FileNotFoundError(f"DiffuSeq source missing at {source}. Run: python scripts/prepare_diffuseq.py")
    existing = sys.modules.get("diffuseq")
    if existing is not None and Path(existing.__file__).resolve().parent != source / "diffuseq":
        raise RuntimeError("Another `diffuseq` package is already imported; use a fresh Python process.")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return (importlib.import_module("diffuseq.transformer_model"), importlib.import_module("diffuseq.gaussian_diffusion"),
            importlib.import_module("diffuseq.rounding"))


def eager(config):
    """Plain (eager) attention, as in the transformers of DiffuSeq's time. Newer transformers
    leave ``_attn_implementation`` unset (None) on a hand-made config until a model is loaded
    with from_pretrained, and upstream builds ``BertEncoder(config)`` directly, which then fails."""
    config._attn_implementation = "eager"
    return config


def build(source, args: dict):
    """(model, diffusion, rounding module) with upstream create_model_and_diffusion's settings.

    The BERT config is built here (bert-base-uncased's, which BertConfig's defaults are)
    instead of AutoConfig.from_pretrained, so nothing is downloaded."""
    from transformers import BertConfig

    tm, gd, rounding = import_diffuseq(source)
    if args["config_name"] != "bert-base-uncased" or args.get("use_plm_init", "no") != "no":
        raise ValueError(f"unsupported DiffuSeq config: {args['config_name']}, use_plm_init={args.get('use_plm_init')}")
    config = eager(BertConfig(hidden_dropout_prob=args["dropout"]))
    hidden = args["hidden_dim"]
    model = tm.TransformerNetModel(input_dims=hidden, output_dims=hidden * 2 if args["learn_sigma"] else hidden,
                                   hidden_t_dim=args["hidden_t_dim"], dropout=args["dropout"], config=config,
                                   vocab_size=args["vocab_size"], init_pretrained="no")
    betas = gd.get_named_beta_schedule(args["noise_schedule"], args["diffusion_steps"])
    respacing = args["timestep_respacing"] or [args["diffusion_steps"]]
    diffusion = gd.SpacedDiffusion(use_timesteps=gd.space_timesteps(args["diffusion_steps"], respacing), betas=betas,
                                   rescale_timesteps=args["rescale_timesteps"], predict_xstart=args["predict_xstart"],
                                   learn_sigmas=args["learn_sigma"], sigma_small=args["sigma_small"],
                                   use_kl=args["use_kl"], rescale_learned_sigmas=args["rescale_learned_sigmas"])
    return model, diffusion, rounding


class DiffuSeqTrajectoryExtractor:
    """Source rows of DiffuSeq read during upstream sampling (see the module docstring)."""

    def __init__(self, model, diffusion, rounding, seq_len=128, sep_id=102, pad_id=0, noise_seed=0,
                 probe_times=PROBE_TIMES):
        self.model = model.eval().requires_grad_(False)
        self.diffusion, self.seq_len, self.sep_id, self.pad_id = diffusion, seq_len, sep_id, pad_id
        self.noise_seed, self.probe_times = noise_seed, tuple(probe_times)
        self.T = diffusion.num_timesteps
        self.model_emb = torch.nn.Embedding(model.word_embedding.num_embeddings, model.word_embedding.embedding_dim,
                                            _weight=model.word_embedding.weight.detach().clone())
        self.model_emb.eval().requires_grad_(False)
        # sample_seq2seq.py: denoised_fn=partial(denoised_fn_round, args, model_emb), args unused
        self.denoised_fn = partial(rounding.denoised_fn_round, None, self.model_emb)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def to(self, device):
        self.model.to(device)
        self.model_emb.to(device)
        return self

    def all_points(self):
        return ["t0", *(f"t{t:g}" for t in self.probe_times), "t1"]

    def step_of(self, label: str) -> int:
        """Diffusion step i at which a point is read (t = 1 - i / T)."""
        if label == "t0":
            return self.T - 1
        if label == "t1":
            return 0
        tau = float(label[1:])
        i = round(self.T * (1.0 - tau))
        if not 0 < i < self.T:
            raise ValueError(f"{label}: no diffusion step")
        return i

    def _randn(self, gens, shape):
        return torch.stack([torch.randn(shape, generator=g) for g in gens]).to(self.device)

    def __call__(self, ids: torch.Tensor, index: int = 0) -> dict:
        return self.run_points(ids, index)

    def run_points(self, ids: torch.Tensor, index: int = 0, points=None) -> dict:
        return self.run_batch([ids], [index], points)[0]

    @torch.no_grad()
    def run_batch(self, ids_list, indices, points=None, randn=None) -> list:
        """Prompts of equal length ``[CLS] ... [SEP]`` -> per prompt {label: {"tokens", "hidden"}}.

        randn(shape) -> noise of shape (B, *shape) replaces the per-prompt generators
        (tests: the global generator, to compare with upstream p_sample_loop)."""
        points = list(points) if points is not None else self.all_points()
        dev, S = self.device, self.seq_len
        n = {int(i.numel()) for i in ids_list}
        if len(n) != 1:
            raise ValueError("a batch needs prompts of one length")
        n = n.pop()
        n_src = n + 1                          # + DiffuSeq's separator row (merge_and_mask)
        if n_src + 2 > S:
            raise ValueError(f"source of {n} tokens leaves no target rows in {S}")
        B = len(ids_list)
        src = torch.stack([i.cpu().long() for i in ids_list])
        seq = torch.full((B, S), self.pad_id, dtype=torch.long)
        seq[:, :n] = src
        seq[:, n] = self.sep_id
        seq = seq.to(dev)
        if randn is None:
            gens = [torch.Generator(device="cpu").manual_seed(self.noise_seed * 1_000_003 + int(k)) for k in indices]
            randn = partial(self._randn, gens)
        x_start = self.model.get_embeds(seq)                                   # (B, S, D)
        mask = (torch.arange(S, device=dev) >= n_src)[None, :, None].expand_as(x_start).long()  # 0 = source
        x = torch.where(mask == 0, x_start, randn(tuple(x_start.shape[1:])).to(x_start.dtype))
        steps = {}
        for p in points:
            steps.setdefault(self.step_of(p), []).append(p)
        last = min(steps)

        captured, armed = {}, [False]
        layers = list(self.model.input_transformers.layer)

        def store(l, out):
            if armed[0]:
                h = out[0] if isinstance(out, tuple) else out
                captured[l] = h[:, :n].float().clone()

        hooks = [self.model.LayerNorm.register_forward_hook(lambda _m, _i, out: store(0, out))]
        for l, layer in enumerate(layers, start=1):
            hooks.append(layer.register_forward_hook(lambda _m, _i, out, l=l: store(l, out)))
        out_points = [{} for _ in range(B)]
        tokens = self.model.get_embeds(src.to(dev)).float()
        try:
            for i in range(self.T - 1, last - 1, -1):       # upstream p_sample_loop_progressive
                armed[0] = i in steps
                t = torch.full((B,), i, device=dev, dtype=torch.long)
                out = self.diffusion.p_mean_variance(self.model, x, t, clip_denoised=False,
                                                     denoised_fn=self.denoised_fn, model_kwargs={})
                noise = randn(tuple(x.shape[1:])).to(x.dtype)
                nonzero = (t != 0).float().view(-1, 1, 1)
                sample = out["mean"] + nonzero * torch.exp(0.5 * out["log_variance"]) * noise
                x = torch.where(mask == 0, x_start, sample)
                if i in steps:
                    hidden = [captured[l] for l in range(len(layers) + 1)]
                    for p in steps[i]:
                        for b in range(B):
                            out_points[b][p] = {"tokens": tokens[b], "hidden": [h[b] for h in hidden]}
                    captured.clear()
        finally:
            for h in hooks:
                h.remove()
        self.last_sample = x
        return out_points


def load_diffuseq(name="qqp", source=DEFAULT_DIFFUSEQ_SOURCE, checkpoints=DEFAULT_DIFFUSEQ_CHECKPOINTS,
                  device="cpu", noise_seed=0, cache_dir=None):
    """-> (extractor, tokenizer, meta) for an official checkpoint (fetch it first with
    scripts/prepare_diffuseq.py; never downloaded here)."""
    from tokid.data import load_bert_tokenizer

    spec = DIFFUSEQ_CHECKPOINTS[name]
    path = checkpoint_path(name, checkpoints)
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/prepare_diffuseq.py")
    args = json.loads((path.parent / "training_args.json").read_text())
    model, diffusion, rounding = build(source, args)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    tokenizer = load_bert_tokenizer(cache_dir)
    vocab = (path.parent / "vocab.txt").read_text(encoding="utf-8").splitlines()
    if [t for t, _ in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1])] != vocab:
        raise ValueError("the checkpoint's vocabulary differs from the bert-base-uncased tokenizer")
    extractor = DiffuSeqTrajectoryExtractor(model, diffusion, rounding, seq_len=args["seq_len"],
                                            sep_id=tokenizer.sep_token_id, pad_id=tokenizer.pad_token_id,
                                            noise_seed=noise_seed).to(device)
    meta = {"model": f"DiffuSeq ({name})", "weights": name, "init": "trained", "checkpoint": str(path),
            "checkpoint_sha256": spec["sha256"], "diffuseq_revision": DIFFUSEQ_REVISION,
            "training_args": args, "num_layers": len(model.input_transformers.layer), "d_model": model.hidden_size,
            "d_token": args["hidden_dim"], "rows": "prompt", "seq_len": args["seq_len"],
            "trajectory": dict(sampler="p_sample (ancestral, every step)", diffusion_steps=extractor.T,
                               rounding="denoised_fn_round at every step (clamp_step 0)", clip_denoised=False,
                               top_p=None, noise_seed=noise_seed,
                               steps={p: extractor.step_of(p) for p in extractor.all_points()},
                               probe_times=list(extractor.probe_times), precision="fp32"),
            "encoder": None}
    return extractor, tokenizer, meta
