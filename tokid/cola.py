"""Cola DLM (Guo et al., 2026, arXiv:2605.06548): token identity in the Text VAE encoder and
in the block-causal DiT prior, on the clean prompt prefix.

Cola DLM is a Text VAE (OLMo 2 tokenizer, 100,278 tokens; encoder of 4 blocks, 1536-d, causal)
that maps every token to a 16-d latent (patch size 1: one latent per token), plus a DiT
(24 blocks, 2048-d) that generates new latents in blocks of 16 with block-causal attention,
by flow matching. At inference (``cola_dlm.inference.generate_task_repaint_inference``) the
prompt's latents (posterior mode) go through the DiT **once**, clean (timestep 0), to fill its
KV cache; every later DiT call processes only the block being generated and reads the prompt
from the cache, and with block-causal attention the prompt rows never see generated rows.
So the prompt rows have no trajectory: one pass gives their states for the whole generation.

Two feature sets per prompt (both: x_i = the VAE's input embedding of token i, 1536-d, whose
rows are also the vocabulary-wide candidates):
* ``vae``: hidden[0] = the rows entering encoder block 1 (embedding + the patch projection,
  a linear map), hidden[1..4] = the 4 encoder blocks (1536-d);
* ``dit``: hidden[0] = the rows entering DiT block 1 = a linear map of the 16-d latent (so
  this layer is the latent itself, up to an affine map), hidden[1..24] = the 24 DiT blocks
  (2048-d), from the prefix pass at timestep 0.
Precision as upstream: bfloat16 autocast on CUDA (fp32 weights).
"""

import importlib
from pathlib import Path
import sys

import torch

from tokid.data import COLA_BLOCK, COLA_DLM

ROOT = Path(__file__).resolve().parents[1]
COLA_REPO = "https://github.com/ByteDance-Seed/Cola-DLM.git"
COLA_REVISION = "7d1daeea1455a6cb9e23ddd4f06b8a2e59e63a8c"
DEFAULT_COLA_SOURCE = ROOT / ".deps/cola-dlm"
COLA_HEAD = "cola-dlm"
COLA_PARTS = ("vae", "dit")


def import_cola(source=DEFAULT_COLA_SOURCE):
    """The upstream package from the pinned checkout (never modified)."""
    source = Path(source).resolve()
    if not (source / "cola_dlm/modeling_cola_dit.py").is_file():
        raise FileNotFoundError(f"Cola DLM source missing at {source}. Run: python scripts/prepare_cola.py")
    existing = sys.modules.get("cola_dlm")
    if existing is not None and Path(existing.__file__).resolve().parent != source / "cola_dlm":
        raise RuntimeError("Another `cola_dlm` package is already imported; use a fresh Python process.")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return importlib.import_module("cola_dlm")


def _store(captured, key, rows):
    def hook(_m, args, out=None):
        x = args[0] if out is None else out
        captured[key] = x.reshape(-1, x.shape[-1])[rows].float().clone()
    return hook


class ColaExtractor:
    """``run_points(ids, index)`` -> {"vae": {"tokens", "hidden"}, "dit": {...}} for one prompt
    (length a multiple of the DiT block, so the whole prompt is the clean prefix)."""

    def __init__(self, vae, dit):
        self.vae = vae.eval().requires_grad_(False)
        self.dit = dit.eval().requires_grad_(False)
        self.block = dit.block_size

    @property
    def device(self):
        return next(self.dit.parameters()).device

    def all_points(self):
        return list(COLA_PARTS)

    def __call__(self, ids, index=0):
        return self.run_points(ids, index)

    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def run_points(self, ids: torch.Tensor, index: int = 0, points=None) -> dict:
        dev, n = self.device, int(ids.numel())
        if n == 0 or n % self.block:
            raise ValueError(f"prompt of {n} tokens: Cola DLM's clean prefix is whole blocks of {self.block}")
        ids = ids.to(dev).long()
        rows = slice(0, n)
        enc_blocks, dit_blocks = self.vae.encoder.blocks, self.dit.blocks
        vae_h, dit_h, hooks = {}, {}, []
        hooks.append(enc_blocks[0].register_forward_pre_hook(_store(vae_h, 0, rows)))
        for l, b in enumerate(enc_blocks, start=1):
            hooks.append(b.register_forward_hook(_store(vae_h, l, rows)))
        hooks.append(dit_blocks[0].register_forward_pre_hook(_store(dit_h, 0, rows)))
        for l, b in enumerate(dit_blocks, start=1):
            hooks.append(b.register_forward_hook(_store(dit_h, l, rows)))
        try:
            # generate_task_repaint_inference, steps 2 and 4: posterior mode, (mode - shift) * scale,
            # prefix pass of the DiT at timestep 0 (the KV cache only stores this pass's K/V)
            with self._autocast():
                lat = self.vae.encode([ids]).latents_list[0]
            lat = ((lat - self.vae.shifting_factor) * self.vae.scaling_factor).float()
            shape = torch.tensor([[n]], dtype=torch.long, device=dev)
            dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
            with self._autocast():
                self.dit(txt=lat.to(dtype), txt_shape=shape, txt_q_shape=shape,
                         timestep=torch.zeros(n, device=dev, dtype=dtype), update_kv=False, use_kv_cache=False)
        finally:
            for h in hooks:
                h.remove()
        tokens = self.vae.encoder.wte(ids).float()
        self.last_latent = lat
        return {"vae": {"tokens": tokens, "hidden": [vae_h[l] for l in range(len(enc_blocks) + 1)]},
                "dit": {"tokens": tokens, "hidden": [dit_h[l] for l in range(len(dit_blocks) + 1)]}}


def load_cola(source=DEFAULT_COLA_SOURCE, device="cpu", cache_dir=None, local_files_only=False):
    """-> (extractor, tokenizer, meta) for the pinned official checkpoint (fp32 weights)."""
    from huggingface_hub import snapshot_download

    from tokid.data import load_olmo_tokenizer

    cola = import_cola(source)
    root = Path(snapshot_download(COLA_DLM[0], revision=COLA_DLM[1], cache_dir=cache_dir,
                                  local_files_only=local_files_only))
    dit = cola.ColaDiTModel.from_pretrained(root / "cola_dlm/cola_dit", torch_dtype=torch.float32)
    vae = cola.ColaTextVAEModel.from_pretrained(root / "cola_dlm/cola_vae", torch_dtype=torch.float32)
    if dit.block_size != COLA_BLOCK:
        raise ValueError(f"DiT block size {dit.block_size}, expected {COLA_BLOCK}")
    extractor = ColaExtractor(vae.to(device), dit.to(device))
    tokenizer = load_olmo_tokenizer(cache_dir, local_files_only)
    meta = {"model": "Cola DLM", "weights": "Cola-DLM", "init": "trained", "repo": COLA_DLM[0],
            "revision": COLA_DLM[1], "code_revision": COLA_REVISION, "rows": "prompt", "encoder": None,
            "block_size": dit.block_size, "latent_dim": vae.latent_dim,
            "precision": "bf16 autocast on CUDA (as upstream inference), fp32 weights",
            "pass": "clean prefix pass (timestep 0), as the KV-cache prefetch of generate_task_repaint_inference",
            "parts": {"vae": dict(layers=len(vae.encoder.blocks), d_model=vae.config.dim,
                                  layer_names="input of encoder block 1, encoder blocks 1-4"),
                      "dit": dict(layers=len(dit.blocks), d_model=dit.config.txt_dim,
                                  layer_names="input of DiT block 1 (linear in the 16-d latent), DiT blocks 1-24")}}
    return extractor, tokenizer, meta
