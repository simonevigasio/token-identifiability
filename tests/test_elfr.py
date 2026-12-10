"""ELF-R trajectory extractor on tiny randomly initialised models (no downloads): it must follow
upstream's own conditional sampler exactly. Needs transformers >= 4.51 (Qwen3) and the ELF-REG
checkout (python scripts/prepare_elfr.py)."""

import sys

import pytest
import torch

from tokid.elfr import DEFAULT_ELFR_SOURCE

elfr_available = (DEFAULT_ELFR_SOURCE / "src/modules/model.py").is_file()
try:
    from transformers import Qwen3Config, Qwen3Model
except ImportError:  # transformers < 4.51
    Qwen3Config = None

pytestmark = [
    pytest.mark.skipif(not elfr_available, reason="ELF-R source not prepared (python scripts/prepare_elfr.py)"),
    pytest.mark.skipif(Qwen3Config is None, reason="transformers without Qwen3 (needs >= 4.51)"),
]

S, N_PROMPT, VOCAB, D_ENC = 24, 7, 50, 16


def tiny_config(up, reg):
    c = up.config.Config()
    values = dict(model="tiny", encoder_dim=D_ENC, encoder_layer=2, max_length=S, max_input_length=12,
                  latent_mean=0.0, latent_std=1.0, num_time_tokens=4, num_self_cond_cfg_tokens=4,
                  num_model_mode_tokens=4, bottleneck_dim=8, repa_enabled=reg, reg_enabled=reg,
                  repa_teacher_dim=12, reg_teacher_dim=12, repa_projector_dim=16, repa_projector_layers=3,
                  repa_projector_type="mlp", reg_projection_topology="shared_text", denoiser_p_mean=-1.5,
                  denoiser_p_std=0.8, denoiser_noise_scale=2.0, t_eps=0.05, self_cond_prob=0.5)
    for k, v in values.items():
        setattr(c, k, v)
    return c


@pytest.fixture(scope="module", params=[True, False], ids=["reg", "baseline"])
def tiny_elfr(request):
    from tokid.elfr import ELFRTrajectoryExtractor, build_encoder, import_elfr

    reg = request.param
    up = import_elfr(DEFAULT_ELFR_SOURCE)
    config = tiny_config(up, reg)
    torch.manual_seed(0)
    qwen = Qwen3Model(Qwen3Config(vocab_size=VOCAB + 6, hidden_size=D_ENC, intermediate_size=32, num_hidden_layers=3,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                                  max_position_embeddings=64)).eval()
    encoder = build_encoder(up, qwen, "tiny-qwen3", config)
    up.model.ELF_models["tiny"] = lambda **kw: up.model.ELF(depth=2, hidden_size=32, num_heads=4, **kw)
    from tokid.elfr import build_elf

    elf = build_elf(up, config, VOCAB).eval()
    with torch.no_grad():  # the output heads start at zero: give them weights so the trajectory moves
        for p in elf.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.05)
    ext = ELFRTrajectoryExtractor(up, encoder, elf, config, pad_id=VOCAB - 1, vocab_size=VOCAB, noise_seed=3,
                                  num_steps=6, self_cond_cfg_scale=3.0)
    return up, config, ext, reg


def prompt(seed, n=N_PROMPT):
    return torch.randint(0, VOCAB - 1, (n,), generator=torch.Generator().manual_seed(seed))


def test_elfr_matches_upstream_generation(tiny_elfr):
    """Final latent, REG state and decoded ids = upstream _generate_samples_single_batch (ODE, CFG 1,
    SC-CFG 3) + _dlm_decode_batch, from the same clean latent, noise and time grid."""
    from types import SimpleNamespace

    up, config, ext, reg = tiny_elfr
    ids = prompt(0)
    mine = ext.run_points(ids, index=4, points=["t0", "decoder"], return_state=True)["_final"]

    # the same draws as run_points: schedule, text noise, REG noise
    gen = torch.Generator().manual_seed(ext.noise_seed * 1_000_003 + 4)
    t_steps = ext.schedule(gen)
    z = torch.randn((1, S, D_ENC), generator=gen) * 2.0
    reg_z = torch.randn((1, 1, 12), generator=gen) * 2.0 if reg else None
    # upstream collate_fn masks + encode_text
    is_cond = torch.arange(S) < N_PROMPT
    enc_mask, _, cond_mask = up.encoder.build_self_attn_cond_masks(is_cond[None].numpy(), is_cond[None].numpy())
    seq = torch.cat([ids, torch.full((S - N_PROMPT,), VOCAB - 1)])[None]
    clean = up.encoder.encode_text(seq, torch.as_tensor(enc_mask), ext.encoder, 0.0, 1.0, use_bf16=False)
    cond_mask = torch.as_tensor(cond_mask)
    z = up.sampling.restore_cond(z, clean, cond_mask)

    gen_utils = _upstream_generation_utils(up)
    sc = SimpleNamespace(**vars(ext.sampler_config), use_bf16=False)
    out = gen_utils._generate_samples_single_batch(
        model=ext.elf, generator=None, z=z, t_steps=t_steps, cond_seq=clean, cond_seq_mask=cond_mask, config=sc,
        sampling_config=SimpleNamespace(sampling_method="ode"), cfg_scale=1.0, self_cond_cfg_scale=3.0, reg_z=reg_z)
    z_up, reg_up = out if reg else (out, None)
    ids_up = gen_utils._dlm_decode_batch(z_up, ext.elf, 1.0, sc, 3.0, reg_z=reg_up)
    assert torch.equal(mine["z"], z_up)
    if reg:
        assert torch.equal(mine["reg_z"], reg_up)
    assert torch.equal(mine["ids"], ids_up)


def _upstream_generation_utils(up):
    """utils.generation_utils of the ELF-REG checkout, imported like tokid.elfr.import_elfr does."""
    import importlib

    from tokid.elfr import _upstream_name

    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if _upstream_name(k)}
    sys.path.insert(0, str(up.source))
    try:
        return importlib.import_module("utils.generation_utils")
    finally:
        sys.path.remove(str(up.source))
        for k in [k for k in sys.modules if _upstream_name(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_elfr_states_are_the_prompt_rows_of_the_model_pass(tiny_elfr):
    """t0 = the first step's ELF pass on [noise with clean prompt | zero self-cond. with clean prompt]:
    prompt rows of the block-1 input and of every block output."""
    up, config, ext, reg = tiny_elfr
    ids = prompt(1)
    got = ext.run_points(ids, index=2, points=["t0", "t0.5", "decoder"])
    assert set(got) == {"t0", "t0.5", "decoder"}
    gen = torch.Generator().manual_seed(ext.noise_seed * 1_000_003 + 2)
    ext.schedule(gen)
    x0, m = ext.encode(ids)
    z = up.sampling.restore_cond(torch.randn((1, S, D_ENC), generator=gen) * 2.0, x0, m)
    x_pred = up.sampling.restore_cond(torch.zeros_like(z), x0, m)
    kw = {"reg_x": torch.cat([torch.randn((1, 1, 12), generator=gen) * 2.0, torch.zeros(1, 1, 12)], -1)} if reg else {}
    states = []
    hooks = [ext.elf.blocks[0].register_forward_pre_hook(lambda _m, a: states.append(a[0]))]
    hooks += [b.register_forward_hook(lambda _m, _i, o: states.append(o)) for b in ext.elf.blocks]
    with torch.no_grad():
        ext.elf(torch.cat([z, x_pred], -1), torch.zeros(1), deterministic=True, attention_mask=None,
                self_cond_cfg_scale=torch.full((1,), 3.0), **kw)
    for h in hooks:
        h.remove()
    assert len(got["t0"]["hidden"]) == len(ext.elf.blocks) + 1
    for mine, ref in zip(got["t0"]["hidden"], states):
        assert torch.allclose(mine, ref[0, -S:-S + N_PROMPT], atol=1e-6)
    assert torch.equal(got["t0"]["tokens"], ext.encoder.model.get_input_embeddings().weight[ids])
    assert not torch.allclose(got["t0.5"]["hidden"][-1], got["t0"]["hidden"][-1])


def test_elfr_prompt_latent_is_qwen3_on_the_prompt_alone(tiny_elfr):
    """Prompt rows of the clean latent = standardized layer-2 state of Qwen3 run on the prompt only."""
    up, config, ext, reg = tiny_elfr
    ids = prompt(2)
    x0, m = ext.encode(ids)
    # the truncated encoder keeps layers 0..1 and drops the final norm: its last state is layer 2
    h = ext.encoder.model(input_ids=ids[None], use_cache=False).last_hidden_state
    ref = (h - h.mean(-1, keepdim=True)) / torch.sqrt(h.var(-1, keepdim=True) + 1e-6)
    assert torch.allclose(x0[0, :N_PROMPT], ref[0], atol=1e-5)
    assert torch.equal(m[0], (torch.arange(S) < N_PROMPT).float())


def test_elfr_import_leaves_elf_modules_alone():
    """ELF-REG and ELF share top-level package names; importing one must not shadow the other."""
    from tokid.elfr import import_elfr
    from tokid.models import DEFAULT_ELF_SOURCE, import_elf

    up = import_elfr(DEFAULT_ELFR_SOURCE)
    assert "reg_target_dim" in up.model.ELF.__init__.__code__.co_varnames
    if (DEFAULT_ELF_SOURCE / "src/modules/model.py").is_file():
        elf = import_elf(DEFAULT_ELF_SOURCE)
        assert "reg_target_dim" not in elf.ELF.__init__.__code__.co_varnames
        assert import_elfr(DEFAULT_ELFR_SOURCE) is up


def test_elfr_extraction_cli(tiny_elfr, tmp_path, monkeypatch):
    """--model elfr writes the 7 trajectory points; the stored states are run_points' prompt rows."""
    import numpy as np

    import tokid.elfr as elfr_mod
    import tokid.extract as extract

    up, config, ext, reg = tiny_elfr

    class Tok:
        name_or_path, eos_token_id = "Qwen/Qwen3-Embedding-0.6B", VOCAB - 1

        def __len__(self):
            return VOCAB

    meta = {"model": "ELF-R-B (GSM8K)", "observation": {"noise_seed": 0}, "reg": reg}
    weights = "reg" if reg else "baseline"
    monkeypatch.setattr(elfr_mod, "load_elfr", lambda *a, **k: (ext, Tok(), meta))
    prompts = [{"ids": prompt(10 + k, n=5 + k).tolist(), "domain": "ab"[k % 2], "length": 64,
                "queries": list(range(5 + k)), "text": "x"} for k in range(4)]
    monkeypatch.setattr(extract, "load_multidoc", lambda *a, **k: prompts)
    try:
        extract.main(["--model", "elfr", "--elfr-weights", weights, "--dataset", "multidoc64", "--device", "cpu",
                      "--out-dir", str(tmp_path), "--elfr-source", str(DEFAULT_ELFR_SOURCE)])
    finally:
        torch.set_grad_enabled(True)
    head = "elf-r-b" if reg else "elf-r-b-baseline"
    labels = ["t0", "t0.1", "t0.3", "t0.5", "t0.7", "t0.9", "decoder"]
    for label in labels:
        f = torch.load(tmp_path / f"{head}_{label}_multidoc64.pt", weights_only=False)
        assert f["meta"]["hidden_shape"] == [3, 26, 32] and f["meta"]["tokenizer"] == "qwen3"
        assert f["meta"]["observation"]["mode"] == ("decoder" if label == "decoder" else "denoiser")
    h = np.load(tmp_path / f"{head}_t0.5_multidoc64.hidden.npy")
    ref = ext.run_points(torch.tensor(prompts[1]["ids"]), 1, points=["t0.5"])["t0.5"]["hidden"][2]
    np.testing.assert_allclose(h[2, 5:11], ref.half().numpy())
