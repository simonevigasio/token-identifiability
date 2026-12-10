"""DiffuSeq trajectory extractor, ELF-B with a BERT prompt encoder and batched query
extraction, on tiny randomly initialised models (no downloads)."""

import numpy as np
import pytest
import torch
from torch import nn
from transformers import BertConfig, BertModel, T5Config, T5EncoderModel

from tokid.diffuseq import DEFAULT_DIFFUSEQ_SOURCE, DiffuSeqTrajectoryExtractor
from tokid.extract import extract_queries
from tokid.models import DEFAULT_ELF_SOURCE, BertLatent, ELFObservation, ELFTrajectoryExtractor

diffuseq_available = (DEFAULT_DIFFUSEQ_SOURCE / "diffuseq/transformer_model.py").is_file()
elf_available = (DEFAULT_ELF_SOURCE / "src/modules/model.py").is_file()

TINY_ARGS = dict(config_name="bert-base-uncased", use_plm_init="no", dropout=0.1, hidden_dim=8, hidden_t_dim=8,
                 learn_sigma=False, vocab_size=60, noise_schedule="sqrt", diffusion_steps=20, timestep_respacing="",
                 rescale_timesteps=True, predict_xstart=True, sigma_small=False, use_kl=False,
                 rescale_learned_sigmas=False, seq_len=24)


@pytest.fixture(scope="module")
def tiny_diffuseq():
    if not diffuseq_available:
        pytest.skip("DiffuSeq source not prepared (python scripts/prepare_diffuseq.py)")
    from tokid.diffuseq import eager, import_diffuseq

    tm, gd, rounding = import_diffuseq(DEFAULT_DIFFUSEQ_SOURCE)
    torch.manual_seed(0)
    config = eager(BertConfig(vocab_size=60, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                              intermediate_size=64, max_position_embeddings=64))
    model = tm.TransformerNetModel(input_dims=8, output_dims=8, hidden_t_dim=8, dropout=0.1, config=config,
                                   vocab_size=60, init_pretrained="no").eval()
    betas = gd.get_named_beta_schedule("sqrt", 20)
    diffusion = gd.SpacedDiffusion(use_timesteps=gd.space_timesteps(20, [20]), betas=betas, rescale_timesteps=True,
                                   predict_xstart=True, learn_sigmas=False, sigma_small=False, use_kl=False,
                                   rescale_learned_sigmas=False)
    return model, diffusion, rounding


def prompt(seed, n=7):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([torch.tensor([1]), torch.randint(5, 60, (n - 2,), generator=g), torch.tensor([2])])


def test_diffuseq_matches_upstream_p_sample_loop(tiny_diffuseq):
    """With the global generator as noise source, run_batch is upstream decoding
    (sample_seq2seq.py: x_noised, p_sample_loop with rounding, mask, clamp_step 0)."""
    from functools import partial

    model, diffusion, rounding = tiny_diffuseq
    ext = DiffuSeqTrajectoryExtractor(model, diffusion, rounding, seq_len=24, sep_id=2, pad_id=0)
    ids = [prompt(0), prompt(1)]
    torch.manual_seed(5)
    ext.run_batch(ids, [0, 1], points=["t1"], randn=lambda shape: torch.randn((2, *shape)))
    mine = ext.last_sample

    seq = torch.zeros(2, 24, dtype=torch.long)
    seq[:, :7] = torch.stack(ids)
    seq[:, 7] = 2
    mask = torch.ones(2, 24, dtype=torch.long)
    mask[:, :8] = 0                                       # merge_and_mask: len(src) + 1 rows
    torch.manual_seed(5)
    x_start = model.get_embeds(seq)
    noise = torch.randn_like(x_start)
    mask = torch.broadcast_to(mask.unsqueeze(-1), x_start.shape)
    x_noised = torch.where(mask == 0, x_start, noise)
    model_emb = nn.Embedding(60, 8, _weight=model.word_embedding.weight.clone()).eval().requires_grad_(False)
    with torch.no_grad():
        samples = diffusion.p_sample_loop(model, (2, 24, 8), noise=x_noised, clip_denoised=False,
                                          denoised_fn=partial(rounding.denoised_fn_round, None, model_emb),
                                          model_kwargs={}, top_p=-1, clamp_step=0, clamp_first=True, mask=mask,
                                          x_start=x_start, gap=1)
    torch.testing.assert_close(mine, samples[-1], rtol=0, atol=0)


def test_diffuseq_batch_equals_single_prompts(tiny_diffuseq):
    model, diffusion, rounding = tiny_diffuseq
    ext = DiffuSeqTrajectoryExtractor(model, diffusion, rounding, seq_len=24, sep_id=2, pad_id=0)
    ids = [prompt(k) for k in range(3)]
    batch = ext.run_batch(ids, [4, 5, 6])
    assert list(batch[0]) == ["t0", "t0.1", "t0.3", "t0.5", "t0.7", "t0.9", "t1"]
    assert [ext.step_of(p) for p in batch[0]] == [19, 18, 14, 10, 6, 2, 0]
    for k in range(3):
        single = ext.run_points(ids[k], index=4 + k)
        for p in single:
            torch.testing.assert_close(batch[k][p]["tokens"], model.get_embeds(ids[k]))
            assert len(single[p]["hidden"]) == 4 and single[p]["hidden"][0].shape == (7, 32)
            for a, b in zip(batch[k][p]["hidden"], single[p]["hidden"]):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    # the prompt rows differ between points (the target rows around them change) ...
    assert not torch.allclose(batch[0]["t0"]["hidden"][-1], batch[0]["t1"]["hidden"][-1])
    # ... and between prompts with different noise
    other = ext.run_points(ids[0], index=99)
    assert not torch.allclose(other["t0"]["hidden"][-1], batch[0]["t0"]["hidden"][-1])


def test_diffuseq_hidden_are_the_model_states(tiny_diffuseq):
    """hidden[0] = LayerNorm(up-proj + position + time), hidden[l] = BERT block l, source rows."""
    model, diffusion, rounding = tiny_diffuseq
    ext = DiffuSeqTrajectoryExtractor(model, diffusion, rounding, seq_len=24, sep_id=2, pad_id=0)
    ids = prompt(3)
    out = ext.run_points(ids, index=0, points=["t0"])["t0"]
    seq = torch.zeros(1, 24, dtype=torch.long)
    seq[0, :7], seq[0, 7] = ids, 2
    x_start = model.get_embeds(seq)
    g = torch.Generator().manual_seed(0)
    x = torch.where(torch.arange(24)[None, :, None] >= 8, torch.randn((1, 24, 8), generator=g), x_start)
    t = torch.full((1,), 19.0) * (1000.0 / 20)
    with torch.no_grad():
        from diffuseq.utils.nn import timestep_embedding

        emb = model.LayerNorm(model.position_embeddings(model.position_ids[:, :24]) + model.input_up_proj(x)
                              + model.time_embed(timestep_embedding(t, 8)).unsqueeze(1))
        states = model.input_transformers(emb, output_hidden_states=True).hidden_states
    for a, b in zip(out["hidden"], states):
        torch.testing.assert_close(a, b[0, :7], rtol=1e-5, atol=1e-5)


def test_extract_queries_batched_equals_unbatched(tmp_path):
    torch.manual_seed(0)
    embedding = torch.randn(30, 6)

    def run(ids, index):
        g = torch.Generator().manual_seed(index)
        h = embedding[ids]
        return {"p": {"tokens": h, "hidden": [h, h + torch.randn(h.shape, generator=g)]}}

    rng = np.random.default_rng(0)
    prompts = [{"ids": rng.integers(3, 30, 9).tolist(), "domain": "a", "length": 9, "queries": [0, 2, 5],
                "text": "x"} for _ in range(23)]
    outs = {}
    for name, kw in (("single", {}), ("batch", dict(run_batch=lambda b, idx: [run(i, k) for i, k in zip(b, idx)],
                                                    batch_size=4))):
        out = tmp_path / name / "x_multidoc.pt"
        out.parent.mkdir()
        extract_queries(run, ["p"], prompts, {"p": out}, embedding, lambda l: {}, log_every=10, **kw)
        outs[name] = np.load(out.with_name("x_multidoc.hidden.npy"))
    np.testing.assert_array_equal(outs["single"], outs["batch"])


# ------------------------------------------------- ELF-B with a BERT prompt encoder

def tiny_bert_latent(d=32):
    torch.manual_seed(2)
    bert = BertModel(BertConfig(vocab_size=100, hidden_size=d, num_hidden_layers=2, num_attention_heads=4,
                                intermediate_size=64, max_position_embeddings=32), add_pooling_layer=False).eval()
    return BertLatent(bert)


def test_bert_latent_calibration_matches_t5_statistics():
    enc = tiny_bert_latent()
    prompts = [torch.randint(3, 100, (9,), generator=torch.Generator().manual_seed(k)) for k in range(20)]
    with torch.no_grad():
        h = torch.cat([enc.raw(p) for p in prompts])
        t5_mean, t5_std = torch.linspace(-1, 1, 32), torch.linspace(0.1, 0.5, 32)
        enc.set_calibration({"bert_mean": h.mean(0), "bert_std": h.std(0), "t5_mean": t5_mean, "t5_std": t5_std})
        z = torch.cat([enc.prompt_latent(p) for p in prompts])
    torch.testing.assert_close(z.mean(0), t5_mean, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(z.std(0), t5_std, rtol=1e-4, atol=1e-4)
    with pytest.raises(RuntimeError):
        tiny_bert_latent().prompt_latent(prompts[0])  # not calibrated


def test_elf_trajectory_with_bert_uses_only_the_prompt_latent(monkeypatch):
    """With BERT, the prompt rows of x0 are BERT(prompt) calibrated; the other rows never
    matter. Same states as the T5 code path given the same prompt latent and any other rows."""
    if not elf_available:
        pytest.skip("ELF source not prepared (python scripts/prepare_elf.py)")
    import tokid.models as models

    module = models.import_elf(DEFAULT_ELF_SOURCE)
    torch.manual_seed(1)
    elf = module.ELF(text_encoder_dim=32, max_length=16, hidden_size=48, depth=3, num_heads=4, bottleneck_dim=8,
                     num_time_tokens=4, num_self_cond_cfg_tokens=4, num_model_mode_tokens=4, vocab_size=100).eval()
    enc = tiny_bert_latent()
    enc.set_calibration({"bert_mean": torch.zeros(32), "bert_std": torch.ones(32), "t5_mean": torch.zeros(32),
                         "t5_std": torch.full((32,), 0.3)})
    ids = torch.tensor([1, 7, 9, 5, 2])
    kw = dict(max_length=16, max_input_length=8, num_steps=8, pad_id=0)
    with torch.no_grad():
        a = ELFTrajectoryExtractor(enc, elf, ELFObservation(mode="decoder"), **kw).run_points(ids, index=3)

    class Plain(nn.Module):  # not a BertLatent: takes the T5 code path (encode_masked)
        def __init__(self):
            super().__init__()
            self.inner = enc

        def get_input_embeddings(self):
            return enc.get_input_embeddings()

    def fake_encode(encoder, seq, mask):
        x0 = torch.randn(1, 16, 32) * 5                       # garbage outside the prompt
        x0[0, :5] = enc.prompt_latent(ids)
        return x0

    monkeypatch.setattr(models, "encode_masked", fake_encode)
    with torch.no_grad():
        b = ELFTrajectoryExtractor(Plain(), elf, ELFObservation(mode="decoder"), **kw).run_points(ids, index=3)
    for p in a:
        for x, y in zip(a[p]["hidden"], b[p]["hidden"]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_random_deen_matches_checkpoint_shapes_and_new_tags():
    from tokid.extract import ELF_HEADS, parse_elf_tag
    from tokid.models import ELF_WEIGHTS

    assert ELF_WEIGHTS["deen"]["trajectory"] and ELF_WEIGHTS["deen"]["max_length"] == 128
    assert ELF_WEIGHTS["deen-random"]["random_init"] and ELF_WEIGHTS["deen-bert"]["encoder"] == "bert-small"
    for w in ("deen", "deen-random", "deen-bert"):
        assert parse_elf_tag(f"{ELF_HEADS[w]}_t0.3")["elf_weights"] == w


def test_extract_queries_hidden_scale(tmp_path):
    torch.manual_seed(0)
    embedding = torch.randn(30, 6)

    def run(ids, index):
        h = embedding[ids] * 1e5                      # beyond float16's range
        return {"p": {"tokens": embedding[ids], "hidden": [h]}}

    prompts = [{"ids": [3, 4, 5, 6], "domain": "a", "length": 4, "queries": [0, 2], "text": "x"}] * 3
    with pytest.raises(OverflowError):
        extract_queries(run, ["p"], prompts, {"p": tmp_path / "a_multidoc.pt"}, embedding, lambda l: {})
    out = tmp_path / "b" / "b_multidoc.pt"
    out.parent.mkdir()
    extract_queries(run, ["p"], prompts, {"p": out}, embedding, lambda l: {}, hidden_scale=64.0)
    h = np.load(out.with_name("b_multidoc.hidden.npy"))
    np.testing.assert_allclose(h[0, :2], (embedding[[3, 5]] * 1e5 / 64).half().numpy())
    assert torch.load(out, weights_only=False)["meta"]["hidden_scale"] == 64.0
    from tokid.models import ELF_WEIGHTS
    assert all(ELF_WEIGHTS[w]["hidden_scale"] == 64.0 for w in ("deen", "deen-random", "deen-bert"))


def test_diffuseq_extraction_cli(tiny_diffuseq, tmp_path, monkeypatch):
    """tokid.extract --model diffuseq end to end (tiny model, a few prompts): all 7 points written."""
    import tokid.diffuseq as dq
    import tokid.extract as extract

    model, diffusion, rounding = tiny_diffuseq
    ext = DiffuSeqTrajectoryExtractor(model, diffusion, rounding, seq_len=24, sep_id=2, pad_id=0)

    class Tok:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    monkeypatch.setattr(dq, "load_diffuseq", lambda *a, **k: (ext, Tok(), {"model": "DiffuSeq (tiny)"}))
    prompts = [{"ids": prompt(k).tolist(), "domain": "ab"[k % 2], "length": 7, "queries": [1, 3, 5], "text": "x"}
               for k in range(5)]
    monkeypatch.setattr(extract, "load_multidoc", lambda *a, **k: prompts)
    try:
        extract.main(["--model", "diffuseq", "--dataset", "multidoc64", "--device", "cpu", "--batch-size", "2",
                      "--out-dir", str(tmp_path), "--diffuseq-source", str(DEFAULT_DIFFUSEQ_SOURCE)])
    finally:
        torch.set_grad_enabled(True)  # extract.main turns autograd off for the whole process
    for p in ext.all_points():
        f = torch.load(tmp_path / f"diffuseq-qqp_{p}_multidoc64.pt", weights_only=False)
        assert f["meta"]["point"]["label"] == p and f["meta"]["hidden_shape"] == [4, 15, 32]
        torch.testing.assert_close(f["embedding"], model.word_embedding.weight.detach())


# ------------------------------------------------------------------- Cola DLM

from tokid.cola import DEFAULT_COLA_SOURCE  # noqa: E402

cola_available = (DEFAULT_COLA_SOURCE / "cola_dlm/modeling_cola_dit.py").is_file()


@pytest.fixture(scope="module")
def tiny_cola():
    if not cola_available:
        pytest.skip("Cola DLM source not prepared (python scripts/prepare_cola.py)")
    from tokid.cola import ColaExtractor, import_cola

    cola = import_cola(DEFAULT_COLA_SOURCE)
    torch.manual_seed(0)
    dit = cola.ColaDiTModel(cola.ColaDiTConfig(block_size=16, emb_dim=16, expand_ratio=2, head_dim=8, heads=2,
                                               num_layers=3, patch_size=1, rope_dim=6, txt_dim=16,
                                               txt_in_channels=4, txt_out_channels=4)).eval()
    vae = cola.ColaTextVAEModel(cola.ColaTextVAEConfig(dim=16, ffn_dim=32, num_heads=2, encoder_num_blocks=2,
                                                       decoder_num_blocks=1, latent_dim=4, vocab_size=50,
                                                       block_size=1, block_causal=True, patch_size=1)).eval()
    return ColaExtractor(vae, dit)


def test_cola_prefix_pass_matches_upstream_kv_cache_prefetch(tiny_cola):
    ext = tiny_cola
    ids = torch.randint(0, 50, (32,), generator=torch.Generator().manual_seed(1))
    out = ext.run_points(ids)
    assert len(out["vae"]["hidden"]) == 3 and len(out["dit"]["hidden"]) == 4
    assert out["dit"]["hidden"][0].shape == (32, 16)
    torch.testing.assert_close(out["vae"]["tokens"], ext.vae.encoder.wte(ids))
    # upstream generate_task_repaint_inference step 4: KV cache on, update_kv + use_kv_cache
    shape = torch.tensor([[32]])
    lat = ext.vae.encode([ids]).latents_list[0]
    torch.testing.assert_close(lat, ext.last_latent)
    for b in ext.dit.blocks:
        b.set_kv_cache(True)
    cap = {}
    h = ext.dit.blocks[-1].register_forward_hook(lambda m, a, o: cap.__setitem__("x", o.clone()))
    try:
        with torch.no_grad():
            ext.dit(txt=lat, txt_shape=shape, txt_q_shape=shape, timestep=torch.zeros(32), update_kv=True,
                    use_kv_cache=True)
    finally:
        h.remove()
        for b in ext.dit.blocks:
            b.set_kv_cache(False)
    torch.testing.assert_close(cap["x"], out["dit"]["hidden"][-1])
    # the input of DiT block 1 is linear in the latent
    torch.testing.assert_close(out["dit"]["hidden"][0], ext.dit.txt_in.proj(lat))
    with pytest.raises(ValueError):
        ext.run_points(ids[:20])                     # not whole blocks of 16


def test_cola_extraction_cli(tiny_cola, tmp_path, monkeypatch):
    import tokid.cola as cola_mod
    import tokid.extract as extract

    class Tok:
        kind, eos_token_id, pad_token_id = "olmo", 49, 48

    meta = {"model": "Cola DLM", "parts": {"vae": dict(layers=2, d_model=16), "dit": dict(layers=3, d_model=16)}}
    monkeypatch.setattr(cola_mod, "load_cola", lambda *a, **k: (tiny_cola, Tok(), meta))
    g = torch.Generator().manual_seed(0)
    prompts = [{"ids": torch.randint(0, 48, (16 * (1 + k % 2),), generator=g).tolist(), "domain": "ab"[k % 2],
                "length": 64, "queries": list(range(16 * (1 + k % 2))), "text": "x"} for k in range(5)]
    monkeypatch.setattr(extract, "load_multidoc", lambda *a, **k: prompts)
    try:
        extract.main(["--model", "cola", "--dataset", "multidoc64", "--device", "cpu", "--out-dir", str(tmp_path),
                      "--cola-source", str(DEFAULT_COLA_SOURCE)])
    finally:
        torch.set_grad_enabled(True)
    vae = torch.load(tmp_path / "cola-dlm-vae_multidoc64.pt", weights_only=False)
    dit = torch.load(tmp_path / "cola-dlm-dit_multidoc64.pt", weights_only=False)
    assert vae["meta"]["hidden_shape"] == [3, 112, 16] and dit["meta"]["hidden_shape"] == [4, 112, 16]
    assert vae["meta"]["hidden_scale"] == 1.0 and dit["meta"]["hidden_scale"] == 16.0
    assert dit["meta"]["model"] == "Cola DLM (DiT)" and vae["meta"]["model"] == "Cola DLM (VAE encoder)"
    h = np.load(tmp_path / "cola-dlm-dit_multidoc64.hidden.npy")
    ref = tiny_cola.run_points(torch.tensor(prompts[0]["ids"]))["dit"]["hidden"][2]
    np.testing.assert_allclose(h[2, :16], (ref / 16).half().numpy())
