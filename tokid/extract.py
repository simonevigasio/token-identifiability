"""Extract input embeddings and all hidden layers for a GLUE dev set (paper Sec. 4.1).

Every sentence (pair) is processed on its own (batch size 1, no padding), so the
features are exactly the model's hidden states for that input.

For the conditional ELF-B De-En checkpoint (``--elf-weights de-en``, dataset wmt14) the
"sentence" is the German prompt: ELF sees [prompt | English target | pad] and only the
prompt rows are kept (tokid.models.ELFCondExtractor). For the XSum checkpoint
(``--elf-weights xsum``, dataset docmix) the prompts are English documents from six
domains and the states are read during a real sampling run (ELFTrajectoryExtractor).

Example:
    python -m tokid.extract --model elf --dataset mrpc
    python -m tokid.extract --model t5 --t5-name google-t5/t5-small --dataset mrpc
    python -m tokid.extract --model elf --variant elf-b-de-en_t0.3_g2_scpred --dataset wmt14
    python -m tokid.extract --model elf --variant elf-b-xsum_t0.3 --dataset docmix
    python -m tokid.extract --model elf --elf-weights xsum --dataset multidoc   # all 7 points
    python -m tokid.extract --model elf --elf-weights xsum-random --dataset multidoc   # untrained ELF-B
    python -m tokid.extract --model t5 --t5-name google-t5/t5-small --dataset multidoc
    python -m tokid.extract --model elf --elf-weights deen --dataset multidoc64        # all 7 elf-b-deen_* points
    python -m tokid.extract --model elf --elf-weights deen-random --dataset multidoc64 # untrained, De-En shape
    python -m tokid.extract --model elf --elf-weights deen-bert --dataset multidoc64   # BERT-small encoder
    python -m tokid.extract --model diffuseq --dataset multidoc64                      # all 7 diffuseq-qqp_* points
    python -m tokid.extract --model cola --dataset multidoc64                          # cola-dlm-vae, cola-dlm-dit
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from tokid.data import (DATASET_NAMES, DATASETS, DOCMIX, MULTIDOC, TRANSLATION, load_docmix, load_multidoc, load_texts,
                        load_translation, tokenizer_kind)
from tokid.models import DEFAULT_ELF_SOURCE, ELF_WEIGHTS, ELFObservation, load_elf, load_t5


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


ELF_DEFAULTS = {"elf_weights": "owt", "elf_t": 1.0, "elf_mode": "denoiser", "elf_cfg_scale": 1.0,
                "elf_guidance": 1.0, "elf_self_cond": "zero"}
ELF_HEADS = {"owt": "elf-b", "de-en": "elf-b-de-en", "xsum": "elf-b-xsum", "xsum-random": "elf-b-xsum-random",
             "deen": "elf-b-deen", "deen-random": "elf-b-deen-random", "deen-bert": "elf-b-deen-bert"}
# Which datasets each checkpoint is run on. The De-En trajectory runs take prompts of <= 64
# tokens, hence multidoc64 only.
ELF_DATASETS = {"owt": set(DATASETS), "de-en": set(TRANSLATION), "xsum": {*DOCMIX, *MULTIDOC},
                "xsum-random": {*DOCMIX, *MULTIDOC}, "deen": {"multidoc64"}, "deen-random": {"multidoc64"},
                "deen-bert": {"multidoc64"}}


def model_tag(args) -> str:
    """File tag of a feature set; for ELF it encodes the checkpoint and every non-default
    observation setting, e.g. ``elf-b``, ``elf-b_decoder_cfg3``, ``elf-b_t0.3_cfg3_scpred``,
    ``elf-b-de-en_t0.3_g2_scpred``."""
    if args.model == "t5":
        return args.t5_name.split("/")[-1]
    tag = ELF_HEADS[args.elf_weights]
    if args.elf_t != 1.0:
        tag += f"_t{args.elf_t:g}"
    if args.elf_mode != "denoiser":
        tag += f"_{args.elf_mode}"
    if args.elf_cfg_scale != 1.0:
        tag += f"_cfg{args.elf_cfg_scale:g}"
    if args.elf_guidance != 1.0:
        tag += f"_g{args.elf_guidance:g}"
    if args.elf_self_cond != "zero":
        tag += f"_sc{args.elf_self_cond}"
    return tag


def parse_elf_tag(tag: str) -> dict:
    """Inverse of model_tag for ELF: ``elf-b_t0.3_cfg3_scpred`` -> the --elf-* settings."""
    head, *parts = tag.split("_")
    weights = {h: w for w, h in ELF_HEADS.items()}.get(head)
    if weights is None:
        raise ValueError(f"not an ELF tag: {tag!r}")
    out = {**ELF_DEFAULTS, "elf_weights": weights}
    for part in parts:
        if part == "decoder":
            out["elf_mode"] = "decoder"
        elif part.startswith("cfg"):
            out["elf_cfg_scale"] = float(part[3:])
        elif part.startswith("g"):
            out["elf_guidance"] = float(part[1:])
        elif part.startswith("sc"):
            out["elf_self_cond"] = part[2:]
        elif part.startswith("t"):
            out["elf_t"] = float(part[1:])
        else:
            raise ValueError(f"unknown part {part!r} in ELF tag {tag!r}")
    return out


def extract(extractor, tokenizer, texts, add_eos=True, log_every=100, targets=None, ids_list=None):
    """targets: per-text target token ids, for the conditional checkpoint (texts are prompts).
    ids_list: pre-tokenized inputs (used instead of tokenizing ``texts``)."""
    token_ids, sentence_ids, positions, tokens, hidden, lengths = [], [], [], [], None, []
    start = time.time()
    for s, text in enumerate(texts):
        if ids_list is not None:
            ids = torch.tensor(ids_list[s], dtype=torch.long)
        else:
            ids = torch.tensor(tokenizer(text, add_special_tokens=add_eos)["input_ids"], dtype=torch.long)
        out = extractor(ids, index=s) if targets is None else extractor(ids, index=s, target_ids=targets[s])
        n = ids.numel()
        token_ids.append(ids)
        sentence_ids.append(torch.full((n,), s, dtype=torch.long))
        positions.append(torch.arange(n))
        tokens.append(out["tokens"].float().cpu())
        if hidden is None:
            hidden = [[] for _ in out["hidden"]]
        for l, h in enumerate(out["hidden"]):
            hidden[l].append(h.float().cpu())
        lengths.append(n)
        if log_every and (s + 1) % log_every == 0:
            print(f"  {s + 1}/{len(texts)} sentences ({time.time() - start:.0f}s)", flush=True)
    offsets = torch.zeros(len(texts) + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(torch.tensor(lengths), 0)
    return {
        "token_ids": torch.cat(token_ids), "sentence_ids": torch.cat(sentence_ids),
        "positions": torch.cat(positions), "offsets": offsets,
        "tokens": torch.cat(tokens),                                   # (N, d_tok)
        "hidden": torch.stack([torch.cat(h) for h in hidden]),         # (L+1, N, d)
    }


def extract_queries(run, labels, prompts, out_paths, embedding, base_meta, log_every=100, run_batch=None,
                    batch_size=1, hidden_scale=1.0):
    """Query-position features of many prompts, for several observation points at once.

    run(ids, index) -> {label: {"tokens", "hidden"}}; or, with ``run_batch`` and
    ``batch_size`` > 1, run_batch(list of ids, list of indices) -> a list of those (the
    result must not depend on the batch, e.g. DiffuSeq's per-prompt noise). ``hidden_scale``: the
    states are stored divided by it (a power of two, so float16 keeps its relative precision),
    for models whose states exceed float16's range (a number, or {label: number}); recorded in
    the meta. For every label, the hidden states
    of the prompts' ``queries`` positions go to a float16 .npy file (written in place via
    memmap); the token arrays, the T5 embedding matrix and the meta go to the .pt file,
    which is written last, so its existence means the extraction is complete. Progress
    is checkpointed every ``log_every`` prompts and an interrupted run resumes."""
    ids = [torch.tensor(p["ids"], dtype=torch.long) for p in prompts]
    lengths = torch.tensor([len(i) for i in ids])
    offsets = torch.zeros(len(ids) + 1, dtype=torch.long)
    offsets[1:] = lengths.cumsum(0)
    n_q = torch.tensor([len(p["queries"]) for p in prompts])
    q_off = torch.zeros(len(ids) + 1, dtype=torch.long)
    q_off[1:] = n_q.cumsum(0)
    query_index = torch.cat([offsets[i] + torch.tensor(p["queries"], dtype=torch.long) for i, p in enumerate(prompts)])
    query_doc = torch.arange(len(ids)).repeat_interleave(n_q)
    npy = {l: out_paths[l].with_name(out_paths[l].stem + ".hidden.npy") for l in labels}
    partial = {l: npy[l].with_name(npy[l].name + ".partial") for l in labels}
    progress = out_paths[labels[0]].with_name(out_paths[labels[0]].stem + ".progress.json")
    state = {"labels": labels, "num_prompts": len(ids), "num_queries": int(q_off[-1]), "done": 0}
    # A label's states live in .partial until finalized, then in .npy (and its .pt is written).
    stored = lambda l: partial[l] if partial[l].exists() else npy[l]  # noqa: E731
    if progress.exists() and all(stored(l).exists() for l in labels):
        saved = json.loads(progress.read_text())
        if {k: v for k, v in saved.items() if k != "done"} == {k: v for k, v in state.items() if k != "done"}:
            state["done"] = saved["done"]
            print(f"[extract] resuming at prompt {state['done']}/{len(ids)}", flush=True)
    scale_of = {l: float(hidden_scale.get(l, 1.0) if isinstance(hidden_scale, dict) else hidden_scale) for l in labels}
    mm = {}
    start = time.time()
    step = batch_size if run_batch is not None else 1
    i = state["done"]
    while i < len(ids):
        # batches never cross a checkpoint, so a resumed run makes the same batches
        j = min(i + step, len(ids), (i // log_every + 1) * log_every)
        outs = run_batch(ids[i:j], list(range(i, j))) if run_batch is not None else [run(ids[i], i)]
        for k, out in zip(range(i, j), outs):
            if k == 0:
                torch.testing.assert_close(out[labels[0]]["tokens"].float().cpu(), embedding[ids[0]])
            for l in labels:
                h = torch.stack(out[l]["hidden"])[:, prompts[k]["queries"]]
                if l not in mm:
                    shape = (h.shape[0], int(q_off[-1]), h.shape[-1])
                    mode = "r+" if state["done"] > 0 else "w+"
                    mm[l] = np.lib.format.open_memmap(partial[l], mode=mode, dtype=np.float16, shape=shape)
                h16 = (h / scale_of[l]).to(torch.float16)
                if not bool(torch.isfinite(h16).all()):
                    raise OverflowError(f"prompt {k}, {l}: hidden states exceed the float16 range "
                                        f"(max |h| {float(h.abs().max()):.0f}, hidden_scale {scale_of[l]:g})")
                mm[l][:, q_off[k]:q_off[k + 1]] = h16.cpu().numpy()
        if j % log_every == 0 or j == len(ids):
            for m in mm.values():
                m.flush()
            state["done"] = j
            tmp = progress.with_name(progress.name + ".tmp")  # atomic: a kill never leaves a torn file
            tmp.write_text(json.dumps(state))
            os.replace(tmp, progress)
            print(f"  {j}/{len(ids)} prompts ({time.time() - start:.0f}s)", flush=True)
        i = j
    # Finalize label by label. Each step is idempotent, so a kill in the middle of this
    # loop is resumed too: finished labels are skipped, a renamed .npy is reused.
    for l in labels:
        if out_paths[l].exists():
            continue
        if l not in mm:  # nothing left to do in this session
            mm[l] = np.load(stored(l), mmap_mode="r")
        shape = mm[l].shape
        del mm[l]
        if partial[l].exists():
            os.replace(partial[l], npy[l])
        feats = {"format": "queries", "token_ids": torch.cat(ids), "offsets": offsets, "query_index": query_index,
                 "query_doc": query_doc, "query_offsets": q_off, "embedding": embedding,
                 "domains": [p["domain"] for p in prompts], "doc_lengths": torch.tensor([p["length"] for p in prompts]),
                 "texts": [p["text"] for p in prompts],
                 "meta": {**base_meta(l), "hidden_file": npy[l].name, "hidden_shape": list(shape),
                          "hidden_dtype": "float16", "hidden_scale": scale_of[l],
                          "num_sentences": len(ids), "num_tokens": int(offsets[-1]),
                          "num_queries": int(q_off[-1]), "min_len": int(lengths.min()), "max_len": int(lengths.max()),
                          "mean_len": float(lengths.float().mean()),
                          "layer_names": ["input"] + [f"block {k}" for k in range(1, shape[0])]}}
        tmp = out_paths[l].with_name(out_paths[l].name + ".tmp")
        torch.save(feats, tmp)
        os.replace(tmp, out_paths[l])
        print(f"[extract] {out_paths[l]}: {len(ids)} prompts, {int(q_off[-1])} queries, hidden {tuple(shape)} "
              f"float16 -> {npy[l]}", flush=True)
    progress.unlink(missing_ok=True)


def calibrate_bert(encoder, dataset, prompts, device, cache_dir=None, local_files_only=False):
    """Per-dimension mean / std of BERT-small's and T5-small's prompt encodings over every
    token of the *dev* prompts (tokid.selection.protocol_splits with its defaults; no test
    prompt is used). Both encode each prompt alone, as ELF's prompt rows are."""
    from tokid.data import load_multidoc
    from tokid.models import ELF_ENCODER
    from tokid.selection import protocol_splits

    spec = MULTIDOC[dataset]
    t5, t5_tok, _ = load_t5(ELF_ENCODER, cache_dir, local_files_only, device)
    t5_prompts = load_multidoc(dataset, t5_tok, cache_dir)
    if [q["domain"] for q in t5_prompts] != [q["domain"] for q in prompts]:
        raise ValueError("T5 and BERT prompts are not the same documents")
    dev = protocol_splits([q["domain"] for q in prompts], [q["length"] for q in prompts], spec.ood)["dev"]
    sums = {}
    for name, fn, ps in (("bert", encoder.raw, prompts), ("t5", lambda i: t5(i)["hidden"][-1], t5_prompts)):
        h = torch.cat([fn(torch.tensor(ps[d]["ids"])).double().cpu() for d in dev])
        sums[f"{name}_mean"], sums[f"{name}_std"] = h.mean(0), h.std(0)
    del t5
    stats = {k: v.float() for k, v in sums.items()}
    info = {"prompts": len(dev), "split": "dev (tokid.selection.protocol_splits, seed 0)",
            "mean_abs_bert_mean": float(stats["bert_mean"].abs().mean()),
            "mean_bert_std": float(stats["bert_std"].mean()), "mean_t5_std": float(stats["t5_std"].mean())}
    return stats, info


def main_multidoc(args, p):
    """--dataset multidoc / multidoc64: query positions only; trajectory models (ELF XSum /
    De-En, DiffuSeq, ELF-R): all points of the sampling trajectory at once."""
    from tokid.models import BertLatent, ELFTrajectoryExtractor

    if args.no_eos or args.max_examples or args.out is not None:
        p.error("multidoc: the prompts are fixed (tokid.data.MultiDocSpec); no --no-eos / --max-examples / --out")
    if args.model == "elf":
        if not ELF_WEIGHTS[args.elf_weights].get("trajectory"):
            p.error("multidoc is for the trajectory checkpoints: --elf-weights xsum / xsum-random / deen / "
                    "deen-random / deen-bert")
        if args.dataset not in ELF_DATASETS[args.elf_weights]:
            p.error(f"--elf-weights {args.elf_weights} runs on --dataset "
                    f"{' / '.join(sorted(ELF_DATASETS[args.elf_weights]))}")
        if args.variant is not None or any(getattr(args, k) != v for k, v in ELF_DEFAULTS.items() if k != "elf_weights"):
            p.error("multidoc with ELF writes all trajectory points (t = 0, 0.1 ... 0.9, decoder) in one run; "
                    "no --variant / --elf-* options")
    if args.model in ("diffuseq", "cola", "elfr") and args.dataset != "multidoc64":
        p.error(f"{args.model} runs on the multidoc64 documents: --dataset multidoc64")
    device = resolve_device(args.device)
    torch.set_grad_enabled(False)
    spec = MULTIDOC[args.dataset]
    run_batch, calibration = None, None
    if args.model == "t5":
        extractor, tokenizer, meta = load_t5(args.t5_name, args.cache_dir, args.local_files_only, device)
        labels, tags = ["t5"], {"t5": model_tag(args)}
        embedding_of = extractor.encoder

        def run(ids, index):
            return {"t5": extractor(ids, index)}
    elif args.model == "cola":
        from tokid.cola import COLA_HEAD, load_cola

        extractor, tokenizer, meta = load_cola(args.cola_source, device, args.cache_dir, args.local_files_only)
        labels = extractor.all_points()                       # "vae", "dit"
        tags = {l: f"{COLA_HEAD}-{l}" for l in labels}
        run, embedding_of = extractor.run_points, extractor.vae.encoder.wte
    elif args.model == "elfr":
        from tokid.elfr import ELFR_HEADS, load_elfr

        extractor, tokenizer, meta = load_elfr(args.elfr_weights, args.elfr_source, device, args.cache_dir,
                                               args.local_files_only, args.elf_noise_seed)
        labels = extractor.all_points()
        tags = {l: f"{ELFR_HEADS[args.elfr_weights]}_{l}" for l in labels}
        # Qwen3's input embeddings, restricted to the 151,669 tokenizer entries
        run, embedding_of = extractor.run_points, extractor.embedding
    elif args.model == "diffuseq":
        from tokid.diffuseq import DIFFUSEQ_HEADS, load_diffuseq

        extractor, tokenizer, meta = load_diffuseq(args.diffuseq_weights, args.diffuseq_source,
                                                   args.diffuseq_checkpoints, device, args.elf_noise_seed,
                                                   args.cache_dir)
        labels = extractor.all_points()
        tags = {l: f"{DIFFUSEQ_HEADS[args.diffuseq_weights]}_{l}" for l in labels}
        # DiffuSeq's model is a plain nn.Module: its token table is model.word_embedding
        run, run_batch, embedding_of = extractor.run_points, extractor.run_batch, extractor.model.word_embedding
    else:
        obs = ELFObservation(t=1.0, mode="decoder", noise_seed=args.elf_noise_seed)  # mode/t unused by run_points
        extractor, tokenizer, meta = load_elf(args.elf_source, obs, args.cache_dir, args.local_files_only,
                                              args.elf_checkpoint, device, weights=args.elf_weights)
        if not isinstance(extractor, ELFTrajectoryExtractor):
            raise TypeError("expected the trajectory extractor")
        labels = extractor.all_points()
        tags = {l: f"{ELF_HEADS[args.elf_weights]}_{l}" for l in labels}
        run, embedding_of = extractor.run_points, extractor.encoder
    out_paths = {l: args.out_dir / f"{tags[l]}_{args.dataset}.pt" for l in labels}
    done = [str(o) for o in out_paths.values() if o.exists()]
    if len(done) == len(out_paths) and not args.overwrite:  # partly done: resume the rest
        p.error(f"{', '.join(done)} exist (use --overwrite)")
    if args.overwrite:  # start from scratch: drop outputs and any checkpoint
        for o in out_paths.values():
            for f in (o, o.with_name(o.stem + ".hidden.npy"), o.with_name(o.stem + ".hidden.npy.partial"),
                      o.with_name(o.stem + ".progress.json")):
                f.unlink(missing_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_multidoc(args.dataset, tokenizer, args.cache_dir)
    table = embedding_of if isinstance(embedding_of, torch.nn.Embedding) else embedding_of.get_input_embeddings()
    embedding = table.weight.detach().float().cpu()
    if args.model == "elf" and isinstance(extractor.encoder, BertLatent):
        stats, calibration = calibrate_bert(extractor.encoder, args.dataset, prompts, device, args.cache_dir,
                                            args.local_files_only)
        extractor.encoder.set_calibration(stats)
        calibration = {**calibration, **{k: v.tolist() for k, v in stats.items()}}
        print(f"[extract] BERT latent calibrated to T5-small on {calibration['prompts']} dev prompts", flush=True)
    print(f"[extract] {meta['model']} on {args.dataset}: {len(prompts)} prompts, points {labels}, device={device}",
          flush=True)

    def base_meta(label):
        m = {**meta, "tag": tags[label], "dataset": args.dataset, "add_eos": True, "rows": "prompt",
             "domain_names": list(spec.sources), "ood_domains": list(spec.ood), "lengths": list(spec.lengths),
             "queries_per_doc": spec.queries_per_doc, "tokenizer": tokenizer_kind(tokenizer)}
        if args.model in ("elf", "elfr"):
            m["observation"] = {**m["observation"], "t": 1.0 if label == "decoder" else float(label[1:]),
                                "mode": "decoder" if label == "decoder" else "denoiser"}
        if args.model == "diffuseq":
            m["point"] = {"label": label, "step": extractor.step_of(label),
                          "t": 1.0 - extractor.step_of(label) / extractor.T}
        if calibration is not None:
            m["calibration"] = calibration
        if args.model == "cola":
            m.update(part=label, num_layers=meta["parts"][label]["layers"], d_model=meta["parts"][label]["d_model"],
                     model=f"Cola DLM ({'VAE encoder' if label == 'vae' else 'DiT'})")
        return m

    # ELF-B De-En's residual stream reaches ~1e4-1e5: stored / 2^k (the same k for every point and
    # layer of a model, so a shared probe sees one fixed rescaling of all its cells)
    scale = ELF_WEIGHTS[args.elf_weights].get("hidden_scale", 1.0) if args.model == "elf" else 1.0
    if args.model == "cola":
        scale = {"dit": 16.0}   # Cola DLM's DiT reaches |h| ~ 8e4 (above float16's 65504); VAE ~ 30
    extract_queries(run, labels, prompts, out_paths, embedding, base_meta, run_batch=run_batch,
                    batch_size=args.batch_size, hidden_scale=scale)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["t5", "elf", "diffuseq", "cola", "elfr"], required=True)
    p.add_argument("--dataset", choices=DATASET_NAMES, default="mrpc")
    p.add_argument("--max-examples", type=int, default=None,
                   help="Default: all (MRPC, CoLA) / first 500 (MNLI), as in the paper; "
                        "first 500 prompts of <= 64 tokens (WMT14); docmix: 64 documents per domain.")
    p.add_argument("--pair-format", choices=["concat", "t5"], default="concat",
                   help="concat: 's1 s2' plain text (default). t5: T5's GLUE prompt, e.g. 'mrpc sentence1: ...'.")
    p.add_argument("--no-eos", action="store_true", help="Do not append T5's </s> token.")
    p.add_argument("--t5-name", default="google-t5/t5-small")
    p.add_argument("--elf-source", type=Path, default=DEFAULT_ELF_SOURCE)
    p.add_argument("--elf-checkpoint", type=Path, default=None, help="Local checkpoint file instead of the official one.")
    p.add_argument("--elf-weights", choices=sorted(ELF_WEIGHTS), default="owt",
                   help="owt: unconditional ELF-B (default). de-en: WMT14 German->English ELF-B; "
                        "probes the prompt rows, needs --dataset wmt14. xsum: XSum summarization ELF-B; "
                        "prompt rows on the real sampling trajectory, needs --dataset docmix. "
                        "xsum-random: the same with untrained (randomly initialized) ELF-B weights. "
                        "deen / deen-random / deen-bert: the De-En checkpoint on its real sampling trajectory "
                        "(trained / untrained weights / BERT-small encoder), --dataset multidoc64.")
    p.add_argument("--elf-t", type=float, default=1.0, help="Flow time; 1.0 = clean input (default).")
    p.add_argument("--elf-mode", choices=["denoiser", "decoder"], default="denoiser")
    p.add_argument("--elf-cfg-scale", type=float, default=1.0)
    p.add_argument("--elf-self-cond", choices=["zero", "pred"], default="zero",
                   help="Self-conditioning input: zero (default) or ELF's own x-prediction (denoiser only).")
    p.add_argument("--elf-guidance", type=float, default=1.0,
                   help="CFG on the prompt for the x-prediction fed back as self-conditioning "
                        "(de-en with --elf-self-cond pred; official sampling uses 2).")
    p.add_argument("--elf-noise-seed", type=int, default=0, help="Sampling noise seed (ELF and DiffuSeq).")
    p.add_argument("--diffuseq-weights", choices=["qqp"], default="qqp", help="Official DiffuSeq checkpoint.")
    p.add_argument("--diffuseq-source", type=Path, default=None, help="DiffuSeq code (default .deps/diffuseq).")
    p.add_argument("--diffuseq-checkpoints", type=Path, default=None,
                   help="Folder of the downloaded checkpoints (default .deps/diffuseq-checkpoints).")
    p.add_argument("--cola-source", type=Path, default=None, help="Cola DLM code (default .deps/cola-dlm).")
    p.add_argument("--elfr-weights", choices=["reg", "baseline"], default="reg",
                   help="ELF-R GSM8K checkpoint: reg = ELF-REG-B (REPA + REG, head elf-r-b), baseline = the same "
                        "ELF-B without them (elf-r-b-baseline).")
    p.add_argument("--elfr-source", type=Path, default=None, help="ELF-R (ELF-REG) code (default .deps/elf-reg).")
    p.add_argument("--batch-size", type=int, default=50,
                   help="DiffuSeq: prompts sampled together (upstream decoding uses 50); the states do not "
                        "depend on it. Other models: one prompt at a time.")
    p.add_argument("--variant", default=None,
                   help="ELF tag that sets all --elf-* options at once, e.g. elf-b_t0.3_cfg3_scpred.")
    p.add_argument("--cache-dir", default=None, help="HuggingFace cache directory.")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", type=Path, default=Path("features"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if args.model == "diffuseq":
        from tokid.diffuseq import DEFAULT_DIFFUSEQ_CHECKPOINTS, DEFAULT_DIFFUSEQ_SOURCE

        args.diffuseq_source = args.diffuseq_source or DEFAULT_DIFFUSEQ_SOURCE
        args.diffuseq_checkpoints = args.diffuseq_checkpoints or DEFAULT_DIFFUSEQ_CHECKPOINTS
        if args.dataset not in MULTIDOC:
            p.error("DiffuSeq runs on --dataset multidoc64")
    if args.model == "cola":
        from tokid.cola import DEFAULT_COLA_SOURCE

        args.cola_source = args.cola_source or DEFAULT_COLA_SOURCE
        if args.dataset not in MULTIDOC:
            p.error("Cola DLM runs on --dataset multidoc64")
    if args.model == "elfr":
        from tokid.elfr import DEFAULT_ELFR_SOURCE

        args.elfr_source = args.elfr_source or DEFAULT_ELFR_SOURCE
        if args.dataset not in MULTIDOC:
            p.error("ELF-R runs on --dataset multidoc64")
    if args.dataset in MULTIDOC:
        return main_multidoc(args, p)
    if args.variant is not None:
        if args.model != "elf":
            p.error("--variant is only for --model elf")
        try:
            settings = parse_elf_tag(args.variant)
        except ValueError as e:
            p.error(str(e))
        set_by_hand = [k for k, v in ELF_DEFAULTS.items() if getattr(args, k) != v]
        if set_by_hand:
            p.error(f"--variant cannot be combined with {', '.join('--' + k.replace('_', '-') for k in set_by_hand)}")
        vars(args).update(settings)
        if model_tag(args) != args.variant:
            p.error(f"non-canonical variant {args.variant!r}; write it as {model_tag(args)!r}")
    if args.model == "elf":  # fail before loading anything
        if args.elf_self_cond == "pred" and args.elf_mode == "decoder":
            p.error("ELF's decoder step always uses zero self-conditioning (--elf-self-cond zero)")
        if not 0.0 <= args.elf_t <= 1.0:
            p.error("--elf-t must be in [0, 1]")
        spec = ELF_WEIGHTS[args.elf_weights]
        if args.dataset not in ELF_DATASETS[args.elf_weights]:
            p.error(f"--elf-weights {args.elf_weights} runs on --dataset {' / '.join(sorted(ELF_DATASETS[args.elf_weights]))}")
        if spec.get("trajectory"):
            if args.elf_self_cond != "zero" or args.elf_guidance != 1.0 or args.elf_cfg_scale != 1.0:
                p.error(f"--elf-weights {args.elf_weights} follows the official sampler (CFG 2, self-cond. CFG 1, "
                        "self-cond. from the previous step); only --elf-t / --elf-mode can be set")
            if args.elf_mode == "denoiser" and args.elf_t == 1.0:
                p.error("the denoiser is never evaluated at t = 1 in sampling; use --elf-mode decoder")
        elif args.elf_guidance != 1.0 and not (spec["conditional"] and args.elf_self_cond == "pred"):
            p.error("--elf-guidance only applies to a conditional checkpoint with --elf-self-cond pred")

    if args.dataset in TRANSLATION and args.no_eos:
        p.error("--no-eos: the WMT14 prompts are tokenized with </s>, as in ELF's training data")
    if args.dataset in DOCMIX and (args.no_eos or args.max_examples):
        p.error("docmix prompts are fixed (64 per domain, 255 tokens + </s>); no --no-eos / --max-examples")

    out = args.out or args.out_dir / f"{model_tag(args)}_{args.dataset}.pt"
    if out.exists() and not args.overwrite:
        p.error(f"{out} exists (use --overwrite)")
    device = resolve_device(args.device)
    torch.set_grad_enabled(False)

    if args.model == "t5":
        extractor, tokenizer, meta = load_t5(args.t5_name, args.cache_dir, args.local_files_only, device)
    else:
        obs = ELFObservation(t=args.elf_t, mode=args.elf_mode, cfg_scale=args.elf_cfg_scale,
                             noise_seed=args.elf_noise_seed, self_cond=args.elf_self_cond, guidance=args.elf_guidance)
        extractor, tokenizer, meta = load_elf(args.elf_source, obs, args.cache_dir, args.local_files_only,
                                              args.elf_checkpoint, device, weights=args.elf_weights)
    targets = ids_list = domains = None
    if args.dataset in DOCMIX:
        prompts = load_docmix(args.dataset, tokenizer, args.cache_dir)
        texts, ids_list, domains = ([q[k] for q in prompts] for k in ("text", "ids", "domain"))
    elif args.dataset in TRANSLATION:
        texts, targets = load_translation(args.dataset, args.max_examples, args.cache_dir)
        if args.model == "t5":
            targets = None  # T5 encodes the prompt alone, as ELF's frozen encoder does for prompt rows
    else:
        texts = load_texts(args.dataset, args.max_examples, args.pair_format, args.cache_dir)
    print(f"[extract] {meta['model']} on {args.dataset}: {len(texts)} examples, device={device}", flush=True)
    feats = extract(extractor, tokenizer, texts, add_eos=not args.no_eos, targets=targets, ids_list=ids_list)
    n_tok, n_sent = feats["token_ids"].numel(), len(texts)
    lengths = feats["offsets"].diff()
    feats["texts"] = texts
    if domains is not None:  # one label per sentence (prompt)
        feats["domains"] = domains
    feats["meta"] = {**meta, "tag": model_tag(args), "dataset": args.dataset, "pair_format": args.pair_format,
                     "add_eos": not args.no_eos, "num_sentences": n_sent, "num_tokens": n_tok,
                     "min_len": int(lengths.min()), "max_len": int(lengths.max()),
                     "mean_len": float(lengths.float().mean()),
                     "domain_names": list(DOCMIX[args.dataset].domains) if domains is not None else None,
                     "layer_names": ["input"] + [f"block {l}" for l in range(1, feats["hidden"].shape[0])]}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")  # atomic: a killed job never leaves a truncated file
    torch.save(feats, tmp)
    os.replace(tmp, out)
    print(f"[extract] {n_sent} sentences, {n_tok} tokens (len {feats['meta']['min_len']}-"
          f"{feats['meta']['max_len']}, mean {feats['meta']['mean_len']:.1f}); "
          f"hidden {tuple(feats['hidden'].shape)} -> {out}")


if __name__ == "__main__":
    main()
