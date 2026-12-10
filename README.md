# Token identifiability for T5 and ELF

Reproduces the **token identifiability** experiments of
Brunner et al., *On Identifiability in Transformers*, ICLR 2020 (arXiv:1908.04211),
Section 4 and Appendix B, with BERT replaced by:

| tag | model | layers | width | role |
|---|---|---|---|---|
| `t5-small` | `google-t5/t5-small` encoder | 6 | 512 | ELF's frozen text encoder |
| `t5-base`  | `google-t5/t5-base` encoder | 12 | 768 | same size as BERT-base in the paper |
| `elf-b`    | ELF-B (OWT, 105M, `embedded-language-flows/ELF-B-owt-torch`) | 12 | 768 | tokens → T5-small → ELF-B |
| `elf-b-de-en` | ELF-B (WMT14 De→En, 105M, `embedded-language-flows/ELF-B-de-en-torch`) | 12 | 768 | prompt rows of a conditional ELF |
| `elf-b-xsum` | ELF-B (XSum summarization, `embedded-language-flows/ELF-B-xsum-torch`) | 12 | 768 | prompt rows on the real sampling trajectory |
| `elf-b-deen` | ELF-B De-En on its own sampling trajectory (`multidoc64`) | 12 | 768 | prompt rows; also `-random` (untrained) and `-bert` (BERT-small encoder) |
| `diffuseq-qqp` | DiffuSeq (Gong et al., ICLR 2023), official QQP checkpoint | 12 | 768 | source rows on the real sampling trajectory (`multidoc64`) |
| `cola-dlm-vae` / `cola-dlm-dit` | Cola DLM (`ByteDance-Seed/Cola-DLM`): Text VAE encoder / block-causal DiT | 4 / 24 | 1536 / 2048 | clean prompt prefix (`multidoc64`, OLMo tokenizer) |
| `elf-r-b` / `elf-r-b-baseline` | ELF-R (ELF-REG, `zl310/elf-reg`), GSM8K ELF-B with / without REPA + REG | 12 | 768 | prompt rows on the real sampling trajectory (`multidoc64`, Qwen3 tokenizer) |

## Method (as in the paper)

* Data: MRPC dev set, all 408 pairs (Sec. 4.1). With `cola` / `mnli` you get Appendix D:
  all 1043 CoLA dev sentences, and the first 500 MNLI-matched dev pairs.
* For every token i and layer l we store the input embedding `x_i` and the hidden state `e^l_i`.
* Token identifiability: `e^l_i` is identified if `NN(g_l(e^l_i)) = x_i`, where NN is a
  1-nearest-neighbour lookup **among the input tokens of the same sentence**. The reported
  number is the fraction of identified tokens.
* `g_l`: a linear perceptron without bias, or an MLP (1 hidden layer, 1000 units, GELU).
  Glorot-uniform init, Adam (lr 1e-4, β=(0.9, 0.999)), batch 256, early stopping after
  20 epochs without validation improvement. Loss and NN metric are both cosine or both L2.
  Naive baseline: `g = identity`.
* 10 folds, each a random 70/15/15 train/val/test split **by sentence** (App. B.1).
* Experiments:
  * `identity`: Fig. 2a (same layer), Fig. 2b / 8 / 9 / 10 (trained on layer l, tested on all
    layers), Fig. 7 (train vs. test).
  * `hidden2hidden`: App. B.4 / Fig. 11 (identify `e^{l-1}` from `e^l`).
  * `neighbours`: App. B.5 / Fig. 14–17 (recover `x_{i±k}`, k = 1, 2, 3).
  * Optional `--lr-search`: the App. B.1 grid {3e-3 … 3e-6}, picked on fold 0's validation set.

## What has to change for T5 and ELF

* **Input embedding `x_i`.** BERT's `x_i` = token + segment + position embedding. T5 has
  no absolute position embedding (it uses relative attention biases) and ELF uses RoPE, so
  `x_i` is the T5 token-embedding row (512-d). The same word twice in a sentence therefore
  gives two identical candidates. Retrieving either one counts as correct: the check is
  "retrieved vector == true `x_i`" (`tokid/identify.py`).
* **Input text.** Pairs are joined as plain text, `"<s1> <s2>"`, followed by T5's `</s>`
  (the analogue of BERT's `[CLS] … [SEP] … [SEP]` tokens being counted). T5 and ELF see the
  exact same token ids. `--pair-format t5` uses T5's own GLUE prompt instead, and
  `--no-eos` drops `</s>`.
* **T5 layers.** `hidden[0]` = token embeddings, `hidden[l]` = output of encoder block l.
  These are HF `output_hidden_states`, so the last one includes T5's final RMSNorm.
* **ELF.** Observed with a clean input, like the paper observes BERT on clean text:
  tokens → T5-small → `z = (h − 0)/0.2` → ELF-B at **t = 1** (clean), zero
  self-conditioning, CFG-scale token 1, denoiser mode. Only the language rows are kept
  (the 12 time / CFG / mode prefix rows are dropped). `hidden[0]` is the text rows going
  into block 1, after the self-conditioning and 128-d bottleneck projections.
  `hidden[1..12]` are the outputs of the 12 blocks. Two targets are run for ELF:
  * `--target token` (main result): recover the T5 token embedding (512-d) from ELF's
    768-d states. The dimensions differ, so **there is no naive baseline** for this target.
    Layer "in" (`hidden[0]`) is a real data point here: it shows how much identity
    survives T5 plus the rank-128 bottleneck.
  * `--target input`: recover ELF's own block-1 input rows (768-d). This is the literal
    analogue of BERT's `x_i`, and the naive baseline is defined.
  * Options: `--elf-t <t>` (noisy input `z_t = t·z + (1−t)·2·ε`, noise seeded per
    sentence), `--elf-mode decoder`, `--elf-cfg-scale <s>` and `--elf-self-cond pred`.
    They are not used by default.
* **ELF as in standard inference** (`MODELS=elf-inference`). The default `elf-b` (denoiser
  at t = 1) is a setting ELF never meets when generating. Official sampling
  (`.deps/elf-pytorch/src/utils/sampling_utils.py`) evaluates the denoiser only at t < 1:
  every ODE/SDE step calls the network at the step's *start* time, so the last step goes
  from `t_steps[-2]` to 1 without a call at t = 1. Then one decoder step at t = 1
  (model-mode tokens on, zero self-conditioning) maps the latent to tokens
  (`generation.py: _dlm_decode_batch`). `elf-inference` covers both, with self-cond. CFG
  token 3 as in `uncond_sampling_configs.yml`:

  | tag | mode | t | self-conditioning |
  |---|---|---|---|
  | `elf-b_decoder_cfg3` | decoder | 1 | zero |
  | `elf-b_t{0.1,0.3,0.5,0.7,0.9}_cfg3_scpred` | denoiser | 0.1 … 0.9 | ELF's own x̂ |

  `scpred`: during sampling the second half of the input is the previous step's
  x-prediction. Here a first forward pass with zero self-conditioning gives x̂, and the
  states are read from a second pass on `[z_t, x̂]`. This is exactly two sampler calls at
  the same t (`tests/test_models.py` checks it against upstream `_forward_sample_self_cond`).
  Note that sampling draws t from logit-normal(−1.5, 0.8) (median t ≈ 0.18, 90% below
  ≈ 0.38). The input `z_t` is a noised real sentence, as in training, not a sampler
  trajectory, so the true tokens are known.
  Variant names are feature tags: `--variant <tag>` sets all `--elf-*` options
  (`scripts/models.sh`).
* **Pipeline figure.** `figures/pipeline_<ds>/` puts T5-small blocks 1–6 and ELF-B
  in, 1–12 on one axis. It shows how token identity decays through ELF's whole stack.
* **Conditional ELF: prompt rows** (`MODELS="t5-small elf-de-en-inference"`, dataset
  `wmt14`). The OWT checkpoint is unconditional, so every row is generated. The
  translation checkpoint (`ELF-B-de-en-torch`, German → English) works on a 128-row
  sequence `[prompt (≤ 64) | target | </s> pad]` (`train_de-en_ELF-B.yml`). The prompt
  rows are the clean T5 latent of the German sentence and are kept fixed during
  sampling, while the target rows are generated. Here the queries and candidates are the
  **prompt rows** only: `x_i` = T5 embedding of prompt token i, `e^l_i` = ELF state of
  prompt row i. Everything follows upstream conditional generation
  (`generation.py: test_generation_cond`, `cond_sampling_configs.yml`: 64-step ODE,
  CFG 2, self-cond. CFG 1):
  * T5 latent with the upstream masks: prompt rows attend only to the prompt (so they
    equal T5 on the prompt alone); target/pad rows attend to every non-pad token.
  * Target/pad rows: `z_t = t·x0 + (1−t)·2·ε` (seeded); prompt rows: clean `x0`.
  * ELF gets no attention mask, as in sampling. The states are read from the
    conditional pass.

  | tag | step of inference | t | self-conditioning half |
  |---|---|---|---|
  | `elf-b-de-en_t0` | first step | 0 (target = pure noise) | zeros, prompt rows = clean prompt |
  | `elf-b-de-en_t{0.1,0.3,0.5,0.7,0.9}_g2_scpred` | later denoiser steps | 0.1 … 0.9 | guided x̂ (CFG 2), prompt restored |
  | `elf-b-de-en_decoder` | final decoder step | 1 (mode tokens on) | zeros |

  x̂ is upstream `_forward_sample` at the same t (`x_uncond + 2·(x_cond − x_uncond)`),
  i.e. what the next ODE step gets as `x_pred_prev`. The target rows hold the reference
  translation (`x0`), noised to t. Data: the first 500 WMT14 validation pairs whose
  prompt fits in 64 tokens (≈ 16.5k prompt tokens, mean length 33; `--max-examples`).
  The prompt ids are the dataset's `condition_input_ids`, which equal T5's tokenization
  with `</s>`. `t5-small` on `wmt14` encodes the same prompts and gives the pipeline
  figure `figures/pipeline_de-en_<variant>_wmt14/`.

* **Summarization ELF on its real sampling trajectory** (`MODELS="t5-small elf-xsum-inference"`).
  The XSum checkpoint (`ELF-B-xsum-torch`, English article → one-sentence summary, 1088
  rows, prompts ≤ 1024 tokens) is run exactly like upstream conditional generation, from
  noise and with no reference target: 64-step logit-normal ODE schedule, CFG 2 on the
  prompt, self-conditioning on the previous step's guided x-prediction, final decoder
  step. The probe times 0.1, 0.3, 0.5, 0.7, 0.9 are always inserted into the schedule, so
  every variant reads the same trajectory (`tokid.models.ELFTrajectoryExtractor`). The
  states of the prompt rows are read at the first step (`elf-b-xsum_t0`), at the steps
  starting at t = 0.1 … 0.9 (`elf-b-xsum_t0.1` …), and at the decoder step
  (`elf-b-xsum_decoder`). Two datasets:
  * `docmix`: 64 documents from each of 6 domains (XSum, web, Wikipedia, PubMed, law,
    books), all cut to 255 tokens + `</s>`. Identity experiment with three splits:
    by sentence, leave-one-domain-out, and unseen word types (`--split`).
  * `multidoc`: **model selection of g_l with a locked test set** (`tokid/selection.py`),
    described next.

### Model selection of g_l (`multidoc`)

Question: how well can *any* probe recover the token from layer l? The best probe found
gives a lower bound on identifiability. Picking the best of many probes by its *test*
score would overstate that bound, so no test document is ever used for a decision.

* **Data, as varied as possible.** 3,099 prompts from 17 sources: XSum validation
  articles plus 16 Pile test-split subsets (web, Wikipedia, StackExchange, GitHub,
  USPTO, PubMed Central, FreeLaw, PubMed abstracts, arXiv, DM Mathematics, NIH,
  HackerNews, Enron e-mails, EuroParl, Gutenberg, PhilPapers). Up to 200 documents
  per source. Each prompt gets a length of 64, 128, 256 or 512 tokens, balanced per
  source. 64 random positions per prompt are queries (198k in total), but **every token
  of the prompt is a candidate**, so the lookup is as hard as when using all tokens.
  Only the queries' hidden states are stored (float16, `<tag>_multidoc.hidden.npy`).
* **Splits, fixed before training, by document** (`protocol_splits`):
  * OOD test: every document of HackerNews and NIH (English prose, close to training)
    and GitHub (code, far). Never used to train or select.
  * In-distribution test: 20% of each other source, stratified by prompt length.
  * Dev: the remaining 80%. All training and all choices use only these documents.
* **Search** on a dev train/val split: 48 random configurations plus the paper's four
  probes, by **successive halving**. Every configuration trains for 5 epochs and the best
  third (a configuration survives if it ranks high for *some* layer) trains for 20 epochs.
  The best 6 are the finalists. Search space: linear (no bias) / affine / MLP with 1–2
  GELU layers of 512–2048 units; dropout; per-layer input standardization; loss cosine,
  squared L2 or **contrastive** (InfoNCE over the prompt's own tokens, which is the
  identification task itself, with a temperature); learning rate 1e-5–3e-3; AdamW weight
  decay; batch size 256 / 1024. Cosine/contrastive probes are evaluated with cosine
  nearest neighbours, L2 probes with Euclidean ones.
* **Selection:** 4-fold cross-validation of the finalists on dev, with early stopping on
  the validation identifiability rate. **Each layer picks its own configuration** (best
  mean validation rate).
* **Test, once:** each chosen configuration is retrained on all dev documents for the
  median best epoch of its CV runs, with 3 seeds, and evaluated on both test sets. The
  report gives the rate with a 95% bootstrap confidence interval over test documents, per
  source, per prompt length, and for tokens whose type never occurred as a training
  target. The paper's four probes (paper training procedure) are tested on the same
  documents as a reference.
* **Efficiency:** one sampling run per prompt writes all 7 trajectory points; queries
  instead of all tokens keep ~8× more documents in the same memory; cheap halving rounds
  weed out bad configurations; TF32 for probe training; every trained unit is
  checkpointed (`results/<tag>_multidoc/selection.json.partial`), and so is the
  extraction (every 100 prompts).
* Note: T5's vocabulary has no `{`, `}`, `<` and similar characters, so code contains
  many `<unk>` tokens. All of them share one embedding, so retrieving any `<unk>` counts
  as correct (same rule as for repeated words).

### Vocabulary-wide identifiability (`multidoc`, test only)

The paper's test, used everywhere above, compares a token only with the **other distinct
tokens of its own prompt** (a few dozen to a few hundred candidates). The selection runs also
report a harder test: the probe output is compared with **every row of the T5 embedding
matrix** (the whole vocabulary, ~32k tokens; T5's 28 unused padding rows included), and the
token counts as identified if it is the nearest (`vocab_top1`) or among the 5 nearest
(`vocab_top5`); also for unseen token types (`vocab_top1_unseen`). Same probes, same metric
(cos / L2), same test documents and paired bootstrap resamples as the same-prompt rate.
Training and selection are unchanged (same-prompt), so this only re-scores the chosen probes.
Top-1 over the vocabulary can never exceed the same-prompt rate.

* New runs compute it automatically. Runs finished before it existed are re-tested with
  `--retest` (`STAGE=retest` in `scripts/run_all.sh`): the halving and CV results are read
  from the finished `selection.json`, only the chosen and paper probes are retrained, with the
  same seeds, and tested both ways. The same-prompt rates reproduce the original run (exactly
  on CPU; the run logs the largest difference); the old file is kept as
  `selection.prompt-only.json`. Cost: the refit and paper stages only, a few hours per run.
* Output: `vocab_top1`, `vocab_top5`, `vocab_top1_unseen` next to `all` in
  `selection.json`; rows "whole vocabulary" in `summary.md`; figure `selection_vocab`
  (per-point runs) and the vocabulary grids, shared vs dedicated, in the shared runs' summary.

### Whole-vocabulary probes (`multidoc`, `--objective vocab`)

The test above only re-scores probes that were *trained and selected* for the paper's task
(nearest among the prompt's own tokens). With `--objective vocab` (`OBJECTIVE=vocab` in
`scripts/run_all.sh` / `slurm/run.sbatch`) the probes are trained and selected for the whole
vocabulary instead:

* **Every choice uses the vocabulary-wide validation top-1** (the true token is the nearest
  of all 32,128 rows of the T5 embedding matrix): early stopping, the halving rounds and the
  per-layer CV selection. `CV val rate` in the summary is that rate.
* **Contrastive loss over the whole vocabulary** (`infonce_vocab`): a softmax over every
  embedding row (cosine similarity / temperature) with the true token as the class. The
  frozen T5 embeddings are the classes (no learned classifier or bias), so token types that
  never occur as a training target are still scored meaningfully. The loss is computed in
  blocks of 4096 rows (`tokid.probes.info_nce_vocab_loss`), so it never holds the full
  (batch × 32k) score matrix: the extra GPU memory is about 1 GB, also in the shared runs.
* **Same search otherwise:** the same 52 configurations, drawn with the same random numbers;
  the 1/3 that used the same-prompt contrastive loss use `infonce_vocab` (cos and L2 do not
  depend on candidates). Same documents, splits, CV folds, seeds, refit and paper probes
  (paper procedure, unchanged), same test: both rates are reported, as always.
* **Runs:** the 7 per-point runs (dedicated probes, one per point and layer) and the
  time-independent shared run (`elf-b-xsum_share-time`, one probe per layer for all 7
  points). Results go to `results/<run>_multidoc_vocab/` and figures to
  `figures/<run>_multidoc_vocab/`, so the prompt-objective runs are never overwritten. The
  shared run's summary compares it with the `_vocab` per-point runs; a per-point summary
  compares its probes with the prompt-trained ones of the same point (if that run exists),
  and `selection_vocab` shows those as dashed lines.
* **Cost:** about 1.5–2× the same-prompt runs on A10/L4/A40/L40s GPUs (the extra cost is a
  large matrix product per batch plus a vocabulary-wide validation pass per epoch), more on
  T4s, which the commands below exclude. Not yet measured on AI Cloud.

### Saved probe weights

Every selection run (both objectives) saves the weights of the **selected** probes after each
refit: `results/<run>/probes/<config>_seed<s>.pt` holds, for configuration `<config>` and
refit seed `s`, the probes that chose it (per-layer runs: probe = layer; `share-time`:
probe = layer, read at every point). `selection.json` lists the files under `weights`. Each
file has the configuration, the cells each probe reads (`cell_names`, e.g.
`elf-b-xsum_t0.3/layer7`), the refit epochs, the training seed, the nearest-neighbour metric
(cos / L2) and the parameters (input standardization included). To use them:

```python
from tokid.selection import load_selected
probes = load_selected("results/elf-b-xsum_t0.3_multidoc_vocab", seed=0)   # one entry per probe
e = probes[7]                                   # layer 7
pred = e["model"](hidden[None])[0]              # hidden: (B, 768) states of layer 7 -> (B, 768) token space
```

The tests check that the reloaded probes reproduce the reported test rates exactly. Size:
at most about 30 MB per probe and seed (2 × 2048-unit MLP), so at most ~1.2 GB per run with 3
seeds, usually much less. Runs that finished before weight saving existed have none (re-run
the selection to get them).

### Shared probes: is g time- or layer-independent? (`multidoc`, `--share`)

The selection above trains a separate g for every (trajectory point, layer) pair. Here one g
is shared by several of them. If a shared g does as well as the dedicated ones, ELF keeps the
token in the *same form* across those points or layers, not just *somewhere*. A cell is one
(point, layer) pair: 7 points (t0, t0.1, …, t0.9, decoder) × 13 layers = 91 cells.

| run (`MODELS=elf-xsum-shared`) | `--share` | probes | each probe is trained on |
|---|---|---|---|
| `elf-b-xsum_share-time` | `time` | 13, one per layer | that layer at all 7 points (time-independent) |
| `elf-b-xsum_share-layer` | `layer` | 7, one per point | all 13 layers of that point (layer-independent) |
| `elf-b-xsum_share-both` | `both` | 1 | all 91 cells (time- and layer-independent); **not** in `elf-xsum-shared`, see cost |

* **Same protocol, with "probe" in place of "layer".** The same documents and splits (same
  prompts and seed, so test sets are identical to the per-point runs), the same 52
  configurations, successive halving, 4-fold CV, refit with 3 seeds, paper probes and
  bootstrap CIs. A probe's training set is every (query, cell) pair of its cells, and an
  epoch passes over all of them. Early stopping and CV selection use the validation rate
  averaged over the probe's cells. A configuration survives halving if it ranks high for
  some probe, and each probe picks its own configuration. Input standardization uses the
  probe's pooled data, so nothing cell-specific enters a shared probe.
* **Output:** the test rate for every cell (`results/elf-b-xsum_share-<mode>_multidoc/selection.json`).
  `figures/elf-b-xsum_share-<mode>_multidoc/` compares it with the dedicated probes of the
  per-point runs (`results/elf-b-xsum_<point>_multidoc/`, used when present):
  `shared_layers` (rate per layer, shared vs dedicated) and `shared_delta` (shared minus
  dedicated, in percentage points, per point and layer), plus tables in `summary.md`.
* **Cost.** An epoch covers 7×, 13× or 91× more pairs than a per-point probe sees, so a
  training unit (one halving round, CV fold, refit seed or paper probe) takes up to that many
  times longer. On AI-LAB the slowest per-point units ran at ~21 s/epoch, so a unit of
  ~100-200 epochs takes up to ~4-8 h (time), ~8-15 h (layer) or ~2-4 days (both), and a whole
  run up to ~7× (time) or ~13× (layer) one per-point selection. `both` (up to ~91×) is
  therefore left out of `elf-xsum-shared`; run it explicitly with
  `MODELS=elf-b-xsum_share-both` if wanted.
* **Units longer than one job.** Besides the per-unit checkpoint, the state of the unit in
  progress (weights, optimizer, early stopping, random generators) is saved every
  `--unit-save-min` minutes (default 15) to `<out>.unit.pt`, so a unit that outlasts the
  12 h limit resumes after the requeue and ends exactly as without the break
  (`tests/test_selection.py`). Give the jobs enough restarts (`MAX_RESTARTS`, below).
* **Memory.** The hidden states
  of all 7 points (~26 GiB float16) do not fit on one 24 GB GPU. They are spread over all of
  the job's GPUs (`CellStore`): the other GPUs first, then the training GPU, keeping
  `--reserve-gb` (default 6) free there for training, so
  the Slurm jobs ask for 2 GPUs. With `--share none` and one features file, the code is the
  per-layer protocol, unchanged: `tests/test_selection.py` covers both.

### Untrained ELF-B control (`--elf-weights xsum-random`)

Do the shared probes find the token because ELF-B *learned* to keep it, or would any network
with this architecture keep it? The control runs the same time-independent probes
(`--share time`) on an **untrained** ELF-B:

* **Weights:** the XSum architecture built with ELF's own initializers (upstream
  `modules/layers.py`: xavier-uniform kernels, zero biases, N(0, 0.02) prefix tokens and time
  embedders, RMSNorm gains 1, zero output head), i.e. the model at step 0 of training, seed 0
  (`tokid.models.RANDOM_INIT_SEED`). The checkpoint is read only to check that every parameter
  name and shape matches.
* **Everything else is unchanged:** the pretrained T5-small encoder (it makes the input latent
  and the target token embeddings), the same prompts, queries, noise, schedule and sampler
  (CFG 2, self-conditioning), the same splits, search, selection, refit and test.
* **Note:** the zero-initialized output head makes every x-prediction 0, so the generated rows
  shrink from noise to 0 along the trajectory instead of forming a summary. The prompt rows
  (the probed ones) are the clean prompt latent at every step, as with the trained model.
* **Names:** features `features/elf-b-xsum-random_<point>_multidoc.pt`, run
  `elf-b-xsum-random_share-time`, results `results/elf-b-xsum-random_share-time_multidoc[_vocab]/`.
  The summary and the figure `random_vs_trained` compare every cell with the trained model's
  run of the same objective (`results/elf-b-xsum_share-time_multidoc[_vocab]/`), when it exists.
* **Cost:** one extraction (as for the trained model), then a share-time selection (same cost
  as the trained one).

### Four more models on 64-token prompts (`multidoc64`, `--share time`)

The time-independent probe (one probe per layer, shared by the 7 points of the sampling
trajectory) is run on four more models, to see whether the result depends on ELF-B's
training, on its T5 encoder, or on ELF at all:

| run (`MODELS=multidoc64-shared`, array index) | model | prompt encoder (x_i) |
|---|---|---|
| 0 `diffuseq-qqp_share-time` | DiffuSeq, official QQP checkpoint | none: DiffuSeq's own 128-d word embeddings |
| 1 `elf-b-deen-random_share-time` | ELF-B, De-En architecture, **untrained** (ELF's initializers, seed 0) | T5-small, pretrained, frozen |
| 2 `elf-b-deen_share-time` | ELF-B De-En (trained) | T5-small, pretrained, frozen |
| 3 `elf-b-deen-bert_share-time` | ELF-B De-En (trained) | BERT-small, pretrained, frozen |

* **Data: `multidoc64`.** ELF-B De-En takes prompts of at most 64 tokens and DiffuSeq a source
  of at most ~64 of its 128 rows, so `multidoc` (64-512 tokens) does not fit. `multidoc64` is
  `multidoc` with every prompt 64 tokens long: the same 17 sources, OOD sources, splits and
  rules (3,098 documents). A document is kept only if it has 64 tokens under both the T5 and the
  BERT tokenizer, so **all four models see the same documents** (and the same splits). T5:
  63 tokens + `</s>`, queries = all 63 text tokens (195k); BERT (DiffuSeq, BERT-small, same
  uncased WordPiece vocabulary): `[CLS]` + 62 tokens + `[SEP]`, queries = all 62 text tokens
  (192k). The prompts are English, also for the German-to-English model (a fixed choice: same
  texts for every model).
* **ELF-B De-En** (`--elf-weights deen`) runs exactly like the XSum model above: the real
  upstream sampling trajectory (`cond_sampling_configs.yml`: 64-step logit-normal ODE, CFG 2,
  self-conditioning on the previous guided x-prediction, final decoder step), 128 rows
  `[prompt | generated]`, no reference target, 7 points t0, t0.1 ... t0.9, decoder.
* **Untrained ELF-B** (`deen-random`): the De-En architecture with ELF's own initializers, like
  `xsum-random` above (zero output head, so the generated rows shrink to 0); same T5-small,
  prompts, noise and sampler. `random_vs_trained` compares it with `elf-b-deen`.
* **ELF-B De-En with BERT** (`deen-bert`): the prompt latent is made by BERT-small
  (`google/bert_uncased_L-4_H-512_A-8`, 4 layers, 512-d like T5-small's output, so no
  projection) instead of T5-small; ELF-B keeps its trained weights. ELF-B was trained on
  T5-small latents, so the BERT output is mapped per dimension d to T5-small's statistics,
  `(h_d - mean_bert_d) / std_bert_d * std_t5_d + mean_t5_d`, before ELF's own `/0.2`. The
  statistics are computed on every token of the **dev** prompts (never the test prompts), with
  BERT and T5 each encoding the prompt alone (as ELF's prompt rows are), and stored in the
  features' meta (`calibration`). x_i is BERT's WordPiece embedding (512-d), and the
  vocabulary-wide test uses BERT's 30,522 rows.
* **DiffuSeq** (`--model diffuseq`, `tokid/diffuseq.py`): the official code at a pinned commit
  (`.deps/diffuseq`) and the official QQP checkpoint (EMA, step 50k; Google Drive, SHA-256
  checked, `.deps/diffuseq-checkpoints`). DiffuSeq denoises `[CLS] source [SEP] [SEP] target pad`
  (128 rows) in its learned 128-d word-embedding space with a 12-layer BERT-base transformer and
  keeps the source rows clean, like ELF's prompt rows. Sampling is upstream decoding
  (`sample_seq2seq.py` with `run_decode.py` defaults): all 2000 ancestral steps, the x_0
  prediction rounded to the nearest word embedding at every step, target rows from N(0, 1)
  noise, no reference target. x_i = DiffuSeq's word embedding (128-d), hidden[0] = the rows
  entering block 1 (up-projection + position + time embedding, LayerNorm), hidden[l] = block l.
  Points, with DiffuSeq time t = 1 - step/2000 (t = 1 clean, as in ELF): `t0` = first step
  (2000 → 1999), `t0.1 ... t0.9` = the step at 2000·(1 - t) (1800, 1400, 1000, 600, 200), `t1` =
  last step (step 0). The noise is seeded per prompt, so 50 prompts are sampled at once with the
  same states as one by one (`tests/test_new_models.py` also checks the sampler against upstream
  `p_sample_loop` exactly).
* **float16 range:** ELF-B De-En's states reach |h| ≈ 3·10^5 (above float16's 65504), so the
  three ELF-B De-En models store their query features divided by `hidden_scale` = 2^6 (meta
  `hidden_scale`; one constant for every point and layer, so float16 keeps its relative precision
  and a shared probe sees a single fixed rescaling of all its cells).
* **Output:** `results/<run>_multidoc64[_vocab]/`, `figures/<run>_multidoc64[_vocab]/`, and
  `STAGE=compare` writes `figures/compare_share-time_multidoc64[_vocab]/` (`compare_layers`: rate
  per layer of the four models, mean over the 7 points with a min..max band, + `summary.md`).
  No per-point (dedicated) runs exist for these models, so the shared-vs-dedicated tables are
  empty. There is no `g = identity` baseline (x_i and the states have different widths).
* **Cost:** extraction ~1 GPU-hour per ELF model (3,098 prompts x ~130 ELF calls of 128 rows);
  DiffuSeq ~3-6 GPU-hours (2000 BERT-base calls per batch of 50 prompts). Selection: like
  `elf-b-xsum_share-time` (the same number of queries, 13 layers x 7 points of 768-d states,
  ~26 GiB float16, hence 2 GPUs).

### Cola DLM (`multidoc64`, one probe per layer)

Cola DLM (Guo et al., 2026, arXiv:2605.06548) is a Text VAE plus a DiT prior. The VAE encoder
(OLMo 2 tokenizer, 100,278 tokens; 4 causal blocks, 1536-d) maps every token to a 16-d latent;
the DiT (24 blocks, 2048-d) generates new latents in blocks of 16 by flow matching, with
block-causal attention. At inference the prompt latents go through the DiT **once**, clean
(timestep 0), to fill the KV cache; later calls process only the block being generated, and
the prompt rows never attend to it. So the prompt rows have **no trajectory**, and the
time-independent probe does not apply: the experiment is the per-layer selection
(`--share none`, as the per-point ELF runs) on that single prefix pass.

* **Two runs** from one extraction (`tokid/cola.py`): `cola-dlm-vae` (5 layers: the input of
  encoder block 1, i.e. embedding + a linear patch projection, and the 4 encoder blocks) and
  `cola-dlm-dit` (25 layers: the input of DiT block 1, which is a linear map of the 16-d latent,
  so this layer *is* the latent up to an affine map, and the 24 DiT blocks). x_i = the VAE's
  input embedding (1536-d); its 100,279 rows are the vocabulary-wide candidates.
* **Faithful to upstream** (official code at a pinned commit in `.deps/cola-dlm`, checkpoint
  pinned on the Hub): posterior mode as the latent, bf16 autocast on CUDA, the DiT prefix pass
  at timestep 0. Checked on the real checkpoint: the states equal those of upstream's KV-cache
  prefetch exactly, and the VAE decodes the 16-d latents back to the prompt (100% of tokens).
* **Data:** the same 3,098 `multidoc64` documents and splits as the four models above,
  re-tokenized with OLMo: the first 64 tokens, no special token, every token a query (197k).
  A prompt must be whole blocks of 16 to be entirely in the clean prefix, so the 56 documents
  with fewer than 64 OLMo tokens keep 48.
* **float16:** the DiT's states reach |h| ≈ 8·10^4, so `cola-dlm-dit` is stored divided by 16
  (`hidden_scale`); the VAE's (|h| ≈ 30) are stored as they are.
* **Cost:** extraction is one forward pass per prompt (minutes on one GPU; the checkpoint is ~9 GB
  in fp32). Selection: `cola-dlm-dit` holds ~20 GB of states (2 GPUs on A10 nodes), `cola-dlm-vae`
  ~3 GB.

```bash
#    once, on a compute node with internet (adds the Cola DLM code, checkpoint and rotary-embedding-torch):
srun --mem=24G --cpus-per-task=8 --gres=gpu:1 --time=01:00:00 bash slurm/setup.sh
#    extraction (both runs at once), then the two selections (0=cola-dlm-vae, 1=cola-dlm-dit):
jid=$(MODELS=cola-dlm-dit DATASETS=multidoc64 STAGE=extract sbatch --parsable --array=0 \
  --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch)
OBJECTIVE=vocab MAX_RESTARTS=5 MODELS=cola-dlm DATASETS=multidoc64 STAGE=select \
  sbatch --dependency=afterok:$jid -p prioritized --time=6-00:00:00 --gres=gpu:2 --mem=48G --array=0-1 \
  --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch
```

### ELF-R (`multidoc64`, time-independent probes)

ELF-R (ELF-REG; Li et al., 2026, arXiv:2609.29102) is the ELF architecture trained for reasoning
(GSM8K) with a different prompt encoder: the frozen, causal **Qwen3-0.6B-Base**, its layer-20 state
(1024-d), each token vector standardized over its features; tokenizer Qwen3-Embedding-0.6B
(151,669 entries). Two official GSM8K checkpoints of ELF-B size (12 blocks, 768-d), same data:

* `elf-r-b`: ELF-REG-B, trained with **REPA** (block 4 aligned to Qwen3-1.7B-Base through a
  training-only projector) and **REG** (one extra row in the sequence carrying a 2048-d global
  state, noised and denoised together with the text);
* `elf-r-b-baseline`: the same ELF-B without REPA and REG, so the pair separates their effect from
  the domain and the encoder.

* **Trajectory** (`tokid/elfr.py`): upstream's full-span conditional sampler, from the official code
  at a pinned commit (`.deps/elf-reg`, never modified): 1024 rows [prompt | pad], clean prompt rows,
  the rest (and the REG row) 2·N(0,1) noise; 64 logit-normal steps plus the probe times, Euler ODE
  with **CFG 1 and self-conditioning CFG 3** (the paper's GSM8K setting), then the decoder step;
  EMA 0.9999 weights, fp32. The same 7 points as the other ELF runs (t0, t0.1 ... t0.9, decoder);
  with CFG 1 every step is a single ELF pass. (The paper's headline sampler stops early, after 63
  of 511 steps, when t ≈ 0.1, and decodes the predicted clean state; the full span is the repo's
  own evaluator and reaches every point.) Tests check the final latent, REG state and decoded ids
  against upstream's `_generate_samples_single_batch` + `_dlm_decode_batch` exactly; on the real
  checkpoint the GSM8K example "Natalia sold clips..." is answered correctly (72).
* **Data:** the same 3,098 `multidoc64` documents and splits, re-tokenized with Qwen3: the first
  64 tokens, no special token (ELF-R's prompts have none), every token a query. x_i = Qwen3's
  input embedding (1024-d); the vocabulary-wide candidates are its 151,669 tokenizer rows.
* **float16:** the residual stream reaches |h| ≈ 5·10^3 (REPA+REG) and 9·10^3 (baseline) on
  multidoc64 prompts, below float16's 65,504: stored as it is (an overflow would stop the extraction).
* **Needs transformers ≥ 4.51** (Qwen3); the cluster's 4.57 is fine. `tests/test_elfr.py` is
  skipped on older versions.

```bash
#    once, on a compute node with internet (adds the ELF-REG code and both checkpoints, ~7.7 GB):
srun --mem=24G --cpus-per-task=8 --gres=gpu:1 --time=01:00:00 bash slurm/setup.sh
#    extraction (0=elf-r-b, 1=elf-r-b-baseline; all 7 points each), then the share-time selections:
jid=$(MODELS=elf-r-extract DATASETS=multidoc64 STAGE=extract sbatch --parsable --array=0-1 \
  --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch)
OBJECTIVE=vocab MAX_RESTARTS=5 MODELS=elf-r DATASETS=multidoc64 STAGE=select \
  sbatch --dependency=afterok:$jid -p prioritized --time=6-00:00:00 --gres=gpu:2 --mem=48G --array=0-1 \
  --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch
```

Implementation notes:
* The G layers of a model are trained together as G independent probes: parameters have a
  leading layer dimension, the loss is the sum of per-layer losses, and early stopping and
  best-weight restore are per layer. Because gradients never mix across layers and Adam is
  element-wise, this is identical to training each layer on its own.
  `tests/test_probes.py` checks that weights and stopping epochs match exactly.
* "L2 loss" is the squared Euclidean distance. Validation *loss* is what early stopping monitors.
* The ELF code is the official `pytorch_elf` branch at a pinned commit (cloned to
  `.deps/elf-pytorch`, never modified). The weights are pinned to an exact HF revision and
  use the EMA parameters. The extractor gives bit-identical states to
  `../sipit-elf`'s independent wrapper.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch            # pick the CUDA build matching the machine
pip install -e ".[test]"
python scripts/prepare_elf.py   # clones github.com/lillian039/ELF @ b29d883 (pytorch_elf)
python -m pytest -q             # CPU, no downloads needed
```

## Running on AAU AI-LAB / AI Cloud (Slurm + Singularity)

Follows the CLAAUDIA docs (hpc.aau.dk). Jobs run in the cluster's PyTorch Singularity
container: `/ceph/container/pytorch/` on AI-LAB, `/home/container/pytorch/` on AI Cloud.
The newest one is picked automatically; override with `CONTAINER=...`. Extra packages go
into a venv (`.venv-aau`) built on top of the container, so torch/CUDA always come from
the container. Run everything from the repository root on the front-end node:

```bash
# 1. once, needs internet: venv + packages, ELF code, models + GLUE into .cache/huggingface, tests
srun --mem=24G --cpus-per-task=8 --gres=gpu:1 --time=01:00:00 bash slurm/setup.sh
#    (if the compute node has no internet, run `bash slurm/setup.sh` directly on the front-end)

# 2. experiments: one 1-GPU job per model (0=t5-small, 1=t5-base, 2=elf-b), MRPC
sbatch --array=0-2 slurm/run.sbatch
#    + Appendix D datasets:
DATASETS="mrpc cola mnli" sbatch --array=0-2 slurm/run.sbatch
#    ELF as in standard inference (0=decoder t=1, 1-5=denoiser t=0.1..0.9):
MODELS=elf-inference sbatch --array=0-5 slurm/run.sbatch
#    translation ELF-B, prompt rows (0=t5-small, 1=t=0, 2-6=t=0.1..0.9 scpred, 7=decoder):
MODELS="t5-small elf-de-en-inference" DATASETS=wmt14 sbatch --array=0-7 slurm/run.sbatch
#    summarization ELF-B, model selection of g_l: extraction (all 7 ELF points in one job), then
#    one selection job per variant (0=t5-small, 1=t=0, 2-6=t=0.1..0.9, 7=decoder):
jid=$(MODELS="t5-small elf-b-xsum_t0" DATASETS=multidoc STAGE=extract sbatch --parsable --array=0-1 slurm/run.sbatch)
MODELS="t5-small elf-xsum-inference" DATASETS=multidoc STAGE=select \
  sbatch --dependency=afterok:$jid --array=0-7 slurm/run.sbatch
#    shared probes (0=time-independent, 1=layer-independent), after the extraction; up to
#    ~7x / ~13x a per-point selection, hence many restarts;
#    2 GPUs because the hidden states of all 7 points (~26 GiB) are spread over them:
#    vocabulary-wide test of finished selections (no new search; 0=t5-small, 1-7=ELF points):
MODELS="t5-small elf-xsum-inference" DATASETS=multidoc STAGE=retest sbatch --array=0-7 slurm/run.sbatch
MAX_RESTARTS=30 MODELS=elf-xsum-shared DATASETS=multidoc STAGE=select \
  sbatch --gres=gpu:2 --mem=48G --array=0-1 slurm/run.sbatch
#    ... or on AI Cloud, 6-day jobs on the prioritized partition (far fewer restarts); not on
#    the T4 nodes, whose 2 x 16 GB cannot hold the ~26 GiB (the command-line --exclude
#    replaces the script's, so the V100 nodes are listed again):
MAX_RESTARTS=5 MODELS=elf-xsum-shared DATASETS=multidoc STAGE=select \
  sbatch -p prioritized --time=6-00:00:00 --gres=gpu:2 --mem=48G --array=0-1 \
    --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch

#    whole-vocabulary probes (--objective vocab; results/<run>_multidoc_vocab/), after the
#    extraction: the 7 per-point runs (0=t=0, 1-5=t=0.1..0.9, 6=decoder) ...
OBJECTIVE=vocab MODELS=elf-xsum-inference DATASETS=multidoc STAGE=select \
  sbatch -p prioritized --time=6-00:00:00 --array=0-6 \
    --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch
#    ... and the time-independent shared run (2 GPUs, as above):
OBJECTIVE=vocab MAX_RESTARTS=5 MODELS=elf-b-xsum_share-time DATASETS=multidoc STAGE=select \
  sbatch -p prioritized --time=6-00:00:00 --gres=gpu:2 --mem=48G --array=0 \
    --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch

#    untrained ELF-B control: extraction of all 7 points (1 GPU), then its time-independent
#    shared probes (as above; drop OBJECTIVE=vocab for the paper's objective):
jid=$(MODELS=elf-b-xsum-random_t0 DATASETS=multidoc STAGE=extract sbatch --parsable --array=0 slurm/run.sbatch)
OBJECTIVE=vocab MAX_RESTARTS=5 MODELS=elf-b-xsum-random_share-time DATASETS=multidoc STAGE=select \
  sbatch --dependency=afterok:$jid -p prioritized --time=6-00:00:00 --gres=gpu:2 --mem=48G --array=0 \
    --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch

#    four more models on 64-token prompts (multidoc64), time-independent probes only
#    (0=diffuseq-qqp, 1=elf-b-deen-random, 2=elf-b-deen, 3=elf-b-deen-bert): extraction (1 GPU each),
#    then the share-time selections (2 GPUs each, as above), then the comparison figure:
jid=$(MODELS=multidoc64-extract DATASETS=multidoc64 STAGE=extract sbatch --parsable --array=0-3 \
  --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch)
OBJECTIVE=vocab MAX_RESTARTS=5 MODELS=multidoc64-shared DATASETS=multidoc64 STAGE=select \
  sbatch --dependency=afterok:$jid -p prioritized --time=6-00:00:00 --gres=gpu:2 --mem=48G --array=0-3 \
    --exclude=nv-ai-02,nv-ai-03,a256-t4-01,a256-t4-02,a256-t4-03,a256-t4-04 slurm/run.sbatch
#    (drop OBJECTIVE=vocab for the paper's objective); when they are done, all figures including
#    the comparison of the four (figures/compare_share-time_multidoc64[_vocab]/):
srun --mem=8G --cpus-per-task=2 --time=00:30:00 bash slurm/plots.sh

# 3. monitor
squeue --me
tail -f logs/tokid_<jobid>_2.out
```

* GPUs: the V100 nodes `nv-ai-02` and `nv-ai-03` are excluded in `slurm/run.sbatch`. Their compute
  capability (7.0) is below what the container's PyTorch supports (≥ 7.5), so every job there fails
  with `no kernel image is available for execution on the device`. Every other GPU node works.
* Resources per job: 1 GPU, 8 CPUs, 24 GB RAM, 12 h. Those fit AI-LAB's limits: ≤24 GB and
  ≤15 CPUs per GPU, ≤12 h per job, ≤4 GPUs per job, ≤8 GPUs and 8 jobs per user.
* **12 h limit:** Slurm signals the job 10 min before the limit, and the job requeues itself
  (`scontrol requeue`, at most `MAX_RESTARTS=6` times). Experiments checkpoint after every
  trained probe (`results/.../*.json.partial`), so a restarted job resumes where it stopped;
  finished steps are skipped. If a job dies anyway, submit the same command again.
  The warning is `SIGUSR1`; `scancel` (`SIGTERM`) stops a job for good, and the same command
  resumes it later from its checkpoints.
* Jobs run with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, since setup
  already downloaded everything. Set `ONLINE=1` to allow downloads.
* Other variables: `OBJECTIVE=vocab` (multidoc), `MODELS`, `DATASETS`, `FOLDS`, `EXTRA="--lr-search"`, `CONTAINER`, `VENV`,
  `HF_HOME`, `MAX_RESTARTS`. Also set: `PYTHONNOUSERSITE=1` (ignore `~/.local`),
  `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`, `PYTHONUNBUFFERED=1`.
* AI Cloud: add a partition if your account needs one, e.g. `sbatch -p prioritized --array=0-2 ...`.
* Figures are made automatically at the end of each job. To (re)generate all of them:
  `srun --mem=8G --cpus-per-task=2 --time=00:30:00 bash slurm/plots.sh`. Then copy them
  to your laptop: `rsync -av <user>@<front-end>:<repo>/figures ./`.

DiffuSeq's checkpoint is only on Google Drive: `slurm/setup.sh` runs `scripts/prepare_diffuseq.py`
(code at a pinned commit + checkpoint with `gdown`, SHA-256 checked). If setup already ran before
the `multidoc64` models existed, run `slurm/setup.sh` again on the front-end node (it needs
internet and only adds what is missing).

The first run downloads T5-small/base, the two ELF-B checkpoints (~0.8 GB each), GLUE and
the WMT14 De-En validation set from the Hugging Face Hub. If setup already ran before the
translation experiment existed, run `slurm/setup.sh` again (step 1). It is idempotent:
it keeps the venv and ELF code and only downloads what is missing. Set `HF_HOME` or `HF_CACHE=...` to choose where they are stored.

## Run

Everything (MRPC, all three models, all experiments, figures):

```bash
bash scripts/run_all.sh                 # MRPC (main text)
bash scripts/run_all.sh mrpc cola mnli  # + Appendix D
```

Environment knobs: `MODELS="t5-small elf-b"` (or `elf-inference`, `elf-de-en-inference`
with dataset `wmt14`, or any ELF tag such as `elf-b_t0.3_cfg3_scpred`), `FOLDS=10`, `DEVICE=cuda`, `EXTRA="--lr-search"`,
`PY=python`. Finished steps are skipped, so after an interruption just re-run the same command.
The `neighbours` experiment costs about 6× `identity`, since it trains one probe set per offset.

Single steps:

```bash
python -m tokid.extract --model elf --dataset mrpc                               # features/elf-b_mrpc.pt
python -m tokid.extract --model t5 --t5-name google-t5/t5-small --dataset mrpc   # features/t5-small_mrpc.pt
python -m tokid.extract --model elf --variant elf-b_decoder_cfg3 --dataset mrpc  # features/elf-b_decoder_cfg3_mrpc.pt
python -m tokid.extract --model elf --variant elf-b-de-en_t0.3_g2_scpred --dataset wmt14  # prompt rows
python -m tokid.experiments --features features/elf-b_mrpc.pt --experiment identity --target token
python -m tokid.experiments --features features/elf-b_mrpc.pt --experiment hidden2hidden
python -m tokid.experiments --features features/elf-b_mrpc.pt --experiment neighbours
python -m tokid.extract --model elf --elf-weights xsum --dataset multidoc   # all 7 elf-b-xsum_* points
python -m tokid.selection --features features/elf-b-xsum_t0.3_multidoc.pt  # results/elf-b-xsum_t0.3_multidoc/selection.json
python -m tokid.plots --results results/elf-b_mrpc --out figures/elf-b_mrpc
python -m tokid.plots --pipeline results/t5-small_mrpc results/elf-b_mrpc --out figures/pipeline_mrpc
```

## Outputs

* `features/<model>_<dataset>.pt`: token ids, sentence ids, positions, `tokens` (N×d_tok),
  `hidden` ((L+1)×N×d), texts, metadata (revisions, lengths).
* `results/<model>_<dataset>/*.json`: per-fold, per-layer rates (`test`, `train`, `val`, the
  `cross` layer matrix), best epochs, learning rates, splits.
* `figures/pipeline[_<variant>]_<dataset>/`: T5-small + ELF on one axis, for `elf-b` and every ELF variant.
* `figures/<model>_<dataset>/`: `summary.md` (all tables, mean ± std over folds),
  `identity_token/fig2a_identifiability.png`, `fig2b_crosslayer_linear_cos.png`,
  `fig7_generalization_l2.png`, `fig8–10_*`, `hidden2hidden/fig11_*`,
  `neighbours_token/fig14–17_*` (PNG + PDF).
* `multidoc`: `features/<tag>_multidoc.pt` (token ids, query positions, T5 embedding
  matrix, sources, prompt lengths) + `<tag>_multidoc.hidden.npy` ((L+1)×queries×d,
  float16); `results/<tag>_multidoc/selection.json` (splits, search pool, halving rounds,
  CV, chosen configuration per layer, test rates with CIs);
  `figures/<tag>_multidoc/selection/selection_layers.png`, `selection_by_source.png`,
  `selection_by_length.png`, and the tables in `summary.md`.

## Layout

```
tokid/data.py         GLUE dev sets and text formatting
tokid/models.py       T5 / ELF-B hidden-state extractors (+ BERT-small prompt encoder)
tokid/diffuseq.py     DiffuSeq source rows on its sampling trajectory
tokid/cola.py         Cola DLM: Text VAE encoder and DiT states of the clean prompt prefix
tokid/elfr.py         ELF-R (ELF-REG): prompt rows on its GSM8K sampling trajectory (Qwen3 encoder)
tokid/extract.py      CLI: features
tokid/selection.py    CLI: model selection of g_l with a locked test set (multidoc)
tokid/splits.py       sentence-level 70/15/15 folds
tokid/probes.py       batched linear/MLP probes, training with per-layer early stopping
tokid/identify.py     within-sentence nearest-neighbour identification
tokid/experiments.py  CLI: identity / hidden2hidden / neighbours
tokid/plots.py        CLI: figures + summary tables
tokid/prefetch.py     CLI: download all models/datasets once
scripts/prepare_elf.py, scripts/prepare_diffuseq.py, scripts/prepare_cola.py, scripts/run_all.sh, scripts/models.sh (ELF variants)
slurm/common.sh, slurm/setup.sh, slurm/run.sbatch   AAU AI-LAB / AI Cloud
```
