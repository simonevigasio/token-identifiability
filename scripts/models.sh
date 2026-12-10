# Model lists shared by scripts/run_all.sh and slurm/run.sbatch. Sourced, not executed.
#
# ELF variants are named by their feature tag (tokid.extract.model_tag), which sets the
# --elf-* options of tokid.extract:
#   elf-b              clean input, t = 1, denoiser mode, zero self-cond., self-cond. CFG 1
#   _t<t>              flow time t (noisy input z_t = t*z + (1-t)*2*eps)
#   _decoder           decoder step (model-mode tokens on)
#   _cfg<s>            self-conditioning CFG token s
#   _g<s>              CFG on the prompt for the self-conditioning x-prediction (de-en, _scpred)
#   _scpred            self-conditioning on ELF's own x-prediction (denoiser only)
#   elf-b-de-en...     the WMT14 German->English checkpoint; probes the *prompt* rows (dataset wmt14)
#
# "elf-inference": ELF as in standard inference with the official unconditional sampling
# config (self-cond. CFG 3). The denoiser is only ever evaluated at t < 1, with
# self-conditioning; the final decoder step runs at t = 1 with zero self-conditioning.
ELF_INFERENCE="elf-b_decoder_cfg3 elf-b_t0.1_cfg3_scpred elf-b_t0.3_cfg3_scpred elf-b_t0.5_cfg3_scpred elf-b_t0.7_cfg3_scpred elf-b_t0.9_cfg3_scpred"

# "elf-de-en-inference": the whole conditional inference cycle of the translation
# checkpoint with the official cond_sampling_configs.yml (64-step ODE, CFG 2, self-cond. CFG 1):
# first step t = 0 (pure-noise target, zero self-cond.), denoiser steps t = 0.1 ... 0.9 with
# the guided x-prediction as self-cond., final decoder step at t = 1. Run with DATASETS=wmt14.
ELF_DEEN_INFERENCE="elf-b-de-en_t0 elf-b-de-en_t0.1_g2_scpred elf-b-de-en_t0.3_g2_scpred elf-b-de-en_t0.5_g2_scpred elf-b-de-en_t0.7_g2_scpred elf-b-de-en_t0.9_g2_scpred elf-b-de-en_decoder"

# "elf-xsum-inference": the XSum summarization checkpoint on English document prompts
# (dataset docmix), states read on the *real* sampling trajectory (official sampler:
# 64-step ODE, CFG 2, self-cond. CFG 1; the probe times are inserted into the schedule):
# first step t = 0, the steps starting at t = 0.1 ... 0.9, final decoder step. Run with DATASETS=docmix.
ELF_XSUM_INFERENCE="elf-b-xsum_t0 elf-b-xsum_t0.1 elf-b-xsum_t0.3 elf-b-xsum_t0.5 elf-b-xsum_t0.7 elf-b-xsum_t0.9 elf-b-xsum_decoder"

# "elf-xsum-shared": probes shared across the XSum trajectory (dataset multidoc; needs the
# features of all 7 points above). time = one probe per layer for every point
# (time-independent), layer = one probe per point for every layer (layer-independent).
# Same selection protocol as the per-point runs. elf-b-xsum_share-both (a single probe for
# every point and layer) also works when named explicitly, but costs up to ~91x a per-point
# selection, so it is not in the list.
ELF_XSUM_SHARED="elf-b-xsum_share-time elf-b-xsum_share-layer"

# multidoc64 (every prompt 64 tokens): time-independent shared probes of four more models,
# in this order: DiffuSeq (QQP checkpoint), ELF-B untrained (De-En architecture, pretrained
# frozen T5-small), ELF-B De-En (trained), ELF-B De-En with BERT-small as prompt encoder.
# Each runs on its own real sampling trajectory; 7 points each:
#   ELF:      t0 t0.1 t0.3 t0.5 t0.7 t0.9 decoder
#   DiffuSeq: t0 t0.1 t0.3 t0.5 t0.7 t0.9 t1     (t = 1 - step / 2000; t1 = the last step)
# "multidoc64-extract": one extraction job per model (writes all 7 points);
# "multidoc64-shared": the share-time selection of each model. Run with DATASETS=multidoc64.
MULTIDOC64_HEADS="diffuseq-qqp elf-b-deen-random elf-b-deen elf-b-deen-bert"
ELF_POINTS="t0 t0.1 t0.3 t0.5 t0.7 t0.9 decoder"
DIFFUSEQ_POINTS="t0 t0.1 t0.3 t0.5 t0.7 t0.9 t1"

# "cola-dlm": Cola DLM on the multidoc64 documents (OLMo tokenizer), one probe per layer, on its
# clean prompt prefix (no trajectory: the prompt rows are computed once). Two runs: the Text VAE
# encoder (cola-dlm-vae, 5 layers, 1536-d) and the DiT (cola-dlm-dit, 25 layers, 2048-d). One
# extraction writes both (MODELS=cola-dlm-dit STAGE=extract).
COLA_DLM_RUNS="cola-dlm-vae cola-dlm-dit"

# "elf-r": ELF-R (ELF-REG, tokid.elfr) on the multidoc64 documents re-tokenized with Qwen3, the
# same 7 trajectory points as ELF (its own GSM8K sampler: 64-step ODE, CFG 1, self-cond. CFG 3),
# time-independent shared probes. Two GSM8K checkpoints of ELF-B size with a Qwen3-0.6B-Base
# prompt encoder: elf-r-b (REPA + REG) and elf-r-b-baseline (neither). "elf-r-extract": one
# extraction job per checkpoint (all 7 points); "elf-r": the share-time selections.
ELF_R_HEADS="elf-r-b elf-r-b-baseline"

# trajectory_points head -> the 7 point labels of a trajectory model, in time order
trajectory_points() {
  case $1 in
    diffuseq*) echo "$DIFFUSEQ_POINTS" ;;
    *) echo "$ELF_POINTS" ;;
  esac
}

# expand_models "list" -> the list with the keywords elf-inference / elf-de-en-inference /
# elf-xsum-inference / elf-xsum-shared / multidoc64-extract / multidoc64-shared / cola-dlm /
# elf-r-extract / elf-r replaced
expand_models() {
  local out=() m
  for m in $1; do
    if [ "$m" = elf-inference ]; then
      read -r -a extra <<< "$ELF_INFERENCE"
      out+=("${extra[@]}")
    elif [ "$m" = elf-de-en-inference ]; then
      read -r -a extra <<< "$ELF_DEEN_INFERENCE"
      out+=("${extra[@]}")
    elif [ "$m" = elf-xsum-inference ]; then
      read -r -a extra <<< "$ELF_XSUM_INFERENCE"
      out+=("${extra[@]}")
    elif [ "$m" = elf-xsum-shared ]; then
      read -r -a extra <<< "$ELF_XSUM_SHARED"
      out+=("${extra[@]}")
    elif [ "$m" = cola-dlm ]; then
      read -r -a extra <<< "$COLA_DLM_RUNS"
      out+=("${extra[@]}")
    elif [ "$m" = elf-r-extract ] || [ "$m" = elf-r ]; then
      local h sfx=_t0
      [ "$m" = elf-r ] && sfx=_share-time
      for h in $ELF_R_HEADS; do out+=("$h$sfx"); done
    elif [ "$m" = multidoc64-extract ] || [ "$m" = multidoc64-shared ]; then
      local h sfx=_t0
      [ "$m" = multidoc64-shared ] && sfx=_share-time
      for h in $MULTIDOC64_HEADS; do out+=("$h$sfx"); done
    else
      out+=("$m")
    fi
  done
  echo "${out[*]}"
}
