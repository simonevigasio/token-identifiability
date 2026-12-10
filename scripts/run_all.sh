#!/usr/bin/env bash
# Full reproduction of Brunner et al. (2020), Sec. 4 + App. B token identifiability,
# for T5-small (ELF's frozen encoder), T5-base (BERT-base sized) and ELF-B.
#
#   bash scripts/run_all.sh                # MRPC (main text)
#   bash scripts/run_all.sh mrpc cola mnli # + Appendix D datasets
#
# Environment overrides:
#   MODELS="t5-small t5-base elf-b"  FOLDS=10  DEVICE=auto  PY=python
#   MODELS="elf-inference"    (ELF as in standard inference: decoder t=1 + denoiser t<1,
#                              see scripts/models.sh; can be mixed with other models)
#   MODELS="t5-small elf-de-en-inference" bash scripts/run_all.sh wmt14
#                             (translation ELF-B, prompt rows, whole inference cycle)
#   MODELS="t5-small elf-xsum-inference" bash scripts/run_all.sh docmix
#                             (summarization ELF-B, prompt rows on the real sampling trajectory;
#                              identity only, with 3 splits: sentence, domain, unseen-token)
#   MODELS="t5-small elf-xsum-inference" bash scripts/run_all.sh multidoc
#                             (summarization ELF-B, 17 sources, prompts of 64-512 tokens: model
#                              selection of g_l with a locked test set, tokid.selection)
#   MODELS=elf-b-xsum-random_t0 STAGE=extract bash scripts/run_all.sh multidoc, then
#   MODELS=elf-b-xsum-random_share-time STAGE=select bash scripts/run_all.sh multidoc
#                             (control: the same time-independent probes on an *untrained* ELF-B,
#                              weights from ELF's own initializers; compared with the trained run)
#   MODELS=multidoc64-extract STAGE=extract bash scripts/run_all.sh multidoc64, then
#   MODELS=multidoc64-shared STAGE=select bash scripts/run_all.sh multidoc64
#                             (time-independent shared probes on 64-token prompts for DiffuSeq-QQP,
#                              untrained ELF-B (De-En shape), ELF-B De-En and ELF-B De-En with a
#                              BERT-small encoder; see scripts/models.sh. Then
#                              STAGE=compare: one figure comparing them and ELF-R (below), runs not
#                              finished yet are skipped; figures/compare_share-time_multidoc64)
#   MODELS=cola-dlm-dit STAGE=extract bash scripts/run_all.sh multidoc64, then
#   MODELS=cola-dlm STAGE=select bash scripts/run_all.sh multidoc64
#                             (Cola DLM, same documents re-tokenized with OLMo: per-layer probes of
#                              the Text VAE encoder (cola-dlm-vae) and of the DiT (cola-dlm-dit) on the
#                              clean prompt prefix; one extraction writes both)
#   MODELS=elf-r-extract STAGE=extract bash scripts/run_all.sh multidoc64, then
#   MODELS=elf-r STAGE=select bash scripts/run_all.sh multidoc64
#                             (ELF-R GSM8K checkpoints, REPA+REG (elf-r-b) and baseline (elf-r-b-baseline),
#                              same documents re-tokenized with Qwen3: time-independent shared probes)
#   MODELS="elf-xsum-shared" bash scripts/run_all.sh multidoc
#                             (probes shared across the 7 XSum trajectory points or the
#                              layers: time- and layer-independent; needs the multidoc
#                              features of all 7 points. MODELS=elf-b-xsum_share-both: both)
#   STAGE=extract|select|all  (multidoc only; default all. The ELF extraction writes all 7
#                              trajectory points at once, so on Slurm run STAGE=extract first,
#                              then the selection jobs; see slurm/run.sbatch)
#   STAGE=retest              (multidoc only: re-test finished selections with the current test
#                              metrics, e.g. vocabulary-wide identifiability; no new search)
#   OBJECTIVE=vocab           (multidoc only: train and select the probes for the whole vocabulary,
#                              tokid.selection --objective vocab; results/<run>_multidoc_vocab/ and
#                              figures/<run>_multidoc_vocab/. Default prompt: the paper's task)
#   SEL_EXTRA="--n-random 64" (extra flags for tokid.selection)
#   EXTRA="--lr-search"   (extra flags for every experiment)
#   HF_CACHE=/path        (HuggingFace cache dir; default: HF default)
# Finished steps are skipped, so the script can simply be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=(mrpc)
if [ $# -gt 0 ]; then DATASETS=("$@"); fi
source scripts/models.sh   # ELF variant names, elf-inference
MODELS=$(expand_models "${MODELS:-t5-small t5-base elf-b}")
FOLDS=${FOLDS:-10}
DEVICE=${DEVICE:-auto}
PY=${PY:-python}
EXTRA=${EXTRA:-}
CACHE_ARGS=()
[ -n "${HF_CACHE:-}" ] && CACHE_ARGS=(--cache-dir "$HF_CACHE")

if [[ " $MODELS " == *" elf-b"* ]] && [ ! -d .deps/elf-pytorch ]; then
  $PY scripts/prepare_elf.py
fi

run_exp() {  # features experiment out [args...]
  local feats=$1 exp=$2 out=$3; shift 3
  if [ -f "$out" ]; then echo "skip $out"; return; fi
  $PY -m tokid.experiments --features "$feats" --experiment "$exp" --folds "$FOLDS" --device "$DEVICE" \
      --out "$out" $EXTRA "$@"
}

STAGE=${STAGE:-all}
SEL_EXTRA=${SEL_EXTRA:-}
OBJECTIVE=${OBJECTIVE:-prompt}
case $OBJECTIVE in
  prompt) SFX="" ;;
  vocab)  SFX="_vocab" ;;
  *) echo "OBJECTIVE must be prompt or vocab, not $OBJECTIVE"; exit 1 ;;
esac
SEL_EXTRA="--objective $OBJECTIVE $SEL_EXTRA"

run_shared() {  # <head>_share-<time|layer|both> dataset: one probe shared across points and/or layers
  local model=$1 ds=$2 mode=${1##*_share-} head=${1%%_*} feats=() p
  local res=results/${1}_${ds}${SFX}
  [ "$STAGE" = extract ] && return   # uses the per-point features; nothing to extract
  read -r -a points <<< "$(trajectory_points "$head")"   # in time order: t0 ... t0.9, decoder / t1
  for p in "${points[@]}"; do
    p=${head}_${p}
    if [ ! -f "features/${p}_${ds}.pt" ]; then
      echo "missing features/${p}_${ds}.pt: run the $ds extraction (STAGE=extract) first"; exit 1
    fi
    feats+=("features/${p}_${ds}.pt")
  done
  if [ "$STAGE" = retest ]; then
    if [ ! -f "$res/selection.json" ]; then echo "missing $res/selection.json: nothing to re-test"; exit 1; fi
    $PY -m tokid.selection --features "${feats[@]}" --share "$mode" --tag "$model" --device "$DEVICE" \
        --out "$res/selection.json" --retest $SEL_EXTRA
  elif [ -f "$res/selection.json" ]; then
    echo "skip $res/selection.json"
  else
    $PY -m tokid.selection --features "${feats[@]}" --share "$mode" --tag "$model" --device "$DEVICE" \
        --out "$res/selection.json" $SEL_EXTRA
  fi
  # compares with results/<head>_<point>_<ds>${SFX}/selection.json where those exist, and an
  # untrained-ELF-B run (<head>-random_*) with the trained one, results/<head>_share-<mode>_<ds>${SFX}
  $PY -m tokid.plots --results "$res" --out "figures/${model}_${ds}${SFX}"
}

run_multidoc() {  # model dataset: extraction (all trajectory points at once) and/or model selection
  local ds=$2
  if [[ $1 == *_share-* ]]; then run_shared "$1" "$ds"; return; fi
  local model=$1 feats=features/${1}_${ds}.pt res=results/${1}_${ds}${SFX} done=features/${1}_${ds}.pt last
  # A trajectory extraction writes all 7 points and finishes with the last one (decoder / t1).
  if [[ $model == elf-b-xsum* || $model == elf-b-deen* || $model == diffuseq* || $model == elf-r-* ]]; then
    last=$(trajectory_points "${model%%_*}"); last=${last##* }
    done=features/${model%%_*}_${last}_${ds}.pt
  fi
  [[ $model == cola-dlm* ]] && done=features/cola-dlm-dit_${ds}.pt   # written last of the two
  if [ "$STAGE" = retest ]; then
    if [ ! -f "$res/selection.json" ]; then echo "missing $res/selection.json: nothing to re-test"; exit 1; fi
    $PY -m tokid.selection --features "$feats" --device "$DEVICE" --out "$res/selection.json" --retest $SEL_EXTRA
    $PY -m tokid.plots --results "$res" --out "figures/${model}_${ds}${SFX}"
    return
  fi
  if [ "$STAGE" != select ] && [ ! -f "$done" ]; then
    local cache=(${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"})
    case $model in
      elf-b-xsum-random*) $PY -m tokid.extract --model elf --elf-weights xsum-random --dataset "$ds" \
                     --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      elf-b-xsum*) $PY -m tokid.extract --model elf --elf-weights xsum --dataset "$ds" --device "$DEVICE" \
                     ${cache[@]+"${cache[@]}"} ;;
      elf-b-deen-random*) $PY -m tokid.extract --model elf --elf-weights deen-random --dataset "$ds" \
                     --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      elf-b-deen-bert*) $PY -m tokid.extract --model elf --elf-weights deen-bert --dataset "$ds" \
                     --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      elf-b-deen*) $PY -m tokid.extract --model elf --elf-weights deen --dataset "$ds" --device "$DEVICE" \
                     ${cache[@]+"${cache[@]}"} ;;
      cola-dlm*)   $PY -m tokid.extract --model cola --dataset "$ds" --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      elf-r-b-baseline*) $PY -m tokid.extract --model elfr --elfr-weights baseline --dataset "$ds" \
                     --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      elf-r-b*)    $PY -m tokid.extract --model elfr --elfr-weights reg --dataset "$ds" --device "$DEVICE" \
                     ${cache[@]+"${cache[@]}"} ;;
      diffuseq-qqp*) $PY -m tokid.extract --model diffuseq --diffuseq-weights qqp --dataset "$ds" \
                     --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      t5-*)        $PY -m tokid.extract --model t5 --t5-name "google-t5/$model" --dataset "$ds" \
                     --device "$DEVICE" ${cache[@]+"${cache[@]}"} ;;
      *) echo "$ds runs t5-*, the trajectory models (elf-b-xsum*, elf-b-deen*, diffuseq-qqp, elf-r-b*) and cola-dlm-*, not $model"
         exit 1 ;;
    esac
  fi
  [ "$STAGE" = extract ] && return
  if [ ! -f "$feats" ]; then echo "missing $feats: run STAGE=extract first"; exit 1; fi
  if [ -f "$res/selection.json" ]; then
    echo "skip $res/selection.json"
  else
    $PY -m tokid.selection --features "$feats" --device "$DEVICE" --out "$res/selection.json" $SEL_EXTRA
  fi
  $PY -m tokid.plots --results "$res" --out "figures/${model}_${ds}${SFX}"
}

for ds in "${DATASETS[@]}"; do
  if [ "$STAGE" = compare ]; then   # share-time runs of the multidoc64 models, side by side
    runs=()
    for h in $MULTIDOC64_HEADS $ELF_R_HEADS; do runs+=("results/${h}_share-time_${ds}${SFX}"); done
    $PY -m tokid.plots --compare "${runs[@]}" --out "figures/compare_share-time_${ds}${SFX}"
    continue
  fi
  for model in $MODELS; do
    if [[ $ds == multidoc* ]]; then
      run_multidoc "$model" "$ds"
      continue
    fi
    feats=features/${model}_${ds}.pt
    if [ ! -f "$feats" ]; then
      case $model in
        elf-b*) $PY -m tokid.extract --model elf --variant "$model" --dataset "$ds" --device "$DEVICE" \
                   ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} --out "$feats" ;;
        t5-*)  $PY -m tokid.extract --model t5 --t5-name "google-t5/$model" --dataset "$ds" --device "$DEVICE" \
                   ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} --out "$feats" ;;
        *) echo "unknown model $model"; exit 1 ;;
      esac
    fi
    res=results/${model}_${ds}
    if [ "$ds" = docmix ]; then
      # How general is g_l: in-domain, leave-one-domain-out, unseen word types.
      run_exp "$feats" identity "$res/identity_token.json"              --target token
      run_exp "$feats" identity "$res/identity_token_domain.json"       --target token --split domain
      run_exp "$feats" identity "$res/identity_token_unseen-token.json" --target token --split unseen-token
      $PY -m tokid.plots --results "$res" --out "figures/${model}_${ds}"
      continue
    fi
    run_exp "$feats" identity      "$res/identity_token.json"   --target token   # Fig. 2a, 2b, 7, 8-10
    run_exp "$feats" hidden2hidden "$res/hidden2hidden.json"                     # App. B.4, Fig. 11
    run_exp "$feats" neighbours    "$res/neighbours_token.json" --target token   # App. B.5, Fig. 14-17
    if [[ $model == elf-b* ]]; then
      # Literal analogue of BERT's x_i: the rows entering ELF block 1.
      run_exp "$feats" identity "$res/identity_input.json" --target input
    fi
    $PY -m tokid.plots --results "$res" --out "figures/${model}_${ds}"
  done
  # Whenever both exist (also when each model ran in its own Slurm array task).
  for model in $MODELS; do
    [[ $model == elf-b* ]] || continue
    name=${model#elf-b}; name=${name/#-/_}   # "" for elf-b, else e.g. "_decoder_cfg3", "_de-en_t0"
    if [ -f "results/t5-small_${ds}/identity_token.json" ] && [ -f "results/${model}_${ds}/identity_token.json" ]; then
      $PY -m tokid.plots --pipeline "results/t5-small_${ds}" "results/${model}_${ds}" --out "figures/pipeline${name}_${ds}"
    fi
  done
done
echo "All done. Tables: figures/*/summary.md"
