"""Download every model and dataset into the Hugging Face cache (run once, with internet).

Afterwards the jobs can run with HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1, so compute
nodes never need network access.

    python -m tokid.prefetch --models t5-small t5-base elf-b elf-b-de-en elf-b-xsum elf-b-deen-bert diffuseq-qqp \
        --datasets mrpc cola mnli wmt14 docmix multidoc multidoc64

elf-b-deen-bert: BERT-small (google/bert_uncased_L-4_H-512_A-8) + the De-En checkpoint.
cola-dlm: Cola DLM checkpoint (~9 GB) + OLMo tokenizer; needs scripts/prepare_cola.py (code).
elf-r-b: both ELF-R GSM8K checkpoints (REPA+REG and baseline, ~7.7 GB) + Qwen3-0.6B-Base and the
Qwen3 tokenizer; needs scripts/prepare_elfr.py (code) and transformers >= 4.51.
diffuseq-qqp: only checks the files of scripts/prepare_diffuseq.py (Google Drive download) and
loads the bert-base-uncased tokenizer; run that script first.
"""

import argparse
from pathlib import Path

from tokid.data import DATASET_NAMES, load_texts
from tokid.models import DEFAULT_ELF_SOURCE, ELF_WEIGHTS, ELFObservation, load_elf, load_t5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    models = ["t5-small", "t5-base", "elf-b", "elf-b-de-en", "elf-b-xsum", "elf-b-deen-bert", "diffuseq-qqp", "cola-dlm",
              "elf-r-b"]
    p.add_argument("--models", nargs="+", default=models, choices=models)
    p.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=DATASET_NAMES)
    p.add_argument("--elf-source", type=Path, default=DEFAULT_ELF_SOURCE)
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)

    for name in args.datasets:
        texts = load_texts(name, cache_dir=args.cache_dir)
        print(f"[prefetch] dataset {name}: {len(texts)} examples")
    for model in args.models:
        if model == "cola-dlm":
            from tokid.cola import load_cola
            from tokid.data import load_multidoc

            _, tok, meta = load_cola(cache_dir=args.cache_dir)
            if "multidoc64" in args.datasets:
                load_multidoc("multidoc64", tok, args.cache_dir)
            print(f"[prefetch] {meta['model']} @ {meta['revision']}")
            continue
        if model == "elf-r-b":
            from tokid.data import load_multidoc
            from tokid.elfr import ELFR_WEIGHTS, load_elfr

            for weights in ELFR_WEIGHTS:
                _, tok, meta = load_elfr(weights, cache_dir=args.cache_dir)
                print(f"[prefetch] {meta['model']}: {meta['checkpoint']} (epoch {meta['checkpoint_epoch']}) "
                      f"+ {meta['encoder']}")
            if "multidoc64" in args.datasets:
                load_multidoc("multidoc64", tok, args.cache_dir)
            continue
        if model == "diffuseq-qqp":
            from tokid.diffuseq import load_diffuseq

            _, _, meta = load_diffuseq("qqp", cache_dir=args.cache_dir)
            print(f"[prefetch] {meta['model']}: {meta['checkpoint']}")
            continue
        if model.startswith("elf-b"):
            weights = "owt" if model == "elf-b" else model.removeprefix("elf-b-")
            # The XSum loader only accepts observations that occur in sampling (not the
            # denoiser at t = 1); the decoder step is one of them. Only downloads matter here.
            obs = ELFObservation(mode="decoder") if ELF_WEIGHTS[weights].get("trajectory") else ELFObservation()
            _, _, meta = load_elf(args.elf_source, obs, cache_dir=args.cache_dir, weights=weights)
            print(f"[prefetch] {meta['model']} checkpoint step {meta['checkpoint_step']} + {meta['encoder']}")
        else:
            _, _, meta = load_t5(f"google-t5/{model}", cache_dir=args.cache_dir)
            print(f"[prefetch] {meta['model']} @ {meta['revision']}")
    print("[prefetch] done")


if __name__ == "__main__":
    main()
