"""Check out the official DiffuSeq code at a pinned commit and download its QQP checkpoint.

The model and sampling code is imported from this checkout (tokid.diffuseq); it is never
modified. The checkpoint is on Google Drive only (README of the repository), so it is
fetched with gdown and verified by SHA-256. Needs internet: run it on the front-end node.

    python scripts/prepare_diffuseq.py
"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokid.diffuseq import (DEFAULT_DIFFUSEQ_CHECKPOINTS, DEFAULT_DIFFUSEQ_SOURCE, DIFFUSEQ_CHECKPOINTS,  # noqa: E402
                            DIFFUSEQ_REPO, DIFFUSEQ_REVISION, fetch_checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DIFFUSEQ_REPO, help="Git URL or local path of a DiffuSeq clone.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DIFFUSEQ_SOURCE)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_DIFFUSEQ_CHECKPOINTS)
    parser.add_argument("--weights", nargs="+", default=["qqp"], choices=sorted(DIFFUSEQ_CHECKPOINTS))
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
        if head != DIFFUSEQ_REVISION:
            parser.error(f"{destination} is at {head}; expected {DIFFUSEQ_REVISION}. Remove it or choose another "
                         "destination.")
        print(f"Already prepared: {destination} ({head})")
    else:
        source = str(Path(args.source).resolve()) if Path(args.source).exists() else args.source
        subprocess.run(["git", "clone", "--no-checkout", source, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", DIFFUSEQ_REVISION], check=True)
        if not (destination / "diffuseq/transformer_model.py").is_file():
            raise SystemExit("Checkout does not contain diffuseq/transformer_model.py; wrong repository?")
        print(f"Prepared {destination} at {DIFFUSEQ_REVISION}")
    for name in args.weights:
        print(f"Checkpoint {name}: {fetch_checkpoint(name, args.checkpoints)}")


if __name__ == "__main__":
    main()
