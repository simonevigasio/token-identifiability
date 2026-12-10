"""Check out the official Cola DLM code (github.com/ByteDance-Seed/Cola-DLM) at a pinned commit.

The model code is imported from this checkout (tokid.cola); it is never modified. The
checkpoint itself comes from the Hugging Face Hub (tokid.prefetch --models cola-dlm).

    python scripts/prepare_cola.py
"""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/ByteDance-Seed/Cola-DLM.git"
REVISION = "7d1daeea1455a6cb9e23ddd4f06b8a2e59e63a8c"   # = tokid.cola.COLA_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=REPO, help="Git URL or local path of a Cola DLM clone.")
    parser.add_argument("--destination", type=Path, default=ROOT / ".deps/cola-dlm")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists():
        head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
        if head != REVISION:
            parser.error(f"{destination} is at {head}; expected {REVISION}. Remove it or choose another destination.")
        print(f"Already prepared: {destination} ({head})")
        return
    source = str(Path(args.source).resolve()) if Path(args.source).exists() else args.source
    subprocess.run(["git", "clone", "--no-checkout", source, str(destination)], check=True)
    subprocess.run(["git", "-C", str(destination), "checkout", "--detach", REVISION], check=True)
    if not (destination / "cola_dlm/modeling_cola_dit.py").is_file():
        raise SystemExit("Checkout does not contain cola_dlm/modeling_cola_dit.py; wrong repository?")
    print(f"Prepared {destination} at {REVISION}")


if __name__ == "__main__":
    main()
