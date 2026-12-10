"""Check out the official ELF-R (ELF-REG) code (github.com/lizeyu090312/scaling_dLM) at a pinned commit.

The model code is imported from this checkout (tokid.elfr); it is never modified. The
checkpoint itself comes from the Hugging Face Hub (tokid.prefetch --models elf-r-b).

    python scripts/prepare_elfr.py
"""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/lizeyu090312/scaling_dLM.git"
REVISION = "cbb0200861999a5c7d3f098243be9c362ae7c108"   # = tokid.elfr.ELFR_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=REPO, help="Git URL or local path of an ELF-REG clone.")
    parser.add_argument("--destination", type=Path, default=ROOT / ".deps/elf-reg")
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
    if not (destination / "src/modules/model.py").is_file():
        raise SystemExit("Checkout does not contain src/modules/model.py; wrong repository?")
    print(f"Prepared {destination} at {REVISION}")


if __name__ == "__main__":
    main()
