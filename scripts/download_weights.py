"""Fetch project checkpoints and verify all local assets before use."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT / "weights.json").read_text())
UPSTREAM = {
    "SuperPoint": "external/LightGlue/weights/superpoint_v1.pth",
}


def digest(path):
    h = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def valid(path, info):
    return path.is_file() and path.stat().st_size == info["size"] and digest(path) == info["sha256"]


def verify(folder):
    errors = [name for name, info in ASSETS.items() if not valid(folder / name, info)]
    if errors:
        raise ValueError(f"Missing or incorrect files in {folder}: {', '.join(errors)}. See README.md.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("PANOGS_WEIGHTS_REPO"))
    parser.add_argument("--source", type=Path, help="Local copy of the model repository")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT / "weights"
    if not args.check:
        target.mkdir(exist_ok=True)
        for name, info in ASSETS.items():
            path = target / name
            if path.exists():
                if not valid(path, info):
                    parser.error(f"Refusing to overwrite {path}. Inspect the checksum first.")
                continue
            if info["source"] in UPSTREAM:
                source = ROOT / UPSTREAM[info["source"]]
                if not source.is_file():
                    print(f"Provide {name} from {info['source']} as described in README.md.")
                    continue
            elif info["source"] == "SphereGlue":
                from huggingface_hub import hf_hub_download

                source = Path(hf_hub_download(
                    repo_id="vismatch/superpoint-sphereglue",
                    filename="model.safetensors",
                    revision="8cf82a6b7c13871595a938bdcbb761fbc8756ff3",
                ))
            elif args.source:
                source = args.source / name
            elif args.repo:
                from huggingface_hub import hf_hub_download

                source = Path(hf_hub_download(repo_id=args.repo, filename=name))
            else:
                parser.error("Specify --repo OWNER/REPOSITORY or --source DIRECTORY.")
            with tempfile.TemporaryDirectory(dir=target) as work:
                temp = Path(work) / name
                copyfile(source, temp)
                if not valid(temp, info):
                    parser.error(f"Checksum mismatch for {source}")
                os.link(temp, path)
    verify(target)
    print("Verified all weights.")


if __name__ == "__main__":
    main()
