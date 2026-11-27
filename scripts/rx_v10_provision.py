"""Provision and verify the pinned Apple Silicon foundation."""
import argparse
import json
from pathlib import Path

from revolution_x.research import file_sha256

DEFAULT = Path(__file__).resolve().parents[1] / "configs/v10/foundation-mlx.json"

def verify(directory, manifest):
    for name, item in manifest["files"].items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise ValueError(f"Foundation file does not match the manifest: {name}")
    return directory

def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--verify-local", type=Path)
    source.add_argument("--download-to", type=Path)
    args = parser.parse_args()
    manifest = json.loads(DEFAULT.read_text())
    if args.verify_local:
        directory = args.verify_local.resolve()
    else:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(repo_id=manifest["repo"], revision=manifest["revision"],
                          allow_patterns=list(manifest["files"]), local_dir=args.download_to, token=False))
    print(verify(directory, manifest), flush=True)

if __name__ == "__main__":
    main()
