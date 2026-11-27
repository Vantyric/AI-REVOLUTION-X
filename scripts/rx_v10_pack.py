"""Build local public-review packages from a sanitized Git tree and allowlisted evidence."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from zipfile import ZipFile

from revolution_x.research import file_sha256, read_jsonl, write_json
from rx_v10_public_history import DENY, audit
from rx_v09_registry import portable

def public_bytes(path):
    raw = path.read_bytes()
    if path.suffix == ".json":
        item = json.loads(raw)
        revised = portable(item)
        if revised != item:
            raw = (json.dumps(revised, ensure_ascii=False, indent=2) + "\n").encode()
    elif path.suffix == ".jsonl":
        items = read_jsonl(path)
        revised = portable(items)
        if revised != items:
            raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in revised).encode()
    if path.suffix in (".json", ".jsonl", ".md", ".log", ".txt") and DENY.search(raw):
        raise ValueError(f"Review private metadata in {path}")
    return raw

def pack(path, paths):
    assert not path.exists()
    records = []
    with tarfile.open(path, "x:gz") as archive:
        for source in sorted(set(paths)):
            if not source.is_file():
                raise FileNotFoundError(source)
            raw = public_bytes(source)
            info = tarfile.TarInfo("AI-REVOLUTION-X/" + str(source))
            info.mode = 0o644
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
            records.append({"name": str(source), "sha256": hashlib.sha256(raw).hexdigest(),
                            "bytes": len(raw), "original_sha256": file_sha256(source)})
    with tarfile.open(path) as archive:
        checked = set()
        for member in archive:
            raw = archive.extractfile(member).read()
            checked.add((member.name.removeprefix("AI-REVOLUTION-X/"), hashlib.sha256(raw).hexdigest()))
    if checked != {(row["name"], row["sha256"]) for row in records}:
        raise ValueError(f"Archive checksum verification failed: {path}")
    return records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-git", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    public = args.public_git.resolve()
    checked = audit(public)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "AI-REVOLUTION-X-v1.0rc1-source.tar.gz"
    subprocess.run(["git", f"--git-dir={public}", "archive", "--format=tar.gz",
                    "--prefix=AI-REVOLUTION-X/", f"--output={source}", "main"], check=True)
    with tarfile.open(source) as archive:
        source_members = [item.name for item in archive if item.isfile()]
    if any(re.search(r"/(?:confirmation|final_locked)\.json$", name) for name in source_members):
        raise ValueError("Sealed evaluation in source")
    weights = []
    evidence = [Path("NOTICE"), Path("THIRD_PARTY_NOTICES.md"), Path("LICENSE")]
    for approach in ("scratch", "scratch-copy", "scratch-boundary"):
        folder = Path("runtime/v10", approach)
        weights += sorted(folder.glob("*.pt"))
        evidence += sorted(folder.glob("*.json"))
    for arm in ("mean", "project"):
        folder = Path(f"runtime/adapters/v10-{arm}-1010")
        weights += sorted(folder.glob("*.safetensors")) + sorted(folder.glob("*.state.json"))
        evidence += [folder / name for name in ("adapter_config.json", "events.jsonl",
                     "experiment.json", "initial-adapter-sha256.json", "plan.json", "run-config.json")]
    weights += [Path("LICENSE"), Path("deploy/huggingface-model/LICENSE"), Path("MODEL_CARD.md")]
    evidence += sorted(Path("reports/v10").glob("*.json"))
    evidence += [Path("runtime/v10/data", n) for n in ("train.jsonl", "valid.jsonl", "manifest.json", "development.json", "validation.json")]
    evidence += sorted(Path("runtime/v10/retrieval-eval").glob("*.txt"))
    batch_data = Path("runtime/v10/batch-confirm-data.json")
    if batch_data.is_file():
        evidence.append(batch_data)
    evidence += [Path("runtime/v10/small-candidate.json")]
    weight_rows = pack(output / "AI-REVOLUTION-X-v1.0rc1-research-weights.tar.gz", weights)
    evidence_rows = pack(output / "AI-REVOLUTION-X-v1.0rc1-evidence.tar.gz", evidence)
    with ZipFile(args.wheel) as archive:
        assert all(not DENY.search(archive.read(name)) for name in archive.namelist() if not name.endswith("/"))
    shutil.copyfile(args.wheel, output / args.wheel.name)
    commit = subprocess.check_output(["git", f"--git-dir={public}", "rev-parse", "main"], text=True).strip()
    manifest = {"visibility": "local staging", "public_history_candidate_commit": commit,
                "audited_blobs": checked, "source_files": len(source_members),
                "artifacts": {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size}
                              for p in sorted(output.iterdir())},
                "research_weight_members": weight_rows, "evidence_members": evidence_rows,
                "approved_qwen_adapter": None, "sealed_language_model_splits_included": False}
    for record in manifest["artifacts"].values():
        if record["bytes"] >= 2 * 2**30:
            raise ValueError("Asset requires splitting below GitHub Release limit")
    write_json(output / "manifest.json", manifest)
    with (output / "SHA256SUMS").open("x") as digest:
        for path in sorted(output.iterdir()):
            if path.name != "SHA256SUMS":
                digest.write(f"{file_sha256(path)}  {path.name}\n")
    print(len(source_members), "source files,", len(weight_rows), "weight files,", len(evidence_rows), "evidence files")

if __name__ == "__main__":
    main()
