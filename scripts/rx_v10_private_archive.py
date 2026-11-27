"""Stage encrypted exact-byte research recovery archives for the owner."""
import argparse
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from revolution_x.research import file_sha256, write_json

SECRET = re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{25,}|"
                    rb"sk-[A-Za-z0-9_-]{32,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
STATE_ENDINGS = {".safetensors", ".pt", ".pth", ".ckpt", ".npz"}
RESEARCH_ENDINGS = {".json", ".jsonl", ".txt", ".log", ".md", ".csv", ".model", ".gz"}
EXCLUDED = {"wheel", "wheel-review", "wheel-final", "restoration-check", "hf-candidates",
            "portable-compat-packages", "matplotlib", "__pycache__", "history-audit",
            "history-audit-v2", "peft-integration-fixture", ".git", ".venv"}

def eligible(folder, endings):
    if not folder.exists():
        return
    for path in folder.rglob("*"):
        relative = path.relative_to(folder)
        if path.is_file() and not path.is_symlink() and not any(part in EXCLUDED or part.startswith(".")
                                                               for part in relative.parts):
            if path.suffix in endings or path.name in {"LICENSE", "SHA256SUMS"}:
                yield path

def crypto(*args):
    subprocess.run(["openssl", *[str(value) for value in args]], check=True, capture_output=True)

def write_archive(name, output, pairs, identity):
    pem = identity / "recovery-key.pem"
    cert = identity / "recovery-cert.pem"
    files = []
    with tempfile.TemporaryDirectory(prefix="rx-v10-recovery-", dir=output.parent) as scratch:
        scratch = Path(scratch)
        plain = scratch / f"{name}.tar.gz"
        with tarfile.open(plain, "x:gz", compresslevel=1) as tar:
            for path, archive_name in pairs:
                if path.suffix in {".json",".jsonl",".log",".txt",".md",".csv"} and SECRET.search(path.read_bytes()):
                    raise ValueError(f"Review secret pattern in {archive_name}")
                files.append({"name": archive_name, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
                tar.add(path, arcname=archive_name, recursive=False)
        encrypted = output / f"{name}.tar.gz.cms"
        crypto("cms", "-encrypt", "-aes-256-gcm", "-binary", "-stream", "-outform", "DER",
               "-in", plain, "-out", encrypted, cert)
        restored = scratch / "roundtrip.tar.gz"
        crypto("cms", "-decrypt", "-binary", "-inform", "DER",
               "-in", encrypted, "-recip", cert, "-inkey", pem, "-out", restored)
        if file_sha256(plain) != file_sha256(restored):
            raise ValueError(f"Decryption round trip failed for {name}")
        encrypted.chmod(0o600)
        if encrypted.stat().st_size >= 2 * 2**30:
            raise ValueError(f"Split {name} below the Release asset limit")
    print(name, len(files), encrypted.stat().st_size, "verified ciphertext bytes", flush=True)
    return {"archive": encrypted.name, "sha256": file_sha256(encrypted),
            "bytes": encrypted.stat().st_size, "verified_decrypt_roundtrip": True, "files": files}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    identity = args.identity.resolve()
    repo = Path.cwd().resolve()
    if identity.is_relative_to(repo) or identity.is_relative_to(output) or output.is_relative_to(identity):
        raise ValueError("Recovery keys need a separate private directory outside the original repo and upload workspace")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    identity.mkdir(parents=True, exist_ok=False, mode=0o700)
    crypto("req","-x509","-nodes","-newkey","rsa:3072","-subj","/CN=REVOLUTION-X Research Archive",
           "-days","3650","-keyout",identity/"recovery-key.pem","-out",identity/"recovery-cert.pem")
    (identity/"recovery-key.pem").chmod(0o600)
    runtime = Path("runtime")
    subfolders = [p for p in sorted(runtime.iterdir()) if p.is_dir() and
                 (p.name.startswith(("v07", "v08", "v09", "v10")) or p.name == "adapters")]
    states = sorted(set(itertools.chain(runtime.glob("*.pt"), *(eligible(p, STATE_ENDINGS) for p in subfolders))))
    data = sorted(set(itertools.chain(eligible(Path("data"), RESEARCH_ENDINGS),
                 eligible(Path("reports"), RESEARCH_ENDINGS), *(eligible(p, RESEARCH_ENDINGS) for p in subfolders),
                 runtime.glob("v07-model-snapshots.json"))))
    def names(paths):
        return [(path, "AI-REVOLUTION-X/" + str(path)) for path in paths]
    with tempfile.TemporaryDirectory(prefix="rx-v10-history-", dir=output.parent) as temp:
        git_bundle = Path(temp) / "original-history.bundle"
        subprocess.run(["git", "bundle", "create", str(git_bundle), "--all"], check=True, capture_output=True)
        subprocess.run(["git", "bundle", "verify", str(git_bundle)], check=True, capture_output=True)
        history = [(git_bundle,"AI-REVOLUTION-X/original-history.bundle")]
        history += names(sorted(Path("artifacts").glob("revolution_x_scratch_cpu_demo_v0.1.pt")))
        old_packages = sorted(Path("artifacts").glob("v0*/**/*"))
        old_packages = [p for p in old_packages if p.is_file() and p.suffix in {".whl", ".gz", ".bundle", ".json"}]
        records = [write_archive("private-history", output, history, identity),
                   write_archive("private-weights-and-states", output, names(states), identity),
                   write_archive("private-research-data-and-reports", output, names(data), identity)]
        if old_packages:
            records.append(write_archive("private-historical-release-assets", output, names(old_packages), identity))
    shutil.copyfile(identity/"recovery-cert.pem", output/"recovery-cert.pem")
    payload = {"encrypted": "OpenSSL CMS AES-256-GCM with RSA-3072 recipient",
               "archives": records, "private_key_in_output": False,
               "limits": "Base checkpoints are upstream downloads. This archive covers the inventoried original repository, not sibling project copies or environments."}
    write_json(output/"manifest-local.json", payload)
    upload = {k: v for k,v in payload.items() if k != "archives"} | {
        "archives": [{k: v for k,v in item.items() if k != "files"} for item in records]}
    write_json(output/"manifest.json", upload)
    print("Encrypted recovery set verified. Keep recovery-key.pem separately.", flush=True)

if __name__ == "__main__":
    main()
