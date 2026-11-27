"""Create and audit a separate Git history for release, excluding private research."""
import argparse
import json
from pathlib import Path
import re
import subprocess

EXCLUDE = ("reports", "artifacts", "runtime", "data/lora_v061_confirmation.json",
           "docs/v08_directive_ar.md", "docs/v09_directive_ar.md", "docs/v10_directive_ar.md")
HELDOUT_GLOBS = ("data/**/test*", "data/**/heldout*")
LOCAL_PATH = re.compile(rb"/(?:Users|home)/[A-Za-z0-9._-]+/")
DENY = re.compile(rb"/(?:Users|home)/[A-Za-z0-9._-]+/|gh[pousr]_[A-Za-z0-9]{30,}|"
                  rb"github_pat_[A-Za-z0-9_]{25,}|sk-[A-Za-z0-9_-]{32,}|"
                  rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")

def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd)

def audit(root):
    inventory = git("rev-list", "--objects", "--all", cwd=root).decode().splitlines()
    checked = 0
    scanner = subprocess.Popen(["git", "cat-file", "--batch"], cwd=root,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for line in inventory:
            digest, _, name = line.partition(" ")
            scanner.stdin.write((digest + "\n").encode())
            scanner.stdin.flush()
            header = scanner.stdout.readline().split()
            if len(header) != 3:
                raise ValueError("Unexpected git object header")
            size = int(header[2])
            payload = scanner.stdout.read(size)
            assert scanner.stdout.read(1) == b"\n"
            if header[1] in (b"blob", b"commit", b"tag") and DENY.search(payload):
                raise ValueError(f"Sensitive pattern present in public object {digest}")
            if header[1] == b"blob":
                if name.startswith(("reports/", "runtime/", "artifacts/")) or re.search(r"confirmation|final_locked", name, re.I) or re.match(r"data/.*/(?:test|heldout)", name):
                    raise ValueError(f"Private path in public history: {name}")
                checked += 1
    finally:
        scanner.stdin.close()
        scanner.wait()
    if scanner.returncode:
        raise subprocess.CalledProcessError(scanner.returncode, scanner.args)
    return checked

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    map_path = root / "original-marks.json"
    marks_file = root / "public-marks"
    bare = root / "public.git"
    git("init", "--bare", "--initial-branch=main", str(bare))
    branch = "refs/heads/main"
    refs = [branch]
    exporter = subprocess.Popen(
        ["git", "fast-export", "--use-done-feature", "--show-original-ids", *refs, "--", ".",
         *(f":(exclude){name}" for name in EXCLUDE),
         *(f":(glob,exclude){pattern}" for pattern in HELDOUT_GLOBS)], stdout=subprocess.PIPE)
    importer = subprocess.Popen(["git", "fast-import", "--quiet", f"--export-marks={marks_file}"],
                                cwd=bare, stdin=subprocess.PIPE)
    marks = {}
    current_mark = None
    try:
        while line := exporter.stdout.readline():
            if line.startswith(b"mark "):
                current_mark = line.split()[1].decode()
            if line.startswith(b"original-oid "):
                if current_mark:
                    marks[current_mark] = line.split()[1].decode()
                continue
            if line.startswith((b"author ", b"committer ", b"tagger ")):
                role, _ = line.split(b" ", 1)
                _, stamp = line.rsplit(b"> ", 1)
                line = role + b" REVOLUTION-X Research <research@users.noreply.github.com> " + stamp
            if line.startswith(b"data "):
                length = int(line.split()[1])
                payload = exporter.stdout.read(length)
                if b"\0" not in payload:
                    payload = LOCAL_PATH.sub(b"<local>/", payload)
                importer.stdin.write(f"data {len(payload)}\n".encode())
                importer.stdin.write(payload)
            else:
                importer.stdin.write(line)
    finally:
        importer.stdin.close()
        exporter.stdout.close()
        importer.wait()
        exporter.wait()
    if exporter.returncode or importer.returncode:
        raise RuntimeError(f"History recreation failed: {exporter.returncode}/{importer.returncode}")
    checked = audit(bare)
    public_map = {}
    for row in marks_file.read_text().splitlines():
        mark, public_id = row.split()
        if mark in marks:
            public_map[marks[mark]] = public_id
    tip = git("rev-parse", branch, cwd=bare).decode().strip()
    map_path.write_text(json.dumps({"public_head": tip, "audited_blobs": checked, "original_to_public": public_map},
                                   indent=2) + "\n")
    commits = git("rev-list", "--count", branch, cwd=bare).decode().strip()
    print("Sanitized", commits, "commits and audited", checked, "unique blobs. Head", tip)

if __name__ == "__main__":
    main()
