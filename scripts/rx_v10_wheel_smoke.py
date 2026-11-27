"""Test installed-wheel files, genuine loopback HTTP and local MLX."""
import argparse
import fcntl
import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen
from wsgiref.simple_server import make_server
from zipfile import ZipFile

import revolution_x
from revolution_x.research import file_sha256, write_json
from revolution_x.serving import from_environment

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    installed = Path(revolution_x.__file__).resolve().parent
    assert "site-packages" in installed.parts
    files = []
    with ZipFile(args.wheel) as archive:
        for name in archive.namelist():
            if name.startswith("revolution_x/") and not name.endswith("/"):
                expected = archive.read(name)
                relative = name.removeprefix("revolution_x/")
                assert (installed / relative).read_bytes() == expected == (Path("src") / name).read_bytes()
                files.append(relative)
    app = from_environment()
    with make_server("127.0.0.1", 0, app) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        root = f"http://127.0.0.1:{server.server_port}"
        def call(route, body=None):
            request = Request(root+route, data=json.dumps(body).encode() if body else None,
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=60) as response:
                return response.read()
        try:
            health = json.loads(call("/healthz"))
            assert health["version"] == revolution_x.__version__ and health["documents"]
            assert b"documents-option" in call("/")
            assert b"use_documents" in call("/app.js")
            answer = json.loads(call("/v1/answer", {"prompt": "What is the inventory key for project Cedar?",
                                                     "use_documents": True}))
            assert answer["source"] == "model-documents" and answer["passages"][0]["file"] == "case-00.txt"
            assert "VX-" in answer["answer"]
            calculator = json.loads(call("/v1/answer", {"prompt": "21 * 4", "use_tools": True}))
            assert calculator["answer"] == "84" and calculator["source"] == "verified-arithmetic-tool"
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    write_json(args.output, {"wheel_sha256": file_sha256(args.wheel), "files_verified": files,
        "package_version": revolution_x.__version__, "health": health, "documents": answer,
        "calculator": calculator, "server_closed": True})
    print("Installed wheel and loopback MLX passed", len(files), "matched files")

if __name__ == "__main__":
    with Path("runtime/v08/metal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
