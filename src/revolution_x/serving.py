"""Local-first inference and a small WSGI chat API with an optional arithmetic tool."""
import argparse
from collections import deque
import math
import hmac
import json
import logging
import os
import threading
from importlib.resources import files
from pathlib import Path
from time import monotonic, perf_counter
from wsgiref.simple_server import make_server

from . import __version__
from .approved_adapter import verified_adapter
from .llm import DEFAULT_SYSTEM, LocalModel
from .tool_schema import arithmetic_call, execute as execute_tool
from .retrieval import DocumentIndex, retrieval_prompt

MAX_BODY = 16384
MAX_PROMPT = 4000
MAX_INPUT_TOKENS = 2048


class TransformersBackend:
    """Greedy generation from a provisioned local Transformers snapshot."""
    def __init__(self, path, output_tokens):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if os.getenv("RX_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this deployment")
        self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype="auto"
        ).to(self.device_name).eval()
        self.output_tokens = output_tokens

    def __call__(self, prompt):
        messages = [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                  return_dict=False, return_tensors="pt").to(self.model.device)
        limit = getattr(self.model.config, "max_position_embeddings", MAX_INPUT_TOKENS + self.output_tokens)
        if ids.shape[1] > min(MAX_INPUT_TOKENS, limit - self.output_tokens):
            raise ValueError("Prompt exceeds model context budget")
        with self.torch.inference_mode():
            result = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                         max_new_tokens=self.output_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(result[0, ids.shape[1]:], skip_special_tokens=True).strip()


def load_backend(name, path, output_tokens, adapter_manifest=None):
    if adapter_manifest and name != 'mlx':
        raise ValueError('Approved adapter loading requires the MLX backend')
    if name == "tools":
        return None
    if not path or not Path(path).is_dir():
        raise ValueError("Supply a local model snapshot directory")
    if name == "transformers":
        return TransformersBackend(path, output_tokens)
    if name != "mlx":
        raise ValueError("Unknown inference backend")
    if adapter_manifest:
        with verified_adapter(adapter_manifest, path) as directory:
            model = LocalModel(model_id=path, max_tokens=output_tokens, adapter_path=directory)
    else:
        model = LocalModel(model_id=path, max_tokens=output_tokens)

    def answer(prompt):
        turns = [{"role": "system", "content": model.system_prompt}, {"role": "user", "content": prompt}]
        ids = model.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=True, return_dict=False)
        if len(ids) > MAX_INPUT_TOKENS:
            raise ValueError("Prompt exceeds model context budget")
        return model.answer(prompt).text
    return answer


def application(backend, inference, token=None, *, max_requests_per_minute=60, clock=monotonic, documents=None):
    if type(max_requests_per_minute) is not int or not 1 <= max_requests_per_minute <= 600:
        raise ValueError('Request limit must be between 1 and 600 per minute')
    lock = threading.Lock()
    rate_lock = threading.Lock()
    recent_requests = deque()

    def app(env, start):
        def respond(status, payload, mime="application/json; charset=utf-8", extra_headers=()):
            body = json.dumps(payload, ensure_ascii=False).encode() if isinstance(payload, dict) else payload
            start(status, [("Content-Type", mime), ("Content-Length", str(len(body))),
                           ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                           ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")] + list(extra_headers))
            return [body]

        path, method = env.get("PATH_INFO", "/"), env["REQUEST_METHOD"]
        if method == "GET" and path == "/healthz":
            health = {"status": "ready", "backend": backend, "version": __version__}
            if documents is not None and inference is not None:
                health["documents"] = True
            return respond("200 OK", health)
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                  "/app.css": ("app.css", "text/css")}
        if method == "GET" and path in assets:
            name, mime = assets[path]
            return respond("200 OK", files("revolution_x").joinpath("web", name).read_bytes(), mime+"; charset=utf-8")
        if path != "/v1/answer":
            return respond("404 Not Found", {"error": "Unknown endpoint"})
        if method != "POST":
            return respond("405 Method Not Allowed", {"error": "POST required"})
        if token and not hmac.compare_digest(env.get("HTTP_AUTHORIZATION", "").encode(), ("Bearer "+token).encode()):
            return respond("401 Unauthorized", {"error": "Bearer token required"})
        if env.get("CONTENT_TYPE", "").split(";")[0].lower() != "application/json":
            return respond("415 Unsupported Media Type", {"error": "application/json required"})
        try:
            size = int(env.get("CONTENT_LENGTH") or 0)
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BODY:
            return respond("413 Payload Too Large", {"error": "Body must be 1 to 16384 bytes"})
        try:
            data = json.loads(env["wsgi.input"].read(size))
        except (ValueError, RecursionError):
            return respond("400 Bad Request", {"error": "Invalid JSON"})
        if not isinstance(data, dict) or set(data) - {"prompt", "use_tools", "use_documents"}:
            return respond("400 Bad Request", {"error": "Expected prompt and optional tool or document flag"})
        prompt, use_tools = data.get("prompt"), data.get("use_tools", False)
        use_documents = data.get("use_documents", False)
        if type(use_documents) is not bool or (use_documents and use_tools):
            return respond("400 Bad Request", {"error": "Choose either tools or documents for this request"})
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT or type(use_tools) is not bool:
            return respond("400 Bad Request", {"error": "Expected 1–4000 characters and a boolean tool flag"})
        try:
            prompt.encode("utf-8")
        except UnicodeError:
            return respond("400 Bad Request", {"error": "Invalid Unicode text"})
        with rate_lock:
            now = clock()
            while recent_requests and recent_requests[0] <= now - 60:
                recent_requests.popleft()
            if len(recent_requests) >= max_requests_per_minute:
                retry_after = max(1, math.ceil(60 - (now - recent_requests[0])))
                return respond('429 Too Many Requests', {'error': 'Request rate exceeded'},
                               extra_headers=[('Retry-After', str(retry_after))])
            recent_requests.append(now)
        start_time = perf_counter()
        passages = []
        if use_documents:
            if documents is None or inference is None:
                return respond("422 Unprocessable Entity", {"error": "Document retrieval is disabled"})
            if len(prompt) > 1200:
                return respond("400 Bad Request", {"error": "Document question exceeds 1200 characters"})
            passages = documents.find(prompt)
            if not passages:
                return respond("422 Unprocessable Entity", {"error": "No matching document passages"})
            prompt = retrieval_prompt(prompt, passages)
        call = arithmetic_call(prompt) if use_tools else None
        text = None
        if call is not None:
            try:
                text = execute_tool(call)['result']
            except ValueError:
                text = None
        source = "verified-arithmetic-tool"
        if text is None:
            if inference is None:
                return respond("422 Unprocessable Entity", {"error": "No model configured for this request"})
            if not lock.acquire(blocking=False):
                return respond("503 Service Unavailable", {"error": "Model busy"})
            try:
                text = inference(prompt)
                if not isinstance(text, str):
                    raise TypeError('Model output must be text')
                if any(tag in text for tag in ('<tool_call', '<|tool_call|>', '<tool_response')):
                    text = inference('Reply in plain text without tool tags. Answer this request.\n' + prompt)
                    if not isinstance(text, str) or any(tag in text for tag in ('<tool_call', '<|tool_call|>', '<tool_response')):
                        return respond('502 Bad Gateway', {'error': 'Invalid model output format'})
                    source = 'model-format-retry'
            except ValueError:
                return respond("400 Bad Request", {"error": "Invalid model input"})
            except Exception as error:
                logging.getLogger(__name__).error("Inference failed (%s)", type(error).__name__)
                return respond("500 Internal Server Error", {"error": "Inference failed"})
            finally:
                lock.release()
            if source != "model-format-retry":
                source = "model"
        result = {"answer": text, "source": source, "backend": backend,
                  "seconds": round(perf_counter()-start_time, 6)}
        if passages:
            result["source"] = "model-documents" if source == "model" else "model-documents-format-retry"
            result["passages"] = [{"number": i, "file": p.filename, "part": p.part}
                                  for i, p in enumerate(passages, 1)]
        return respond("200 OK", result)
    return app


def from_environment():
    backend = os.getenv("RX_BACKEND", "tools")
    output_tokens = int(os.getenv("RX_OUTPUT_TOKENS", "160"))
    if not 1 <= output_tokens <= 2048:
        raise ValueError("RX_OUTPUT_TOKENS must be 1 to 2048")
    manifest = os.getenv("RX_APPROVED_ADAPTER_MANIFEST")
    inference = load_backend(backend, os.getenv("RX_MODEL"), output_tokens, manifest)
    request_limit = int(os.getenv("RX_MAX_REQUESTS_PER_MINUTE", "60"))
    directory = os.getenv("RX_DOCUMENT_DIR")
    documents = DocumentIndex.from_directory(directory) if directory else None
    return application(backend, inference, os.getenv("RX_API_TOKEN"),
                       max_requests_per_minute=request_limit, documents=documents)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve REVOLUTION-X on the loopback interface")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    with make_server("127.0.0.1", args.port, from_environment()) as http:
        print(f"REVOLUTION-X ready at http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
