"""Loopback-only interface to the RX Genesis Prime v1.6 experiments."""
import sys
import gc
import secrets
import hmac
import json
import os
from pathlib import Path
import queue
import re
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "scripts" / "prime_ui"
PORT = 8742
BUILD = "RX-GENESIS-PRIME-1.6-local"
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
REG = "f69e937b0b194b42bba91e600663dd59a53a2e40e9e09bbb5f19e16c73e2f197"
CAP = 768
NINE = sys.argv[1:] == ["--reference-9"]
QNAME = "Qwen3.5-9B-4bit" if NINE else "Qwen3-4B-Instruct-2507-4bit"
from rx_v16_live import GEN, LocalPrime
RULE = (f"You are the local language model of REVOLUTION-X, based on {QNAME}. "
        "Answer in the user's language, use natural Iraqi Arabic if the user writes in Iraqi Arabic. "
        "Be accurate and concise. Write code in fenced blocks. Do not invent tools, live data, "
        "training or execution. You only produce text.")
MODES = ("base", "hybrid", "independent", "tools")
LABS = ("inventory", "archive", "trial", "parallel", "read", "learn", "paths", "ring")
CLOCK = time.perf_counter


class RequestProblem(Exception):
    pass


def require(test, reason):
    if not test:
        raise RequestProblem(reason)


def validate(data):
    require(type(data) is dict, "طلب غير صالح")
    require(not set(data).difference({"mode","action","text","confirm","history"}), "حقول إضافية")
    mode = data.get("mode")
    action = data.get("action", "chat")
    require(mode in MODES and action in ("chat", *LABS), "اختر وضعاً متاحاً")
    text = data.get("text")
    require(isinstance(text, str) and 0 < len(text.strip()) <= 6000,
            "اكتب طلباً من 1 إلى 6000 حرف")
    require(not any(0xD800 <= ord(c) <= 0xDFFF for c in text), "ترميز النص غير صالح")
    if action in ("trial", "inventory"):
        require(data.get("confirm") is True, "يحتاج المرشح إلى موافقة مستقلة")
    if action == "learn":
        require(data.get("confirm") is True and text in ("twice","near","product","hinge"),
                "تتطلب دورة التعلّم تأكيداً من المختبر")
    history = data.get("history", [])
    require(type(history) is list and len(history) <= 4 and not len(history) % 2,
            "تعذّر قراءة سياق المحادثة")
    for i, msg in enumerate(history):
        require(type(msg) is dict and msg.get("role") == ("user", "assistant")[i % 2]
                and type(msg.get("content")) is str and len(msg["content"]) <= 6000 and not any(0xD800 <= ord(c) <= 0xDFFF for c in msg["content"]),
                "تعذّر قراءة سياق المحادثة")
    return dict(mode=mode, action=action, text=text.strip(),
                history=[dict(role=x["role"], content=x["content"]) for x in history])


def repetitive(tokens):
    # Stop a degenerate decode, including a repeated phrase. Do not rewrite the answer.
    for size, count in ((1, 10), (2, 8), (3, 7), (4, 6), (5, 6), (6, 6), (8, 5), (12, 5), (16, 5)):
        if len(tokens) >= size * count and tokens[-size:] * count == tokens[-size*count:]:
            return True
    return False


def verify_install():
    from rx_v14_common import P, read, sha
    path = P / "HANDOVER/RX-EXPERIMENT-REGISTRY.json"
    if sha(path) != REG:
        raise RuntimeError("Unexpected research registry")
    baseline = read(path)
    files = baseline["files"]
    for p in [P / s for s in ("student.json", "parents.json", "arena/gate.json",
                              "gen-compact-48-2203/1200.pt", "evolve-2321/parent.pt",
                              "anchor-latent-2609/512.pt")]:
        if sha(p) != files[str(p)]:
            raise RuntimeError("Model or gate verification failed")
    for f in ("core", "runtime", "cycle", "power", "genesis", "local", "witness", "evolve", "anchor", "span"):
        name = f"scripts/rx_v14_{f}.py"
        if sha(name) != files[name]:
            raise RuntimeError("Research code has changed")
    if sha("runtime/v15/gate/result.json") != "56b1a2369304841c7fd9b536f0739a8db934d24a359e8cbd8ffc82abbe20b617":
        raise RuntimeError("Missing routing calibration")
    for path,digest in (("scripts/rx_v15_core.py","6615fc6dd473ef31e5df0cfc831f5e2fe8bd00402e34b6da53c96fd767534b65"),
                        ("scripts/rx_v15_skills.py","21572eb92701597ac6e107771452d72d60fd8e9661bf20da0129c6cac36ae193")):
        if sha(path)!=digest:
            raise RuntimeError("Local component changed")
    return baseline


def check_qwen(reg):
    from rx_v14_common import read, sha
    if NINE:
        manifest = "configs/v15/reference-nine.json"
        index = "runtime/v11/screen/reference-9.json"
        if (sha(manifest) != "8f09486c10c06756960920cb9b9a41fe515d52306b8f5f6ea3ebdb26414ed627"
                or sha(index) != "84830d9ef2ba29adfe170fb58f1a5cedc0a4e2ece3390e9d064b9de3d9d583e3"
                or sha("scripts/rx_v15_reference.py") != "ec214e6f8b38c0381b2bf111b05fb2f0587a196341cfd296bd2e82bf39ac239c"):
            raise RuntimeError("Reference file list changed")
        home = Path(read(index)["path"])
        if {p.name:sha(p) for p in home.iterdir() if p.is_file()} != read(manifest):
            raise RuntimeError("Reference mismatch")
        return
    home = Path(read("runtime/v11/model-paths.json")["base"])
    cfg = reg["foundation"]
    if not home.is_dir() or home.name != cfg["revision"] or read("configs/v10/foundation-mlx.json") != cfg:
        raise RuntimeError("Expected foundation unavailable")
    for name, entry in cfg["files"].items():
        if sha(home / name) != entry["sha256"]:
            raise RuntimeError("Foundation digest mismatch")
    if {p.name for p in home.glob("*.safetensors")} != {"model.safetensors"}:
        raise RuntimeError("Unexpected weights")


def tool(action, text, bot, session):
    from rx_v14_core import choose, extract, safe_calc, ten
    table = str.maketrans("٠١٢٣٤٥٦٧٨٩×÷−", "0123456789*/-")
    text = text.translate(table)
    if action == "learn":
        require(not bot.used, "اكتملت دورة التعلّم المتاحة لهذا التشغيل.")
        from revolution_x.resources import snapshot
        from rx_v16_common import P, G
        import shutil
        if snapshot()['host_available_bytes'] < 6*2**30:
            raise RequestProblem("الذاكرة المتاحة لا تكفي للتجربة")
        require(shutil.disk_usage(".").free>=20*G,"المساحة غير كافية")
        root = P / 'interactive'
        root.mkdir(mode=0o700,exist_ok=True)
        stamp = str(time.time_ns())
        dest = root / stamp
        bot.used = True
        result = subprocess.run([sys.executable,'scripts/rx_v16_live.py',text,stamp],
            stdin=subprocess.DEVNULL, timeout=25, check=True, capture_output=True, text=True)
        row = json.loads(result.stdout)
        if row['available']:
            bot.trial = (session,dest,row['hash'])
        state = "متاح للتجربة بموافقتك" if row['available'] else "مرفوض"
        return dict(engine="RX Skill Lab", params=3280, systems=["49 معاملاً متدرّباً", "240 تحديثاً", "12 مهمة محمية"],
                    text=f"{text}   {row['before']}/512 → {row['after']}/512 · {state}. لم يتغير نموذج المحادثة.",
                    artifact=str(dest), training_s=row["seconds"], used=True)
    if action == "trial":
        trial = getattr(bot,'trial',None)
        require(trial and hmac.compare_digest(trial[0],session),"درّب مرشحاً ناجحاً في هذه الجلسة أولاً")
        require(re.fullmatch(r"[0-9]{1,3} +[0-9]{1,3}",text),"أدخل عددين من صفر إلى مئة")
        from rx_v16_skills import try_candidate
        row=try_candidate(trial[1],trial[2],*map(int,text.split()))
        agreed = row['pred']==row['reference']
        msg = ("نعم" if row['pred'] else "لا") if agreed else "امتناع بسبب اختلاف الفحص"
        return dict(engine="RX Skill Trial", params=3280, weights=trial[2], systems=["مرشح الجلسة","فحص مستقل"],
                    text=f"{row['skill']} · {msg} · درجة النموذج {row['prob']:.3f}",abstained=not agreed)
    if action in ("inventory", "archive"):
        from rx_v15_core import inventory, evidence
        if action == "archive":
            return dict(engine="RX Evidence", params=0, systems=["أحدث نسخة", "فحص التعارض"], text=evidence(text))
        return dict(engine="RX Binding", params=11, systems=["ربط الكلمات", "قراءة عددية", "فحص مستقل"], text=inventory(text))
    if action == "parallel":
        parts = [p.strip() for p in re.split(r"[;؛\n]", text) if p.strip()]
        require(len(parts) == 10, "أدخل عشر عمليات، واحدة في كل سطر")
        from rx_v15_core import mixed
        answers = mixed(parts)
        return dict(engine="RX Parallel", params=0, systems=["دفعة من 10 طلبات", "4 عمّال كحد أقصى", "عمليات محددة"],
                    text="\n".join(f"{x} = {y}" for x, y in zip(parts, answers)))
    if action == "read":
        expr, _, values = text.partition("|")
        opts = values.split()
        require(1 <= len(opts) <= 1000 and all(re.fullmatch(r"-?[0-9]{1,14}", x) for x in opts)
                and extract(expr)[0] == 1, "أدخل عملية حسابية ثم بدائل صحيحة مفصولة بمسافات")
        return dict(engine="RX Hyperperception", params=0, systems=[f"مقارنة {len(opts)} بديلاً", "NumPy", "تحقق مزدوج"],
                    text=choose(text))
    if action == "paths":
        k, arg = extract(text)
        require(k == 1, "هذه الأداة تتحقق من تعبيرات حسابية صحيحة فقط")
        y = safe_calc(arg)
        return dict(engine="RX Truth Engine", params=0, systems=["شجرة التعبير", "أولويات العمليات"],
                    text=f"{arg} = {y}\n\nاتفق المحلّلان المستقلان على النتيجة.")
    if action == "ring":
        result = bot.command("/ring " + text)
        return dict(engine="RX-GENESIS Anchor", params=23736, systems=["Anchor 2609", "تحقق مستقل"],
                    text=f"الموضع النهائي {result['value']} من بين المواضع 0 إلى 7.\nعدد الحركات {result['steps']}. تطابقت نتيجة الأوزان مع الفحص الحسابي.")
    raise RequestProblem("الأداة غير متاحة")


class Engine:
    """Only the main thread may touch MLX. Conversation context stays with the tab."""
    def __init__(self):
        from rx_v14_runtime import OmegaChat
        from rx_v14_common import P, read
        self.registry = verify_install()
        self.bot = OmegaChat()
        self.prime = LocalPrime()
        self.gates = (1,)
        self.genparams = self.prime.spec['params']
        self.last = CLOCK()
        self.qparams = 8953801728 if NINE else 4022468096

    def open_model(self):
        from mlx_lm.utils import get_total_parameters
        if self.bot.q is None:
            check_qwen(self.registry)
            self.generation = dict(temperature=0., top_p=1., top_k=0)
            if NINE:
                from rx_v15_reference import foundation
                self.bot.q = foundation("9")
                self.bot.q[0].eval()
            model, _ = self.bot.language()
            self.qparams = int(get_total_parameters(model))
            self.last = CLOCK()
            self.loaded = self.last
        return self.bot.q

    def idle(self):
        # Retire an idle inference session, preserving the original guard for every active run.
        if self.bot.q is not None and (CLOCK() - self.last > 900 or CLOCK() - self.loaded > 3500):
            import rx_v12_infer as backend
            self.bot.q = None
            gc.collect()
            backend.mx.clear_cache()
            backend.lock.close()

    def info(self):
        return dict(build=BUILD, qwen=QNAME, qparams=self.qparams, genesis=GEN,
                    gparams=self.genparams, prime=self.prime.spec["hash"], router_params=0,
                    loaded=self.bot.q is not None, used=self.bot.used, gated=list(self.gates),
                    cap=CAP, offline=True, lora=False)

    def respond(self, request, emit):
        from revolution_x.resources import snapshot
        start = CLOCK()
        mode, text, action = (request[k] for k in ("mode", "text", "action"))
        meta = {}
        route = []
        if action != "chat":
            meta = tool(action, text, self.bot, request["session"])
        elif mode != 'base':
            if mode in ('tools','hybrid'):
                from rx_v15_core import route as dispatch
                meta = dispatch(text) or {}
                if meta.get("engine") == "RX Project Record":
                    meta = {}
                route = ['فحص الأداة']
            if not meta and self.prime.supports(text):
                meta = self.prime.stream(text,request['history'],emit,start)
                meta['systems'] = route + meta['systems']
            elif not meta and mode != 'hybrid':
                meta = dict(engine="خارج النطاق",params=0,systems=route+["فحص المفردات"],abstained=True,
                            text="خارج نطاق PRIME حالياً. جرّب سؤالاً قصيراً من الأمثلة أو انتقل إلى Synergy للمساعدة بمرجع محلي.")
            elif not meta:
                route.append("إحالة معلنة إلى المرجع")
        if meta:
            if "text" in meta:
                emit(dict(delta=meta.pop("text")))
        else:
            from rx_v12_infer import mx, health
            from mlx_lm import stream_generate
            model, tok = self.open_model()
            health()
            messages = [dict(role="system", content=RULE), *request["history"], dict(role="user", content=text)]
            while True:
                ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                              add_generation_prompt=True, enable_thinking=False)
                if len(ids) <= 6144 or len(messages) <= 2:
                    break
                del messages[1:3]
            require(len(ids) <= 6144, "النص طويل على ميزانية هذه الجلسة، اختصره قليلاً.")
            mx.reset_peak_memory()
            first = None
            from mlx_lm.sample_utils import make_sampler
            sampler = make_sampler(temp=self.generation["temperature"], top_p=self.generation["top_p"],
                                   top_k=self.generation["top_k"])
            processors = []
            stream = stream_generate(model, tok, ids, max_tokens=CAP, sampler=sampler,
                                     logits_processors=processors)
            generated = []
            loop = False
            try:
                for z in stream:
                    if first is None:
                        first = CLOCK() - start
                    generated.append(z.token)
                    if repetitive(generated):
                        loop = True
                        break
                    if z.text:
                        emit(dict(delta=z.text))
                    if z.generation_tokens % 192 == 0:
                        health()
                    require(CLOCK()-start < 150, "بلغ الطلب حدّ الوقت المسموح")
            finally:
                stream.close()
                self.last = CLOCK()
            meta = dict(engine=QNAME, params=self.qparams, systems=route+["MLX · Metal"],
                        input_tokens=z.prompt_tokens, output_tokens=z.generation_tokens,
                        tps=z.generation_tps, ttft=first, repetition_stop=loop, truncated=z.finish_reason == "length",
                        mlx_peak=mx.get_peak_memory(), history_turns=(len(messages)-2)//2)
        meta.update(reference=meta["engine"]==QNAME,seconds=CLOCK()-start, mode=mode, action=action, rss=snapshot()["rss_bytes"],
                    mlx_active=sys.modules["rx_v12_infer"].mx.get_active_memory() if self.bot.q else 0, router_params=0)
        emit(dict(done=meta))


ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/mark.svg": ("mark.svg", "image/svg+xml")}


class Web(BaseHTTPRequestHandler):
    server_version = "RX-Prime"
    sys_version = ""

    def log_message(self, *args):
        pass  # Never retain requests or conversations.

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def headers_for(self, code, mime, length=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; connect-src 'self'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if getattr(self,"issued",False):
            self.send_header("Set-Cookie", "rx16="+self.issued+"; Path=/api; HttpOnly; SameSite=Strict")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def reply(self, status, data):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.headers_for(status, "application/json; charset=utf-8", len(raw))
        self.wfile.write(raw)

    def local_session(self, issue=False):
        m = re.search(r"(?:^|; *)rx16=([a-f0-9]{32})\.([a-f0-9]{64})(?:;|$)", self.headers.get("Cookie", ""))
        def sign(s):
            return hmac.digest(self.server.nonce, s.encode(), "sha256").hex()
        if m and hmac.compare_digest(sign(m[1]), m[2]):
            return sign("tab"+m[1])
        if issue:
            sid = secrets.token_hex(16)
            self.issued = sid+"."+sign(sid)
            return sign("tab"+sid)
        return ""

    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.reply(403, {})
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self.reply(200, dict(self.server.engine.info(),session=self.local_session(True)))
        if path in ASSETS:
            f, mime = ASSETS[path]
            body = (UI / f).read_bytes()
        elif path == "/report.zip":
            from rx_v16_common import P, sha
            p = P / "REVOLUTION-X-v1.6-RX-GENESIS-PRIME-HANDOVER-20261214.zip"
            if not p.is_file() or not (P/"bundle.sha256").is_file() or sha(p) != (P/"bundle.sha256").read_text().strip():
                return self.reply(409, {})
            body, mime = p.read_bytes(), "application/zip"
        else:
            return self.reply(404, {})
        self.headers_for(200, mime, len(body))
        self.wfile.write(body)

    def event(self, data):
        blob = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.wfile.write(blob+b"\n")
        self.wfile.flush()

    def do_POST(self):
        session = self.local_session()
        if not session or not hmac.compare_digest(session.encode(), self.headers.get("X-RX-Session","").encode()):
            return self.reply(403, {"error":"حدّث الصفحة لفتح جلسة جديدة"})
        host = self.headers.get("Host")
        if (host not in HOSTS or self.headers.get("Origin") != "http://" + host
                or self.headers.get("X-RX-Local") != "1"):
            return self.reply(403, {"error": "افتح المحادثة من رابط الجهاز المحلي"})
        if self.path != "/api/run":
            return self.reply(404, {})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            require(0 < length <= 128000 and self.headers.get_content_type() == "application/json",
                    "حجم الرسالة غير مناسب")
            req = validate(json.loads(self.rfile.read(length)))
            req["session"] = session
        except RequestProblem as e:
            return self.reply(400, {"error": str(e)})
        except (ValueError, RecursionError, TypeError):
            return self.reply(400, {"error": "تعذّرت قراءة الطلب"})
        finished = threading.Event()
        if not self.server.available.acquire(blocking=False):
            return self.reply(409, {"error": "النموذج يعالج طلباً آخر. حاول بعد قليل."})
        try:
            self.headers_for(200, "application/x-ndjson; charset=utf-8")
            self.server.pending.put((req, self.event, finished))
            finished.wait()
        finally:
            self.server.available.release()


class Service(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def __init__(self):
        super().__init__(("127.0.0.1", PORT), Web)
        self.nonce = secrets.token_bytes(32)
        self.available = threading.Lock()
        self.pending = queue.Queue(1)
        self.engine = Engine()

    def run(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        print(f"{BUILD} http://localhost:{PORT}", flush=True)
        while True:
            self.engine.idle()
            try:
                req, emit, done = self.pending.get(timeout=10)
            except queue.Empty:
                continue
            error = ""
            try:
                self.engine.respond(req, emit)
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                pass
            except RequestProblem as exc:
                error = str(exc)
            except (ArithmeticError, ValueError, KeyError, SyntaxError, RecursionError):
                error = "تحقق من الصيغة والأعداد أو استخدم المثال المقترح لهذه الأداة."
            except (RuntimeError, subprocess.SubprocessError, OSError):
                error = "تعذّر تشغيل المكوّن المحلي. راجع موارد الجهاز أو توفّر النموذج."
            except Exception as exc:
                print("Request failed:", type(exc).__name__, flush=True)
                error = "تعذّرت معالجة الطلب. حاول برسالة أقصر."
            finally:
                if error:
                    try:
                        emit(dict(error=error))
                    except OSError:
                        pass
                done.set()
                del req, emit, done


if __name__ == "__main__":
    os.chdir(ROOT)
    os.umask(0o077)
    with Service() as server:
        server.run()
