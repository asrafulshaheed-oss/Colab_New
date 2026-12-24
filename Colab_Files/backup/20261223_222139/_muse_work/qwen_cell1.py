#@title 1️⃣ Setup — fetch llama.cpp and download Qwen3.5-9B (Q8_0 + vision encoder, ≈2 min first run) { display-mode: "form" }
MODEL_QUANT = "Q8_0 · 9.5 GB · best quality (default)" #@param ["Q8_0 · 9.5 GB · best quality (default)", "Q6_K · 7.4 GB · near-lossless", "Q4_K_M · 5.6 GB · balanced, most room for context"]
DOWNLOAD_VISION = True #@param {type:"boolean"}
USE_DRIVE_CACHE = True #@param {type:"boolean"}
# MODEL_QUANT: the repo ships pre-quantized GGUFs — this is a plain download, no conversion.
#   Q8_0 (9.5 GB) fits a free 15 GB T4 together with the vision encoder and the full 262K context (the model keeps a KV cache
#   in only 8 of its 32 layers), so it is the default. BF16 (17.9 GB) can never fit a T4 and is not offered.
# DOWNLOAD_VISION: also downloads the ~0.9 GB vision encoder (mmproj file) so you can attach images in the chat.
#   If the chosen quant is missing from the repo, the next-best one is picked automatically.
# USE_DRIVE_CACHE: mounts Google Drive and keeps a compiled server there, so a session that ever needs the slow
#   fallback build (only used when the official prebuilt binaries cannot run) reuses it instead of recompiling.
#
# Speed: llama.cpp is taken from the official prebuilt CUDA release of this exact tag (~15 s) instead of being
#   compiled (~15 min); if that build cannot run on the machine, the notebook compiles from source exactly as
#   before. The GGUF and the vision encoder download at the same time, through hf_xet (parallel chunks, all cores).

import os, sys, time, json, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor

SCRATCH = "/content"
QUANT     = MODEL_QUANT.split()[0]                     # e.g. "Q8_0"
REPO_ID   = "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive"
FILENAME  = f"Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-{QUANT}.gguf"
MMPROJ_FILE = "mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf"      # the vision encoder
PREFERENCE = ["Q8_0", "Q6_K", "Q4_K_M"]                # auto-fallback order if the chosen quant is missing
SIZE_GB   = {"Q8_0": 9.53, "Q6_K": 7.36, "Q4_K_M": 5.63}   # for the progress display only
LLAMA_TAG = "b11925"                                   # pinned llama.cpp release (exists; verified), so upstream changes can't break this notebook
WITH_QUANTIZE = False

LLAMA_DIR    = "/content/llama.cpp"
SOURCE_BIN   = f"{LLAMA_DIR}/build/bin/llama-server"       # only used by the fallback source build
SOURCE_QBIN  = f"{LLAMA_DIR}/build/bin/llama-quantize"
PREBUILT_DIR = "/content/llama-prebuilt"                   # official prebuilt CUDA release: no compile
PREBUILT_BIN = f"{PREBUILT_DIR}/llama-server"
PREBUILT_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_URL   = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
TINY_URL     = "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf"
TINY_GGUF    = "/content/tiny-bench.gguf"                  # 1.2 MB: proves the prebuilt's GPU kernels really run
BIN_PATH     = SOURCE_BIN                                  # re-pointed at the prebuilt folder when that build is used
QBIN_PATH    = SOURCE_QBIN
STAMP     = f"{LLAMA_DIR}/build/qwen35_build_stamp.txt"
MODEL_DIR = "/content/models"
CF_PATH   = "/content/cloudflared"
CONFIG    = "/content/qwen35_9b_config.json"
BUILD_LOG = "/content/build.log"
CF_LOG    = "/content/cf.log"
UI_LOG    = "/content/ui.log"
UI_TGZ    = "/content/llama-ui.tar.gz"
WEBUI_SRC = "/content/webui_src"
CACHE_DIR = "/content/drive/MyDrive/qwen35_cache"
os.environ["PATH"] += ":/usr/local/cuda/bin"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"   # hf_xet: every core + full bandwidth for the GGUF download
os.makedirs(MODEL_DIR, exist_ok=True)

# ==== PURE-BEGIN  (no side effects: unit-tested outside Colab) ====
import os, re, json, struct

# ---------------------------------------------------------------- chat templates
# One template body, two tool-response styles. Both render the tools block + <tool_call> format that
# llama.cpp's Hermes-2-Pro parser understands, and both know about `enable_thinking`, so the server can
# split <think>...</think> into the reasoning panel (and --reasoning off closes the think block at once).
_TEMPLATE_HEAD = r"""{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages and messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- '__DEFAULT_SYSTEM__' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages and messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\n__DEFAULT_SYSTEM__<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content %}
            {{- '\n' + message.content }}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\n<tool_call>\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
"""
_TOOL_QWEN = r"""    {%- elif message.role == "tool" %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
"""
_TOOL_HERMES = r"""    {%- elif message.role == "tool" %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>tool' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
"""
_TEMPLATE_TAIL = r"""{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
"""

# --- styles for a BASE model (Code Llama family, e.g. LLM Compiler): Llama-2 [INST] chat, and raw completion ---
_RAW_TEMPLATE = r"""{%- for message in messages %}
    {%- if message.role != 'system' %}
        {{- message.content or '' }}
        {%- if message.role == 'assistant' and not loop.last %}{{- '\n' }}{%- endif %}
    {%- endif %}
{%- endfor %}
"""

_LLAMA2_TEMPLATE = r"""{%- if messages and messages[0]['role'] == 'system' %}
    {%- set sys_text = messages[0]['content'] %}
    {%- set first_idx = 1 %}
{%- else %}
    {%- set sys_text = '__DEFAULT_SYSTEM__' %}
    {%- set first_idx = 0 %}
{%- endif %}
{%- for message in messages %}
    {%- if loop.index0 < first_idx %}
    {%- elif message.role == 'user' %}
        {{- '<s>[INST] ' }}
        {%- if loop.index0 == first_idx %}
            {{- '<<SYS>>\n' + sys_text }}
            {%- if tools %}
                {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
                {%- for tool in tools %}
                    {{- "\n" }}
                    {{- tool | tojson }}
                {%- endfor %}
                {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>" }}
            {%- endif %}
            {{- '\n<</SYS>>\n\n' }}
        {%- endif %}
        {{- message.content + ' [/INST]' }}
    {%- elif message.role == 'assistant' %}
        {{- ' ' + (message.content or '') }}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\n<tool_call>\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
        {{- ' </s>' }}
    {%- elif message.role == 'tool' %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<s>[INST] ' }}
        {%- endif %}
        {{- '<tool_response>\n' + message.content + '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- ' [/INST]' }}
        {%- else %}
            {{- '\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- ' <think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
"""

def build_chat_template(style, default_system):
    if style == "raw":
        return _RAW_TEMPLATE
    if style == "llama2":
        return _LLAMA2_TEMPLATE.replace("__DEFAULT_SYSTEM__", default_system.replace("'", ""))
    body = _TEMPLATE_HEAD + (_TOOL_HERMES if style == "hermes" else _TOOL_QWEN) + _TEMPLATE_TAIL
    return body.replace("__DEFAULT_SYSTEM__", default_system.replace("'", ""))


# ---------------------------------------------------------------- minimal GGUF header reader
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def read_gguf_meta(path, want_prefixes=("general.", "tokenizer.chat_template"), buf_mb=96):
    """Return {key: value} for the small metadata keys (scalars + strings); big arrays are skipped.
    Pure python, no dependency. Raises ValueError if the file is not a GGUF."""
    with open(path, "rb") as f:
        buf = f.read(buf_mb << 20)
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    ver = struct.unpack_from("<I", buf, 4)[0]
    if ver < 2:
        raise ValueError(f"unsupported GGUF version {ver}")
    n_kv = struct.unpack_from("<Q", buf, 16)[0]
    pos, out = 24, {}

    def rstr(p):
        n = struct.unpack_from("<Q", buf, p)[0]
        return buf[p + 8:p + 8 + n].decode("utf-8", "replace"), p + 8 + n

    def skip(t, p):
        if t in _SCALARS:
            return p + struct.calcsize(_SCALARS[t])
        if t == 8:
            n = struct.unpack_from("<Q", buf, p)[0]
            return p + 8 + n
        if t == 9:
            et, cnt = struct.unpack_from("<IQ", buf, p)
            p += 12
            if et in _SCALARS:
                return p + cnt * struct.calcsize(_SCALARS[et])
            for _ in range(cnt):
                p = skip(et, p)
            return p
        raise ValueError(f"bad GGUF value type {t}")

    for _ in range(n_kv):
        key, pos = rstr(pos)
        t = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        keep = key.startswith(want_prefixes) or key.endswith((".block_count", ".context_length",
               ".head_count_kv", ".head_count", ".embedding_length", ".key_length"))
        if keep and t in _SCALARS:
            out[key] = struct.unpack_from(_SCALARS[t], buf, pos)[0]
            pos += struct.calcsize(_SCALARS[t])
        elif keep and t == 8:
            out[key], pos = rstr(pos)
        else:
            pos = skip(t, pos)
    return out

def model_dims(meta, fallback):
    """(n_layer, n_kv_head, head_dim, n_ctx_train) from GGUF metadata, falling back to the profile."""
    arch = meta.get("general.architecture", "")
    g = lambda k: meta.get(f"{arch}.{k}")
    try:
        n_layer = int(g("block_count") or fallback["N_LAYER"])
        kvh = g("attention.head_count_kv")
        kvh = int(kvh) if isinstance(kvh, (int, float)) and kvh else fallback["N_KV_HEAD"]
        hd = g("attention.key_length")
        if not hd:
            emb, heads = g("embedding_length"), g("attention.head_count")
            hd = (int(emb) // int(heads)) if emb and heads else fallback["HEAD_DIM"]
        return n_layer, kvh, int(hd), int(g("context_length") or 0)
    except Exception:
        return fallback["N_LAYER"], fallback["N_KV_HEAD"], fallback["HEAD_DIM"], 0


# ---------------------------------------------------------------- GPU memory planner
KV_BYTES_PER_ELEM = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}   # ggml block sizes

def kv_mib(ctx, kv, n_layer, n_kv_head, head_dim):
    return 2 * n_layer * n_kv_head * head_dim * KV_BYTES_PER_ELEM[kv] * ctx / 1048576

def plan_candidates(model_mib, total_mib, ladder, target, kv_pref, dims, overhead_mib, min_free_mib, auto_order=None):
    """Ordered (ctx, kv) launch attempts. Largest context first; at equal context the best KV precision first.
    Entries predicted to fit come first; the rest (a safety net if the estimate is too pessimistic) follow."""
    kv_order = {"auto": auto_order or ["q8_0", "q4_0"], "f16": ["f16"], "q8_0": ["q8_0"], "q4_0": ["q4_0"]}[kv_pref]
    sizes = [c for c in ladder if c <= target]
    fit, nofit = [], []
    for c in sizes:
        for kv in kv_order:
            need = model_mib + kv_mib(c, kv, *dims) + overhead_mib + min_free_mib
            (fit if need <= total_mib else nofit).append((c, kv))
    return fit + [x for x in nofit if x[1] == kv_order[-1]][:3]

def yarn_args(ctx, yarn_base):
    """llama-server flags for contexts beyond the model's trained window (Qwen2.5 + YaRN)."""
    if not yarn_base or ctx <= yarn_base:
        return []
    scale = round(ctx / yarn_base * 2) / 2          # 1.5, 2.0, ...
    return ["--rope-scaling", "yarn", "--rope-scale", str(scale), "--yarn-orig-ctx", str(yarn_base)]

def tool_cap_chars(ctx):
    """Max characters one web-tool result may add to the conversation (~1/8 of the window, 3 chars/token)."""
    return int(min(30000, max(5000, ctx * 0.375)))


# ---------------------------------------------------------------- web UI tarball (any archive layout)
def extract_ui(tgz, dest):
    """Unpack llama-<tag>-ui.tar.gz into `dest`, whatever the top-level layout is: the directory that
    holds index.html (shallowest one) becomes `dest`."""
    import tarfile, shutil
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(tgz) as t:
        try:
            t.extractall(tmp, filter="data")
        except TypeError:                       # Python without extraction filters
            t.extractall(tmp)
    root, best = None, 10**6
    for r, _dirs, files in os.walk(tmp):
        if "index.html" in files:
            depth = os.path.relpath(r, tmp).count(os.sep)
            if depth < best:
                best, root = depth, r
    if root is None:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("the UI archive has no index.html")
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


# ---------------------------------------------------------------- choose a GGUF file in a repo listing
def pick_gguf(files, quant, preference, exact_name=None):
    """-> (filename, quant_used) or None. Exact name first, then the requested quant, then the next best."""
    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()
                   and "/" not in f and not re.search(r"-\d{5}-of-\d{5}", f))
    if exact_name and exact_name in ggufs:
        return exact_name, quant
    order = preference[preference.index(quant):] if quant in preference else list(preference)
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.I)
        hit = [f for f in ggufs if pat.search(f)]
        if hit:
            return hit[0], q
    return None


# ---------------------------------------------------------------- tiny PNG for the vision self-test
def make_png_solid(w, h, rgb):
    """A valid w x h solid-colour PNG (no imaging library needed)."""
    import zlib
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * w
    raw = row * h
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def pick_mmproj(files, preferred=""):
    """Vision-encoder GGUF in a repo listing: the preferred name, else BF16 > F16 > F32 > anything called mmproj*."""
    cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
    if preferred and preferred in cands:
        return preferred
    for tag in ("bf16", "f16", "f32"):
        for f in cands:
            if tag in f.lower():
                return f
    return cands[0] if cands else ""
# ==== PURE-END ====


# ======================= shared helpers (identical in both notebooks) =======================
import threading
SRC_LOCK = threading.Lock()
BUILD_STATE = {"done": threading.Event(), "ok": False, "err": ""}

def run(cmd, log, env=None, retries=1):
    for attempt in range(retries):
        with open(log, "a") as f:
            f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if p.returncode == 0:
            return
        if attempt + 1 < retries:
            time.sleep(5)
    tail = open(log, errors="replace").read()[-4000:]
    raise RuntimeError(f"Command failed: {' '.join(cmd)}\n\n{tail}")

def binary_ok(path):
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
        return out.returncode == 0
    except Exception:
        return False

def find_libcuda():
    """Path of the CUDA driver library (libcuda.so / libcuda.so.1), or '' if absent."""
    paths = []
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout or ""
        for line in out.splitlines():
            if "libcuda.so" in line and "=>" in line:
                paths.append(line.rsplit("=> ", 1)[-1].strip())
    except Exception:
        pass
    paths += ["/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1",
              "/usr/local/cuda/compat/libcuda.so.1",
              "/usr/local/cuda/lib64/stubs/libcuda.so",
              "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so"]
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""

def ensure_cuda_driver_link():
    """CMake's FindCUDAToolkit sometimes cannot see the driver library (CUDA::cuda_driver); a libcuda.so
    symlink next to the toolkit libs fixes that. No-op when CMake can already find it."""
    need = [d for d in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib")
            if os.path.isdir(d) and not os.path.exists(f"{d}/libcuda.so")]
    if not need:
        return ""
    drv = find_libcuda()
    if not drv:
        return ""
    for d in need:
        try:
            os.symlink(drv, f"{d}/libcuda.so")
            print(f"🔧 linked {drv} → {d}/libcuda.so (CUDA::cuda_driver fix)")
        except OSError:
            pass
    return drv

def extract_flat(tgz, dest, marker=None):
    """Unpack a release tarball into `dest`, dropping its single top-level folder.
    With `marker`, the folder that holds that file becomes the root (release layouts differ)."""
    import tarfile
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        with tarfile.open(tgz) as t:
            try:
                t.extractall(tmp, filter="data")
            except TypeError:                   # Python without extraction filters
                t.extractall(tmp)
        root = tmp
        if marker:
            best = 10**6
            for r, _dirs, files in os.walk(tmp):
                if marker in files:
                    depth = os.path.relpath(r, tmp).count(os.sep)
                    if depth < best:
                        best, root = depth, r
        else:
            entries = os.listdir(tmp)
            if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])):
                root = os.path.join(tmp, entries[0])
        os.makedirs(dest, exist_ok=True)
        for name in os.listdir(root):
            src, dst = os.path.join(root, name), os.path.join(dest, name)
            if os.path.isdir(src) and not os.path.islink(src):
                shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
            else:
                if os.path.lexists(dst):
                    os.remove(dst)
                shutil.move(src, dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest

def cuda_devices(bin_path, timeout=180):
    """(True, output) when this binary starts and sees at least one CUDA GPU."""
    try:
        p = subprocess.run([bin_path, "--list-devices"], capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        return bool(re.search(r"CUDA\d", out)), out
    except Exception as e:                      # noqa: BLE001
        return False, str(e)

def bench_ok():
    """Runs one real GPU kernel: proves this machine's driver can compile the prebuilt's PTX.
    (--list-devices only enumerates GPUs; it never loads a kernel, so it cannot catch a driver mismatch.)"""
    bench = os.path.join(PREBUILT_DIR, "llama-bench")
    if not os.path.exists(bench):
        return False
    if not (os.path.exists(TINY_GGUF) and os.path.getsize(TINY_GGUF) > 1_000_000):
        try:
            run(["wget", "-q", "--tries=2", "-T", "60", "-O", TINY_GGUF, TINY_URL], BUILD_LOG)
        except Exception:                       # noqa: BLE001
            try:                                # wget missing/blocked: fetch with Python instead
                import urllib.request
                urllib.request.urlretrieve(TINY_URL, TINY_GGUF)
            except Exception:                   # noqa: BLE001
                return False
    try:
        p = subprocess.run([bench, "-m", TINY_GGUF, "-ngl", "99", "-p", "8", "-n", "2", "-r", "1"],
                           capture_output=True, text=True, timeout=180)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode == 0 and re.search(r"\|\s*CUDA\d*\s*\|", out) is not None
    except Exception:                           # noqa: BLE001
        return False

def link_system_cuda():
    """Point the prebuilt build at the CUDA runtime already on the machine (saves a ~600 MB download)."""
    for name in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
        dst = os.path.join(PREBUILT_DIR, name)
        if os.path.lexists(dst):
            continue
        for d in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"):
            src = os.path.join(d, name)
            if os.path.exists(src):
                try:
                    os.symlink(src, dst)
                    break
                except OSError:
                    pass

def prebuilt_ready():
    """True if the official prebuilt CUDA build of this exact tag is unpacked and works on this GPU."""
    stamp = os.path.join(PREBUILT_DIR, ".stamp")
    if not (os.path.exists(PREBUILT_BIN) and os.path.exists(stamp)
            and open(stamp).read().strip() == f"{LLAMA_TAG} sm{ARCH}"):
        return False
    return cuda_devices(PREBUILT_BIN)[0]

def install_prebuilt():
    """Official prebuilt CUDA build of this exact tag: ~15 s instead of a ~15 min compile.
    It is verified on the GPU first; on any problem the caller falls back to the source build."""
    print("   (fetching the official prebuilt CUDA build - nothing to compile)")
    shutil.rmtree(PREBUILT_DIR, ignore_errors=True)
    os.makedirs(PREBUILT_DIR, exist_ok=True)
    tgz = "/content/llama-prebuilt.tar.gz"
    try:
        run(["wget", "-q", "--tries=2", "-T", "60", "-O", tgz, PREBUILT_URL], BUILD_LOG)
        extract_flat(tgz, PREBUILT_DIR, marker="llama-server")
        os.chmod(PREBUILT_BIN, 0o755)
    except Exception as e:                      # noqa: BLE001
        print(f"   (prebuilt build unavailable: {str(e)[:140]})")
        return False
    finally:
        try:
            os.remove(tgz)
        except OSError:
            pass
    # the release links libcudart/libcublas: reuse the CUDA runtime already on the machine, else take its own copy
    ok, out = cuda_devices(PREBUILT_BIN)
    if not ok:
        link_system_cuda()
        ok, out = cuda_devices(PREBUILT_BIN)
    used_own_cudart = False
    if ok and not bench_ok():
        # The system CUDA runtime loaded but could not run the kernels (e.g. an older 12.x libcudart
        # missing a symbol the 12.8 build needs): take the release's matching runtime once before giving up.
        print("   (system CUDA runtime did not run the kernels - adding the release's own CUDA runtime, ~600 MB)")
        try:
            run(["wget", "-q", "--tries=2", "-T", "60", "-O", tgz, CUDART_URL], BUILD_LOG)
            extract_flat(tgz, PREBUILT_DIR)
            used_own_cudart = True
        except Exception as e:                  # noqa: BLE001
            print(f"   (CUDA runtime download failed: {str(e)[:140]})")
        finally:
            try:
                os.remove(tgz)
            except OSError:
                pass
        ok, out = cuda_devices(PREBUILT_BIN)
    if not ok and not used_own_cudart:
        print("   (adding the release's own CUDA runtime libraries, ~600 MB)")
        try:
            run(["wget", "-q", "--tries=2", "-T", "60", "-O", tgz, CUDART_URL], BUILD_LOG)
            extract_flat(tgz, PREBUILT_DIR)
        except Exception as e:                  # noqa: BLE001
            print(f"   (CUDA runtime download failed: {str(e)[:140]})")
            return False
        finally:
            try:
                os.remove(tgz)
            except OSError:
                pass
        ok, out = cuda_devices(PREBUILT_BIN)
    if ok and bench_ok():
        open(os.path.join(PREBUILT_DIR, ".stamp"), "w").write(f"{LLAMA_TAG} sm{ARCH}")
        return True
    if ok:
        print("   (this GPU cannot run the prebuilt GPU kernels - using the source build)")
    else:
        print(f"   (the prebuilt build cannot use this GPU: {out.strip()[:160]})")
    return False

def ensure_llama_source():
    """Pinned llama.cpp checkout (needed by the compiler and, for Cyber-Quack, by convert_hf_to_gguf.py).
    Thread-safe and idempotent: never deletes a checkout that is already in use."""
    with SRC_LOCK:
        marker = f"{LLAMA_DIR}/.pinned_tag"
        ok = (os.path.exists(f"{LLAMA_DIR}/CMakeLists.txt") and os.path.exists(marker)
              and open(marker).read().strip() == LLAMA_TAG)
        if ok:
            return "already there"
        shutil.rmtree(LLAMA_DIR, ignore_errors=True)
        open(BUILD_LOG, "a").close()
        run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
             "https://github.com/ggml-org/llama.cpp", LLAMA_DIR], BUILD_LOG, retries=3)
        open(marker, "w").write(LLAMA_TAG)
        return "cloned"

def prepare_webui():
    """Download + unpack the official prebuilt chat UI of this exact release (no Node.js needed).
    Cell 2 patches a copy of it and serves it with --path, so the server build never depends on it."""
    if os.path.isfile(f"{WEBUI_SRC}/index.html"):
        return "already there"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-ui.tar.gz"
    run(["wget", "-q", "--tries=3", "-O", UI_TGZ, url], UI_LOG)
    extract_ui(UI_TGZ, WEBUI_SRC)
    return "downloaded"

def ui_job():
    """Chat UI inside the background pool; a failure is not fatal (Cell 2 can fetch it again)."""
    try:
        return prepare_webui()
    except Exception as e:                      # noqa: BLE001
        return f"will be fetched by Cell 2 ({str(e)[:80]})"

def build_jobs():
    """Compile jobs: all cores, capped at 4 so nvcc cannot exhaust Colab's RAM (~2 GB each)."""
    ram_gb = None
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(path).read().strip()
            if v.isdigit() and int(v) < (1 << 60):
                ram_gb = int(v) / 1e9
                break
        except OSError:
            pass
    if ram_gb is None:
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        except (ValueError, OSError):
            ram_gb = 12.0
    return max(1, min(os.cpu_count() or 2, 4, int(ram_gb // 2)))

def build_server():
    """llama.cpp, fastest path first: local build -> Drive cache -> official prebuilt -> compile from source."""
    global BIN_PATH, QBIN_PATH
    want = f"{LLAMA_TAG} sm{ARCH}"
    BIN_PATH, QBIN_PATH = SOURCE_BIN, SOURCE_QBIN

    def good(path):
        return os.path.exists(path) and binary_ok(path)

    if good(SOURCE_BIN) and os.path.exists(STAMP) and open(STAMP).read().strip() == want:
        return "already built"
    if USE_CACHE:
        os.makedirs(os.path.dirname(SOURCE_BIN), exist_ok=True)
        if os.path.exists(CACHED_BIN):
            shutil.copy(CACHED_BIN, SOURCE_BIN); os.chmod(SOURCE_BIN, 0o755)
        if WITH_QUANTIZE and os.path.exists(CACHED_QUANT):
            shutil.copy(CACHED_QUANT, SOURCE_QBIN); os.chmod(SOURCE_QBIN, 0o755)
        if good(SOURCE_BIN) and (not WITH_QUANTIZE or good(SOURCE_QBIN)):
            open(STAMP, "w").write(want)
            return "restored from Drive cache"
    if prebuilt_ready():
        BIN_PATH, QBIN_PATH = PREBUILT_BIN, f"{PREBUILT_DIR}/llama-quantize"
        return "already there (official prebuilt build)"
    if install_prebuilt():
        BIN_PATH, QBIN_PATH = PREBUILT_BIN, f"{PREBUILT_DIR}/llama-quantize"
        return "official prebuilt build (no compile)"
    # ---- fallback: compile from source, only when the prebuilt build cannot run on this machine ----
    ensure_llama_source()
    env = dict(os.environ)
    drv = ensure_cuda_driver_link()
    # -DLLAMA_BUILD_UI=OFF: the chat UI is served from files (--path), so a UI download/embedding problem
    # can never break the compile.
    cmake_cmd = ["cmake", "-S", LLAMA_DIR, "-B", f"{LLAMA_DIR}/build",
                 "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={ARCH}",
                 "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF",
                 "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                 "-DCMAKE_BUILD_TYPE=Release"]
    try:
        run(cmake_cmd, BUILD_LOG, env=env)
    except RuntimeError as e:
        if not (drv and "cuda_driver" in str(e)):
            raise
        run(cmake_cmd + [f"-DCUDA_DRIVER_LIBRARY={drv}"], BUILD_LOG, env=env)
    targets = ["--target", "llama-server"] + (["--target", "llama-quantize"] if WITH_QUANTIZE else [])
    run(["cmake", "--build", f"{LLAMA_DIR}/build", "--config", "Release"] + targets +
        ["-j", str(build_jobs())], BUILD_LOG, env=env)
    if not binary_ok(SOURCE_BIN):
        raise RuntimeError(f"The server was built but does not start. See {BUILD_LOG}")
    if WITH_QUANTIZE and not binary_ok(SOURCE_QBIN):
        raise RuntimeError(f"llama-quantize was not built. See {BUILD_LOG}")
    open(STAMP, "w").write(want)
    if USE_CACHE:
        try:
            shutil.copy(SOURCE_BIN, CACHED_BIN)
            if WITH_QUANTIZE:
                shutil.copy(SOURCE_QBIN, CACHED_QUANT)
        except OSError as e:
            print(f"⚠️ could not save the build to Drive ({e}) - continuing")
    return "built from source"

def build_job():
    """build_server() + signal for the threads that need the binaries (quantize stage)."""
    try:
        res = build_server()
        BUILD_STATE["ok"] = True
        return res
    except BaseException as e:      # noqa: BLE001
        BUILD_STATE["err"] = str(e)[:500]
        raise
    finally:
        BUILD_STATE["done"].set()

def get_cloudflared():
    if os.path.exists(CF_PATH) and os.path.getsize(CF_PATH) > 1_000_000 and binary_ok(CF_PATH):
        return "already there"
    run(["wget", "-q", "--tries=3", "-O", CF_PATH,
         "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
        CF_LOG, retries=3)
    os.chmod(CF_PATH, 0o755)
    if os.path.getsize(CF_PATH) < 1_000_000 or not binary_ok(CF_PATH):
        os.remove(CF_PATH)
        raise RuntimeError("cloudflared download looks broken; run this cell again.")
    return "downloaded"

PIP_LOCK = threading.Lock()      # two pip processes at once can corrupt each other

def pip_install(pkgs):
    with PIP_LOCK:
        p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + pkgs,
                           capture_output=True, text=True)
    return p.returncode == 0, (p.stderr or p.stdout or "").strip()[-200:]

def ensure_fast_download():
    """hf_xet downloads the GGUF in parallel chunks (several times faster than the plain downloader).
    Must finish before huggingface_hub is imported: it picks its download backend at import time."""
    try:
        import importlib.util
        if importlib.util.find_spec("hf_xet") is not None:
            return True
        return pip_install(["hf_xet"])[0]
    except Exception:                           # noqa: BLE001
        return False

def get_web_deps():
    # DuckDuckGo search + page-to-text: used by the DuckDuckGo option and as automatic fallback
    ok, err = pip_install(["ddgs", "trafilatura"])
    return "installed" if ok else "skipped (pip failed; Parallel/Exa still work)"

def hf_token():
    try:
        from google.colab import userdata
        return (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        return ""

class Heartbeat(threading.Thread):
    """Prints a progress line every few seconds while a download/conversion runs."""
    def __init__(self, label, watch, is_dir, interval=10, total_bytes=0):
        super().__init__(daemon=True)
        self.label, self.watch, self.is_dir = label, watch, is_dir
        self.interval, self.total = interval, total_bytes
        self.t0 = time.time()
        self.stop_event = threading.Event()

    def _size(self):
        try:
            if self.is_dir:
                total = 0
                for root, _, files in os.walk(self.watch):
                    for name in files:
                        try:
                            total += os.path.getsize(os.path.join(root, name))
                        except OSError:
                            pass
                return total
            return os.path.getsize(self.watch) if os.path.exists(self.watch) else 0
        except OSError:
            return 0

    def run(self):
        while not self.stop_event.wait(self.interval):
            cur = self._size()
            el = int(time.time() - self.t0)
            msg = f"   [{self.label}] {el // 60}:{el % 60:02d} | {cur/1e9:5.1f} GB"
            if self.total:
                msg += f" / ~{self.total/1e9:.0f} GB"
            try:
                msg += f" | {shutil.disk_usage(SCRATCH).free/1e9:5.1f} GB free"
            except OSError:
                pass
            print(msg, flush=True)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)

def run_with_progress(cmd, log, label, watch_path, is_dir, interval):
    """Run a subprocess while printing progress (file/dir size + free disk) every `interval` s."""
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    hb = Heartbeat(label, watch_path, is_dir, interval)
    hb.start()
    try:
        while proc.poll() is None:
            time.sleep(1)
    finally:
        hb.stop()
    return proc.returncode

def gpu_check():
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
                                       "--format=csv,noheader"], text=True).strip().splitlines()[0]
        name, cap, vram = [x.strip() for x in gpu.split(",")]
        print(f"✅ GPU: {name} (sm_{cap.replace('.', '')}, {vram})")
        return cap.replace(".", "")
    except Exception:
        raise RuntimeError("❌ No GPU found. Runtime → Change runtime type → T4 GPU → Save, then run this cell again.")

def mount_drive():
    global USE_DRIVE_CACHE
    if USE_DRIVE_CACHE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            print("✅ Google Drive mounted (build cache)")
        except Exception as e:
            USE_DRIVE_CACHE = False
            print(f"⚠️ Could not mount Google Drive ({e}); continuing without the build cache.")
    return USE_DRIVE_CACHE

def wait_jobs(jobs, t0):
    last = -1
    while not all(j.done() for j in jobs.values()):
        time.sleep(5)
        mins = int((time.time() - t0) // 60)
        if mins != last:
            last = mins
            print(f"   {mins:>2} min | " + " | ".join(f"{k}: {'done' if j.done() else '…'}" for k, j in jobs.items()))
    errors = [f"[{k}] {j.exception()}" for k, j in jobs.items()
              if j.exception() is not None and k not in ("web tools", "chat UI")]
    if errors:
        raise RuntimeError("Setup failed — just run this cell again (finished parts are reused).\n\n" + "\n\n".join(errors))


# ======================= Qwen3.5-9B specific =======================
def download_mmproj(files, token):
    """The ~0.9 GB vision encoder. Never fatal: without it the model simply runs text-only."""
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download
    name = pick_mmproj(files, MMPROJ_FILE) if files else MMPROJ_FILE
    if not name:
        print("⚠️ No vision encoder (mmproj) file found in the repo - continuing text-only.")
        return ""
    for attempt in range(3):
        try:
            return hf_hub_download(REPO_ID, name, local_dir=MODEL_DIR, token=token)
        except Exception as e:                  # noqa: BLE001
            print(f"⚠️ vision encoder download attempt {attempt + 1}/3 failed: {str(e)[:160]}")
            time.sleep(10 * (attempt + 1))
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""

def download_model():
    try:
        import huggingface_hub  # noqa
    except ImportError:
        pip_install(["huggingface_hub"])
    from huggingface_hub import hf_hub_download, list_repo_files
    token = hf_token() or None
    fname, quant_used = FILENAME, QUANT
    files = []
    try:
        files = list_repo_files(REPO_ID, token=token)
        picked = pick_gguf(files, QUANT, PREFERENCE, exact_name=FILENAME)
        if not picked:
            raise RuntimeError(f"No usable GGUF quant found in {REPO_ID}. Files:\n" + "\n".join(files))
        fname, quant_used = picked
        if fname != FILENAME:
            print(f"   (no {QUANT} file in the repo — using {fname})")
    except RuntimeError:
        raise
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not list repo files: {e}; trying the standard file name)")
    for old in os.listdir(MODEL_DIR):           # free disk: other quants from earlier runs
        if old.endswith(".gguf") and old != os.path.basename(fname) and not old.startswith("mmproj"):
            try:
                os.remove(os.path.join(MODEL_DIR, old))
            except OSError:
                pass
    last = None
    with ThreadPoolExecutor(max_workers=2) as ex:   # the vision encoder downloads while the model does
        mmproj = ex.submit(download_mmproj, files, token)
        for attempt in range(4):
            try:
                path = hf_hub_download(REPO_ID, fname, local_dir=MODEL_DIR, token=token)
                return path, quant_used, mmproj.result()
            except Exception as e:              # noqa: BLE001
                last = e
                print(f"⚠️ download attempt {attempt + 1}/4 failed: {str(e)[:200]}")
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"Download of {fname} failed after 4 tries: {last}")

def download_job():
    hb = Heartbeat("download", MODEL_DIR, True, 15, int((SIZE_GB.get(QUANT, 9.5) + 0.9) * 1e9))
    hb.start()
    try:
        return download_model()
    finally:
        hb.stop()

def main():
    global ARCH, USE_CACHE, CACHED_BIN, CACHED_QUANT, BIN_PATH, QBIN_PATH
    fast = threading.Thread(target=ensure_fast_download, daemon=True)   # overlaps with the Drive mount
    fast.start()
    mount_drive()
    USE_CACHE = USE_DRIVE_CACHE
    ARCH = gpu_check()
    fast.join(timeout=180)
    free_gb = shutil.disk_usage(SCRATCH).free / 1e9
    if free_gb < 25:
        print(f"⚠️ Only {free_gb:.0f} GB of disk free; the build + model need ~20 GB.")
    if USE_CACHE:
        os.makedirs(CACHE_DIR, exist_ok=True)
    CACHED_BIN   = f"{CACHE_DIR}/llama-server-{LLAMA_TAG}-sm{ARCH}"
    CACHED_QUANT = f"{CACHE_DIR}/llama-quantize-{LLAMA_TAG}-sm{ARCH}"

    t0 = time.time()
    print(f"⏳ Setting up llama.cpp {LLAMA_TAG} and downloading {REPO_ID} ({QUANT}) at the same time...")
    with ThreadPoolExecutor(max_workers=5) as ex:
        jobs = {"build": ex.submit(build_job), "download": ex.submit(download_job),
                "tunnel tool": ex.submit(get_cloudflared), "web tools": ex.submit(get_web_deps),
                "chat UI": ex.submit(ui_job)}
        wait_jobs(jobs, t0)
    build_status = jobs["build"].result()
    model_path, quant_used, mmproj_path = jobs["download"].result()
    cf_status = jobs["tunnel tool"].result()
    web_status = jobs["web tools"].result()
    ui_status = jobs["chat UI"].result()

    cfg = {"model": model_path, "quant": quant_used, "bin": BIN_PATH, "cloudflared": CF_PATH,
           "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG, "webui_src": WEBUI_SRC, "mmproj": mmproj_path}
    json.dump(cfg, open(CONFIG, "w"))
    print(f"\n✅ Server:      {build_status} (llama.cpp {LLAMA_TAG})")
    print(f"✅ Model:       {os.path.basename(model_path)} ({os.path.getsize(model_path)/1e9:.1f} GB, {quant_used})")
    print("✅ Vision:      " + (f"{os.path.basename(mmproj_path)} ({os.path.getsize(mmproj_path)/1e9:.2f} GB)" if mmproj_path else "not downloaded (text-only)"))
    print(f"✅ Tunnel tool: {cf_status}")
    print(f"✅ Web tools:   {web_status}")
    print(f"✅ Chat UI:     {ui_status}")
    print(f"⏱  {int(time.time() - t0)//60} min {int(time.time() - t0)%60} s.  👉 Now run Cell 2.")

if __name__ == "__main__":
    main()
