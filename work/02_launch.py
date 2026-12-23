#@title 2️⃣ Launch — choose context, reasoning and web search, then run (keep this cell running!) { display-mode: "form" }
VISION = True #@param {type:"boolean"}
MTP = True #@param {type:"boolean"}
CONTEXT_WINDOW = "Max · largest that fits (native limit 1,048,576, default)" #@param ["Max · largest that fits (native limit 1,048,576, default)", "524288", "262144", "196608", "131072", "98304", "65536", "49152", "32768", "16384", "8192", "4096"]
KV_CACHE = "q8_0 · 8-bit, the model card's choice (default)" #@param ["q8_0 · 8-bit, the model card's choice (default)", "auto · best precision that fits the chosen context", "f16 · full precision, less context", "q4_0 · 4-bit: the most context"]
REASONING = "Max · xhigh, unlimited thinking (default)" #@param ["Max · xhigh, unlimited thinking (default)", "High · high effort, up to 32768 thinking tokens", "Low · low effort, up to 4096 thinking tokens", "Off · answers directly, no thinking"]
WEB_SEARCH = "Parallel · free, no key needed (default)" #@param ["Parallel · free, no key needed (default)", "Exa · free tier is rate-limited, best with a key", "DuckDuckGo · free, no key needed", "Off · no web tools"]
AUTO_FALLBACK = True #@param {type:"boolean"}
PARALLEL_API_KEY = "VtYAbqEv6_sOvxUtcGeHI28jHmIpGuxM_talrLr6" #@param {type:"string"}
EXA_API_KEY = "29334ebe-08ca-4c98-8b57-af84986d1464" #@param {type:"string"}
PUBLIC_LINK = "Cloudflare · no account, new link each run (default)" #@param ["Cloudflare · no account, new link each run (default)", "Off · no public link"]
# CONTEXT_WINDOW: "Max" = the biggest window that physically fits this GPU with the features selected above.
#   Qwen4 has a native 1,048,576-token window, but only every 4th of its 40 layers keeps a full KV cache.
#   The real cost is ~15 kB/token at q8_0 (main KV + DSA indexer + the MTP layer). The analytic planner
#   reads the real GGUF sizes, subtracts weights + vision + MTP + working space, then walks the ladder down.
# KV_CACHE: the chat memory (KV cache). q8_0 is the model card's choice and almost lossless; f16 needs twice
#   the memory; q4_0 roughly halves it and buys context at a small quality cost.
# REASONING: Qwen4 has native reasoning effort levels (xhigh / high / low / off) in its own chat template.
#   Max = xhigh, no token cap; High/Low also get a hard llama.cpp thinking budget. The reasoning panel in the UI
#   shows the thinking as it happens, and "preserve_thinking" keeps earlier reasoning in the history.
# MTP: loads the model's built-in NextN head and uses --spec-type draft-mtp. +18-36% tok/s for ~0.5 GB VRAM;
#   turn it off to trade ~0.5 GB VRAM (plus that layer's KV cache) for a larger window.
# AUTO_FALLBACK: if the chosen search service is down or rate-limited, the other free ones are tried automatically.
# API keys are hardcoded above (source of truth). Colab secrets named PARALLEL_API_KEY / EXA_API_KEY are only
#   used if the field above is emptied. A Parallel key raises limits and adds a deep "research" tool.
# PUBLIC_LINK: anyone with the link can use your session. Cloudflare needs no account; the address changes each run.

# ---------------- advanced (rarely needed) ----------------
MAX_TOKENS = 131072        # Qwen4 model card: up to 131,072 final-answer tokens (the server caps it to the window)
COMPLETION_MODE = False    # set by models that have a raw-completion mode (see the form)
IMAGE_MAX_TOKENS = 1024    # vision: largest image the encoder will process (bigger = sharper but more GPU memory)
MODE_NOTE = ""
TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 20, 0.0   # Qwen4 recommended sampling for THINKING mode
REPEAT_PENALTY   = 1.0                           # the model card uses no repetition penalty
PRESENCE_PENALTY = 0.0         # non-thinking mode uses 1.5 (set automatically below)
USE_BUNDLED_TEMPLATE = False   # Qwen4 ships its own tool-capable + reasoning template inside the GGUF
KEEP_TOKENS      = 1024        # when a chat outgrows the window, the first N tokens (system prompt + tools) are never dropped
MIN_FREE_MIB     = 300         # GPU memory that must stay free after loading, so long chats never crash later
PLAN_FREE_MIB    = 150         # planner reserve only; the post-load MIN_FREE_MIB check is the real guard
MAX_SERVER_RESTARTS = 5
# -----------------------------------------------------------
import os, re, sys, json, time, datetime, subprocess, shutil, socket, threading
import requests
from IPython.display import display, HTML

PROFILE = dict(
    NAME="Qwen4-35B-A3B-Ora",
    N_LAYER=40, N_KV_HEAD=2, HEAD_DIM=256,           # hybrid: only 1 layer in 4 keeps a full KV cache
    FULL_ATTN_INTERVAL=4,                            # 10 full-attention layers x 2 KV heads x 256 dims
    INDEXER_KIB=0.266,                               # indexer/token/layer at q8_0: (128 raw + 128 pooled) elems x 34/32 B = 272 B
    YARN_BASE=0,                                     # native 1,048,576 window - no YaRN needed
    CTX_LADDER=[1048576, 524288, 262144, 229376, 196608, 163840, 131072, 114688, 98304, 81920, 65536, 57344, 49152, 40960, 32768, 16384, 8192, 4096],  # granular steps: no 33% cliff between windows
    KV_AUTO_ORDER=["f16", "q8_0", "q4_0"],           # best precision first at a given context; Max still means the biggest window
    OVERHEAD_MIB=900,                                # CUDA context + compute buffers (248K vocabulary, MoE, qwen4exp graph)
    VISION_MIB=1100,                                 # image encoder weights (~0.9 GB) + its compute buffer
    MTP_MIB=500,                                     # NextN head working space when MTP is on (its weights are measured separately in mtp_mib)
    CONTEXT_SHIFT=False,                             # hybrid/recurrent models cannot shift their context
    NATIVE_REASONING=True,                           # Qwen4 thinks natively: use its reasoning_effort template variable
    CONFIG="/content/qwen4_ora_config.json",
    TEMPLATE_STYLE="native", DEFAULT_SYSTEM="",
    IDENTITY="You are Qwen4-35B-A3B-Ora (Ora Computing's GGUF of Qwen's Qwen4-35B-A3B, run by llama.cpp on a Colab GPU), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today's date is {today}.",
)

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
               ".head_count_kv", ".head_count", ".embedding_length", ".key_length", ".nextn_predict_layers"))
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

def kv_mib(ctx, kv, n_layer, n_kv_head, head_dim, indexer_kib=0.0):
    """KV footprint in MiB. `n_layer` is the number of full-attention layers, and the caller adds
    one more when MTP is on (the NextN layer has its own cache). The DSA indexer stores a raw
    128-dim raw key plus a pooled row per token on each of those layers; the cache physically
    stores both rows side by side (256 elems/token/layer), i.e. 0.266 KiB/token/layer at q8_0."""
    bpe = KV_BYTES_PER_ELEM[kv]
    main = 2 * n_layer * n_kv_head * head_dim * bpe * ctx / 1048576
    idx  = indexer_kib * n_layer * ctx * (bpe / KV_BYTES_PER_ELEM["q8_0"]) / 1024
    return main + idx

def plan_candidates(model_mib, total_mib, ladder, target, kv_pref, dims, overhead_mib, min_free_mib, auto_order=None):
    """Ordered (ctx, kv) launch attempts. Largest context first; at equal context the best KV precision first.
    Entries predicted to fit come first; the rest (a safety net if the estimate is too pessimistic) follow."""
    kv_order = {"auto": auto_order or ["q8_0", "q4_0"], "f16": ["f16"], "q8_0": ["q8_0"], "q4_0": ["q4_0"]}[kv_pref]
    sizes = [c for c in ladder if c <= target]
    fit = []
    for c in sizes:
        for kv in kv_order:
            need = model_mib + kv_mib(c, kv, *dims) + overhead_mib + min_free_mib
            if need <= total_mib:
                fit.append((c, kv))
    if fit:
        return fit
    # Nothing is predicted to fit: try only the smallest window with the most compact KV. A
    # "maybe it fits" larger window costs a full 23 GB load and cannot help after a real OOM.
    return [(min(sizes) if sizes else ladder[-1], kv_order[-1])]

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


# ==== PURE-END ====


LOG, TLOG = "/content/llama-server.log", "/content/tunnel.log"
CONFIG = PROFILE["CONFIG"]
WEB_SCRIPT, MCP_CONFIG = "/content/colab_web_mcp.py", "/content/colab_mcp.json"
TEMPLATE_FILE = "/content/chat_template_tools.jinja"
WEBUI_DIR = "/content/webui"
MiB = 1048576
LOCAL = requests.Session()
LOCAL.trust_env = False       # talk to the local server/tunnel directly, never through a proxy

def free_port(start):
    """First port from `start` that nothing else is using."""
    for p in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            try:
                sk.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free port found near {start}")

def secret(name, typed):
    if typed.strip():
        return typed.strip()
    try:
        from google.colab import userdata
        return (userdata.get(name) or "").strip()
    except Exception:
        return ""

def gpu_mem():
    """(used MiB, total MiB) summed over GPUs, or (None, None)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        used = total = 0
        for line in out.strip().splitlines():
            u, t = line.split(",")
            used += int(u); total += int(t)
        return (used, total) if total else (None, None)
    except Exception:
        return None, None

TOGGLE_JS = r'''/* Injected by the notebook (tpuchat-v2): "Allow tool calls" switch inside the chat box,
   right after the + button. Applies instantly - never reloads the page, so a running
   answer (text or reasoning) is never interrupted. The choice is saved per browser. */
(function () {
  "use strict";
  if (window.__tpuchatAllowTools) return;
  window.__tpuchatAllowTools = true;

  var STATE_KEY = "tpuchat.allowTools";
  var TOOL_NAMES = ["web_search", "web_fetch", "web_research"];
  /* localStorage lists the official UI reads exactly once, at startup */
  var STORE_KEYS = ["LlamaUi.alwaysAllowedTools", "LlamaCppWebui.alwaysAllowedTools"];
  /* permission keys the UI derives for these tools (toolKey(): server:/mcp-<id>:/custom:) */
  var PERM_KEYS = [];
  var JUNK_KEYS = [];
  TOOL_NAMES.forEach(function (n) {
    PERM_KEYS.push("server:" + n, "mcp-web:" + n, "mcp-web:" + n.replace(/^web_/, ""), "custom:" + n);
  });
  ["web_web_search", "web_web_fetch", "web_web_research"].forEach(function (n) {
    JUNK_KEYS.push("server:" + n, "mcp-web:" + n, "custom:" + n);
  });
  TOOL_NAMES.forEach(function (n) {
    JUNK_KEYS.push("browser:" + n, "mcp:" + n);
  });

  function isOn() {
    try { var v = localStorage.getItem(STATE_KEY); return v === null ? true : v === "1"; }
    catch (e) { return true; }
  }
  function readList(k) {
    try {
      var a = JSON.parse(localStorage.getItem(k) || "[]");
      return Array.isArray(a) ? a.filter(function (x) { return typeof x === "string"; }) : [];
    } catch (e) { return []; }
  }
  function writeList(k, list) {
    try { localStorage.setItem(k, JSON.stringify(list)); } catch (e) {}
  }
  function cleanAndWrite(k, set) {
    JUNK_KEYS.forEach(function (p) { delete set[p]; });
    writeList(k, Object.keys(set));
  }
  function syncPerms(on) {
    STORE_KEYS.forEach(function (k) {
      var set = {};
      readList(k).forEach(function (x) { set[x] = 1; });
      PERM_KEYS.forEach(function (p) { if (on) set[p] = 1; else delete set[p]; });
      cleanAndWrite(k, set);
    });
  }
  function allowSaved(tool) {
    var keys = ["server:" + tool, "mcp-web:" + tool, "mcp-web:" + tool.replace(/^web_/, ""), "custom:" + tool];
    STORE_KEYS.forEach(function (k) {
      var set = {};
      readList(k).forEach(function (x) { set[x] = 1; });
      keys.forEach(function (p) { set[p] = 1; });
      cleanAndWrite(k, set);
    });
  }
  /* runs before the UI boots: the app picks this list up when it initializes */
  syncPerms(isOn());

  /* -------------- live plumbing (no reload: streaming is never interrupted) -------------- */

  var sessionAll = false;            /* "allow this session" covers all web tools until OFF again */
  var seenCard = { tool: "", t: 0 }; /* built-in permission card the user may act on */

  function isWebTool(t) { return typeof t === "string" && /^web_/.test(t); }

  /* Fetch gate - active only while the switch is OFF. Covers the one case localStorage
     cannot: web tools the UI still holds in its in-memory allowed set from an earlier
     boot, which would otherwise run silently instead of asking. */
  var origFetch = window.fetch.bind(window);
  window.fetch = function () {
    try {
      var input = arguments[0], init = arguments[1];
      var url = typeof input === "string" ? input : (input && input.url) || "";
      var method = ((init && init.method) || (input && input.method) || "GET").toUpperCase();
      if (method === "POST" && /\/tools\/?$/.test(String(url).split("?")[0]) &&
          init && typeof init.body === "string") {
        var tool = null;
        try { tool = (JSON.parse(init.body) || {}).tool; } catch (e) {}
        if (isWebTool(tool) && !isOn() && !sessionAll &&
            !(seenCard.tool === tool && Date.now() - seenCard.t < 8000)) {
          return gate(tool, arguments);
        }
      }
    } catch (e) { /* never break the app */ }
    return origFetch.apply(null, arguments);
  };

  var activeFinish = null;   /* decision callback of the currently open prompt */
  var gateChain = Promise.resolve();
  function gate(tool, args) {
    var run = function () {
      return new Promise(function (resolve) {
        var settled = false;
        var signal = args[1] && args[1].signal;
        function finish(allow, remember) {
          if (settled) return;
          settled = true;
          activeFinish = null;
          hideGateCard();
          if (remember) sessionAll = true;
          if (remember === "saved") allowSaved(tool);
          if (allow) resolve(origFetch.apply(null, args));
          else resolve(new Response(JSON.stringify({
                   error: "Blocked by the user: the Allow tool calls switch is OFF in the chat box. Turn it ON (green) to run web tools without asking."
                 }), { status: 403, statusText: "Blocked",
                      headers: { "Content-Type": "application/json" } }));
        }
        function abortNow() {
          if (settled) return;
          settled = true;
          activeFinish = null;
          hideGateCard();
          resolve(Promise.reject(new DOMException("The tool call was aborted.", "AbortError")));
        }
        if (signal) {
          if (signal.aborted) { abortNow(); return; }
          signal.addEventListener("abort", abortNow, { once: true });
        }
        showGateCard(tool, finish);
      });
    };
    gateChain = gateChain.then(run, run);
    return gateChain;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  var gateEl = null;
  function showGateCard(tool, finish) {
    hideGateCard();
    var d = document.createElement("div");
    d.id = "tpu-gate-card";
    d.setAttribute("role", "dialog");
    d.setAttribute("aria-label", "Tool call permission");
    d.innerHTML = '<div class="t">The model wants to run <b>' + esc(tool) + "</b></div>" +
      '<div class="s">The "Allow tool calls" switch is OFF, so this call needs your OK.</div>' +
      '<div class="row">' +
      '<button type="button" data-a="once">Allow once</button>' +
      '<button type="button" data-a="session">Allow this session</button>' +
      '<button type="button" data-a="saved">Always allow</button>' +
      '<button type="button" data-a="deny" class="deny">Deny</button>' +
      "</div>";
    d.addEventListener("click", function (e) {
      var b = e.target && e.target.closest ? e.target.closest("button[data-a]") : null;
      if (!b) return;
      var a = b.getAttribute("data-a");
      finish(a !== "deny", a === "session" ? "session" : (a === "saved" ? "saved" : null));
    });
    (document.body || document.documentElement).appendChild(d);
    gateEl = d;
    activeFinish = finish;
  }
  function hideGateCard() {
    if (gateEl) { try { gateEl.remove(); } catch (e) {} gateEl = null; }
  }
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && activeFinish) activeFinish(false, null);
  }, true);

  /* Watch the built-in permission card ("Allow use of <tool> ..."). While the switch is
     ON, approve it automatically (only needed when the in-memory set is missing keys,
     e.g. the switch was turned ON mid-session). While OFF, just remember it so a call
     the user just approved by hand is never asked twice. */
  function scanForCard() {
    var btns = document.getElementsByTagName("button");
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if ((b.textContent || "").trim() !== "Allow once") continue;
      var root = b.parentElement, cardText = "";
      for (var k = 0; k < 7 && root; k++, root = root.parentElement) {
        cardText = root.textContent || "";
        if (cardText.indexOf("Allow use of ") >= 0) break;
      }
      if (cardText.indexOf("Allow use of ") < 0) continue;
      var m = cardText.match(/Allow use of\s+([A-Za-z0-9_.-]+)/);
      if (m) { seenCard.tool = m[1]; seenCard.t = Date.now(); }
      if (isOn() && !b.dataset.tpuDone) {
        b.dataset.tpuDone = "1";
        try { b.click(); } catch (e) {}
      }
    }
  }

  /* -------------- the switch, rendered inside the composer after the + button -------------- */

  var CSS_TEXT =
    "#tpu-allow-tools{display:inline-flex;align-items:center;gap:7px;height:32px;padding:0 12px;" +
    "border-radius:999px;border:1px solid rgba(148,163,184,.35);background:rgba(100,116,139,.14);" +
    "color:inherit;opacity:.85;font:600 12px/1 ui-sans-serif,system-ui,-apple-system,sans-serif;" +
    "cursor:pointer;user-select:none;white-space:nowrap;flex:0 0 auto;" +
    "transition:border-color .15s,background .15s,opacity .15s}" +
    "#tpu-allow-tools:hover{opacity:1;border-color:rgba(148,163,184,.6)}" +
    "#tpu-allow-tools .dot{width:8px;height:8px;border-radius:50%;background:#64748b;flex:0 0 auto;" +
    "transition:background .15s,box-shadow .15s}" +
    "#tpu-allow-tools.on{border-color:rgba(34,197,94,.55);background:rgba(34,197,94,.13);opacity:1}" +
    "#tpu-allow-tools.on .dot{background:#22c55e;box-shadow:0 0 7px rgba(34,197,94,.8)}" +
    "#tpu-allow-tools.on .lbl{color:#16a34a}" +
    "#tpu-allow-tools .lbl-short{display:none}" +
    "#tpu-gate-card{position:fixed;left:50%;bottom:96px;transform:translateX(-50%);z-index:2147483000;" +
    "width:min(440px,calc(100vw - 24px));padding:14px 16px;border-radius:14px;color:#e2e8f0;" +
    "background:#0f172a;border:1px solid rgba(148,163,184,.3);box-shadow:0 12px 40px rgba(0,0,0,.45);" +
    "font:400 13px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif;animation:tpu-pop .16s ease-out}" +
    "#tpu-gate-card .t{font-weight:600;margin-bottom:2px}" +
    "#tpu-gate-card .s{opacity:.75;margin-bottom:10px}" +
    "#tpu-gate-card .row{display:flex;flex-wrap:wrap;gap:8px}" +
    "#tpu-gate-card button{all:unset;cursor:pointer;padding:6px 12px;border-radius:8px;" +
    "font:600 12px/1 ui-sans-serif,system-ui,sans-serif;color:inherit;" +
    "border:1px solid rgba(148,163,184,.4);background:rgba(148,163,184,.12)}" +
    "#tpu-gate-card button:hover{background:rgba(148,163,184,.24)}" +
    "#tpu-gate-card button.deny{border-color:rgba(239,68,68,.5);color:#f87171}" +
    "@keyframes tpu-pop{from{opacity:0;transform:translateX(-50%) translateY(6px)}" +
    "to{opacity:1;transform:translateX(-50%) translateY(0)}}" +
    "@media (prefers-color-scheme: dark){#tpu-allow-tools.on .lbl{color:#4ade80}}" +
    "@media (prefers-color-scheme: light){#tpu-gate-card{background:#fff;color:#0f172a;" +
    "border-color:#cbd5e1;box-shadow:0 12px 40px rgba(15,23,42,.18)}}" +
    "@media (max-width:640px){#tpu-allow-tools{height:28px;padding:0 9px;gap:5px;font-size:11px}" +
    "#tpu-allow-tools .lbl-long{display:none}#tpu-allow-tools .lbl-short{display:inline}" +
    "#tpu-gate-card{bottom:84px}}";

  var chip = null;
  function paint() {
    if (!chip) return;
    var on = isOn();
    chip.classList.toggle("on", on);
    chip.setAttribute("aria-checked", on ? "true" : "false");
    var long = chip.querySelector(".lbl-long"), short = chip.querySelector(".lbl-short");
    if (long) long.textContent = "Allow tool calls: " + (on ? "ON" : "OFF");
    if (short) short.textContent = "Tools: " + (on ? "ON" : "OFF");
  }
  function buildChip() {
    try {
      var css = document.createElement("style");
      css.id = "tpu-allow-tools-css";
      css.textContent = CSS_TEXT;
      document.head.appendChild(css);
    } catch (e) {}
    var b = document.createElement("button");
    b.id = "tpu-allow-tools";
    b.type = "button";
    b.setAttribute("role", "switch");
    b.setAttribute("aria-label", "Allow tool calls");
    b.title = "ON: web tools (search / fetch) run without asking. OFF: each web tool call asks first. " +
      "Applies instantly - no reload, typing and generating continue undisturbed.";
    b.innerHTML = '<span class="dot"></span><span class="lbl lbl-long"></span><span class="lbl lbl-short"></span>';
    /* keep the composer textarea focused and never trigger the + menu or a form submit */
    ["mousedown", "pointerdown", "touchstart", "touchend"].forEach(function (ev) {
      b.addEventListener(ev, function (e) { e.preventDefault(); e.stopPropagation(); });
    });
    b.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
      var next = !isOn();
      try { localStorage.setItem(STATE_KEY, next ? "1" : "0"); } catch (err) {}
      syncPerms(next);
      if (!next) sessionAll = false;   /* a fresh OFF period asks again */
      paint();
      /* turning ON while a call is waiting for permission: let it through */
      if (next && activeFinish) activeFinish(true, "session");
      try {
        window.dispatchEvent(new StorageEvent("storage", { key: STATE_KEY, newValue: next ? "1" : "0" }));
      } catch (err) {}
    });
    paint();
    return b;
  }
  function ensureChip() {
    var host = document.querySelector("button.file-upload-button");
    if (!host || !host.isConnected) return false;
    if (!chip) chip = buildChip();
    /* preferred spot: the left group that holds the + button, next to it */
    var group = host.closest(".mr-auto") || host.parentElement;
    if (!group) return false;
    if (chip.isConnected && chip.parentElement === group) return true;
    try { group.appendChild(chip); paint(); } catch (e) { return false; }
    return true;
  }

  window.addEventListener("storage", function (e) {
    if (e && e.key === STATE_KEY) { try { paint(); } catch (err) {} }
  });

  /* -------------- keep-alive: survive Svelte re-renders and route changes -------------- */

  var scanTimer = 0, chipTimer = 0;
  function scheduleScan() {
    if (scanTimer) return;
    scanTimer = setTimeout(function () { scanTimer = 0; try { scanForCard(); } catch (e) {} }, 120);
  }
  function scheduleChip() {
    if (chipTimer) return;
    chipTimer = setTimeout(function () { chipTimer = 0; try { ensureChip(); } catch (e) {} }, 150);
  }
  function start() {
    try {
      var mo = new MutationObserver(function (muts) {
        scheduleChip();
        for (var i = 0; i < muts.length; i++) {
          var nodes = muts[i].addedNodes;
          for (var j = 0; j < nodes.length; j++) {
            var n = nodes[j];
            if (n.nodeType === 1 && (n.textContent || "").indexOf("Allow use of ") >= 0) {
              scheduleScan();
              return;
            }
          }
        }
      });
      mo.observe(document.documentElement, { childList: true, subtree: true });
    } catch (e) {}
    setInterval(function () {
      try { ensureChip(); } catch (e) {}
      try { scanForCard(); } catch (e) {}
    }, 1500);
    try { ensureChip(); } catch (e) {}
    console.info("[tpuchat] Allow tool calls switch installed (in the chat box, next to +)");
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();'''


WEB_MCP_SOURCE = r'''#!/usr/bin/env python3
"""Colab web tools: a tiny stdio MCP server for llama-server (--mcp-servers-config).

Gives the model web_search / web_fetch (and web_research when a Parallel key is set), backed by:
  parallel   - Parallel MCP (https://mcp.parallel.ai/mcp), free without a key
  exa        - Exa MCP (https://mcp.exa.ai/mcp), free tier is rate limited, key optional
  duckduckgo - DuckDuckGo search (ddgs) + direct page download, no key
If the chosen backend fails (rate limit, network, timeout) the next one is tried, and EVERY call is
bounded by a hard deadline (WEB_DEADLINE, default 80 s): a slow backend can never leave the chat
hanging, and the answer always comes back before a proxy (Cloudflare: 100 s) would cut the request.

Settings come from environment variables set by the notebook:
  WEB_BACKEND        parallel | exa | duckduckgo        (default parallel)
  PARALLEL_API_KEY   optional, higher limits + adds web_research
  EXA_API_KEY        optional
  WEB_FALLBACK       1 = try other backends on failure  (default 1)
  WEB_MAX_CHARS      cap on characters returned per call (set by the notebook from the context size)
  WEB_DEADLINE       hard limit in seconds for one tool call (default 80)
Only JSON-RPC goes to stdout; diagnostics go to stderr.
"""
import json, os, re, sys, time, html, threading, socket, ipaddress, urllib.request, urllib.error, urllib.parse

BACKEND = os.environ.get("WEB_BACKEND", "parallel").strip().lower() or "parallel"
PARALLEL_KEY = os.environ.get("PARALLEL_API_KEY", "").strip()
EXA_KEY = os.environ.get("EXA_API_KEY", "").strip()
FALLBACK = os.environ.get("WEB_FALLBACK", "1") != "0"
MAX_CHARS = int(os.environ.get("WEB_MAX_CHARS", "12000") or 12000)
DEADLINE = float(os.environ.get("WEB_DEADLINE", "80") or 80)
HTTP_TIMEOUT = 25
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"


def log(*a):
    print("[colab-web]", *a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- remote MCP client
class RemoteMCP:
    """Minimal Streamable-HTTP MCP client (JSON or SSE replies)."""

    def __init__(self, url, headers=None, timeout=HTTP_TIMEOUT):
        self.url, self.timeout, self.sid = url, timeout, None
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "User-Agent": "colab-llama/5"}
        self.headers.update(headers or {})
        self._id = 0

    def _post(self, payload, want_reply=True):
        h = dict(self.headers)
        if self.sid:
            h["Mcp-Session-Id"] = self.sid
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                sid = r.headers.get("Mcp-Session-Id")
                if sid:
                    self.sid = sid
                ctype = (r.headers.get("Content-Type") or "").lower()
                body = r.read().decode("utf-8", errors="replace")   # always UTF-8 (no mojibake)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} from {self.url}: {detail}")
        if not want_reply:
            return None
        msgs = []
        if "event-stream" in ctype:
            data_lines = []
            for line in body.splitlines() + [""]:          # SSE: blank line ends an event
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
                elif line.strip() == "":
                    if data_lines:
                        try:
                            msgs.append(json.loads("\n".join(data_lines)))
                        except ValueError:
                            pass
                        data_lines = []
        elif body.strip():
            j = json.loads(body)
            msgs = j if isinstance(j, list) else [j]
        for m in msgs:
            if isinstance(m, dict) and m.get("id") == payload.get("id"):
                return m
        for m in msgs:                                      # some servers reply with id null on errors
            if isinstance(m, dict) and "error" in m:
                return m
        raise RuntimeError("No reply from MCP server")

    def _rpc(self, method, params=None):
        self._id += 1
        reply = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        if "error" in reply:
            err = reply["error"]
            raise RuntimeError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
        return reply.get("result", {})

    def call(self, tool, args):
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "colab-llama", "version": "5"}})
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, want_reply=False)
        except Exception:
            pass
        res = self._rpc("tools/call", {"name": tool, "arguments": args})
        text = result_text(res)
        if res.get("isError"):
            raise RuntimeError(text or "tool error")
        return text


def result_text(res):
    parts = []
    for c in res.get("content") or []:
        if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
            parts.append(c["text"])
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False, indent=1))
    return "\n".join(parts).strip()


# ----------------------------------------------------------------- backends  (each takes: args, timeout)
def _queries(a):
    q = a.get("query") or ""
    qs = a.get("search_queries") or []
    if isinstance(qs, str):
        qs = [qs]
    qs = [str(x).strip() for x in qs if str(x).strip()]
    if q.strip() and q.strip() not in qs:
        qs.insert(0, q.strip())
    return qs[:5]


def _urls(a):
    u = a.get("urls") or a.get("url") or []
    if isinstance(u, str):
        u = re.split(r"[\s,]+", u)
    out = []
    for x in u:
        x = str(x).strip().strip("<>\"'")
        if x and not re.match(r"^https?://", x, re.I):
            x = "https://" + x
        if x and x not in out:
            out.append(x)
    return out[:10]


def _phdr():
    return {"Authorization": f"Bearer {PARALLEL_KEY}"} if PARALLEL_KEY else {}


def parallel_search(a, timeout):
    qs = _queries(a)
    objective = (a.get("objective") or "").strip() or (qs[0] if qs else "")
    return RemoteMCP("https://mcp.parallel.ai/mcp", _phdr(), timeout).call(
        "web_search", {"objective": objective[:4000], "search_queries": qs or [objective[:200]]})


def parallel_fetch(a, timeout):
    args = {"urls": _urls(a)}
    if a.get("objective"):
        args["objective"] = str(a["objective"])[:200]
    if a.get("full_content"):
        args["full_content"] = True
    return RemoteMCP("https://mcp.parallel.ai/mcp", _phdr(), timeout).call("web_fetch", args)


def parallel_research(a, timeout):
    args = {"input": str(a.get("question") or a.get("input") or a.get("query") or "")[:20000]}
    return RemoteMCP("https://mcp.parallel.ai/mcp", _phdr(), timeout).call("web_research", args)


def _exa(timeout):
    hdr = {"Authorization": f"Bearer {EXA_KEY}"} if EXA_KEY else {}
    return RemoteMCP("https://mcp.exa.ai/mcp", hdr, timeout)


def exa_search(a, timeout):
    qs = _queries(a)
    args = {"query": " ".join(qs[:1]) or a.get("objective", ""), "numResults": 8}
    if a.get("objective"):
        args["objective"] = str(a["objective"])[:4000]
    return _exa(timeout).call("web_search_exa", args)


def exa_fetch(a, timeout):
    return _exa(timeout).call("web_fetch_exa", {"urls": _urls(a),
                                                "maxCharacters": 60000 if a.get("full_content") else 8000})


def ddg_search(a, timeout):
    try:
        from ddgs import DDGS
    except ImportError:
        raise RuntimeError("ddgs is not installed (pip install ddgs)")
    out, seen = [], set()
    for q in _queries(a)[:3] or [a.get("objective", "")]:
        try:
            hits = DDGS(timeout=min(15, timeout)).text(q, max_results=8) or []
        except TypeError:                       # very old ddgs without the timeout kwarg
            hits = DDGS().text(q, max_results=8) or []
        for r in hits:
            url = r.get("href") or r.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            out.append(f"## {r.get('title','')}\nURL: {url}\n{r.get('body','')}")
    if not out:
        raise RuntimeError("DuckDuckGo returned no results")
    return "\n\n".join(out)


def _check_public_url(url):
    """Refuse non-public fetch targets: localhost, LAN and cloud-metadata addresses are
    never legitimate search results, and a prompt-injected page must not steer this tool
    at them. Best-effort: the name is resolved again when connecting."""
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".lan", ".home")):
        raise RuntimeError(f"blocked non-public host: {host or url}")
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except OSError as e:
        raise RuntimeError(f"cannot resolve {host}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise RuntimeError(f"blocked non-public address {ip} for {host}")
    return url


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_CheckedRedirect())


def _download(url, timeout):
    _check_public_url(url)   # also re-checked on every redirect by _CheckedRedirect
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*;q=0.8"})
    with _OPENER.open(req, timeout=timeout) as r:
        raw = r.read(3_000_000)
        cs = r.headers.get_content_charset() or "utf-8"
        ctype = (r.headers.get("Content-Type") or "").lower()
    try:
        txt = raw.decode(cs, errors="replace")
    except LookupError:
        txt = raw.decode("utf-8", errors="replace")
    if "html" not in ctype and "<html" not in txt[:2000].lower():
        return txt
    try:
        import trafilatura
        ext = trafilatura.extract(txt, url=url, include_links=False, include_tables=True,
                                  output_format="markdown")
        if ext and len(ext) > 200:
            return ext
    except Exception:
        pass
    txt = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", txt)
    txt = re.sub(r"(?s)<[^>]+>", " ", txt)
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n\n", html.unescape(txt))).strip()


def direct_fetch(a, timeout):
    urls, parts = _urls(a), []
    if not urls:
        raise RuntimeError("no valid URL given")
    per = max(3000, MAX_CHARS // len(urls))
    for u in urls[:5]:
        try:
            parts.append(f"# {u}\n{_download(u, min(timeout, 20))[:per]}")
        except Exception as e:
            parts.append(f"# {u}\n(could not load: {e})")
    return "\n\n".join(parts)


SEARCH = {"parallel": parallel_search, "exa": exa_search, "duckduckgo": ddg_search}
FETCH = {"parallel": parallel_fetch, "exa": exa_fetch, "duckduckgo": direct_fetch}


def _call_bounded(fn, args, seconds):
    """Run fn(args, seconds) in a worker thread and give up after `seconds` (the worker is a daemon)."""
    box = {}

    def work():
        try:
            box["r"] = fn(args, seconds)
        except BaseException as e:          # noqa: BLE001 - reported to the caller
            box["e"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(max(0.5, seconds))
    if t.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f}s")
    if "e" in box:
        raise box["e"]
    return box["r"]


def run_with_fallback(table, args, budget=None):
    """Try the chosen backend, then the others; the WHOLE call is bounded by `budget` seconds."""
    t0 = time.time()
    budget = DEADLINE if budget is None else budget
    order = [BACKEND] + ([b for b in ("parallel", "duckduckgo", "exa") if b != BACKEND] if FALLBACK else [])
    errors = []
    todo = [b for b in order if b in table]
    for i, b in enumerate(todo):
        left = budget - (time.time() - t0)
        if left < 3:
            errors.append(f"{b}: skipped (out of time)")
            break
        # fair slice: a hung backend must never starve the fallbacks that come after it
        per = min(HTTP_TIMEOUT, max(3.0, (left - 1) / (len(todo) - i)))
        try:
            text = _call_bounded(table[b], args, per)
            if text and text.strip():
                note = "" if b == BACKEND else f"[results from {b}; {BACKEND} was unavailable]\n"
                return note + text
            raise RuntimeError("empty result")
        except Exception as e:              # noqa: BLE001
            msg = str(e) or type(e).__name__
            log(f"{b} failed: {msg[:300]}")
            errors.append(f"{b}: {msg[:160]}")
    raise RuntimeError("all web backends failed - " + " | ".join(errors))


def trim(text, limit):
    if len(text) <= limit:
        return text
    cut = text[:limit]
    nl = cut.rfind("\n")
    if nl > limit * 0.7:
        cut = cut[:nl]
    return cut + "\n\n[...truncated to fit the context window]"


# ----------------------------------------------------------------- MCP server side
TOOLS = [
    {"name": "search",
     "description": ("Search the web for current information. Returns titles, URLs and text excerpts. "
                     "Use for anything recent, factual, or that you are unsure about."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Short keyword search query, 3-8 words."},
         "objective": {"type": "string", "description": "Optional: one sentence on what you want to find."}},
         "required": ["query"]}},
    {"name": "fetch",
     "description": "Read one or more web pages (e.g. URLs from web_search) and return their main text.",
     "inputSchema": {"type": "object", "properties": {
         "urls": {"type": "array", "items": {"type": "string"}, "description": "Page URLs to read (1-3)."},
         "objective": {"type": "string", "description": "Optional: what to look for on the pages."},
         "full_content": {"type": "boolean", "description": "Return the whole page instead of the relevant parts."}},
         "required": ["urls"]}},
]
if BACKEND == "parallel" and PARALLEL_KEY:
    TOOLS.append({"name": "research",
                  "description": ("Deep research on ONE broad question; returns a cited answer. Slow (up to ~80 s) "
                                  "and uses credits - prefer search + fetch unless the question needs many sources."),
                  "inputSchema": {"type": "object", "properties": {
                      "question": {"type": "string", "description": "The research question."}},
                      "required": ["question"]}})


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None                                          # notification
    if method == "initialize":
        pv = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
        return {"protocolVersion": pv, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "colab-web", "version": "5.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        p = msg.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"query": args}
        if not isinstance(args, dict):
            args = {"query": str(args)}
        try:
            if name in ("search", "web_search"):
                if not _queries(args) and not args.get("objective"):
                    raise RuntimeError("web_search needs a 'query'")
                text = run_with_fallback(SEARCH, args)
            elif name in ("fetch", "web_fetch"):
                if not _urls(args):
                    raise RuntimeError("web_fetch needs at least one URL in 'urls'")
                text = run_with_fallback(FETCH, args)
            elif name in ("research", "web_research"):
                if not PARALLEL_KEY:
                    raise RuntimeError("web_research needs a Parallel API key")
                text = _call_bounded(parallel_research, args, max(10, DEADLINE - 3))
            else:
                raise RuntimeError(f"unknown tool {name}")
            return {"content": [{"type": "text", "text": trim(text, MAX_CHARS)}], "isError": False}
        except Exception as e:                  # noqa: BLE001
            note = ("Web tool error: " + (str(e) or type(e).__name__) +
                    "\n(Do not repeat the same call. Either try ONE differently-worded query, or answer now "
                    "from your own knowledge and say that the live lookup failed.)")
            return {"content": [{"type": "text", "text": note}], "isError": True}
    raise KeyError(method)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        msgs = msg if isinstance(msg, list) else [msg]
        for m in msgs:
            if not isinstance(m, dict):
                continue
            try:
                res = handle(m)
                if res is None:
                    continue
                out = {"jsonrpc": "2.0", "id": m.get("id"), "result": res}
            except KeyError:
                out = {"jsonrpc": "2.0", "id": m.get("id"),
                       "error": {"code": -32601, "message": f"Method not found: {m.get('method')}"}}
            except Exception as e:              # noqa: BLE001
                out = {"jsonrpc": "2.0", "id": m.get("id"), "error": {"code": -32603, "message": str(e)}}
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


def patch_webui(index_path):
    try:
        with open(index_path, encoding="utf-8") as f:
            html = f.read()
        tag = "<script>" + TOGGLE_JS + "</script>\n"
        if "</head>" in html:
            html = html.replace("</head>", tag + "</head>", 1)
        elif "<body" in html:
            html = html.replace("<body", tag + "<body", 1)
        else:
            html = tag + html
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(html)
        return True
    except OSError:
        return False

def ensure_webui(cfg):
    """Copy the official chat UI (prepared by Cell 1, or downloaded now) and add the Allow-tool-calls switch."""
    src = cfg.get("webui_src") or "/content/webui_src"
    dest = "/content/webui"                 # fixed destination: reruns after a failure must recover
    try:
        if not os.path.isfile(os.path.join(src, "index.html")):
            tag = cfg.get("ui_tag") or cfg.get("tag")
            print(f"\u23f3 Downloading the chat UI ({tag})...")
            r = requests.get(f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-ui.tar.gz", timeout=180)
            r.raise_for_status()
            with open("/content/webui.tar.gz", "wb") as f:
                f.write(r.content)
            extract_ui("/content/webui.tar.gz", src)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(src, dest)
        if patch_webui(os.path.join(dest, "index.html")):
            print("\u2705 Chat UI ready (with the Allow tool calls switch)")
        else:
            print("\u26a0\ufe0f Chat UI ready, but the Allow tool calls switch could not be added (the UI asks per tool call instead).")
        return dest
    except Exception as e:                      # noqa: BLE001
        # Never let a UI download failure cost a 23 GB model load: the API still starts,
        # and the next run of this cell retries the UI download.
        print(f"\u26a0\ufe0f Could not prepare the chat UI ({str(e)[:120]}). "
              "The model API will still start; re-run this cell to retry the UI.")
        return ""

# ---------------- system prompt (identity + web workflow + reasoning protocol) ----------------
def build_system_message():
    if COMPLETION_MODE:
        return ""
    today = datetime.date.today().strftime("%A, %B %d, %Y")
    parts = [PROFILE["IDENTITY"].format(today=today)]
    if WEB_BACKEND != "off":
        guide = ("WEB TOOLS: you can call web_search (short keyword query, 3-8 words) and web_fetch (read specific URLs). "
                 "Use them for anything recent, factual or uncertain. Workflow: search, then fetch the 1-3 most relevant pages "
                 "if the excerpts are not enough, then WRITE THE ANSWER. Make at most about 6 tool calls for one question, never "
                 "repeat an identical call, and ALWAYS finish with a complete written answer that cites the URLs you used - "
                 "never stop right after a tool result. If a tool returns an error or times out, say so briefly and continue "
                 "with what you know, or try one differently-worded query.")
        if PKEY and WEB_BACKEND == "parallel":
            guide += " web_research is slow and uses credits: only for broad questions that need many sources."
        parts.append(guide)
    if not PROFILE.get("NATIVE_REASONING"):
        parts.append(REASONING_GUIDE[REASONING_KEY])
    return "\n\n".join(parts)

REASONING_GUIDE = {
    "max": ("REASONING MODE: MAX. Before every answer, think deeply and step by step inside <think>...</think>: restate the task, "
            "list what is known and unknown, break the problem into sub-problems, consider at least two approaches, work through "
            "them carefully, double-check commands, numbers and assumptions, hunt for mistakes in your own reasoning, and decide "
            "which tools (if any) to call. Take as much space as you need - depth and correctness matter more than brevity. "
            "After </think>, write the final answer clearly (no hidden reasoning there). After every tool result, think again "
            "inside <think>...</think> before continuing. Always close </think> before calling a tool or answering."),
    "high": ("REASONING MODE: HIGH. Before answering, think step by step inside <think>...</think> (up to roughly 2,000 words): "
             "break the task down, compare approaches, verify the result. After </think>, give the final answer. After a tool result, "
             "think briefly again. Always close </think> before calling a tool or answering."),
    "medium": ("REASONING MODE: MEDIUM. Before answering, reason briefly inside <think>...</think> (up to roughly 500 words): the key facts, "
               "the plan, a quick check. After </think>, give the final answer. Always close </think> before calling a tool or answering."),
    "low": ("REASONING MODE: LOW. Before answering, jot down a very short plan inside <think>...</think> (a few sentences), "
            "then give the final answer after </think>."),
    "off": "REASONING MODE: OFF. Answer directly and concisely without a <think> block.",
}

# ---------------- parse the form ----------------
_m = re.match(r"\d+", CONTEXT_WINDOW.strip())
TARGET_CONTEXT = int(_m.group()) if _m else PROFILE["CTX_LADDER"][0]      # "Max ..." -> the top of the ladder
KV_PREF = KV_CACHE.split()[0].lower()
if KV_PREF not in ("auto", "f16", "q8_0", "q4_0"):
    KV_PREF = "auto"
REASONING_KEY = REASONING.split()[0].lower()
if REASONING_KEY not in ("max", "high", "low", "off"):
    REASONING_KEY = "max"
REASONING_EFFORT = {"max": "xhigh", "high": "high", "low": "low", "off": "off"}[REASONING_KEY]
REASONING_BUDGET = {"max": -1, "high": 32768, "low": 4096, "off": 0}[REASONING_KEY]
WEB_BACKEND = {"parallel": "parallel", "exa": "exa", "duckduckgo": "duckduckgo"}.get(WEB_SEARCH.split()[0].lower(), "off")
LINK_MODE = PUBLIC_LINK.split()[0].lower()
if LINK_MODE not in ("cloudflare", "off"):
    LINK_MODE = "cloudflare"

# ---------------- model-specific: Qwen's recommended sampling differs between thinking and non-thinking ----------------
if REASONING_KEY == "off":
    TEMP, TOP_P, TOP_K, MIN_P = 0.7, 0.8, 20, 0.0   # Qwen4 recommended sampling for NON-thinking mode
    PRESENCE_PENALTY = 1.5                           # recommended with thinking disabled

if not os.path.exists(CONFIG):
    raise RuntimeError("Run Cell 1 first.")
with open(CONFIG) as _f:
    cfg = json.load(_f)
BIN, MODEL_PATH, CF, QUANT = cfg["bin"], cfg["model"], cfg["cloudflared"], cfg["quant"]
if cfg.get("repo") != "oracomputing/Qwen4-35B-A3B-Ora-GGUF" or QUANT not in ("2.6bpw", "3.5bpw") or "Ora-" not in os.path.basename(MODEL_PATH):
    raise RuntimeError(f"This config belongs to another notebook (repo={cfg.get('repo')!r}, quant={QUANT!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook's Cell 1 first.")
LD_PATH = cfg.get("ld_library_path", "")
if LD_PATH:
    os.environ["LD_LIBRARY_PATH"] = LD_PATH + (":" + os.environ["LD_LIBRARY_PATH"]
                                               if os.environ.get("LD_LIBRARY_PATH") else "")
for _p in dict.fromkeys([BIN, MODEL_PATH] + list(cfg.get("parts") or [])):
    if not os.path.exists(_p):
        raise RuntimeError(f"Missing {_p}. Run Cell 1 again.")
if LINK_MODE == "cloudflare" and not os.path.exists(CF):
    LINK_MODE = "off"
if LINK_MODE == "cloudflare" and not os.path.exists(CF):
    LINK_MODE = "off"
    print("\u26a0\ufe0f cloudflared is missing - continuing without a public link. "
          "Re-run Cell 1 (or set PUBLIC_LINK to Off) to silence this.")

PKEY = secret("PARALLEL_API_KEY", PARALLEL_API_KEY) if WEB_BACKEND != "off" else ""
EKEY = secret("EXA_API_KEY", EXA_API_KEY) if WEB_BACKEND != "off" else ""

# ---------------- model facts (from the GGUF itself) ----------------
try:
    META = read_gguf_meta(MODEL_PATH)
except Exception as _e:                         # noqa: BLE001
    print(f"\u26a0\ufe0f Could not read the GGUF header ({_e}); using built-in model facts.")
    META = {}
N_LAYER, N_KV_HEAD, HEAD_DIM, CTX_TRAIN = model_dims(META, PROFILE)
N_LAYER_ALL = N_LAYER
if PROFILE.get("FULL_ATTN_INTERVAL"):           # hybrid model: only every Nth layer keeps a full KV cache
    N_LAYER = max(1, N_LAYER // PROFILE["FULL_ATTN_INTERVAL"])
NEXTN_LAYERS = 1                                # MTP/NextN blocks, read from the GGUF header below
_nextn = META.get(f"{META.get('general.architecture', '')}.nextn_predict_layers")
if _nextn is not None:
    try:
        NEXTN_LAYERS = max(0, int(_nextn))
    except (TypeError, ValueError):
        NEXTN_LAYERS = 1
MTP_ON = bool(globals().get("MTP", True))
# The NextN/MTP layer is a full-attention block with its own small cache; it is added to the
# planner's dimensions inside launch_best_once(), where MTP can still be turned off by a fallback.
TRUNK_MIB = float(cfg.get("gpu_mib") or cfg.get("nonple_mib") or (os.path.getsize(MODEL_PATH) / MiB))   # PLE table stays on SSD
MTP_MIB = float(cfg.get("mtp_mib") or 0)        # NextN/MTP head weights (loaded only while MTP is on)
def model_mib():
    """GPU-resident weights: trunk + the MTP head only while MTP speculative decoding is on."""
    return TRUNK_MIB + (MTP_MIB if MTP_ON else 0.0)
PLE_GB = float(cfg.get("ple_gb") or 0)
ALIAS = f"{PROFILE['NAME']}-{QUANT}"

# ---------------- vision (image input through the mmproj file) ----------------
MMPROJ = cfg.get("mmproj", "")
VISION_STATE = "off"                            # "gpu" -> "cpu" -> "off": degraded automatically if it fails
if globals().get("VISION", False) and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "gpu"
elif globals().get("VISION", False):
    print("\u26a0\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")

# ---------------- chat template ----------------
# Qwen4's stock template raises an error for two "conflicting" reasoning combinations. The
# official chat UI sends enable_thinking=false on its own (e.g. when it writes a chat title),
# and clients that toggle thinking without also clearing --reasoning-effort would get HTTP 400.
# Coercing the conflict keeps every such request working; the explicit choice still wins.
_TMPL_THINK_ON_RAISE = "{{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}"
_TMPL_THINK_OFF_RAISE = "{{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}"

def sanitize_native_template(t):
    """Rewrite only the two conflict branches; every other line of the model template is untouched.

    Exact-string match first (the shipped GGUF); if the wording ever changes upstream,
    fall back to matching the branch shape so the patch does not silently stop applying.
    Either branch may be rewritten on its own."""
    out = t.replace(_TMPL_THINK_ON_RAISE, "{%- set reasoning_effort = 'high' -%}")
    out = out.replace(_TMPL_THINK_OFF_RAISE, "{%- set reasoning_effort = 'off' -%}")
    if "Conflicting thinking settings: enable_thinking=true" in out or "Conflicting thinking settings: enable_thinking=false" in out:
        out, n1 = re.subn(r"\{\{- raise_exception\('Conflicting thinking settings: enable_thinking=true[^']*'\) -\}\}",
                          "{%- set reasoning_effort = 'high' -%}", out)
        out, n2 = re.subn(r"\{\{- raise_exception\('Conflicting thinking settings: enable_thinking=false.*?\) -\}\}",
                          "{%- set reasoning_effort = 'off' -%}", out, flags=re.S)
        if not (n1 or n2):
            return None
    return out if out != t else None

def prepare_template():
    emb = META.get("tokenizer.chat_template", "") or ""
    embedded_has_tools = "<tool_call>" in emb
    style = PROFILE["TEMPLATE_STYLE"]
    if style == "native":
        note = "the model's own native template (thinking and tool calls built in)"
        if not emb:
            note += " - WARNING: the GGUF carries no chat template, llama.cpp will fall back to ChatML"
            return False, note
        fixed = sanitize_native_template(emb)
        if fixed:
            with open(TEMPLATE_FILE, "w", encoding="utf-8") as f:
                f.write(fixed)
            return True, ("the model's own native template (thinking and tool calls built in; "
                          "conflicting reasoning toggles are coerced instead of rejected)")
        note += " - note: the template file is left to llama.cpp"
        return False, note
    if USE_BUNDLED_TEMPLATE or not embedded_has_tools or style in ("raw", "llama2"):
        with open(TEMPLATE_FILE, "w", encoding="utf-8") as f:
            f.write(build_chat_template(style, PROFILE["DEFAULT_SYSTEM"]))
        if style == "raw":
            return True, "raw pass-through template (what you type is the prompt, nothing is added)"
        if style == "llama2":
            return True, "bundled Code-Llama [INST] chat template" + (" with tool support" if WEB_BACKEND != "off" else "")
        return True, ("bundled tool-calling template" +
                      ("" if embedded_has_tools else " (the model's own template has no tool support)"))
    return False, "the model's own template"

USE_TEMPLATE_FILE, TEMPLATE_NOTE = prepare_template()

# ---------------- web tools (stdio MCP server) ----------------
def write_mcp_config(ctx):
    open(WEB_SCRIPT, "w").write(WEB_MCP_SOURCE)
    env = {"WEB_BACKEND": WEB_BACKEND, "WEB_FALLBACK": "1" if AUTO_FALLBACK else "0",
           "PARALLEL_API_KEY": PKEY, "EXA_API_KEY": EKEY, "PYTHONIOENCODING": "utf-8",
           "WEB_MAX_CHARS": str(tool_cap_chars(ctx)), "WEB_DEADLINE": "80"}
    json.dump({"mcpServers": {"web": {"command": sys.executable, "args": ["-u", WEB_SCRIPT],
                                      "env": env, "timeout_ms": 120000}}}, open(MCP_CONFIG, "w"))
    for _f in (MCP_CONFIG, WEB_SCRIPT):
        try:
            os.chmod(_f, 0o600)                 # the config embeds the API keys
        except OSError:
            pass
    return env

def probe_web(env):
    print(f"\u23f3 Testing web search ({WEB_BACKEND})... ", end="", flush=True)
    try:
        probe = "\n".join(json.dumps(m) for m in [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "search", "arguments": {"query": "llama.cpp github"}}}]) + "\n"
        out = subprocess.run([sys.executable, "-u", WEB_SCRIPT], input=probe, capture_output=True, text=True,
                             timeout=120, env=dict(os.environ, **env)).stdout
        res = []
        for l in out.splitlines():
            if l.strip().startswith("{"):
                try:
                    res.append(json.loads(l))     # a tool may print JSON of its own on stdout
                except ValueError:
                    pass
        r2 = next((r for r in res if isinstance(r, dict) and r.get("id") == 2), {}).get("result", {})
        if r2 and not r2.get("isError"):
            txt = (r2.get("content") or [{"text": ""}])[0].get("text", "")
            print("\u2705" + (f"  (note: {txt.splitlines()[0][1:-1]})" if txt.startswith("[results from") else ""))
        else:
            msg = (r2.get("content") or [{"text": "no reply"}])[0]["text"].splitlines()[0]
            print(f"\u26a0\ufe0f {msg[:300]}\n   The tools stay enabled and retry on every call.")
    except Exception as e:                      # noqa: BLE001
        print(f"\u26a0\ufe0f test failed ({e}); the tools stay enabled and retry on every call.")

# ---------------- model server ----------------
OPTIONAL_FLAGS = {"--fit", "--cache-ram", "--keep", "--sse-ping-interval", "--cors-origins", "--repeat-penalty",
                  "--load-mode", "--lazy-mode", "--no-warmup", "--reasoning-effort",
                  "--min-p", "--reasoning", "--reasoning-budget", "--reasoning-budget-message", "--context-shift",
                  "--chat-template-file", "--ui-config", "--presence-penalty", "--rope-scaling", "--rope-scale",
                  "--yarn-orig-ctx", "--top-k", "--top-p", "--temp", "--image-max-tokens",
                  "--spec-type", "--spec-draft-n-max", "--no-mmproj-offload"}
DROPPED = set()          # optional flags this llama.cpp build rejected (learned at runtime)

def learn_optional_flags():
    """Drop flags this build does not accept BEFORE the 23 GB load, in one cheap call.
    MTP is the one optional feature with a visible effect: if --spec-type is missing, turn it off.

    --help is preferred (no GPU work). If a build's help output cannot be used, --list-devices
    still runs the real argument parser, so it is a safe second check. Anything still unknown
    after that is caught by the single service-down probe inside try_launch().
    """
    global MTP_ON
    text = ""
    for flags in (["--help"], ["--list-devices"]):
        try:
            p = subprocess.run([BIN] + flags, capture_output=True, text=True, timeout=60)
            out = (p.stdout or "") + (p.stderr or "")
            if "--model" in out and "--parallel" in out:      # a real usage listing, not an error page
                text = out
                break
        except Exception:
            text = ""
    if not text:
        return
    for flag in OPTIONAL_FLAGS:
        if flag not in text:
            DROPPED.add(flag)
    if DROPPED:
        print(f"   (this build lacks {len(DROPPED)} optional flag(s); continuing without them)")
    if "--spec-type" in DROPPED and MTP_ON:
        MTP_ON = False
        print("   (this build has no MTP support - continuing without speculative decoding)")

def pkill(name):
    subprocess.run(["pkill", "-x", name], stderr=subprocess.DEVNULL)

def pkill_wait(name, timeout=5.0):
    """Stop leftover processes and continue the moment they are gone (no fixed sleep)."""
    pkill(name)
    t = time.time()
    while time.time() - t < timeout:
        if subprocess.run(["pgrep", "-x", name], capture_output=True).returncode != 0:
            return
        time.sleep(0.1)

def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()

def server_command(ctx, kv):
    ui_config = json.dumps({"systemMessage": SYSTEM_MSG, "agenticMaxTurns": 100,
                            "max_tokens": min(MAX_TOKENS, max(1024, ctx // 2)),
                            "showThoughtInProgress": True})
    cmd = [BIN, "-m", MODEL_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--alias", ALIAS,
           "-ngl", "99", "-c", str(ctx), "--parallel", "1", "-fa", "on", "-ctk", kv, "-ctv", kv, "--jinja"]
    def opt(flag, *vals):
        if flag not in DROPPED:
            cmd.extend([flag] + [str(v) for v in vals])
    # Qwen4's 11.5-21.8 GB per-layer-embedding (PLE) table must stay on disk: mmap + lazy row reads.
    opt("--load-mode", "mmap")
    opt("--lazy-mode", "on")
    opt("--no-warmup")                          # a warmup would fault in rows of the PLE table for nothing
    opt("--fit", "off")                         # fit would probe a 1M-token context and OOM on a T4
    opt("--cache-ram", 2048)   # prompt cache for cache_prompt clients (Crush): a 98K-token KV is ~1.4 GiB
    if PROFILE.get("CONTEXT_SHIFT", True):       # hybrid/recurrent models cannot shift their context
        opt("--context-shift")
        opt("--keep", KEEP_TOKENS)
    opt("--sse-ping-interval", 10)
    opt("--cors-origins", "*")                  # MCP tools default CORS to localhost-only; the tunnel origins differ
    if USE_TEMPLATE_FILE and TEMPLATE_OK[0]:
        opt("--chat-template-file", TEMPLATE_FILE)
    opt("--ui-config", ui_config)
    opt("--temp", TEMP); opt("--top-p", TOP_P); opt("--top-k", TOP_K); opt("--min-p", MIN_P)
    opt("--repeat-penalty", REPEAT_PENALTY)
    if PRESENCE_PENALTY > 0:
        opt("--presence-penalty", PRESENCE_PENALTY)
    if REASONING_KEY == "off":
        opt("--reasoning", "off")
        opt("--reasoning-effort", "off")
    else:
        opt("--reasoning", "on")
        # Only xhigh/high/low/off exist in this Qwen4 template. "max" would raise inside the
        # template and turn every request into HTTP 500/400, so Max maps to xhigh.
        opt("--reasoning-effort", REASONING_EFFORT)
        if REASONING_BUDGET > 0:
            opt("--reasoning-budget", REASONING_BUDGET)
            opt("--reasoning-budget-message", " Okay, I have thought about this enough. Time to give the final answer.\n")
    if MTP_ON:
        # The MTP head is inside the same GGUF (nextn_predict_layers=1); no draft model needed.
        opt("--spec-type", "draft-mtp")
        opt("--spec-draft-n-max", 3)   # depth 3: the single NextN head drafts autoregressively (model card value)
    y = yarn_args(ctx, PROFILE["YARN_BASE"])
    for i in range(0, len(y), 2):
        opt(y[i], y[i + 1])
    if VISION_STATE != "off":
        cmd += ["--mmproj", MMPROJ]
        if VISION_STATE == "cpu":
            opt("--no-mmproj-offload")
        opt("--image-max-tokens", IMAGE_MAX_TOKENS)
    if WEB_BACKEND != "off":
        cmd += ["--mcp-servers-config", MCP_CONFIG]
    if WEBUI_DIR:
        cmd += ["--path", WEBUI_DIR]
    return cmd

TEMPLATE_OK = [True]

def start_server(ctx, kv):
    global WEB_BACKEND
    if WEB_BACKEND != "off":
        try:
            write_mcp_config(ctx)
        except OSError as e:               # cannot write the config -> run without web tools, not without a model
            WEB_BACKEND = "off"
            print(f"\n   (could not write the web-tool config: {str(e)[:80]} - continuing with web tools OFF) ", end="", flush=True)
    try:
        out = open(LOG, "w")
    except OSError:                        # read-only /content: keep the log in the memory of no one, run anyway
        out = open(os.devnull, "w")
    try:
        return subprocess.Popen(server_command(ctx, kv), stdout=out, stderr=subprocess.STDOUT)
    finally:
        out.close()                        # the child keeps its own descriptor

SERVICE_FLAGS = ("--fit", "--load-mode", "--lazy-mode", "--no-warmup", "--cache-ram")
SERVICE_FALLBACK = False   # set when the service-down probe says a service flag is unsupported (probing once)

def probe_service_start():
    """Verify the pre-launch --help probe against a real start, ONCE.

    --help lists flags, but help text and accepted options are not always identical. The
    first candidate launch is also the probe: if the server dies on one of these flags, it
    is recorded in DROPPED and we fall back to the proven source-built behaviour instead of
    failing or waiting for the full load timeout.
    """
    global SERVICE_FALLBACK
    flag = unknown_flag()
    if flag in SERVICE_FLAGS:
        # Drop ONLY the rejected flag. Dropping --load-mode/--lazy-mode as well would read the whole
        # 12 GB PLE table into RAM and defeat the SSD-streaming design this notebook depends on.
        DROPPED.add(flag)
        SERVICE_FALLBACK = True
        print(f"\n   ({flag} was rejected at start-up - dropping just that flag) ", end="", flush=True)
        return True
    return False

def wait_ready(proc, timeout=600):   # a cold 23 GB mmap load + first CUDA JIT can take >5 min on a slow disk
    """Wait for /health, but give up as soon as the process logs an argument error.

    Without the early exit a single rejected flag would sit here for the full timeout while the
    server is long dead, which is exactly the slow failure this notebook must avoid.
    """
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        if unknown_flag():
            return False
        try:
            if LOCAL.get(f"http://127.0.0.1:{PORT}/health", timeout=3).status_code == 200:
                time.sleep(1)
                return proc.poll() is None
        except requests.RequestException:
            pass
        time.sleep(2)
    return False

def log_text():
    try:
        return open(LOG, errors="replace").read()
    except OSError:
        return ""

def unknown_flag():
    for line in log_text().splitlines():
        l = line.lower()
        if "invalid argument" in l or "error while handling argument" in l or "unknown argument" in l:
            m = re.search(r"(--?[a-z][a-z0-9-]*)", line)
            if m:
                return m.group(1)
    return ""

def fail_reason():
    log = log_text().lower()
    if any(s in log for s in ("out of memory", "cudamalloc failed", "failed to allocate", "unable to allocate",
                              "cuda error: out of memory")):
        return "out of memory"
    if "unknown model architecture" in log:
        return "model architecture not supported by this llama.cpp build"
    if "couldn't bind" in log or "address already in use" in log:
        return "port busy"
    if unknown_flag():
        return "bad argument: " + unknown_flag()
    for line in log.splitlines():
        if "template" in line and any(w in line for w in ("error", "failed", "exception", "invalid", "unable")):
            return "chat template error"
    for line in log.splitlines():
        if any(w in line for w in ("mmproj", "clip_", "clip:", "mtmd")) and any(w in line for w in ("error", "failed", "unable", "cannot")):
            return "vision (mmproj) error"
    if any(s in log for s in ("kv cache type", "cache type", "cache_type")) and "support" in log:
        return "kv type unsupported"
    if any(s in log for s in ("invalid cache type", "unsupported cache type", "type_k", "type_v")):
        # e.g. "failed to create context: invalid cache type 1" - the FA kernel for this KV pair is missing
        return "kv type unsupported"
    if "flash" in log and ("not supported" in log or "requires" in log):
        return "flash-attention / KV-quantization problem"
    for line in log.splitlines():     # same line only: a stray "mtp" elsewhere in the log is not an MTP failure
        if any(s in line for s in ("draft-mtp", "speculative", "spec-type", "mtp")) and \
                any(w in line for w in ("error", "failed", "not supported", "unsupported", "unknown")):
            return "mtp error"
    if "failed to load model" in log or "error loading model" in log:
        return "model failed to load"
    if "no space left on device" in log:
        return "disk full (free space in /content)"
    return "see log"

def fully_on_gpu():
    # The PLE table lives on the CPU on purpose, so accept a near-complete offload (and no line at all).
    m = re.search(r"offloaded (\d+)/(\d+) layers to gpu", log_text().lower())
    if m is None:
        return True
    return int(m.group(1)) >= int(m.group(2)) - 1

KV_BAD = set()   # KV precisions this GPU/build rejected (e.g. a missing FA kernel); never retried
PREMIUM_LEVELS = 4   # how many context levels get the best KV precision that fits before falling back
# A failure that another window size cannot fix: retrying only costs another full model load.
STOP_REASONS = ("model failed to load", "chat template error",
                "model architecture not supported by this llama.cpp build", "vision (mmproj) error")

def mem_label(kv):
    return {"q8_0": "8-bit chat memory", "q4_0": "4-bit chat memory"}.get(kv, "16-bit chat memory")

def try_launch(ctx, kv):
    """Start the server for one (context, kv) choice, repairing recoverable start-up problems on the way."""
    global PORT, VISION_STATE, MTP_ON
    for _ in range(4):
        proc = start_server(ctx, kv)
        if wait_ready(proc):
            return proc, ""
        if not SERVICE_FALLBACK and probe_service_start():
            stop(proc)
            continue
        reason = fail_reason()
        stop(proc)
        if reason.startswith("bad argument"):
            flag = reason.split(": ", 1)[1]
            if flag in OPTIONAL_FLAGS and flag not in DROPPED:
                DROPPED.add(flag)
                if flag == "--spec-type":
                    MTP_ON = False
                    print("\n   (MTP is not supported by this build - continuing without it) ", end="", flush=True)
                else:
                    print(f"\n   (this llama.cpp build does not know {flag} - continuing without it) ", end="", flush=True)
                continue
        if reason == "port busy":
            PORT = free_port(PORT + 1)
            print(f"\n   (port was busy, switching to {PORT}) ", end="", flush=True)
            continue
        if reason in ("kv type unsupported", "flash-attention / KV-quantization problem"):
            # e.g. the release build ships FA kernels for f16/q8_0 but not q4_0: retrying the same
            # (ctx, kv) is pointless, and picking it again would cost another full model load.
            KV_BAD.add(kv)
            print(f"\n   ({mem_label(kv)} is not supported by this GPU build - skipping it) ", end="", flush=True)
            return None, reason
        if reason == "vision (mmproj) error" and VISION_STATE != "off":
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print(f"\n   (the image encoder failed - continuing with {'the encoder on the CPU' if VISION_STATE == 'cpu' else 'vision OFF, text only'}) ", end="", flush=True)
            continue
        if reason == "mtp error" and MTP_ON:
            MTP_ON = False
            print("\n   (MTP speculative decoding failed - continuing without it) ", end="", flush=True)
            continue
        if reason == "chat template error" and USE_TEMPLATE_FILE and TEMPLATE_OK[0]:
            TEMPLATE_OK[0] = False
            print("\n   (the bundled chat template was rejected - using the model's own template) ", end="", flush=True)
            continue
        return None, reason
    return None, "too many start-up retries"

def launch_best(target):
    """Fit with vision on GPU first, then vision on CPU, then text-only, and only then drop MTP."""
    global VISION_STATE, MTP_ON
    if QUANT.startswith("3.5"):
        _used0, _total = gpu_mem()
        if _total and _total < 20000:
            raise RuntimeError(
                f"3.5bpw is for 24 GB+ GPUs: its ~14.0 GB of GPU weights leave no useful context on this "
                f"{_total/1024:.1f} GiB GPU. In Cell 1 pick 2.6bpw (or leave AUTO_FIT on), run Cell 1 again, then this cell.")
    while True:
        try:
            return launch_best_once(target)
        except RuntimeError:
            if VISION_STATE != "off":
                VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
                print("   Nothing fit with the image encoder on the GPU - trying again with " +
                      ("the encoder on the CPU." if VISION_STATE == "cpu" else "vision OFF (text only)."))
                continue
            if MTP_ON:
                MTP_ON = False
                print("   Still too tight - turning MTP speculative decoding OFF to make room.")
                continue
            raise

def launch_best_once(target):
    dims = (N_LAYER + (NEXTN_LAYERS if MTP_ON else 0), N_KV_HEAD, HEAD_DIM, PROFILE.get("INDEXER_KIB", 0.0))
    used0, total = gpu_mem()
    # Subtract at most 1 GiB of "already used" memory: right after a crash the old process may still show up in
    # nvidia-smi for a moment. If something really does hog the GPU, the load fails and the next step is tried.
    avail = (total - min(used0 or 0, 1024)) if total else 15000
    overhead = (PROFILE["OVERHEAD_MIB"]
                + (PROFILE.get("VISION_MIB", 0) if VISION_STATE == "gpu" else 0)
                + (PROFILE.get("MTP_MIB", 0) if MTP_ON else 0))
    good = [k for k in ("f16", "q8_0", "q4_0") if k not in KV_BAD]
    cands = [(c, kv) for c, kv in plan_candidates(
        model_mib(), avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,
        overhead, PLAN_FREE_MIB, auto_order=PROFILE.get("KV_AUTO_ORDER")) if kv in good]
    # An explicitly chosen window (the form, not "Max") is always tried once, even when the
    # planner predicts it will not fit: the estimate can be pessimistic, and silently launching
    # a much smaller window than the user asked for is worse than one failed load that then
    # falls back down the ladder.
    if int(target) < PROFILE["CTX_LADDER"][0] and all(c != int(target) for c, _ in cands):
        probe_kv = KV_PREF
        if probe_kv == "auto":
            probe_kv = "q8_0" if "q8_0" in good else (good[-1] if good else "f16")
        elif probe_kv not in good:
            probe_kv = good[-1] if good else "f16"
        cands = [(int(target), probe_kv)] + cands
    if not cands:
        cands = [(PROFILE["CTX_LADDER"][-1], good[-1] if good else "f16")]
    floor = model_mib() + overhead + PLAN_FREE_MIB + kv_mib(PROFILE["CTX_LADDER"][-1], good[-1] if good else "f16", *dims)
    if total and floor > avail:
        raise RuntimeError(
            f"The GPU-resident part of this model ({model_mib()/1024:.1f} GiB, PLE excluded) is too large for the {avail/1024:.1f} GiB GPU: even a "
            f"{PROFILE['CTX_LADDER'][-1]:,}-token window would not fit. In Cell 1 pick a smaller quant, run Cell 1 again, then this cell.")
    # One candidate per context level: at a given window the lower-precision KV never needs less
    # memory than the better one, so retrying the same window with a different KV only burns a load.
    # The list is already memory-ascending, so the first PREMIUM_LEVELS levels get the best KV that
    # fits and anything below falls back to the most compact one (a safety net that still gives a
    # usable window on a GPU where the estimate was a little optimistic).
    ladder, seen_ctx = [], set()
    for c in cands:
        if len(ladder) >= PREMIUM_LEVELS:
            break
        if c[0] in seen_ctx or c[1] in KV_BAD:
            continue
        seen_ctx.add(c[0]); ladder.append(c)
    if cands and cands[-1][0] not in seen_ctx:
        # Safety net when the estimate was optimistic: the smallest window with the most compact KV
        # (cands is memory-ascending, so [-1] is that pair). Never a window larger than one already tried.
        ladder.append((min(c for c, _ in cands), good[-1] if good else "f16"))
    # One-step probe on "Max": the overhead terms are estimates and can be off by several
    # hundred MiB either way, so if the next size up misses the prediction by <=1024 MiB
    # (llama.cpp --fit's own margin), try it first. If it loads with the post-load safety
    # margin intact we keep the extra context; if it OOMs we fall straight back to the
    # predicted best. Cost: at most one extra failed load per launch.
    if int(target) >= PROFILE["CTX_LADDER"][0] and ladder:
        _lad = PROFILE["CTX_LADDER"]
        _top_ctx, _top_kv = ladder[0]
        if _top_ctx in _lad and _lad.index(_top_ctx) > 0:
            _probe_ctx = _lad[_lad.index(_top_ctx) - 1]
            _need = model_mib() + kv_mib(_probe_ctx, _top_kv, *dims) + overhead + PLAN_FREE_MIB
            if 0 < _need - avail <= 1024:
                ladder = [(_probe_ctx, _top_kv)] + ladder
    upper = ladder[0][0] if ladder else PROFILE["CTX_LADDER"][-1]
    print(f"   plan: up to {upper:,} tokens, model {model_mib()/1024:.1f} GiB + chat memory + {overhead} MiB working space"
          f"{' (incl. vision on GPU)' if VISION_STATE == 'gpu' else (' (vision on CPU)' if VISION_STATE == 'cpu' else ' (text only)')}"
          f"{' + MTP' if MTP_ON else ''} on a {avail/1024:.1f} GiB GPU"
          f" ({len(ladder) or 1} load attempt(s) at most)")
    for ctx, kv in (ladder or [(upper, "f16")]):
        if kv in KV_BAD:                       # a previous attempt in this same ladder proved it unsupported
            continue
        extra = f", YaRN \u00d7{ctx / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and ctx > PROFILE["YARN_BASE"] else ""
        print(f"   trying {ctx:>7,} tokens ({mem_label(kv)}{extra}) ... ", end="", flush=True)
        proc, reason = try_launch(ctx, kv)
        if proc is not None and not fully_on_gpu():
            stop(proc); proc, reason = None, "model did not fully fit on the GPU"
        if proc is not None:
            used, tot = gpu_mem()
            if used is not None and tot - used < MIN_FREE_MIB:
                stop(proc); proc, reason = None, f"fits, but only {tot-used} MiB GPU memory left (unsafe for long chats)"
        if proc is not None:
            print("\u2705")
            return proc, ctx, kv
        print(f"\u274c ({reason})")
        if reason.startswith("bad argument") or reason in STOP_REASONS:
            break
        time.sleep(3)
    print(log_text()[-3000:])
    raise RuntimeError("Could not start the model - see the log above.")

# ---------------- vision self-test ----------------
def vision_test():
    """Send a tiny solid-red PNG and ask for its colour. -> (server_ok, answer_text_or_error)."""
    import base64
    b64 = base64.b64encode(make_png_solid(128, 128, (220, 20, 20))).decode()
    try:
        r = LOCAL.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": "What is the main colour of this image? Answer with one word."}]}],
            "max_tokens": 32, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}})
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:160]}"
        return True, (r.json()["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:                      # noqa: BLE001
        return False, str(e)[:160]

# ---------------- self tests (non-fatal) ----------------
def smoke_test(ctx):
    base = f"http://127.0.0.1:{PORT}"
    try:
        p = LOCAL.get(base + "/props", timeout=10).json()
        n_ctx = (p.get("default_generation_settings") or {}).get("n_ctx")
        if n_ctx:
            print(f"   server reports a {n_ctx:,}-token window" + ("" if n_ctx >= ctx else f" (asked for {ctx:,})"))
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not read /props: {str(e)[:80]})")
    if WEB_BACKEND != "off":
        try:
            names = [t.get("tool") or t.get("name") for t in LOCAL.get(base + "/tools", timeout=15).json()]
            web = [n for n in names if n and n.startswith("web_")]
            print(("   \u2705 web tools exposed to the model: " + ", ".join(sorted(web))) if web else
                  "   \u26a0\ufe0f the server lists no web_* tools - see /content/llama-server.log")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f could not list tools: {str(e)[:100]}")
    try:
        t0 = time.time()
        r = LOCAL.post(base + "/v1/chat/completions", timeout=180, json={
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 24, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}})
        r.raise_for_status()
        u = r.json().get("usage", {})
        print(f"   \u2705 generation works ({u.get('completion_tokens', '?')} tokens in {time.time()-t0:.1f} s)")
    except Exception as e:                      # noqa: BLE001
        print(f"   \u26a0\ufe0f test generation failed: {str(e)[:160]}")
        return
    if WEB_BACKEND != "off":
        try:
            tools = [{"type": "function", "function": {"name": "web_search", "description": "search the web",
                      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
            r = LOCAL.post(base + "/v1/chat/completions", timeout=180, json={
                "messages": [{"role": "user", "content": "Find the newest llama.cpp release."}],
                "tools": tools, "tool_choice": "required", "max_tokens": 160, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}})
            r.raise_for_status()
            calls = (r.json()["choices"][0]["message"].get("tool_calls") or [])
            print("   \u2705 tool-call parsing works" if calls else
                  "   \u26a0\ufe0f the model answered without a parsed tool call in the self-test (usually still fine in chat)")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f tool-call self-test failed: {str(e)[:200]}")

# ---------------- public link ----------------
LINK_DNS_WAIT = 1500       # seconds to wait for a slow Cloudflare quick-tunnel DNS record (do not restart!)
LINK_HEALTH_WAIT = 180     # seconds allowed for public HTTPS /health once DNS exists and the model is ready
LINK_POLL = 5              # seconds between verification attempts
LINK_PROGRESS = 30         # seconds between "still waiting" progress lines

def tunnel_ready():
    try:
        return LOCAL.get(f"http://127.0.0.1:{METRICS_PORT}/ready", timeout=3).status_code == 200
    except requests.RequestException:
        return False

def tunnel_host(url):
    return url.split("://", 1)[-1].split("/", 1)[0]

def doh_record(host):
    """True = public A/AAAA exists, False = DoH answered 'no record', None = DoH unreachable."""
    for base, headers in (("https://cloudflare-dns.com/dns-query", {"accept": "application/dns-json"}),
                          ("https://dns.google/resolve", {})):
        replied = False
        for rtype in ("A", "AAAA"):
            try:
                r = LOCAL.get(base, params={"name": host, "type": rtype}, headers=headers, timeout=8)
                if r.status_code != 200:
                    continue
                j = r.json()
            except (requests.RequestException, ValueError):
                continue
            if not isinstance(j, dict):
                continue
            replied = True
            if j.get("Status") == 0 and any(x.get("type") in (1, 28) and x.get("data")
                                             for x in (j.get("Answer") or [])):
                return True
        if replied:
            return False            # answered authoritatively: no A/AAAA record yet
    return None                     # both DoH endpoints failed

def url_answers(url):
    try:
        return LOCAL.get(url + "/health", timeout=10).status_code == 200   # ignore HTTP(S)_PROXY
    except requests.RequestException:
        return False

def start_cloudflare():
    pkill("cloudflared")
    time.sleep(1)
    for attempt in range(3):
        try:
            out = open(TLOG, "w")
            p = subprocess.Popen([CF, "tunnel", "--url", f"http://127.0.0.1:{PORT}",
                                  "--protocol", "http2", "--no-autoupdate",
                                  "--metrics", f"127.0.0.1:{METRICS_PORT}"],
                                 stdout=out, stderr=subprocess.STDOUT)
            out.close()                         # the child keeps its descriptor
        except Exception as e:                  # missing/broken binary
            print(f"\u26a0\ufe0f cloudflared could not start ({str(e)[:120]}) - continuing without a public link.")
            return None, None
        url = None
        for _ in range(60):
            if p.poll() is not None:
                break
            try:
                with open(TLOG, errors="replace") as f:
                    found = [u for u in re.findall(r"https://[-a-z0-9]+\.trycloudflare\.com", f.read())
                             if not u.startswith("https://api.")]
            except OSError:
                found = []
            if found:
                url = found[0]
                break
            time.sleep(1)
        if not url:
            print("\u26a0\ufe0f cloudflared did not issue a quick-tunnel address; retrying...")
            stop(p)
            time.sleep(3)
            continue

        # Cloudflare quick-tunnel DNS provisioning can lag many minutes (cloudflared#1835):
        # /ready + the printed URL appear long before the public record resolves. Never show the
        # link before DoH + public HTTPS /health succeed, and do NOT restart cloudflared while
        # waiting (a restart creates a new hostname and starts the DNS wait over).
        host = tunnel_host(url)
        t0 = time.time()
        next_note = t0 + LINK_PROGRESS
        deadline = t0 + LINK_DNS_WAIT
        dns_ok_at = None
        dns_timeout = False
        print(f"   \u23f3 Waiting for Cloudflare to publish {host} in public DNS "
              "(quick-tunnel provisioning can take several minutes; tunnel kept alive)...", flush=True)
        while True:
            if p.poll() is not None:
                print("\u26a0\ufe0f cloudflared exited while waiting for the link; restarting...")
                break
            now = time.time()
            if not tunnel_ready():
                if now - t0 > 90:               # still not connected to the edge after 90 s
                    print("\u26a0\ufe0f cloudflared did not connect to the Cloudflare edge; restarting...")
                    break
                time.sleep(LINK_POLL)
                continue
            if dns_ok_at is None:
                dns_state = doh_record(host)
                if dns_state is True:
                    dns_ok_at = now
                    deadline = now + LINK_HEALTH_WAIT
                    print(f"   \u2705 Public DNS record found for {host}; checking HTTPS /health...", flush=True)
                elif dns_state is None and url_answers(url):
                    # DoH endpoints blocked from this network, but the public HTTPS check works
                    print(f"   \u2705 Public link verified ({host}).", flush=True)
                    return p, url
                else:
                    if now >= deadline:
                        print(f"\u26a0\ufe0f {host} still has no public DNS after {LINK_DNS_WAIT // 60} min; "
                              "restarting the tunnel...")
                        dns_timeout = True
                        break
                    if now >= next_note:
                        print(f"   \u23f3 Still waiting for public DNS for {host} "
                              f"({int(now - t0)}s elapsed; tunnel kept alive)...", flush=True)
                        next_note = now + LINK_PROGRESS
                    time.sleep(LINK_POLL)
                    continue
            if url_answers(url):
                print(f"   \u2705 Public link verified ({host}).", flush=True)
                return p, url
            if server_healthy():
                if now >= deadline:
                    print("\u26a0\ufe0f Public DNS exists but the HTTPS /health check still fails; "
                          "restarting the tunnel...")
                    break
            else:
                deadline = now + LINK_HEALTH_WAIT   # model still loading: do not blame the tunnel
            time.sleep(LINK_POLL)
        stop(p)
        time.sleep(3)
        if dns_timeout:
            return None, None
    return None, None

def link_alive(handle, url=None):
    if handle is None or handle.poll() is not None or not tunnel_ready():
        return False
    if not url:
        return False
    dns_state = doh_record(tunnel_host(url))
    if dns_state is False:
        return False
    if not server_healthy():
        return True             # the model server is the problem, not the tunnel
    return url_answers(url)

def show_link(url, title):
    display(HTML(f'<div style="font-size:16px;margin:8px 0">{title} <b><a href="{url}" target="_blank">{url}</a></b></div>'))

def server_healthy():
    try:
        return LOCAL.get(f"http://127.0.0.1:{PORT}/health", timeout=8).status_code == 200
    except requests.RequestException:
        return False

# ================= main =================
def main():
    global PORT, METRICS_PORT, SYSTEM_MSG, VISION_STATE, WEBUI_DIR, WEB_BACKEND
    pkill_wait("llama-server")
    pkill_wait("cloudflared")
    PORT, METRICS_PORT = free_port(8090), free_port(20241)
    SYSTEM_MSG = build_system_message()
    WEBUI_DIR = ensure_webui(cfg)
    if not WEBUI_DIR:
        print("\u2139\ufe0f The chat page is unavailable, but the model API is still served at "
              f"http://127.0.0.1:{PORT}/v1 (OpenAI-compatible).")
    try:
        web_env = write_mcp_config(TARGET_CONTEXT) if WEB_BACKEND != "off" else {}
    except OSError as e:
        print(f"\u26a0\ufe0f Web tools off this session (could not write {MCP_CONFIG}: {str(e)[:80]})")
        WEB_BACKEND, web_env = "off", {}
        SYSTEM_MSG = build_system_message()
    if WEB_BACKEND != "off":
        # The search probe is independent of the 23 GB model load. Run it on a daemon
        # thread so its network latency overlaps the load instead of adding to it.
        threading.Thread(target=probe_web, args=(web_env,), daemon=True).start()
    learn_optional_flags()

    # The public tunnel is a pure network wait: open it while the model loads instead of after it.
    link = {}
    def link_job():
        try:
            link["handle"], link["url"] = start_cloudflare()
        except Exception as e:                  # noqa: BLE001
            print(f"\u26a0\ufe0f Public link setup failed: {str(e)[:160]}")
    link_thread = threading.Thread(target=link_job, daemon=True)
    if LINK_MODE != "off":
        link_thread.start()

    print(f"\u23f3 Loading {PROFILE['NAME']} {QUANT} - target: " +
          ("the largest context that fits" if CONTEXT_WINDOW.strip().lower().startswith("max") else f"{TARGET_CONTEXT:,} tokens") + "...")
    print(f"   chat template: {TEMPLATE_NOTE}")
    server, CTX, KV = launch_best(TARGET_CONTEXT)

    used, total = gpu_mem()
    think_txt = ("OFF" if REASONING_KEY == "off" else
                 "xhigh (unlimited)" if REASONING_BUDGET < 0 else
                 f"{REASONING_EFFORT} (up to {REASONING_BUDGET:,} tokens)")
    yarn = f", YaRN \u00d7{CTX / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"] else ""
    vision_txt = {"gpu": "GPU", "cpu": "CPU (slower encode)", "off": "OFF"}[VISION_STATE]
    mtp_txt = "ON (draft-mtp)" if MTP_ON else "off"
    print(f"\n\u2705 Model ready  |  model: {QUANT}  |  context: {CTX:,} tokens ({mem_label(KV)}{yarn})  |  reasoning: {think_txt}")
    print(f"   vision: {vision_txt}  |  MTP: {mtp_txt}  |  GPU weights: {model_mib()/1024:.1f} GiB")
    if PLE_GB >= 1:
        _ple_file = os.path.basename(cfg["parts"][1]) if len(cfg.get("parts") or []) > 1 else "shard 2"
        print(f"   PLE table: {PLE_GB:.1f} GB on SSD ({_ple_file}), read lazily (mmap); the token embedding stays in system RAM")
    if QUANT.startswith("3.5") and (VISION_STATE != "gpu" or CTX < 32768):
        print("   \u2139\ufe0f 3.5bpw is at the edge of a 16 GB T4. For the full experience use an L4/A100, "
              "or switch to 2.6bpw in Cell 1.")
    if MODE_NOTE:
        print("   " + MODE_NOTE)
    if "Max" not in CONTEXT_WINDOW and CTX < TARGET_CONTEXT:
        print(f"   \u2139\ufe0f {TARGET_CONTEXT:,} didn't fit in GPU memory; using {CTX:,}.")
    if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"]:
        print(f"   \u2139\ufe0f Above {PROFILE['YARN_BASE']:,} tokens this model uses YaRN extension (quality at the far end of the window is slightly lower). "
              f"Pick {PROFILE['YARN_BASE']:,} in the form for the best quality.")
    web_txt = "OFF"
    if WEB_BACKEND != "off":
        web_txt = "ON \u00b7 " + WEB_BACKEND + (" + auto-fallback" if AUTO_FALLBACK else "")
    cap_txt = f"  |  one web result is capped at {tool_cap_chars(CTX):,} characters" if WEB_BACKEND != "off" else ""
    print(f"   web search: {web_txt}{cap_txt}  |  GPU memory: {used} / {total} MiB")
    while VISION_STATE != "off":
        print(f"\u23f3 Testing image input (vision on the {'GPU' if VISION_STATE == 'gpu' else 'CPU'})... ", end="", flush=True)
        ok, ans = vision_test()
        if ok:
            print(f"\u2705  the model sees images (test answer: \u201c{ans[:40]}\u201d)" +
                  ("" if "red" in ans.lower() else "  (unexpected answer - check with a real image)"))
            break
        print(f"\u26a0\ufe0f failed ({ans})")
        stop(server)
        VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
        print("   Restarting with " + ("the encoder on the CPU (slower image encoding)..." if VISION_STATE == "cpu" else "vision OFF (text only)..."))
        server, CTX, KV = launch_best(TARGET_CONTEXT)
    if globals().get("VISION", False) and VISION_STATE == "off":
        print("   \u2139\ufe0f Running text-only: image attachments will not work this session.")
    print()

    tunnel, public_url = None, None
    try:
        if LINK_MODE != "off":
            if link_thread.is_alive():
                print(f"\u23f3 Waiting for the public link ({LINK_MODE})...")
            link_thread.join()
            tunnel, public_url = link.get("handle"), link.get("url")
            if public_url:
                show_link(public_url, "\U0001F30D Public link:")
                print(f"   OpenAI-compatible API: {public_url}/v1")
                print(f"   Crush on your PC:      crush-colab model add {public_url}")
                print("   (Verified reachable before being shown; if it stops working, Cell 2 reconnects automatically.)")
            else:
                print("\u26a0\ufe0f The public link is not ready yet - it keeps retrying below.")

        print("\nHow to use: open a link \u2192 type your message. Long text/code (1,000+ lines) is fine: paste it or attach the file.")
        if WEB_BACKEND != "off":
            print("Web search: use the \u201cAllow tool calls: ON / OFF\u201d switch inside the chat box, right after the + button, to control whether searches ask for permission (applies instantly, no reload).")
        print("Keep this cell running. Press \u25a0 (stop) to shut everything down.\n")

        # Non-fatal self-tests run after the chat/link is already usable. Their only effect
        # is printed diagnostics, so they must not delay first token or the public link.
        threading.Thread(target=smoke_test, args=(CTX,), daemon=True).start()

        start, last_report, recovered_at = time.time(), 0, time.time()
        server_restarts = tunnel_restarts = bad_ticks = bad_health = 0
        while True:
            time.sleep(20)

            # 1) model server: restart on crash (smaller context if it ran out of memory) or if it stops answering
            crashed = server.poll() is not None
            if not crashed:
                bad_health = 0 if server_healthy() else bad_health + 1
                if server_restarts and time.time() - recovered_at > 600:
                    server_restarts = 0          # healthy for 10 min: forgive earlier crashes
            hung = bad_health >= 6                   # ~2 minutes without a single /health answer
            if crashed or hung:
                # KeyError: the thread had already died - the handle pointed at a dead process.
                if server_restarts >= MAX_SERVER_RESTARTS:
                    print("\u274c Model server keeps failing. Last log lines:\n")
                    print(log_text()[-3000:])
                    break
                server_restarts += 1
                reason = "hung (no answer for ~2 min)" if hung else fail_reason()
                stop(server)
                target = CTX
                if reason == "out of memory":
                    smaller = [c for c in PROFILE["CTX_LADDER"] if c < CTX]
                    if smaller:
                        target = smaller[0]
                        print(f"\u26a0\ufe0f Ran out of GPU memory at {CTX:,} tokens - restarting with at most {target:,}.")
                print(f"\u26a0\ufe0f Model server stopped ({reason}) - restarting ({server_restarts}/{MAX_SERVER_RESTARTS})...")
                try:
                    server, CTX, KV = launch_best(target)
                    bad_health = 0
                    recovered_at = time.time()
                    print("\u2705 Model server is back. Your chats are kept in your browser; just resend the last message.")
                except RuntimeError as e:
                    print(f"\u274c {e}")
                    if server_restarts >= MAX_SERVER_RESTARTS:
                        break                # do not print the same fatal error on every tick
                continue

            # 2) public link
            if LINK_MODE != "off":
                proc_dead = tunnel is None or tunnel.poll() is not None
                public_ok = (not proc_dead and link_alive(tunnel, public_url)
                             and (not public_url or bad_health > 0 or url_answers(public_url)))
                bad_ticks = 0 if public_ok else bad_ticks + 1
                if proc_dead or bad_ticks >= 3:
                    tunnel_restarts += 1
                    print(f"\u26a0\ufe0f Public link dropped - reconnecting (#{tunnel_restarts})...")
                    stop(tunnel)
                    tunnel, new_url = start_cloudflare()
                    bad_ticks = 0
                    if new_url and new_url != public_url:
                        public_url = new_url
                        show_link(public_url, "\U0001F30D NEW public link (the old one no longer works):")
                        print(f"   OpenAI-compatible API: {public_url}/v1")
                        print(f"   Crush on your PC:      crush-colab model add {public_url}")
                    elif new_url:
                        print("\u2705 Public link reconnected (same address).")
                    else:
                        print("\u26a0\ufe0f Public link still unavailable - it keeps retrying below.")

            # 3) heartbeat every 10 min
            mins = int((time.time() - start) // 60)
            if mins - last_report >= 10:
                last_report = mins
                print(f"\u23f1 Up {mins} min | server restarts: {server_restarts} | link restarts: {tunnel_restarts}")
    except KeyboardInterrupt:
        print("Stopping...")
    except Exception as e:                      # e.g. KeyError from a thread killed by a Colab timeout
        print(f"\u26a0\ufe0f The keep-alive loop ended unexpectedly ({type(e).__name__}: {str(e)[:160]}). "
              "The model server was stopped; run Cell 2 again.")
    finally:
        stop(tunnel)
        stop(server)
        print("Shut down.")

if __name__ == "__main__":
    main()
