# ---------------- system prompt (identity + web workflow) ----------------
def build_system_message():
    if COMPLETION_MODE:
        return ""
    parts = [PROFILE["IDENTITY"]]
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
    return "\n\n".join(parts)

# ---------------- parse the form ----------------
_m = re.match(r"\d+", CONTEXT_WINDOW.strip())
TARGET_CONTEXT = int(_m.group()) if _m else PROFILE["CTX_LADDER"][0]      # "Max ..." -> the top of the ladder
KV_PREF = KV_CACHE.split()[0].lower()
if KV_PREF not in ("auto", "f16", "q8_0", "q4_0"):
    KV_PREF = "auto"
REASONING_KEYS = {"max": "xhigh", "high": "high", "medium": "medium", "low": "low"}
REASONING_STRENGTHS = {"max": 512, "high": 256, "medium": 32, "low": 8}
REASONING_KEY = REASONING.split()[0].lower()
if REASONING_KEY not in REASONING_KEYS:
    REASONING_KEY = "max"
REASONING_EFFORT = REASONING_KEYS[REASONING_KEY]
REASONING_STRENGTH = REASONING_STRENGTHS[REASONING_KEY]
WEB_BACKEND = {"parallel": "parallel", "exa": "exa", "duckduckgo": "duckduckgo"}.get(WEB_SEARCH.split()[0].lower(), "off")
LINK_MODE = PUBLIC_LINK.split()[0].lower()
if LINK_MODE not in ("cloudflare", "off"):
    LINK_MODE = "cloudflare"

# Meta's recommended sampling is the same for every reasoning strength (no mode override)
TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 64, 0.0

if not os.path.exists(CONFIG):
    raise RuntimeError("Run Cell 1 first.")
cfg = json.load(open(CONFIG))
BIN, MODEL_PATH, CF, QUANT = cfg["bin"], cfg["model"], cfg["cloudflared"], cfg["quant"]
for _p in (BIN, MODEL_PATH):
    if not os.path.exists(_p):
        raise RuntimeError(f"Missing {_p}. Run Cell 1 again.")
if LINK_MODE == "cloudflare" and not os.path.exists(CF):
    raise RuntimeError("cloudflared is missing. Run Cell 1 again (or set PUBLIC_LINK to Off).")

PKEY = secret("PARALLEL_API_KEY", PARALLEL_API_KEY) if WEB_BACKEND != "off" else ""
EKEY = secret("EXA_API_KEY", EXA_API_KEY) if WEB_BACKEND != "off" else ""

# ---------------- model facts (from the GGUF itself) ----------------
try:
    META = read_gguf_meta(MODEL_PATH)
except Exception as _e:                         # noqa: BLE001
    print(f"\u26a0\ufe0f Could not read the GGUF header ({_e}); using built-in model facts.")
    META = {}
N_LAYER, N_KV_HEAD, HEAD_DIM, CTX_TRAIN = model_dims(META, PROFILE)
N_GLOBAL, N_SWA = kv_layout(N_LAYER, PROFILE)   # Muse: 13 global + 39 sliding-window layers
DIMS = (N_GLOBAL, N_SWA, N_KV_HEAD, HEAD_DIM)
SWA_WINDOW = int(PROFILE.get("SWA_WINDOW", 0) or 0)
SWA_UBATCH = int(PROFILE.get("SWA_UBATCH", 512) or 512)
MODEL_MIB = os.path.getsize(MODEL_PATH) / MiB
ALIAS = f"{PROFILE['NAME']}-{QUANT}"

# ---------------- vision (image/video input through the mmproj file) ----------------
MMPROJ = cfg.get("mmproj", "")
VISION_STATE = "off"                            # "gpu" -> "cpu" -> "off": degraded automatically if it fails
if globals().get("VISION", False) and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "gpu"
elif globals().get("VISION", False):
    print("\u26a0\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")

# ---------------- chat template ----------------
def prepare_template():
    emb = META.get("tokenizer.chat_template", "") or ""
    style = PROFILE["TEMPLATE_STYLE"]
    if style == "muse" and WEB_BACKEND != "off" and USE_BUNDLED_TEMPLATE:
        with open(TEMPLATE_FILE, "w", encoding="utf-8") as f:
            f.write(MUSE_TOOL_TEMPLATE)
        return True, ("bundled Muse Glimmer 1.5 ATEM tool template (Meta preamble/date + numeric reasoning strength; "
                      "non-lazy grammar so tool calls are valid even as the first message of a turn)")
    note = "the model's own native Meta template"
    if style == "muse":
        if WEB_BACKEND != "off":
            note += " (Muse Spark parser; note: llama.cpp b13544 lazy-grammar caveat for first-message tool calls)"
        else:
            note += " (Muse Spark parser; no tools attached, commentary enabled)"
    if not emb:
        note += " - WARNING: the GGUF carries no chat template, llama.cpp will fall back to ChatML"
    return False, note

USE_TEMPLATE_FILE, TEMPLATE_NOTE = prepare_template()
