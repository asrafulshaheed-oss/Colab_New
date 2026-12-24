#@title 2️⃣ Launch — choose context, reasoning and web search, then run (keep this cell running!) { display-mode: "form" }
VISION = True #@param {type:"boolean"}
CONTEXT_WINDOW = "Max · 1048576, the native limit (default)" #@param ["Max · 1048576, the native limit (default)", "524288", "262144", "131072", "98304", "65536", "49152", "32768", "16384", "8192", "4096"]
KV_CACHE = "auto · best precision that fits the chosen context (default)" #@param ["auto · best precision that fits the chosen context (default)", "f16 · full precision, less context", "q8_0 · 8-bit: higher quality, less context", "q4_0 · 4-bit: the most context"]
REASONING = "Max · xhigh, strength 512 (default)" #@param ["Max · xhigh, strength 512 (default)", "High · strength 256", "Medium · strength 32", "Low · strength 8"]
WEB_SEARCH = "Parallel · free, no key needed (default)" #@param ["Parallel · free, no key needed (default)", "Exa · free tier is rate-limited, best with a key", "DuckDuckGo · free, no key needed", "Off · no web tools"]
AUTO_FALLBACK = True #@param {type:"boolean"}
PARALLEL_API_KEY = "VtYAbqEv6_sOvxUtcGeHI28jHmIpGuxM_talrLr6" #@param {type:"string"}
EXA_API_KEY = "29334ebe-08ca-4c98-8b57-af84986d1464" #@param {type:"string"}
PUBLIC_LINK = "Cloudflare · no account, new link each run (default)" #@param ["Cloudflare · no account, new link each run (default)", "Off · private Colab link only"]
SHOW_INLINE = True #@param {type:"boolean"}
# CONTEXT_WINDOW: "Max" = the biggest window that physically fits this GPU. Muse Glimmer 1.5 has a native
#   1,048,576-token window and hybrid attention: 39 of its 52 layers only keep a 2,048-token sliding window
#   (a fixed ~2,560-cell cache), while 13 global layers keep the full chat (13,312 bytes/token at f16).
#   The planner uses 4/8/16-bit cache precision as needed; a fixed number is honoured the same way.
# KV_CACHE: the chat memory (KV cache, used for both the global and sliding-window layers). 8-bit is almost
#   lossless; 4-bit allows ~2x the context but is a bit less precise.
# REASONING: Muse Glimmer 1.5 has native controllable reasoning — xhigh (Max, 512), high (256), medium (32),
#   low (8) — set via reasoning_effort / --reasoning-effort. There is no "Off" level. Sampling stays at Meta's
#   recommended temperature 1.0, top-p 0.95, top-k 64 for every level.
# AUTO_FALLBACK: if the chosen search service is down or rate-limited, the other free ones are tried automatically.
# API keys are hardcoded above (source of truth). Colab secrets named PARALLEL_API_KEY / EXA_API_KEY are only
#   used if the field above is emptied. A Parallel key raises limits and adds a deep "research" tool.
# PUBLIC_LINK: anyone with the link can use your session. Cloudflare needs no account; the address changes each run.
# SHOW_INLINE: also shows the chat right here in the notebook (private, always works).

# ---------------- advanced (rarely needed) ----------------
MAX_TOKENS = 81920         # longest single reply the chat UI will ask for (-1 = unlimited)
COMPLETION_MODE = False    # set by models that have a raw-completion mode (see the form)
IMAGE_MAX_TOKENS = 1024    # vision: max image tokens (896 px / 14 px patches, 2x merge = 1024 native; model max 4096)
MODE_NOTE = ""
TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 64, 0.0   # Meta / Unsloth recommended sampling for Muse Glimmer 1.5
REPEAT_PENALTY   = 1.0                           # Meta's generation config uses no repetition penalty
PRESENCE_PENALTY = 0.0         # if answers ever loop/repeat, set e.g. 1.0
USE_BUNDLED_TEMPLATE = True    # non-lazy tool-calling template (see prepare_template / Troubleshooting)
KEEP_TOKENS      = 1024        # kept for compatibility; context shifting is OFF for this hybrid SWA model
MIN_FREE_MIB     = 350         # GPU memory that must stay free after loading, so long chats never crash later
MAX_SERVER_RESTARTS = 5
# -----------------------------------------------------------
import os, re, sys, json, time, datetime, subprocess, shutil, socket, threading
import requests
from IPython.display import display, HTML

PROFILE = dict(
    NAME="Muse-Glimmer-1.5-30B",
    N_LAYER=52, N_KV_HEAD=2, HEAD_DIM=128,           # re-read from the GGUF header at run time
    SWA_PERIOD=4,                                    # [local, local, local, global] repeating -> 13 global + 39 SWA layers
    SWA_WINDOW=2048,                                 # sliding-window size of the 39 local layers
    SWA_UBATCH=512,                                  # llama.cpp default -ub -> fixed SWA cache = pad(min(ctx, 2048 + 512), 256) = 2560 cells
    YARN_BASE=0,                                     # native 1,048,576 window; no YaRN extension needed
    CTX_LADDER=[1048576, 524288, 262144, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096],
    KV_AUTO_ORDER=["f16", "q8_0", "q4_0"],           # best precision first at a given context; Max still means the biggest window
    OVERHEAD_MIB=1300,                               # fallback text working-space estimate (refined by llama-fit-params when available)
    DRIVER_MIB=350,                                  # CUDA driver/runtime context not counted by llama-fit-params
    VISION_COMPUTE_MIB=550,                          # image/video encoder compute buffer (weights are added from the mmproj file size)
    CONTEXT_SHIFT=False,                             # hybrid SWA models: keep --context-shift off
    NATIVE_REASONING=True,                           # native reasoning_effort: no prompt protocol, llama.cpp extracts to=self analysis
    CONFIG="/content/muse_glimmer_config.json",
    TEMPLATE_STYLE="muse", DEFAULT_SYSTEM="",
    IDENTITY="You are Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B), a multimodal assistant by Meta that can read images and video, call web tools and reason carefully before answering.",
)
