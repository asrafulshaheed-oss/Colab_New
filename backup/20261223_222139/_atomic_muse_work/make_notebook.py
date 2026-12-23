#!/usr/bin/env python3
"""Build the AtomicChat Muse-Glimmer-1.5-30B-Uncensored Colab notebook from the read-only Muse template."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "Muse-Glimmer-1.5-30B_Colab_Chat_v1.ipynb"
DST = HERE.parent / "AtomicChat_Muse-Glimmer-1.5-30B-Uncensored_Colab_Chat_v1.ipynb"

nb = json.loads(SRC.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
assert len(cells) == 4


def sub(text, old, new, count=1):
    found = text.count(old)
    assert found == count, f"expected {count} occurrence(s), found {found}: {old[:100]!r}"
    return text.replace(old, new, count)


# ------------------------------------------------------------------ Cell 0 (markdown)
cell0 = r"""# AtomicChat Muse-Glimmer-1.5-30B Uncensored (GGUF) — Colab chat v1: **Q2_K** • vision + video • native reasoning • tool calls • web search • hybrid SWA context • public link

**How to use**
1. **Runtime → Change runtime type → T4 GPU** (preselected if you opened this file in Colab).
2. **Cell 1** — pick the model quant (default **Q2_K**, 10.69 GB) and vision encoder (default **Q4_K_M**, 1.66 GB), then run it. It mounts Google Drive (optional build cache) and fetches the official prebuilt llama.cpp CUDA release (~15 s, **nothing is compiled**) while the quantized GGUF **plus the vision encoder** (`mmproj`, 1.66 GB) download *at the same time* (~3 min the first time; re-running is seconds). No conversion needed.
3. **Cell 2** — keep the defaults (**Max** context, **Max** reasoning = `xhigh`, **Parallel** web search, **vision on**) or change them, then run it. It shows the chat right in the notebook, plus a private link and a **public link**.
4. **Keep this tab open and leave Cell 2 running.** It watches the model server and the link and repairs them automatically.

**What makes this model different (and how the notebook handles it)**
- **AtomicChat Uncensored, rebuilt 19 December 2026.** This is Meta's Muse Glimmer 1.5 30B with AtomicChat's refusal-direction edit baked into every quantized file (residual row 32, strength 1.1). The edit is already part of each Uncensored GGUF — **no LoRA is needed**. The repo also ships a rank-1 `LoRA.gguf` adapter for the *standard* GGUFs; Cell 1 automatically ignores `-LoRA.gguf`/adapter files and never mistakes one for the model.
- **Quant choices and quality on a 15 GB T4.** Sizes and Top-1 agreement below are from AtomicChat's model card (higher agreement is better). Cell 1's dropdown exposes the T4-relevant choices; the larger files can be typed into `MODEL_QUANT` on a bigger GPU.

| Quant | GB on disk | Top-1 agreement | T4 note |
| --- | ---: | ---: | --- |
| Q8_0 | 29.61 | 96.896% | bigger GPU only |
| Q6_K | 22.87 | 96.848% | bigger GPU only |
| Q5_K_M | 19.81 | 96.084% | bigger GPU only |
| Q4_K_M | 16.94 | 94.752% | bigger GPU only |
| IQ4_XS | 15.22 | 94.911% | bigger GPU only |
| Q3_K_M | 13.68 | 91.147% | selectable · very tight; low context, vision may move to CPU |
| IQ3_S | 12.52 | 92.064% | selectable · tight; little context room |
| IQ3_XXS | 11.14 | 89.974% | selectable · tighter than Q2_K |
| **Q2_K** | **10.69** | **86.516%** | **default · best all-round fit with Q4_K_M vision** |
| IQ2_M | 9.85 | 86.064% | selectable · a little more context room |
| IQ2_S | 9.13 | 82.979% | selectable · more context room |
| IQ2_XS | 8.71 | 81.171% | selectable · much more context room |
| IQ2_XXS | 7.96 | 75.721% | selectable · smallest, most context room |

- **A dense 30B hybrid-attention model, not a small 9B.** Muse Glimmer 1.5 (Meta) has **52 layers** with 32 query heads / **2 KV heads** / 128 head dims (`general.architecture = muse-glimmer`). Its attention pattern is `[local, local, local, global]` repeated: **39 layers** attend only to a **2,048-token sliding window** and **13 layers** attend to the full chat. Its trained context is **1,048,576 tokens**, but the full window would need ~13.1 GiB of KV memory alone at 16-bit, so on a free **15 GB T4** the notebook automatically picks the largest window that actually fits (typically **~128K–262K tokens** with the default Q2_K model, Q4_K_M vision encoder and 4-bit chat memory; smaller IQ2 quants can reach **~524K or more** — the planner measures the text model with `llama-fit-params` when available and then verifies the real launch).
- **KV cache accounting matches llama.cpp exactly.** Only the 13 global layers grow with context (13,312 bytes/token at f16); the 39 sliding-window layers use a fixed **~2,560-cell** cache (2,048 window + 512 ubatch, padded to 256) that costs only ~97.5 MiB at f16 / ~52 MiB at q8_0 / ~27 MiB at q4_0. *KV_CACHE = auto* tries 16-bit, then 8-bit, then 4-bit for the largest context that fits.
- **Native controllable reasoning — no prompt tricks.** Muse Glimmer 1.5 defaults to **`xhigh`** and also supports `high`, `medium` and `low` via `reasoning_effort` (rendered as `Reasoning strength: 512 / 256 / 32 / 8`). Cell 2 defaults to **Max** context (the 1,048,576-token native limit, reduced by the planner to the largest window that fits) and **Max** reasoning (`xhigh`, strength 512); it exposes the levels as **Max / High / Medium / Low** and passes `--reasoning-effort`. llama.cpp extracts the model's `to=self` analysis into the collapsible reasoning panel. There is **no Off level** — the model has no non-thinking mode (the UI's “Off” item is ignored; pick **Low** for short thinking). Sampling follows Meta's recommendation for every level: **temperature 1.0, top-p 0.95, top-k 64**, no repeat/presence penalty.
- **A Muse-specific tool template for reliable tool calls on llama.cpp b13544.** Muse Glimmer 1.5 uses an ATEM XML tool protocol (`<atem:function_calls>…`) and llama.cpp b13544 ships two parsers. The GGUF's native template (with a `commentary` recipient) selects the older **Muse Spark** parser, whose lazy grammar has a known b13544 bug: a tool call that opens a turn (common right after a tool result, especially at low reasoning effort) is sampled unconstrained and can arrive malformed. When web tools are enabled, this notebook instead writes a bundled template — Meta's native template with the `commentary` recipient removed and pre-tool assistant text rendered as supported “inform then act” `to=user` messages — which selects the **Muse Glimmer** parser. Its ATEM grammar is **non-lazy**, so every tool call is constrained from the first token (including parallel calls and first-message calls). Meta identity, knowledge cutoff (2026-02-28), current date, numeric reasoning strength and control-sequence escaping are preserved. With web tools **Off**, the model's own native template (Spark parser, commentary allowed) is used because no tool grammar is needed.
- **Vision and video, with a compact cross-repo projector.** Attach images with the **+** button (PNG/JPEG/WebP). The encoder is ViT-G/14 (896 px, 14 px patches, 2× spatial merge → **1,024 visual tokens** by default; `IMAGE_MAX_TOKENS` in the advanced block can go up to 4,096). **Short videos (MP4/MOV/WebM)** are supported too via the same projector (sampled at 4 fps by default; audio is not supported). The encoder runs on the GPU; Cell 2 *tests it at start-up* by showing the model a red square, and if that fails it automatically moves the encoder to the CPU (slower) or switches vision off. AtomicChat Uncensored ships only **BF16/F16** projectors (3.85 GB), which cannot sit beside Q2_K in a 15 GB T4's memory. The default **Q4_K_M** projector (1.66 GB) and the **Q8_0** option (2.06 GB) therefore come from Unsloth's `Muse-Glimmer-1.5-30B-GGUF` — their `muse-glimmer-1.5` vision metadata is identical to AtomicChat's (896 px, patch 14, 50 blocks, 1536 emb, spatial merge 2, projection dim 6656). Cell 1 resolves the source per quant with cross-repo fallbacks, and lists AtomicChat's own **BF16/F16** (3.85 GB) too; those larger projectors cost ~2.2 GB more GPU memory and often will not fit beside Q2_K on a T4.
- **Tools & web:** the model gets `web_search` and `web_fetch` (Parallel + Exa + DuckDuckGo with auto-fallback; the Parallel key also adds the slow `web_research` tool — the keys are pre-filled). Results are capped relative to the context size and every call is time-bounded. The first search asks permission — click **Always allow** — or use the **Allow tool calls: ON / OFF** switch inside the chat box, right after the + button.
- **No context shifting:** hybrid sliding-window models cannot drop their oldest turns to make room. If a chat truly fills the window it stops with a “context full” message — start a new chat. Replies are capped at **81,920 tokens** (`MAX_TOKENS` in the advanced block; `-1` = unlimited).
- **Not used:** the optional DFlash-2 drafter from Unsloth's repo (1.88 GB) is not loaded — it saves no VRAM on a 15 GB T4 and is unnecessary for a first chat setup.
- **About the model:** Muse Glimmer 1.5 30B by Meta (open weights; license `apache-2.0` per the GGUF metadata), uncensored GGUF edition by AtomicChat (base revision `4bc2b4050e6e`, edit baked in). Default file: `Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf` (10.69 GB). The same repo provides `IQ2_*`/`IQ3_*`/`Q2_K`…`Q8_0` quants plus a LoRA adapter for the standard files; only the full model GGUFs are used here.
- **Public link:** a **Cloudflare** link (no account, new address each run). The chat inside the notebook always works too.
- **Long input:** 1,000+ lines of text or code is fine — paste it or attach the file.
- Chats are stored in your browser tab. If the public link changes, it's a new origin, so export chats you care about from the UI settings.
"""

# ------------------------------------------------------------------ Cell 3 (markdown)
cell3 = r"""## Troubleshooting

- **“the image encoder failed” / “vision on the CPU”** → Cell 2 handled it for you. CPU image encoding works but takes tens of seconds per image. Pick the Q4_K_M vision encoder or a smaller model quant in Cell 1 (re-run Cell 1), lower `IMAGE_MAX_TOKENS` (advanced block), or turn Vision off, then re-run Cell 2. AtomicChat's own BF16/F16 projectors are 3.85 GB and usually cannot share a 15 GB T4 with Q2_K; the default Q4_K_M projector from Unsloth is architecture-identical and much smaller.
- **Images are ignored** → check that Cell 1 printed “Vision: mmproj-…” (tick *DOWNLOAD_VISION* and re-run Cell 1 if not) and that Cell 2 printed “the model sees images”.
- **Video doesn't attach / is very slow** → Muse Glimmer 1.5 supports short MP4/MOV/WebM clips through the same vision encoder (sampled at 4 fps by default, audio is ignored). Long or high-resolution clips produce many visual tokens and can exceed GPU memory or context; trim them or send a few screenshots instead.
- **“Did I need to load the LoRA?”** → No. AtomicChat's `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` is an adapter for the *standard* GGUFs; every Uncensored quant already has the 19 December 2026 refusal-direction edit baked in, and Cell 1 ignores adapter/LoRA files when choosing the model.
- **The model thinks for a very long time / loops** → that is the **Max** (`xhigh`, strength 512) reasoning level; pick **High** or **Medium** in Cell 2 for shorter thinking, or press stop. In the chat UI, **Default** uses the Cell 2 setting, **Extra High** = `xhigh`; the UI's **Off** option does not turn Muse reasoning off (llama.cpp ignores `enable_thinking` for this template) — choose **Low** instead. If answers repeat themselves, set `PRESENCE_PENALTY = 1.0` in the advanced block.
- **“context full”** → hybrid sliding-window models cannot shift their context; start a new chat. Pick a smaller window only if the GPU runs out of memory.
- **Context is lower than you picked** → that is the largest window your GPU can hold with the selected quant and vision encoder; Cell 2 prints the plan and what it actually used. The default Q2_K + Q4_K_M vision setup usually lands around 128K–262K tokens on a T4. `IQ2_XXS`, the Q4_K_M projector, *VISION* off, or 4-bit KV leave more room. The native 1,048,576-token window is theoretical on a T4 and is never expected to fit.
- **Tool calls look odd** → with web tools on, this notebook uses its bundled Muse Glimmer 1.5 tool template and llama.cpp's non-lazy **Muse Glimmer** ATEM parser (it constrains tool calls from the first token). A warning that the bundled template was rejected means the server fell back to the model's own native template (Muse Spark parser, which has a known b13544 lazy-grammar caveat for tool calls that start a turn): please send that line. With web tools Off, the native template is expected.
- **Chat UI reasoning menu** → the UI offers Default / Off / Low / Medium / High / Extra High (from `/props` reasoning levels `low, medium, high, xhigh`). Default uses `--reasoning-effort` from Cell 2 (`xhigh` = Max); Extra High sends `xhigh`; Low/Medium/High map to 8/32/256. Off sends `enable_thinking=false`, which this model's template ignores.
- **Chat stops after a web search / long answer** → web results are capped to a fraction of the context window, every web call is bounded to 80 s (so the answer always comes back before a proxy times out), the first 1,024 tokens (system prompt + tools) are never dropped when a long chat outgrows the window, and the chat UI may take up to 100 agent steps. If it still happens, open `/content/llama-server.log` (the last lines say why) and use the **Allow tool calls** switch to see whether a tool is being blocked.
- **Web search says rate-limited / failed** → it falls back automatically (Parallel → DuckDuckGo → Exa). For heavy use, add a free key from platform.parallel.ai as a secret named `PARALLEL_API_KEY`.
- **Tool prompts keep appearing / never appear** → use the **Allow tool calls: ON / OFF** switch inside the chat box, right after the + button. On (green) = web tools run without asking; Off = every web tool call asks first. The choice is saved in your browser. If the switch is missing, hard-refresh once (Ctrl+Shift+R / Cmd+Shift+R).
- **“this llama.cpp build does not know --xyz”** → harmless: Cell 2 drops optional flags a build does not understand and carries on.
- **Public link doesn't open** → wait ~30 s and refresh. Cloudflare quick tunnels take a moment to propagate. The link changes every run; the monitoring loop reconnects it and prints the new address if it drops.
- **“q8_0 / 4-bit chat memory”** → that is the conversation cache (KV cache for the 13 global + 39 sliding-window layers), not the model. The model quant is shown as `model:`.
- **Colab disconnects** → free Colab stops idle or long sessions (usually after a few hours). Re-run Cell 1 (fast: the prebuilt llama.cpp is a ~15 s download, the GGUF is reused, and a Drive cache of a compiled server is used when one exists) and then Cell 2.
- **Download or build failed** → just run Cell 1 again; finished parts are reused. If the prebuilt llama.cpp cannot run on the machine, Cell 1 says so once and compiles from source automatically — nothing to change.
- **Logs** → `/content/build.log`, `/content/llama-server.log`, `/content/tunnel.log`.
"""

# ------------------------------------------------------------------ Cell 1 (code)
c1 = cells[1]
old_top = r'''#@title 1️⃣ Setup — fetch llama.cpp and download Muse-Glimmer-1.5-30B (UD-IQ2_XS + vision encoder, ≈3 min first run) { display-mode: "form" }
MODEL_QUANT = "UD-IQ2_XS · 11.5 GB · default, best balance on a 15 GB T4" #@param ["UD-IQ2_XS · 11.5 GB · default, best balance on a 15 GB T4", "UD-IQ2_XXS · 10.7 GB · smallest, most room for context", "UD-IQ2_M · 12.3 GB · higher quality, less context room", "UD-Q2_K_XL · 12.4 GB · Unsloth Dynamic 2-bit XL"]
DOWNLOAD_VISION = True #@param {type:"boolean"}
MMPROJ_QUANT = "Q4_K_M · 1.66 GB · default, smallest & best fit on a T4" #@param ["Q4_K_M · 1.66 GB · default, smallest & best fit on a T4", "Q8_0 · 2.06 GB · sharper details, ~0.4 GB more GPU memory", "BF16 · 3.85 GB · full-precision encoder, ~2.2 GB more GPU memory"]
USE_DRIVE_CACHE = True #@param {type:"boolean"}
# MODEL_QUANT: the Unsloth repo ships pre-quantized Muse Glimmer 1.5 GGUFs — a plain download, no conversion.
#   UD-IQ2_XS (11.5 GB) is the default: Muse Glimmer 1.5 is a dense 30B model, so on a free 15 GB T4 it leaves
#   just enough room for the vision encoder (1.7 GB), KV cache and working memory. UD-IQ2_XXS leaves more room
#   for context; UD-IQ2_M / UD-Q2_K_XL are slightly higher quality but will need a smaller context (or move the
#   vision encoder to the CPU automatically). Larger 3/4-bit quants can be typed in on a bigger GPU.
# DOWNLOAD_VISION: also downloads a vision encoder (mmproj file) so you can attach images and short videos.
#   If the chosen quant/file is missing from the repo, the next-best one is picked automatically.
# MMPROJ_QUANT: Q4_K_M (1.66 GB) is Meta's INT4 vision projector converted exactly; Q8_0/BF16 are larger and
#   leave less GPU memory for context. Ignored when DOWNLOAD_VISION is off.
# USE_DRIVE_CACHE: mounts Google Drive and keeps a compiled server there, so a session that ever needs the slow
#   fallback build (only used when the official prebuilt binaries cannot run) reuses it instead of recompiling.
#
# Speed: llama.cpp is taken from the official prebuilt CUDA release of this exact tag (~15 s) instead of being
#   compiled (~15 min); if that build cannot run on the machine, the notebook compiles from source exactly as
#   before. The GGUF and the vision encoder download at the same time, through hf_xet (parallel chunks, all cores).
# Architecture: Muse Glimmer 1.5 is a 52-layer dense hybrid-attention model — 39 layers attend to a 2,048-token
#   sliding window and 13 layers attend to the full context (2 KV heads x 128 dims). Only those 13 global layers
#   grow with context; the sliding-window cache is a fixed ~2,560-cell allocation (see PROFILE in Cell 2).
'''
new_top = r'''#@title 1️⃣ Setup — fetch llama.cpp and download Muse-Glimmer-1.5-30B (Q2_K + vision encoder, ≈3 min first run) { display-mode: "form" }
MODEL_QUANT = "Q2_K · 10.69 GB · default, best all-round fit on a 15 GB T4" #@param ["Q2_K · 10.69 GB · default, best all-round fit on a 15 GB T4", "IQ2_XXS · 7.96 GB · smallest, most room for context", "IQ2_XS · 8.71 GB · small, extra context room", "IQ2_S · 9.13 GB · small, slightly better quality", "IQ2_M · 9.85 GB · higher 2-bit quality, less room", "IQ3_XXS · 11.14 GB · higher quality, tighter fit", "IQ3_S · 12.52 GB · higher quality, little context room", "Q3_K_M · 13.68 GB · best quality that may still fit, very tight on T4"]
DOWNLOAD_VISION = True #@param {type:"boolean"}
MMPROJ_QUANT = "Q4_K_M · 1.66 GB · default, Unsloth projector, best fit on a T4" #@param ["Q4_K_M · 1.66 GB · default, Unsloth projector, best fit on a T4", "Q8_0 · 2.06 GB · Unsloth projector, sharper details, ~0.4 GB more", "BF16 · 3.85 GB · AtomicChat full-precision, ~2.2 GB more", "F16 · 3.85 GB · AtomicChat full-precision, ~2.2 GB more"]
USE_DRIVE_CACHE = True #@param {type:"boolean"}
# MODEL_QUANT: AtomicChat ships pre-quantized Muse Glimmer 1.5 30B Uncensored GGUFs — a plain download, no conversion.
#   Q2_K (10.69 GB) is the default: Muse Glimmer 1.5 is a dense 30B model, so on a free 15 GB T4 it leaves room
#   for the compact Q4_K_M vision encoder (1.66 GB), KV cache and working memory. IQ2_XXS (7.96 GB) is smallest
#   and leaves the most context room; IQ2_XS / IQ2_S / IQ2_M are in between; IQ3_XXS / IQ3_S / Q3_K_M are higher
#   quality but tighter (Q3_K_M can be very tight on a T4). Larger IQ4_XS / Q4_K_M / Q5_K_M / Q6_K / Q8_0 files
#   work on bigger GPUs (type the quant name into MODEL_QUANT; the notebook auto-picks the matching file).
#   The separate `-LoRA.gguf` is an adapter for the standard GGUFs, not a model: it is excluded automatically and
#   is not needed here because the refusal-direction edit is already baked into every Uncensored quant.
# DOWNLOAD_VISION: also downloads a vision encoder (mmproj file) so you can attach images and short videos.
#   If the chosen quant/file is missing from a repo, the next-best available one is picked automatically.
# MMPROJ_QUANT: Q4_K_M (1.66 GB) and Q8_0 (2.06 GB) come from Unsloth's Muse-Glimmer-1.5-30B-GGUF and have the
#   same verified Muse Glimmer 1.5 vision architecture as AtomicChat's projector; BF16/F16 (3.85 GB) come from
#   AtomicChat's Uncensored repo. AtomicChat ships only BF16/F16, which cannot sit beside Q2_K in a 15 GB T4's
#   memory, so the default Q4_K_M projector is fetched cross-repo. Ignored when DOWNLOAD_VISION is off.
# USE_DRIVE_CACHE: mounts Google Drive and keeps a compiled server there, so a session that ever needs the slow
#   fallback build (only used when the official prebuilt binaries cannot run) reuses it instead of recompiling.
#
# Speed: llama.cpp is taken from the official prebuilt CUDA release of this exact tag (~15 s) instead of being
#   compiled (~15 min); if that build cannot run on the machine, the notebook compiles from source exactly as
#   before. The GGUF and the vision encoder download at the same time, through hf_xet (parallel chunks, all cores).
# Architecture: Muse Glimmer 1.5 (`muse-glimmer`) is a 52-layer dense hybrid-attention model — 39 layers attend to a
#   2,048-token sliding window and 13 layers attend to the full context (2 KV heads x 128 dims). Only those 13
#   global layers grow with context; the sliding-window cache is a fixed ~2,560-cell allocation (see PROFILE in Cell 2).
'''
c1 = sub(c1, old_top, new_top)

old_defs = r'''QUANT     = MODEL_QUANT.split()[0]                     # e.g. "UD-IQ2_XS"
REPO_ID   = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
FILENAME  = f"Muse-Glimmer-1.5-30B-{QUANT}.gguf"
MMPROJ_QUANT = MMPROJ_QUANT.split()[0]                 # e.g. "Q4_K_M"
MMPROJ_FILE = f"mmproj-Muse-Glimmer-1.5-30B-{MMPROJ_QUANT}.gguf"      # the vision encoder
PREFERENCE = ["UD-Q2_K_XL", "UD-IQ2_M", "UD-IQ2_XS", "UD-IQ2_XXS"]   # auto-fallback order if the chosen quant is missing
MMPROJ_PREFERENCE = ["Q4_K_M", "Q8_0", "BF16"]
SIZE_GB   = {"UD-IQ2_XXS": 10.74, "UD-IQ2_XS": 11.51, "UD-IQ2_M": 12.25, "UD-Q2_K_XL": 12.44,
             "UD-IQ3_XXS": 13.12, "UD-IQ3_M": 13.35, "UD-Q3_K_XL": 14.12, "UD-IQ4_XS": 15.68,
             "UD-Q4_K_XL": 15.69, "UD-Q5_K_M": 19.19, "UD-Q5_K_L": 19.77, "UD-Q5_K_XL": 21.78,
             "UD-Q6_K_XL": 26.25, "Q8_0": 29.61, "BF16": 55.73, "NVFP4": 16.36}
MMPROJ_SIZE_GB = {"Q4_K_M": 1.66, "Q8_0": 2.06, "BF16": 3.85}   # for the progress display only
'''
new_defs = r'''QUANT     = MODEL_QUANT.split()[0]                     # e.g. "Q2_K"
REPO_ID   = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
FILENAME  = f"Muse-Glimmer-1.5-30B-Uncensored-{QUANT}.gguf"
MMPROJ_QUANT = MMPROJ_QUANT.split()[0]                 # e.g. "Q4_K_M"
PREFERENCE = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_S", "IQ3_XXS",
              "Q2_K", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"]   # auto-fallback order if the chosen quant is missing
MMPROJ_PREFERENCE = ["Q4_K_M", "Q8_0", "BF16", "F16"]
SIZE_GB   = {"IQ2_XXS": 7.955, "IQ2_XS": 8.714, "IQ2_S": 9.131, "IQ2_M": 9.845,
             "Q2_K": 10.687, "IQ3_XXS": 11.142, "IQ3_S": 12.524, "Q3_K_M": 13.681,
             "IQ4_XS": 15.218, "Q4_K_M": 16.935, "Q5_K_M": 19.811, "Q6_K": 22.867, "Q8_0": 29.613}
MMPROJ_SIZE_GB = {"Q4_K_M": 1.66, "Q8_0": 2.06, "BF16": 3.85, "F16": 3.85}   # for the progress display only
'''
c1 = sub(c1, old_defs, new_defs)
c1 = sub(c1, 'STAMP     = f"{LLAMA_DIR}/build/muse_glimmer_build_stamp.txt"',
         'STAMP     = f"{LLAMA_DIR}/build/atomic_muse_build_stamp.txt"')
c1 = sub(c1, 'CONFIG    = "/content/muse_glimmer_config.json"',
         'CONFIG    = "/content/atomic_muse_config.json"')
c1 = sub(c1, 'CACHE_DIR = "/content/drive/MyDrive/muse_glimmer_cache"',
         'CACHE_DIR = "/content/drive/MyDrive/atomic_muse_cache"')

old_mmproj = r'''def download_mmproj(files, token):
    """The vision encoder (~1.7 GB Q4_K_M). Never fatal: without it the model simply runs text-only."""
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download
    name = pick_mmproj(files, MMPROJ_FILE, MMPROJ_PREFERENCE) if files else MMPROJ_FILE
    if not name:
        print("⚠️ No vision encoder (mmproj) file found in the repo - continuing text-only.")
        return ""
    if name != MMPROJ_FILE:
        print(f"   (no {MMPROJ_FILE} in the repo — using {name})")
    for attempt in range(3):
        try:
            return hf_hub_download(REPO_ID, name, local_dir=MODEL_DIR, token=token)
        except Exception as e:                  # noqa: BLE001
            print(f"⚠️ vision encoder download attempt {attempt + 1}/3 failed: {str(e)[:160]}")
            time.sleep(10 * (attempt + 1))
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""
'''
new_mmproj = r'''def download_mmproj(files, token):
    """Vision encoder (default cross-repo Q4_K_M ~1.7 GB). Never fatal: without it the model runs text-only."""
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download, list_repo_files
    for repo_id, fname in mmproj_candidates(MMPROJ_QUANT):
        try:
            repo_files = files if (repo_id == REPO_ID and files) else list_repo_files(repo_id, token=token)
        except Exception as e:                  # noqa: BLE001
            print(f"⚠️ could not list {repo_id} for the vision encoder: {str(e)[:140]}")
            repo_files = []
        name = pick_mmproj(repo_files, fname, MMPROJ_PREFERENCE) if repo_files else fname
        if not name:
            continue
        if repo_id != REPO_ID:
            print(f"   vision encoder source: {repo_id}")
        if name != fname:
            print(f"   (no {fname} in {repo_id} — using {name})")
        for attempt in range(2):
            try:
                return hf_hub_download(repo_id, name, local_dir=MODEL_DIR, token=token)
            except Exception as e:              # noqa: BLE001
                print(f"⚠️ vision encoder download from {repo_id} attempt {attempt + 1}/2 failed: {str(e)[:160]}")
                time.sleep(5 * (attempt + 1))
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""
'''
c1 = sub(c1, old_mmproj, new_mmproj)
c1 = sub(c1,
         '    total_gb = SIZE_GB.get(QUANT, 11.5) + (MMPROJ_SIZE_GB.get(MMPROJ_QUANT, 1.66) if DOWNLOAD_VISION else 0.0)',
         '    total_gb = SIZE_GB.get(QUANT, 10.69) + (MMPROJ_SIZE_GB.get(MMPROJ_QUANT, 1.66) if DOWNLOAD_VISION else 0.0)')

# ------------------------------------------------------------------ Cell 2 (code)
c2 = cells[2]
c2 = sub(c2, '    CONFIG="/content/muse_glimmer_config.json",',
         '    CONFIG="/content/atomic_muse_config.json",')
c2 = sub(c2,
         'f"{min_ctx:,}-token window would not fit. In Cell 1 pick a smaller quant or the Q4_K_M vision encoder, run Cell 1 again, then this cell.")',
         'f"{min_ctx:,}-token window would not fit. In Cell 1 pick a smaller quant, the Q4_K_M vision encoder, or turn Vision off, run Cell 1 again, then this cell.")')

# ------------------------------------------------------------------ Shared pure-block helpers (both code cells)
old_pure_anchor = '# ---------------------------------------------------------------- choose a GGUF file in a repo listing\n'
new_pure_anchor = r'''# ---------------------------------------------------------------- vision-encoder sources (cross-repo fallbacks)
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
ATOMIC_STD_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"
ATOMIC_UNCENSORED_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
# AtomicChat Uncensored ships only BF16/F16 projectors (3.85 GB, too large to share a 15 GB T4 with Q2_K);
# Unsloth ships architecture-identical Q4_K_M (1.66 GB) and Q8_0 (2.06 GB) projectors. Ordered fallbacks:
MMPROJ_SOURCES = {
    "Q4_K_M": [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
               (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
               (ATOMIC_UNCENSORED_REPO, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf")],
    "Q8_0": [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
             (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
             (ATOMIC_UNCENSORED_REPO, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf")],
    "BF16": [(ATOMIC_UNCENSORED_REPO, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"),
             (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
             (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "F16": [(ATOMIC_UNCENSORED_REPO, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf"),
            (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf"),
            (ATOMIC_UNCENSORED_REPO, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"),
            (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
}

def mmproj_candidates(quant):
    """Ordered (repo_id, filename) vision-encoder sources for the chosen quant, with cross-repo fallbacks."""
    if quant in MMPROJ_SOURCES:
        return list(MMPROJ_SOURCES[quant])
    return [(ATOMIC_UNCENSORED_REPO, f"mmproj-Muse-Glimmer-1.5-30B-Uncensored-{quant}.gguf")]


# ---------------------------------------------------------------- choose a GGUF file in a repo listing
'''
old_pick_gguf = r'''def pick_gguf(files, quant, preference, exact_name=None):
    """-> (filename, quant_used) or None. Exact name first, then the requested quant, then the next best."""
    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and not re.search(r"-\d{5}-of-\d{5}", f))
    if exact_name and exact_name in ggufs:
        return exact_name, quant
    order = preference[preference.index(quant):] if quant in preference else list(preference)
    order += [q for q in preference if q not in order]
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.I)
        hit = [f for f in ggufs if pat.search(f)]
        if hit:
            return hit[0], q
    return None
'''
new_pick_gguf = r'''def pick_gguf(files, quant, preference, exact_name=None):
    """-> (filename, quant_used) or None. Exact name first, then the requested quant, then the next best.
    Vision projectors, drafters, MTP files, shards and LoRA adapters are never model choices."""
    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and "lora" not in f.lower()
                   and not re.search(r"-\d{5}-of-\d{5}", f))
    if exact_name and exact_name in ggufs:
        return exact_name, quant
    order = preference[preference.index(quant):] if quant in preference else list(preference)
    order += [q for q in preference if q not in order]
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])", re.I)
        hit = [f for f in ggufs if pat.search(f)]
        if hit:
            return hit[0], q
    return None
'''
old_pick_mmproj = r'''def pick_mmproj(files, preferred="", preference=None):
    """Vision-encoder GGUF in a repo listing: the preferred name, else the first matching quant in
    `preference` (default Q4_K_M > Q8_0 > BF16), else anything called mmproj*."""
    cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
    if preferred and preferred in cands:
        return preferred
    pref = list(preference or [])
    order = list(pref)
    if preferred and pref:
        for i, q in enumerate(pref):
            if q.lower() in preferred.lower():
                order = pref[i:] + pref[:i]
                break
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.I)
        hit = [f for f in cands if pat.search(f)]
        if hit:
            return hit[0]
    return cands[0] if cands else ""
'''
new_pick_mmproj = r'''def pick_mmproj(files, preferred="", preference=None):
    """Vision-encoder GGUF in a repo listing: the preferred name, else the first matching quant in
    `preference` (default Q4_K_M > Q8_0 > BF16 > F16), else anything called mmproj*."""
    cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
    if preferred and preferred in cands:
        return preferred
    pref = list(preference or [])
    order = list(pref)
    if preferred and pref:
        for i, q in enumerate(pref):
            if q.lower() in preferred.lower():
                order = pref[i:] + pref[:i]
                break
    for q in order:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])", re.I)
        hit = [f for f in cands if pat.search(f)]
        if hit:
            return hit[0]
    return cands[0] if cands else ""
'''
for code in (c1, c2):
    pass
c1 = sub(c1, old_pure_anchor, new_pure_anchor)
c1 = sub(c1, old_pick_gguf, new_pick_gguf)
c1 = sub(c1, old_pick_mmproj, new_pick_mmproj)
c2 = sub(c2, old_pure_anchor, new_pure_anchor)
c2 = sub(c2, old_pick_gguf, new_pick_gguf)
c2 = sub(c2, old_pick_mmproj, new_pick_mmproj)

# ------------------------------------------------------------------ assemble notebook
new_cells = [cell0, c1, c2, cell3]
assert len(new_cells) == len(nb["cells"])
for cell, text in zip(nb["cells"], new_cells):
    cell["source"] = text.splitlines(keepends=True)
# Every original cell ended with a newline; keep that invariant.
for cell, text in zip(nb["cells"], new_cells):
    assert text.endswith("\n"), "cell text must end with a newline"
    assert "".join(cell["source"]) == text
nb["metadata"]["colab"]["name"] = DST.name
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("wrote", DST)
