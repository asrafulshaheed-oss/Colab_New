#!/usr/bin/env python3
"""Build the AtomicChat Muse-Glimmer-1.5-30B (standard, non-abliterated) Colab notebook
from our read-only AtomicChat Uncensored notebook."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "AtomicChat_Muse-Glimmer-1.5-30B-Uncensored_Colab_Chat_v1.ipynb"
DST = HERE.parent / "AtomicChat_Muse-Glimmer-1.5-30B_Colab_Chat_v1.ipynb"

nb = json.loads(SRC.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
assert len(cells) == 4


def sub(text, old, new, count=1):
    found = text.count(old)
    assert found == count, f"expected {count} occurrence(s), found {found}: {old[:120]!r}"
    return text.replace(old, new, count)


# ------------------------------------------------------------------ Cell 0 (markdown)
cell0 = r"""# AtomicChat Muse-Glimmer-1.5-30B (standard GGUF) — Colab chat v1: **IQ3_XXS** • vision + video • native reasoning • tool calls • web search • hybrid SWA context • public link

**How to use**
1. **Runtime → Change runtime type → T4 GPU** (preselected if you opened this file in Colab).
2. **Cell 1** — pick the model quant (default **IQ3_XXS**, 11.14 GB) and vision encoder (default **Q4_K_M**, 1.66 GB), then run it. It mounts Google Drive (optional build cache) and fetches the official prebuilt llama.cpp CUDA release (~15 s, **nothing is compiled**) while the quantized GGUF **plus the vision encoder** (`mmproj`, 1.66 GB) download *at the same time* (~3 min the first time; re-running is seconds). No conversion needed.
3. **Cell 2** — keep the defaults (**Max** context, **Max** reasoning = `xhigh`, **Parallel** web search, **vision on**) or change them, then run it. It shows the chat right in the notebook, plus a private link and a **public link**.
4. **Keep this tab open and leave Cell 2 running.** It watches the model server and the link and repairs them automatically.

**What makes this model different (and how the notebook handles it)**
- **AtomicChat's standard GGUF quantization of Meta's original Muse Glimmer 1.5 30B.** These files are quantized directly from Meta's BF16 checkpoint (base revision `4bc2b4050e6e`, license `apache-2.0`), with AtomicChat's importance matrix used for `IQ*` presets and `Q2_K`. This is the standard (non-abliterated) release; no LoRA or adapter is needed. AtomicChat's Uncensored/abliterated edition lives in a separate repo and a separate notebook in this folder.
- **Quant choices and quality on a 15 GB T4.** Sizes and Top-1 agreement below are from AtomicChat's standard model card (higher agreement is better). Cell 1 defaults to **IQ3_XXS** (90.2% Top-1 agreement) because it is the highest-quality quant that still fits a 15 GB T4 with the compact Q4_K_M vision encoder on the GPU and leaves a usable context window (~128K tokens); **Q2_K** and the **IQ2_*** files leave more context room, and AtomicChat recommends **IQ2_M** as the closest match to BF16 under 10 GB. Cell 1's dropdown exposes the T4-relevant choices; the larger files can be edited into `MODEL_QUANT` on a bigger GPU.

| Quant | GB on disk | Top-1 agreement | T4 note |
| --- | ---: | ---: | --- |
| Q8_0 | 29.61 | 99.285% | bigger GPU only |
| Q6_K | 22.87 | 98.644% | bigger GPU only |
| Q5_K_M | 19.81 | 97.568% | bigger GPU only |
| Q4_K_M | 16.94 | 95.448% | bigger GPU only |
| IQ4_XS | 15.22 | 95.668% | bigger GPU only |
| Q3_K_M | 13.68 | 91.642% | selectable · very tight; low context, vision moves to CPU |
| IQ3_S | 12.52 | 92.803% | selectable · higher quality, tighter; vision moves to CPU |
| **IQ3_XXS** | **11.14** | **90.207%** | **default · higher 3-bit quality; tight T4 fit (~128K context)** |
| Q2_K | 10.69 | 86.926% | selectable · best all-round fit, more context room (~256K) |
| IQ2_M | 9.85 | 86.559% | selectable · AtomicChat's closest match to BF16 under 10 GB; more context room |
| IQ2_S | 9.13 | 83.187% | selectable · more context room |
| IQ2_XS | 8.71 | 81.421% | selectable · much more context room |
| IQ2_XXS | 7.96 | 76.197% | selectable · smallest, most context room |

- **A dense 30B hybrid-attention model, not a small 9B.** Muse Glimmer 1.5 (Meta) has **52 layers** with 32 query heads / **2 KV heads** / 128 head dims (`general.architecture = muse-glimmer`). Its attention pattern is `[local, local, local, global]` repeated: **39 layers** attend only to a **2,048-token sliding window** and **13 layers** attend to the full chat. Its trained context is **1,048,576 tokens**, but the full window would need ~13.1 GiB of KV memory alone at 16-bit, so on a free **15 GB T4** the notebook automatically picks the largest window that actually fits (typically **~128K tokens** with the default IQ3_XXS model, Q4_K_M vision encoder and 8-bit/4-bit chat memory; Q2_K and IQ2_M leave room for **~256K–512K**, and IQ2_XXS can reach the full **1,048,576** under the planner's fallback estimate — the planner measures the text model with `llama-fit-params` when available and then verifies the real launch).
- **KV cache accounting matches llama.cpp exactly.** Only the 13 global layers grow with context (13,312 bytes/token at f16); the 39 sliding-window layers use a fixed **~2,560-cell** cache (2,048 window + 512 ubatch, padded to 256) that costs only ~97.5 MiB at f16 / ~52 MiB at q8_0 / ~27 MiB at q4_0. *KV_CACHE = auto* tries 16-bit, then 8-bit, then 4-bit for the largest context that fits.
- **Native controllable reasoning — no prompt tricks.** Muse Glimmer 1.5 defaults to **`xhigh`** and also supports `high`, `medium` and `low` via `reasoning_effort` (rendered as `Reasoning strength: 512 / 256 / 32 / 8`). Cell 2 defaults to **Max** context (the 1,048,576-token native limit, reduced by the planner to the largest window that fits) and **Max** reasoning (`xhigh`, strength 512); it exposes the levels as **Max / High / Medium / Low** and passes `--reasoning-effort`. llama.cpp extracts the model's `to=self` analysis into the collapsible reasoning panel. There is **no Off level** — the model has no non-thinking mode (the UI's “Off” item is ignored; pick **Low** for short thinking). Sampling follows Meta's recommendation for every level: **temperature 1.0, top-p 0.95, top-k 64**, no repeat/presence penalty.
- **A Muse-specific tool template for reliable tool calls on llama.cpp b13544.** Muse Glimmer 1.5 uses an ATEM XML tool protocol (`<atem:function_calls>…`) and llama.cpp b13544 ships two parsers. The standard GGUF's native template (with a `commentary` recipient) selects the older **Muse Spark** parser, whose lazy grammar has a known b13544 bug: a tool call that opens a turn (common right after a tool result, especially at low reasoning effort) is sampled unconstrained and can arrive malformed. When web tools are enabled, this notebook instead writes a bundled template — Meta's native template with the `commentary` recipient removed and pre-tool assistant text rendered as supported “inform then act” `to=user` messages — which selects the **Muse Glimmer** parser. Its ATEM grammar is **non-lazy**, so every tool call is constrained from the first token (including parallel calls and first-message calls). Meta identity, knowledge cutoff (2026-02-28), current date, numeric reasoning strength and control-sequence escaping are preserved. With web tools **Off**, the model's own native template (Spark parser, commentary allowed) is used because no tool grammar is needed.
- **Vision and video, with a compact cross-repo projector.** Attach images with the **+** button (PNG/JPEG/WebP). The encoder is ViT-G/14 (896 px, 14 px patches, 2× spatial merge → **1,024 visual tokens** by default; `IMAGE_MAX_TOKENS` in the advanced block can go up to 4,096). **Short videos (MP4/MOV/WebM)** are supported too via the same projector (sampled at 4 fps by default; audio is not supported). The encoder runs on the GPU; Cell 2 *tests it at start-up* by showing the model a red square, and if that fails it automatically moves the encoder to the CPU (slower) or switches vision off. AtomicChat's standard repo ships only **BF16/F16** projectors (3.85 GB), which cannot sit beside IQ3_XXS (or Q2_K) in a 15 GB T4's memory. The default **Q4_K_M** projector (1.66 GB) and the **Q8_0** option (2.06 GB) therefore come from Unsloth's `Muse-Glimmer-1.5-30B-GGUF` — their `muse-glimmer-1.5` vision metadata is identical to AtomicChat's (896 px, patch 14, 50 blocks, 1536 emb, spatial merge 2, projection dim 6656). Cell 1 resolves the projector quant with cross-repo fallbacks, and AtomicChat's own **BF16/F16** (3.85 GB) are selectable too; those larger projectors cost ~2.2 GB more GPU memory and often will not fit beside the default IQ3_XXS on a T4. AtomicChat's model card reports that the **F16** projector can repeat characters when offloaded on CUDA (it works on the CPU), so Cell 2 runs an F16 projector on the CPU automatically; **BF16** is the recommended AtomicChat projector on CUDA.
- **Tools & web:** the model gets `web_search` and `web_fetch` (Parallel + Exa + DuckDuckGo with auto-fallback; the Parallel key also adds the slow `web_research` tool — the keys are pre-filled). Results are capped relative to the context size and every call is time-bounded. The first search asks permission — click **Always allow** — or use the **Allow tool calls: ON / OFF** switch inside the chat box, right after the + button.
- **No context shifting:** hybrid sliding-window models cannot drop their oldest turns to make room. If a chat truly fills the window it stops with a “context full” message — start a new chat. Replies are capped at **81,920 tokens** (`MAX_TOKENS` in the advanced block; `-1` = unlimited).
- **Not used:** AtomicChat's optional DFlash-2 drafter files (`dflash-…-Q4_0.gguf` 1.57 GB, `dflash-…-Q8_0.gguf` 2.96 GB) are not loaded — Cell 1 excludes `dflash*` files, and speculative decoding is unnecessary for a first chat setup on a 15 GB T4.
- **About the model:** Muse Glimmer 1.5 30B by Meta (open weights; license `apache-2.0` per the GGUF metadata), quantized to GGUF by AtomicChat (base revision `4bc2b4050e6e`). Default file: `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` (11.14 GB). The same repo provides `IQ2_*`/`IQ3_*`/`Q2_K`…`Q8_0` quants, optional DFlash-2 drafter files and BF16/F16 projectors; only the full model GGUFs and a projector are used here. For the abliterated edition, see `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`.
- **Public link:** a **Cloudflare** link (no account, new address each run). The chat inside the notebook always works too.
- **Long input:** 1,000+ lines of text or code is fine — paste it or attach the file.
- Chats are stored in your browser tab. If the public link changes, it's a new origin, so export chats you care about from the UI settings.
"""

# ------------------------------------------------------------------ Cell 3 (markdown)
cell3 = r"""## Troubleshooting

- **“the image encoder failed” / “vision on the CPU”** → Cell 2 handled it for you. CPU image encoding works but takes tens of seconds per image. Pick the Q4_K_M vision encoder or a smaller model quant in Cell 1 (re-run Cell 1), lower `IMAGE_MAX_TOKENS` (advanced block), or turn Vision off, then re-run Cell 2. AtomicChat's own BF16/F16 projectors are 3.85 GB and usually cannot share a 15 GB T4 with IQ3_XXS (or Q2_K); the default Q4_K_M projector from Unsloth is architecture-identical and much smaller. AtomicChat reports that the F16 projector can repeat characters when offloaded on CUDA, so this notebook runs an F16 projector on the CPU automatically (use BF16 if you want AtomicChat's projector on the GPU).
- **Images are ignored** → check that Cell 1 printed “Vision: mmproj-…” (tick *DOWNLOAD_VISION* and re-run Cell 1 if not) and that Cell 2 printed “the model sees images”.
- **Video doesn't attach / is very slow** → Muse Glimmer 1.5 supports short MP4/MOV/WebM clips through the same vision encoder (sampled at 4 fps by default, audio is ignored). Long or high-resolution clips produce many visual tokens and can exceed GPU memory or context; trim them or send a few screenshots instead.
- **Do I need a LoRA or an abliterated edit?** → No for this file: AtomicChat's `Muse-Glimmer-1.5-30B-GGUF` is a plain quantization of Meta's standard Muse Glimmer 1.5 30B BF16 checkpoint. If you want AtomicChat's Uncensored (abliterated) edition, use the separate `AtomicChat_Muse-Glimmer-1.5-30B-Uncensored_Colab_Chat_v1.ipynb` notebook.
- **DFlash-2 drafter files** → the optional `dflash-…` GGUFs in AtomicChat's repo are intentionally ignored; the main model runs alone.
- **The model thinks for a very long time / loops** → that is the **Max** (`xhigh`, strength 512) reasoning level; pick **High** or **Medium** in Cell 2 for shorter thinking, or press stop. In the chat UI, **Default** uses the Cell 2 setting, **Extra High** = `xhigh`; the UI's **Off** option does not turn Muse reasoning off (llama.cpp ignores `enable_thinking` for this template) — choose **Low** instead. If answers repeat themselves, set `PRESENCE_PENALTY = 1.0` in the advanced block.
- **“context full”** → hybrid sliding-window models cannot shift their context; start a new chat. Pick a smaller window only if the GPU runs out of memory.
- **Context is lower than you picked** → that is the largest window your GPU can hold with the selected quant and vision encoder; Cell 2 prints the plan and what it actually used. The default IQ3_XXS + Q4_K_M vision setup usually lands around 128K tokens (131,072) on a T4. `Q2_K`, `IQ2_M`, `IQ2_XXS`, *VISION* off or 4-bit KV leave more room. The native 1,048,576-token window is theoretical on a T4 and is never expected to fit.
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

c1 = sub(c1,
         '#@title 1️⃣ Setup — fetch llama.cpp and download Muse-Glimmer-1.5-30B (Q2_K + vision encoder, ≈3 min first run) { display-mode: "form" }',
         '#@title 1️⃣ Setup — fetch llama.cpp and download Muse-Glimmer-1.5-30B (IQ3_XXS + vision encoder, ≈3 min first run) { display-mode: "form" }')
c1 = sub(c1,
         'MODEL_QUANT = "Q2_K · 10.69 GB · default, best all-round fit on a 15 GB T4" #@param ["Q2_K · 10.69 GB · default, best all-round fit on a 15 GB T4", "IQ2_XXS · 7.96 GB · smallest, most room for context", "IQ2_XS · 8.71 GB · small, extra context room", "IQ2_S · 9.13 GB · small, slightly better quality", "IQ2_M · 9.85 GB · higher 2-bit quality, less room", "IQ3_XXS · 11.14 GB · higher quality, tighter fit", "IQ3_S · 12.52 GB · higher quality, little context room", "Q3_K_M · 13.68 GB · best quality that may still fit, very tight on T4"]',
         'MODEL_QUANT = "IQ3_XXS · 11.14 GB · default, higher 3-bit quality that still fits a 15 GB T4" #@param ["IQ3_XXS · 11.14 GB · default, higher 3-bit quality that still fits a 15 GB T4", "Q2_K · 10.69 GB · best all-round fit, more context room", "IQ2_XXS · 7.96 GB · smallest, most room for context", "IQ2_XS · 8.71 GB · small, extra context room", "IQ2_S · 9.13 GB · small, slightly better quality", "IQ2_M · 9.85 GB · AtomicChat\'s closest match to BF16 under 10 GB", "IQ3_S · 12.52 GB · higher quality, tighter fit, vision on CPU", "Q3_K_M · 13.68 GB · best quality that may still fit, very tight on T4"]')
c1 = sub(c1, 'QUANT     = MODEL_QUANT.split()[0]                     # e.g. "Q2_K"',
         'QUANT     = MODEL_QUANT.split()[0]                     # e.g. "IQ3_XXS"')

old_top = r'''# MODEL_QUANT: AtomicChat ships pre-quantized Muse Glimmer 1.5 30B Uncensored GGUFs — a plain download, no conversion.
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
'''
new_top = r'''# MODEL_QUANT: AtomicChat ships pre-quantized Muse Glimmer 1.5 30B GGUFs — a plain download, no conversion.
#   This is the standard (non-abliterated) release, quantized from Meta's original BF16 weights.
#   IQ3_XXS (11.14 GB) is the default: a 3-bit importance-matrix quant whose measured Top-1 agreement (90.2%)
#   is clearly higher than Q2_K (86.9%), yet it still fits a free 15 GB T4 with the compact Q4_K_M vision
#   encoder (1.66 GB), KV cache and working memory — at a tighter context window (~128K). Q2_K (10.69 GB)
#   leaves more context room (~256K) and IQ2_M (9.85 GB) is AtomicChat's closest match to BF16 under 10 GB;
#   IQ2_XXS (7.96 GB) is smallest and leaves the most context room; IQ2_XS / IQ2_S are in between; IQ3_S /
#   Q3_K_M are higher quality but tighter (vision moves to CPU; Q3_K_M can be very tight on a T4). Larger
#   IQ4_XS / Q4_K_M / Q5_K_M / Q6_K / Q8_0 files work on bigger GPUs (edit the quant name in MODEL_QUANT; the
#   notebook auto-picks the matching file). Optional DFlash-2 drafter GGUFs are excluded automatically and are
#   not loaded. No LoRA or adapter is needed for this standard release.
# DOWNLOAD_VISION: also downloads a vision encoder (mmproj file) so you can attach images and short videos.
#   If the chosen quant/file is missing from a repo, the next-best available one is picked automatically.
# MMPROJ_QUANT: Q4_K_M (1.66 GB) and Q8_0 (2.06 GB) come from Unsloth's Muse-Glimmer-1.5-30B-GGUF and have the
#   same verified Muse Glimmer 1.5 vision architecture as AtomicChat's projector; BF16/F16 (3.85 GB) come from
#   AtomicChat's standard repo. AtomicChat ships only BF16/F16, which cannot sit beside IQ3_XXS in a 15 GB
#   T4's memory, so the default Q4_K_M projector is fetched cross-repo. AtomicChat's model card notes that the
#   F16 projector can repeat characters when offloaded on CUDA, so Cell 2 runs F16 on the CPU automatically.
#   Ignored when DOWNLOAD_VISION is off.
'''
c1 = sub(c1, old_top, new_top)
c1 = sub(c1,
         '"F16 · 3.85 GB · AtomicChat full-precision, ~2.2 GB more"',
         '"F16 · 3.85 GB · AtomicChat F16, vision on CPU, ~2.2 GB more"')
c1 = sub(c1,
         'REPO_ID   = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"\n'
         'FILENAME  = f"Muse-Glimmer-1.5-30B-Uncensored-{QUANT}.gguf"',
         'REPO_ID   = "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"\n'
         'FILENAME  = f"Muse-Glimmer-1.5-30B-{QUANT}.gguf"')
c1 = sub(c1, 'STAMP     = f"{LLAMA_DIR}/build/atomic_muse_build_stamp.txt"',
         'STAMP     = f"{LLAMA_DIR}/build/atomic_muse_std_build_stamp.txt"')
c1 = sub(c1, 'CONFIG    = "/content/atomic_muse_config.json"',
         'CONFIG    = "/content/atomic_muse_std_config.json"')
c1 = sub(c1, 'CACHE_DIR = "/content/drive/MyDrive/atomic_muse_cache"',
         'CACHE_DIR = "/content/drive/MyDrive/atomic_muse_std_cache"')
c1 = sub(c1, 'total_gb = SIZE_GB.get(QUANT, 10.69) +',
         'total_gb = SIZE_GB.get(QUANT, 11.14) +')

# ------------------------------------------------------------------ Cell 2 (code)
c2 = cells[2]
c2 = sub(c2, '    CONFIG="/content/atomic_muse_config.json",',
         '    CONFIG="/content/atomic_muse_std_config.json",')

# F16 projector: run on CPU from the start (AtomicChat's model card reports CUDA F16 repeats characters).
old_vision = r'''if globals().get("VISION", False) and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "gpu"
elif globals().get("VISION", False):
    print("\u26a0\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")
'''
new_vision = r'''if globals().get("VISION", False) and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "gpu"
elif globals().get("VISION", False):
    print("\u26a0\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")
if VISION_STATE == "gpu" and MMPROJ and re.search(r"(?<![A-Za-z0-9_])F16(?![A-Za-z0-9_])", os.path.basename(MMPROJ), re.I):
    # AtomicChat's model card warns the F16 projector can repeat characters when offloaded on CUDA;
    # it works on the CPU, so start F16 there. Q4_K_M / Q8_0 / BF16 stay on the GPU.
    VISION_STATE = "cpu"
    print("\u2139\ufe0f F16 vision encoder: running on the CPU (AtomicChat reports CUDA F16 can repeat characters).")
'''
c2 = sub(c2, old_vision, new_vision)

# ------------------------------------------------------------------ Shared pure-block mmproj sources (both code cells)
old_sources = r'''# ---------------------------------------------------------------- vision-encoder sources (cross-repo fallbacks)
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
'''
new_sources = r'''# ---------------------------------------------------------------- vision-encoder sources (cross-repo fallbacks)
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
ATOMIC_STD_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"
# AtomicChat's standard repo ships only BF16/F16 projectors (3.85 GB, too large to share a 15 GB T4 with IQ3_XXS);
# Unsloth ships architecture-identical Q4_K_M (1.66 GB) and Q8_0 (2.06 GB) projectors. Ordered fallbacks:
MMPROJ_SOURCES = {
    "Q4_K_M": [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
               (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
               (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "Q8_0": [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
             (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
             (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "BF16": [(ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
             (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
    "F16": [(ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf"),
            (ATOMIC_STD_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
            (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")],
}

def mmproj_candidates(quant):
    """Ordered (repo_id, filename) vision-encoder sources for the chosen quant, with cross-repo fallbacks."""
    if quant in MMPROJ_SOURCES:
        return list(MMPROJ_SOURCES[quant])
    return [(ATOMIC_STD_REPO, f"mmproj-Muse-Glimmer-1.5-30B-{quant}.gguf")]
'''
c1 = sub(c1, old_sources, new_sources)
c2 = sub(c2, old_sources, new_sources)

# ------------------------------------------------------------------ assemble notebook
new_cells = [cell0, c1, c2, cell3]
assert len(new_cells) == len(nb["cells"])
for cell, text in zip(nb["cells"], new_cells):
    assert text.endswith("\n"), "cell text must end with a newline"
    cell["source"] = text.splitlines(keepends=True)
    assert "".join(cell["source"]) == text
nb["metadata"]["colab"]["name"] = DST.name
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("wrote", DST)
