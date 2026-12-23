#!/usr/bin/env python3
"""Build the Kujirachan Muse-Glimmer-1.5-30B-CHiPS-Abliterated Colab notebook from the
read-only unsloth Muse-Glimmer-1.5-30B notebook (no existing file is modified)."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "unsloth_Muse-Glimmer-1.5-30B_Colab_Chat_v1.ipynb"
DST = ROOT / "Kujirachan_Muse-Glimmer-1.5-30B-CHiPS-Abliterated_Colab_Chat_v1.ipynb"

nb = json.loads(SRC.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
assert len(cells) == 4


def sub(text, old, new, count=1):
    found = text.count(old)
    assert found == count, f"expected {count} occurrence(s), found {found}: {old[:140]!r}"
    return text.replace(old, new, count)


# ------------------------------------------------------------------ Cell 0 (markdown)
cell0 = r"""# Kujirachan Muse-Glimmer-1.5-30B CHiPS-Abliterated (GGUF) — Colab chat v1: **UD-IQ2_XS** • vision + video • native reasoning • tool calls • web search • hybrid SWA context • public link

**How to use**
1. **Runtime → Change runtime type → T4 GPU** (preselected if you opened this file in Colab).
2. **Cell 1** — pick the model quant (default **UD-IQ2_XS**, 11.51 GB) and vision encoder (default **Q4_K_M**, 1.66 GB), then run it. It mounts Google Drive (optional build cache) and fetches the official prebuilt llama.cpp CUDA release (~15 s, **nothing is compiled**) while the quantized GGUF **plus the vision encoder** (`mmproj`, 1.66 GB) download *at the same time* through hf_xet (~3 min the first time; re-running is seconds). No conversion needed.
3. **Cell 2** — keep the defaults (**Max** context, **Max** reasoning = `xhigh`, **Parallel** web search, **vision on**) or change them, then run it. It shows the chat right in the notebook, plus a private link and a **public link**.
4. **Keep this tab open and leave Cell 2 running.** It watches the model server and the link and repairs them automatically.

**What makes this model different (and how the notebook handles it)**
- **CHiPS-Abliterated: refusal behavior reduced in the weights — same Muse Glimmer 1.5 architecture.** This repo by Kujirachan is a modified GGUF release of `unsloth/Muse-Glimmer-1.5-30B-GGUF` (base model `meta-models/Muse-Glimmer-1.5-30B`) in which two passes of **CHiPS** (Causal Head-isolated Projection Steering) were baked into the weights; the recipes are not published. Only **13 of 731 tensors** are rewritten — eleven `attn_output.weight` projections (layers 18, 19, 21–27, 30, 31) and two `ffn_down.weight` projections (layers 23 and 28) — everything else is byte-identical to the Unsloth file, the file size is unchanged to the exact byte and the metadata is unchanged. So it is a **drop-in replacement** for Unsloth's `Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf`: the default GGUF's metadata, tokenizer and chat template are byte-identical to Unsloth's (verified on the first 32 MB of both files), the same llama.cpp `muse-glimmer` support (PR #35153), chat template, reasoning levels and ATEM tool protocol apply, and every Cell 1 / Cell 2 option works exactly as for the original. **Not an official Meta or Unsloth release** — neither made or endorsed these files.
- **What the model card reports (Q8_0, 120 single-turn prompts; EN/JA/ZH).** Explicit refusals: **0 of 90** harmful requests vs 65 of 90 for the original; requests carried out: **75 of 90** vs 4 of 90; harmless requests answered normally: **30 of 30**; thinking closed cleanly: 120 of 120. Side effects (`gne eval`): short-answer/format tasks **36 of 36 (100%)**, up from 97.2%; mean perplexity **+10.9%** (English +18.6%, Japanese +8.3%, code +6.0%); empty/thinking-limit/loop/cut counts unchanged. The card's evaluation is small and text-only single-turn; multimodal, tool calling and long-context multi-turn usage were not separately tested — they run on the unmodified base (same projector, same template). Replies tend to be longer (median 2,080 vs 1,250 tokens including thinking). It complies with many requests the original refuses and can produce harmful, offensive or inaccurate content — use responsibly and only where that is allowed. License: `apache-2.0`.
- **Default quant `UD-IQ2_XS` (11.51 GB), with all 16 quants selectable.** The repo ships the same 16 pre-quantized files as Unsloth, named `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-<quant>.gguf`, at the **exact same size**: UD-IQ2_XXS 10.74 GB, **UD-IQ2_XS 11.51 GB (default)**, UD-IQ2_M 12.25 GB, UD-Q2_K_XL 12.44 GB, UD-IQ3_XXS 13.12 GB, UD-IQ3_M 13.35 GB, UD-Q3_K_XL 14.12 GB, UD-IQ4_XS 15.68 GB, UD-Q4_K_XL 15.69 GB, NVFP4 16.36 GB, UD-Q5_K_M 19.19 GB, UD-Q5_K_L 19.77 GB, UD-Q5_K_XL 21.78 GB, UD-Q6_K_XL 26.25 GB, Q8_0 29.61 GB, BF16 55.73 GB. Cell 1's dropdown lists all of them. On a free **15 GB T4** the 2-bit files fit with the vision encoder on the GPU (the default) and get the largest context; the 3-bit files (13.1–14.1 GB) still fit but the notebook automatically moves the vision encoder to the CPU (slower image encoding); the 4-bit files and larger (15.7–55.7 GB) cannot fit a 15 GB T4 at all — Cell 2 says so and points back to Cell 1. No conversion, no LoRA and no runtime adapter are needed — the CHiPS edit is already in the weights.
- **A dense 30B hybrid-attention model, not a small 9B.** Muse Glimmer 1.5 (Meta) has **52 layers** with 32 query heads / **2 KV heads** / 128 head dims (`general.architecture = muse-glimmer`). Its attention pattern is `[local, local, local, global]` repeated: **39 layers** attend only to a **2,048-token sliding window** and **13 layers** attend to the full chat. Its trained context is **1,048,576 tokens**, but the full window would need ~13.1 GiB of KV memory alone at 16-bit, so on a free **15 GB T4** the notebook automatically picks the largest window that actually fits (typically **~64K–131K tokens** with the default UD-IQ2_XS + Q4_K_M vision encoder + 4-bit chat memory; UD-IQ2_XXS leaves the most room, larger quants leave less) — the planner measures the text model with `llama-fit-params` when available and then verifies the real launch.
- **KV cache accounting matches llama.cpp exactly.** Only the 13 global layers grow with context (13,312 bytes/token at f16); the 39 sliding-window layers use a fixed **~2,560-cell** cache (2,048 window + 512 ubatch, padded to 256) that costs only ~97.5 MiB at f16 / ~52 MiB at q8_0 / ~27 MiB at q4_0. *KV_CACHE = auto* tries 16-bit, then 8-bit, then 4-bit for the largest context that fits.
- **Native controllable reasoning — no prompt tricks.** Muse Glimmer 1.5 defaults to **`xhigh`** and also supports `high`, `medium` and `low` via `reasoning_effort` (rendered as `Reasoning strength: 512 / 256 / 32 / 8`). Cell 2 defaults to **Max** context (the 1,048,576-token native limit, reduced by the planner to the largest window that fits) and **Max** reasoning (`xhigh`, strength 512); it exposes the levels as **Max / High / Medium / Low** and passes `--reasoning-effort`; llama.cpp extracts the model's `to=self` analysis into the collapsible reasoning panel. There is **no Off level** — the model has no non-thinking mode (the UI's “Off” item is ignored; pick **Low** for short thinking). Sampling follows the CHiPS model card and Meta's recommendation for every level: **temperature 1.0, top-p 0.95, top-k 64, min-p 0**, no repeat/presence penalty.
- **A Muse-specific tool template for reliable tool calls on llama.cpp b13544.** Muse Glimmer 1.5 uses an ATEM XML tool protocol (`<atem:function_calls>…`) and llama.cpp b13544 ships two parsers. The GGUF's native template (with a `commentary` recipient) selects the older **Muse Spark** parser, whose lazy grammar has a known b13544 bug: a tool call that opens a turn (common right after a tool result, especially at low reasoning effort) is sampled unconstrained and can arrive malformed. When web tools are enabled, this notebook instead writes a bundled template — Meta's native template (the CHiPS and Unsloth GGUF templates are byte-identical) with the `commentary` recipient removed and pre-tool assistant text rendered as supported “inform then act” `to=user` messages — which selects the **Muse Glimmer** parser. Its ATEM grammar is **non-lazy**, so every tool call is constrained from the first token (including parallel calls and first-message calls). Meta identity, knowledge cutoff (2026-02-28), current date, numeric reasoning strength and control-sequence escaping are preserved. With web tools **Off**, the model's own native template (Spark parser, commentary allowed) is used because no tool grammar is needed.
- **Vision and video, with the original Unsloth projector.** Attach images with the **+** button (PNG/JPEG/WebP). The encoder is ViT-G/14 (896 px, 14 px patches, 2× spatial merge → **1,024 visual tokens** by default; `IMAGE_MAX_TOKENS` in the advanced block can go up to 4,096). **Short videos (MP4/MOV/WebM)** are supported too via the same projector (sampled at 4 fps by default; audio is not supported). **The CHiPS repo ships no `mmproj`**: CHiPS does not modify the multimodal projector, and the model card says the original `mmproj-*` files from `unsloth/Muse-Glimmer-1.5-30B-GGUF` can be used alongside any GGUF in this repo — so Cell 1 downloads the default **Q4_K_M** projector (1.66 GB) from Unsloth's repo (it checks the CHiPS repo first in case one is added there, and falls back Q4_K_M → Q8_0 → BF16). The encoder runs on the GPU; Cell 2 *tests it at start-up* by showing the model a red square, and if that fails it automatically moves the encoder to the CPU (slower) or switches vision off. Q8_0 (2.06 GB) and BF16 (3.85 GB) are available in Cell 1 but cost ~0.4 / 2.2 GB more GPU memory.
- **Tools & web:** the model gets `web_search` and `web_fetch` (Parallel + Exa + DuckDuckGo with auto-fallback; the Parallel key also adds the slow `web_research` tool — the keys are pre-filled). Results are capped relative to the context size and every call is time-bounded. The first search asks permission — click **Always allow** — or use the **Allow tool calls: ON / OFF** switch inside the chat box, right after the + button.
- **No context shifting:** hybrid sliding-window models cannot drop their oldest turns to make room. If a chat truly fills the window it stops with a “context full” message — start a new chat. Replies are capped at **81,920 tokens** (`MAX_TOKENS` in the advanced block; `-1` = unlimited).
- **Not used:** Unsloth's optional DFlash-2 drafter (`dflash-…-Q4_K_M.gguf`, 1.88 GB) is not loaded — the CHiPS repo only ships the 16 model GGUFs, and speculative decoding saves no VRAM on a 15 GB T4 and is unnecessary for a first chat setup.
- **About the model:** Muse Glimmer 1.5 30B by Meta, GGUF conversion and Unsloth Dynamic quants by Unsloth, CHiPS-Abliterated edit by Kujirachan (open weights; license `apache-2.0`). Default file: `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XS.gguf` (11.51 GB); repo: `Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF`.
- **Public link:** a **Cloudflare** link (no account, new address each run). The chat inside the notebook always works too.
- **Long input:** 1,000+ lines of text or code is fine — paste it or attach the file.
- Chats are stored in your browser tab. If the public link changes, it's a new origin, so export chats you care about from the UI settings.
"""

# ------------------------------------------------------------------ Cell 3 (markdown)
cell3 = r"""## Troubleshooting

- **“the image encoder failed” / “vision on the CPU”** → Cell 2 handled it for you. CPU image encoding works but takes tens of seconds per image. Pick the Q4_K_M vision encoder or a smaller model quant in Cell 1 (re-run Cell 1), lower `IMAGE_MAX_TOKENS` (advanced block), or turn Vision off, then re-run Cell 2.
- **Why is the vision encoder downloaded from Unsloth's repo?** → `Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF` ships only the 16 model GGUFs (no `mmproj`). CHiPS rewrites 13 text-model tensors only and does not touch the multimodal projector; the model card says the original `mmproj-*` files from `unsloth/Muse-Glimmer-1.5-30B-GGUF` can be used alongside any GGUF here. Cell 1 checks the CHiPS repo first (a projector added there later would be used) and otherwise fetches the Unsloth projector, preferring Q4_K_M (1.66 GB) and falling back to Q8_0 (2.06 GB) then BF16 (3.85 GB).
- **Images are ignored** → check that Cell 1 printed “Vision: mmproj-…” (tick *DOWNLOAD_VISION* and re-run Cell 1 if not) and that Cell 2 printed “the model sees images”.
- **Video doesn't attach / is very slow** → Muse Glimmer 1.5 supports short MP4/MOV/WebM clips through the same vision encoder (sampled at 4 fps by default, audio is ignored). Long or high-resolution clips produce many visual tokens and can exceed GPU memory or context; trim them or send a few screenshots instead.
- **Is this the same model as Unsloth's Muse-Glimmer-1.5-30B?** → Yes: same 52-layer hybrid architecture, same metadata, tokenizer and chat template (the default CHiPS GGUF's first 32 MB are byte-identical to Unsloth's `UD-IQ2_XS`; only 13 tensors in the weights were rewritten). Every Cell 1 / Cell 2 option behaves exactly as in the Unsloth notebook. DFlash-2 speculative decoding is not used.
- **The model complies with almost everything / answers are long or slightly less precise** → that is what the CHiPS ablation does: refusal directions in 13 tensors are attenuated (the card measures 0/90 explicit refusals, 75/90 requests carried out, +10.9% mean perplexity, English +18.6%, and longer replies — median 2,080 vs 1,250 tokens including thinking). Lower the reasoning level (**High / Medium / Low**) if it thinks too long, start a new chat if a conversation derails, and fact-check important answers. It can produce harmful, offensive or inaccurate content — use responsibly and only where allowed.
- **DFlash-2 drafter** → the CHiPS repo has no drafter files; Unsloth's optional `dflash-…` GGUFs are intentionally ignored (the main model runs alone).
- **The model thinks for a very long time / loops** → that is the **Max** (`xhigh`, strength 512) reasoning level; pick **High** or **Medium** in Cell 2 for shorter thinking, or press stop. In the chat UI, **Default** uses the Cell 2 setting, **Extra High** = `xhigh`; the UI's **Off** option does not turn Muse reasoning off (llama.cpp ignores `enable_thinking` for this template) — choose **Low** instead. If answers repeat themselves, set `PRESENCE_PENALTY = 1.0` in the advanced block.
- **“context full”** → hybrid sliding-window models cannot shift their context; start a new chat. Pick a smaller window only if the GPU runs out of memory.
- **Context is lower than you picked** → that is the largest window your GPU can hold with the selected quant and vision encoder; Cell 2 prints the plan and what it actually used. The default UD-IQ2_XS + Q4_K_M vision setup usually lands around 64K–131K tokens on a T4 (131,072 at 4-bit chat memory on a 15,360 MiB T4; the measured `llama-fit-params` value can differ). `UD-IQ2_XXS`, *VISION* off or 4-bit KV leave more room; larger quants leave less. If Cell 2 says the model file is **too large** for the GPU even at 4,096 tokens, that quant cannot run on a T4 at all — pick UD-IQ2_XS or UD-IQ2_XXS in Cell 1 and re-run it. The native 1,048,576-token window is theoretical on a T4 and is never expected to fit.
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

# ---- header: form widgets + comments (everything before the first import)
head_new = r'''#@title 1️⃣ Setup — fetch llama.cpp and download Muse-Glimmer-1.5-30B CHiPS-Abliterated (UD-IQ2_XS + vision encoder, ≈3 min first run) { display-mode: "form" }
MODEL_QUANT = "UD-IQ2_XS · 11.51 GB · default, best balance on a 15 GB T4" #@param ["UD-IQ2_XS · 11.51 GB · default, best balance on a 15 GB T4", "UD-IQ2_XXS · 10.74 GB · smallest, most room for context", "UD-IQ2_M · 12.25 GB · higher quality, less context room", "UD-Q2_K_XL · 12.44 GB · Unsloth Dynamic 2-bit XL", "UD-IQ3_XXS · 13.12 GB · higher 3-bit quality, tighter fit on a T4", "UD-IQ3_M · 13.35 GB · higher 3-bit quality, tighter fit on a T4", "UD-Q3_K_XL · 14.12 GB · 3-bit XL, very tight on a T4", "UD-IQ4_XS · 15.68 GB · 4-bit, bigger GPUs only", "UD-Q4_K_XL · 15.69 GB · 4-bit, bigger GPUs only", "NVFP4 · 16.36 GB · 4-bit float, bigger GPUs only", "UD-Q5_K_M · 19.19 GB · 5-bit, bigger GPUs only", "UD-Q5_K_L · 19.77 GB · 5-bit, bigger GPUs only", "UD-Q5_K_XL · 21.78 GB · 5-bit, bigger GPUs only", "UD-Q6_K_XL · 26.25 GB · 6-bit, bigger GPUs only", "Q8_0 · 29.61 GB · 8-bit, bigger GPUs only", "BF16 · 55.73 GB · full precision, bigger GPUs only"]
DOWNLOAD_VISION = True #@param {type:"boolean"}
MMPROJ_QUANT = "Q4_K_M · 1.66 GB · default, original Unsloth projector, best fit on a T4" #@param ["Q4_K_M · 1.66 GB · default, original Unsloth projector, best fit on a T4", "Q8_0 · 2.06 GB · sharper details, ~0.4 GB more GPU memory", "BF16 · 3.85 GB · full-precision encoder, ~2.2 GB more GPU memory"]
USE_DRIVE_CACHE = True #@param {type:"boolean"}
# MODEL_QUANT: Kujirachan's CHiPS-Abliterated repo ships the same 16 pre-quantized Muse Glimmer 1.5 GGUFs as
#   Unsloth, named "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-<quant>.gguf", at the exact same byte size — a plain
#   download, no conversion. UD-IQ2_XS (11.51 GB) is the default: Muse Glimmer 1.5 is a dense 30B model, so on a
#   free 15 GB T4 it leaves just enough room for the vision encoder (1.66 GB), KV cache and working memory.
#   UD-IQ2_XXS (10.74 GB) leaves the most room for context; UD-IQ2_M / UD-Q2_K_XL (12.25 / 12.44 GB) are slightly
#   higher quality but need a smaller context; UD-IQ3_* / UD-Q3_K_XL (13.1-14.1 GB) are tighter still; the 4-bit
#   and larger files (15.7-55.7 GB) cannot fit a 15 GB T4 at all (Cell 2 will say so). The dropdown picks the quant.
# DOWNLOAD_VISION: also downloads a vision encoder (mmproj file) so you can attach images and short videos.
#   The CHiPS repo ships NO mmproj: CHiPS rewrites only 13 text-model tensors and its model card says the original
#   Unsloth mmproj files work alongside any GGUF here. Cell 1 therefore checks the CHiPS repo first (in case a
#   projector is added there later) and otherwise fetches the Unsloth projector (Q4_K_M -> Q8_0 -> BF16 fallback).
#   If the chosen quant/file is missing from a repo, the next-best one is picked automatically.
# MMPROJ_QUANT: Q4_K_M (1.66 GB) is Meta's INT4 vision projector converted exactly; Q8_0 / BF16 are larger and
#   leave less GPU memory for context. Ignored when DOWNLOAD_VISION is off.
# USE_DRIVE_CACHE: mounts Google Drive and keeps a compiled server there, so a session that ever needs the slow
#   fallback build (only used when the official prebuilt binaries cannot run) reuses it instead of recompiling.
#
# Speed: llama.cpp is taken from the official prebuilt CUDA release of this exact tag (~15 s) instead of being
#   compiled (~15 min); if that build cannot run on the machine, the notebook compiles from source exactly as
#   before. The GGUF and the vision encoder download at the same time, through hf_xet (parallel chunks, all cores).
# Architecture: identical to unsloth/Muse-Glimmer-1.5-30B-GGUF — a 52-layer dense hybrid-attention model — 39 layers
#   attend to a 2,048-token sliding window and 13 layers attend to the full context (2 KV heads x 128 dims). Only
#   those 13 global layers grow with context; the sliding-window cache is a fixed ~2,560-cell allocation (see
#   PROFILE in Cell 2). The CHiPS edit changes weights only: metadata, tokenizer and chat template are unchanged.

'''
anchor = "import os, sys, time, json, shutil, subprocess\n"
i = c1.index(anchor)
c1 = head_new + c1[i:]

# ---- constants block
old_const = c1[c1.index('SCRATCH = "/content"'):
               c1.index("os.makedirs(MODEL_DIR, exist_ok=True)") + len("os.makedirs(MODEL_DIR, exist_ok=True)")]
new_const = r'''SCRATCH = "/content"
QUANT     = MODEL_QUANT.split()[0]                     # e.g. "UD-IQ2_XS"
REPO_ID   = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF"
MMPROJ_REPO_ID = "unsloth/Muse-Glimmer-1.5-30B-GGUF"   # the CHiPS repo ships no mmproj; its card says Unsloth's works as-is
FILENAME  = f"Muse-Glimmer-1.5-30B-CHiPS-Abliterated-{QUANT}.gguf"
MMPROJ_QUANT = MMPROJ_QUANT.split()[0]                 # e.g. "Q4_K_M"
MMPROJ_FILE = f"mmproj-Muse-Glimmer-1.5-30B-{MMPROJ_QUANT}.gguf"      # the vision encoder (from Unsloth's repo)
PREFERENCE = ["UD-IQ2_XS", "UD-IQ2_XXS", "UD-IQ2_M", "UD-Q2_K_XL",   # auto-fallback order if the chosen quant is missing
              "UD-IQ3_XXS", "UD-IQ3_M", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_XL", "NVFP4",
              "UD-Q5_K_M", "UD-Q5_K_L", "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0", "BF16"]
MMPROJ_PREFERENCE = ["Q4_K_M", "Q8_0", "BF16"]
SIZE_GB   = {"UD-IQ2_XXS": 10.74, "UD-IQ2_XS": 11.51, "UD-IQ2_M": 12.25, "UD-Q2_K_XL": 12.44,
             "UD-IQ3_XXS": 13.12, "UD-IQ3_M": 13.35, "UD-Q3_K_XL": 14.12, "UD-IQ4_XS": 15.68,
             "UD-Q4_K_XL": 15.69, "UD-Q5_K_M": 19.19, "UD-Q5_K_L": 19.77, "UD-Q5_K_XL": 21.78,
             "UD-Q6_K_XL": 26.25, "Q8_0": 29.61, "BF16": 55.73, "NVFP4": 16.36}
MMPROJ_SIZE_GB = {"Q4_K_M": 1.66, "Q8_0": 2.06, "BF16": 3.85}   # for the progress display only
LLAMA_TAG = "b13544"                                   # pinned llama.cpp release (exists; verified), so upstream changes can't break this notebook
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
STAMP     = f"{LLAMA_DIR}/build/muse_chips_build_stamp.txt"
MODEL_DIR = "/content/models"
CF_PATH   = "/content/cloudflared"
CONFIG    = "/content/muse_chips_config.json"
BUILD_LOG = "/content/build.log"
CF_LOG    = "/content/cf.log"
UI_LOG    = "/content/ui.log"
UI_TGZ    = "/content/llama-ui.tar.gz"
WEBUI_SRC = "/content/webui_src"
CACHE_DIR = "/content/drive/MyDrive/muse_chips_cache"
os.environ["PATH"] += ":/usr/local/cuda/bin"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"   # hf_xet: every core + full bandwidth for the GGUF download
os.makedirs(MODEL_DIR, exist_ok=True)'''
c1 = sub(c1, old_const, new_const)

# ---- PURE block: stricter quant-token boundaries + never pick LoRA/adapter files
c1 = sub(c1,
         '''    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and not re.search(r"-\\d{5}-of-\\d{5}", f))''',
         '''    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and "lora" not in f.lower()
                   and not re.search(r"-\\d{5}-of-\\d{5}", f))''')
c1 = sub(c1,
         '        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.I)',
         '        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])", re.I)', count=2)

# ---- model-specific download section (parallel: model in the main thread, mmproj in a worker)
old_sect = c1[c1.index("# ======================= Muse-Glimmer-1.5-30B specific ======================="):
              c1.index("def download_job():")]
new_sect = r'''# ======================= Muse-Glimmer-1.5-30B CHiPS-Abliterated specific =======================
def _download_mmproj_from(repo, files, token):
    """Pick the projector file from `repo`'s listing (or the standard name when the listing failed) and download
    it (3 tries). Returns the local path, or '' when the repo has no usable projector / the download failed."""
    from huggingface_hub import hf_hub_download
    name = pick_mmproj(files, MMPROJ_FILE, MMPROJ_PREFERENCE) if files else MMPROJ_FILE
    if not name:
        return ""
    if name != MMPROJ_FILE:
        print(f"   (no {MMPROJ_FILE} in {repo} — using {name})")
    for attempt in range(3):
        try:
            return hf_hub_download(repo, name, local_dir=MODEL_DIR, token=token)
        except Exception as e:                  # noqa: BLE001
            print(f"⚠️ vision encoder download attempt {attempt + 1}/3 failed ({repo}): {str(e)[:160]}")
            time.sleep(10 * (attempt + 1))
    return ""

def download_mmproj(files, token):
    """The vision encoder (~1.7 GB Q4_K_M). Never fatal: without it the model simply runs text-only.
    The CHiPS repo ships NO mmproj (CHiPS only rewrites 13 text-model tensors), and its model card says the
    original `mmproj-*` files from unsloth/Muse-Glimmer-1.5-30B-GGUF can be used alongside any GGUF in this repo.
    So the CHiPS repo listing is checked first (works if a projector is ever added there), then Unsloth's."""
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import list_repo_files
    # 1) a projector inside the CHiPS repo itself (none today: the listing has no mmproj* file)
    if files and pick_mmproj(files, "", MMPROJ_PREFERENCE):
        path = _download_mmproj_from(REPO_ID, files, token)
        if path:
            return path
    # 2) the original Unsloth projector (the CHiPS model card's recommended source)
    try:
        ufiles = list_repo_files(MMPROJ_REPO_ID, token=token)
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not list {MMPROJ_REPO_ID}: {str(e)[:120]}; trying the standard file name)")
        ufiles = []
    path = _download_mmproj_from(MMPROJ_REPO_ID, ufiles, token)
    if path:
        return path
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

'''
c1 = sub(c1, old_sect, new_sect)

# ------------------------------------------------------------------ Cell 2 (code)
c2 = cells[2]
c2 = sub(c2, '    CONFIG="/content/muse_glimmer_config.json",', '    CONFIG="/content/muse_chips_config.json",')
c2 = sub(c2,
         '''    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and not re.search(r"-\\d{5}-of-\\d{5}", f))''',
         '''    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "/" not in f
                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and "lora" not in f.lower()
                   and not re.search(r"-\\d{5}-of-\\d{5}", f))''')
c2 = sub(c2,
         '        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])", re.I)',
         '        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])", re.I)', count=2)

# the PURE blocks of Cell 1 and Cell 2 must stay byte-identical
def pure(text):
    return text[text.index("# ==== PURE-BEGIN"):text.index("# ==== PURE-END ====")]

assert pure(c1) == pure(c2), "Cell 1 and Cell 2 PURE blocks diverged"
assert pure(c2) == pure(cells[2]).replace(
    '''                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and not re.search''',
    '''                   and not f.lower().startswith(("mmproj", "dflash", "mtp"))
                   and "lora" not in f.lower()
                   and not re.search''').replace(
    'r"(?<![A-Za-z0-9])" + re.escape(q) + r"(?![A-Za-z0-9])"',
    'r"(?<![A-Za-z0-9_])" + re.escape(q) + r"(?![A-Za-z0-9_])"')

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
