#!/usr/bin/env python3
"""Build the unsloth/Qwen4-35B-A3B Colab notebook from the read-only verified Qwen4 notebook
(Qwen4_35B_A3B_Uncensored_Colab_Chat_v1.ipynb). No existing file is modified."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "Qwen4_35B_A3B_Uncensored_Colab_Chat_v1.ipynb"
DST = ROOT / "unsloth_Qwen4-35B-A3B_Colab_Chat_v1.ipynb"

nb = json.loads(SRC.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
assert len(cells) == 4


def sub(text, old, new, count=1):
    found = text.count(old)
    assert found == count, f"expected {count} occurrence(s), found {found}: {old[:140]!r}"
    return text.replace(old, new, count)


# ------------------------------------------------------------------ Cell 0 (markdown)
cell0 = r"""# Qwen4-35B-A3B (Unsloth Dynamic GGUF) — Colab chat v1: **UD-IQ2_XS** • vision • native xhigh reasoning • tool calls • 1M-context hybrid MoE • MTP • public link

**How to use**
1. **Runtime → Change runtime type → T4 GPU** (preselected if you opened this file in Colab).
2. **Cell 1** — pick the quant (default **UD-IQ2_XS**, 24.5 GB on disk in 2 shards) and the vision encoder (default **F16**, 0.9 GB), then run it. It optionally mounts Google Drive (build cache) and fetches the official prebuilt llama.cpp CUDA release (~15 s, **nothing is compiled** on a current image) while the model shards **and** the vision encoder download *at the same time* through `hf_xet` (~5–10 min the first time; re-running resumes and reuses finished files). No conversion needed.
3. **Cell 2** — keep the defaults (**Max** context, **Max** reasoning = `xhigh`, **vision Auto**, **Parallel** web search) or change them, then run it. It shows the chat right in the notebook, plus a private link and a **public link** with an OpenAI-compatible `/v1`.
4. **Keep this tab open and leave Cell 2 running.** It watches the model server and the link and repairs them automatically.

**What makes this model different (and how the notebook handles it)**
- **A 35B hybrid MoE with 3B active — not a dense model.** Qwen4-35B-A3B (Alibaba/Qwen) has **40 layers** laid out as `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`, **256 experts** with **8 routed + 1 shared** active, expert FF 512, hidden 2048, gated residual/hyper-connections (4 branches, rank 256), attention with **16 query / 2 KV heads × 256 dims**, a **DSA indexer** (MQA, 4 query heads, 128 dims, 512-block / 2,048-token budget), an **MTP NextN layer**, and a native **1,048,576-token** context. Only the **10 sparse-attention layers** keep a growing KV cache (≈**20 KiB/token** at 16-bit, plus ≈2.7 KiB/token for the indexer at 8-bit); the 30 Gated-DeltaNet layers keep a small constant state. That is why long context is cheap here.
- **Every quant is two files inside its own folder** in `unsloth/Qwen4-35B-A3B-GGUF`: shard 1 = the weights, shard 2 = only the **PLE / n-gram table** (`per_layer_token_embd.weight`; 11.52 GB for UD-IQ2_XS, 15.36 GB for Q5, 21.76 GB for Q6/Q8_0, 40.96 GB for BF16). The notebook downloads both, points `llama-server` at shard 1 (it finds the other shard automatically) and keeps the table **memory-mapped on the Colab SSD** (`--load-mode mmap --lazy-mode on`, `--no-warmup`), so only the shard-1 weights — minus the CPU-resident token embedding — need VRAM. For **UD-IQ2_XS** that is **≈12.1 GiB in VRAM** and 24.5 GB on disk, which fits a free **15 GB T4**.
- **Default quant `UD-IQ2_XS`, all 23 quants selectable.** UD-IQ1_S 21.3 GB, UD-IQ1_M 22.4 GB, UD-IQ2_XXS 23.4 GB, **UD-IQ2_XS 24.5 GB (default)**, UD-IQ2_S 25.5 GB, UD-IQ2_M 26.6 GB, UD-Q2_K_XL 27.7 GB, UD-IQ3_XXS 28.7 GB, UD-IQ3_S 29.8 GB, UD-Q3_K_XL 30.9 GB, UD-IQ4_XS 32.0 GB, UD-IQ4_NL 33.1 GB, UD-Q4_K_S 34.2 GB, UD-Q4_K_M 35.2 GB, UD-Q4_K_XL 36.2 GB, UD-Q5_K_S 41.3 GB, UD-Q5_K_M 42.4 GB, UD-Q5_K_XL 43.2 GB, UD-Q6_K 51.0 GB, UD-Q6_K_XL 52.2 GB, Q8_0 60.0 GB, UD-Q8_K_XL 62.3 GB, BF16 112.8 GB (all on disk, both shards). The bigger files also need more VRAM and disk: 3-bit wants an L4/A100 (24 GB), 5-bit wants 32 GB+, 6-bit 40 GB, 8-bit 48 GB+, BF16 80 GB. **AUTO_FIT** (Cell 1) drops to a smaller quant automatically if the picked one cannot fit this GPU.
- **Native reasoning, default Max — no prompt tricks.** Qwen4's own template exposes `reasoning_effort` with **`xhigh` / `high` / `low` / `off`** (plus `preserve_thinking`, on). Cell 2 maps **Max = `xhigh` (unlimited, default)**, **High = `high` with a 32,768-token thinking budget**, **Low = `low` with 4,096**, **Off = answers directly**. Sampling follows the Qwen4 model card: thinking **1.0 / 0.95 / 20 / min-p 0**; **Off** switches to **0.7 / 0.80 / 20 with presence penalty 1.5** automatically.
- **The model's own chat template is used unchanged**, apart from rewriting the two `raise_exception('Conflicting thinking settings…')` branches so the official chat UI (which sends `enable_thinking=false` on its own, e.g. when it writes a chat title) can never produce an HTTP 400. Tool calls use Qwen's `<tool_call>` XML, parsed natively by llama.cpp.
- **Vision, placed automatically.** Attach images with the **+** button (PNG/JPEG/WebP). The encoder is `mmproj-F16.gguf` (0.9 GB, 27-block ViT, 768 px, 16 px patches, 2× merge, `qwen3vl_merger`). Cell 2 *tests it at start-up* with a red square. **Auto** placement keeps the encoder on the GPU when at least 64K tokens of context still fit, and otherwise runs it on the **CPU** (images still work, encoding is slower) so you keep the large context — on a free T4 that is what happens.
- **MTP (optional, off by default).** Every quant already contains the NextN head (`nextn_predict_layers=1`); tick **MTP** in Cell 2 to draft with `--spec-type draft-mtp` for faster generation. It costs ~0.5 GB plus one KV layer, so the planned context shrinks; the target model verifies every drafted token, so output is unchanged.
- **Context on a free T4:** with the encoder on the CPU and auto KV the planner lands around **~230K tokens at 4-bit KV / ~131K at q8_0 / ~65K at f16** (the printed `context:` line is authoritative; a busy GPU lowers it). Bigger GPUs go much higher; the native 1,048,576-token window is theoretical on a T4 and is never expected to fit.
- **Tools & web:** the model gets `web_search` and `web_fetch` (Parallel + Exa + DuckDuckGo with auto-fallback; the Parallel key also adds the slow `web_research` tool — the keys are pre-filled). Results are capped relative to the context size and every call is time-bounded. The first search asks permission — click **Always allow** — or use the **Allow tool calls: ON / OFF** switch inside the chat box, right after the + button.
- **No context shifting:** Qwen4 is a hybrid (recurrent + sparse-attention) model and cannot drop its oldest turns to make room. If a chat fills the window it stops — start a new chat. Replies are capped at **131,072 tokens** (`MAX_TOKENS` in the advanced block; the chat UI also defaults each reply to at most half the window).
- **Not used:** the standalone `MTP/*.gguf` drafters and the `engram/*.gguf_file` sets in the repo are unnecessary here — the built-in PLE table and NextN layer are already inside each quant; `imatrix_unsloth.gguf_file` is only for quantization.
- **About the model:** Qwen4-35B-A3B by Alibaba (Qwen), GGUF conversion and Unsloth Dynamic v3.1 quantization by Unsloth (open weights; license `apache-2.0`). Base model: `Qwen/Qwen4-35B-A3B`.
- **Public link:** a **Cloudflare** link (no account, new address each run) plus the OpenAI-compatible API at `<link>/v1`. The chat inside the notebook always works too.
- **Long input:** 1,000+ lines of text or code is fine — paste it or attach the file.
- Chats are stored in your browser tab. If the public link changes, it's a new origin, so export chats you care about from the UI settings.
"""

# ------------------------------------------------------------------ Cell 3 (markdown)
cell3 = r"""# Troubleshooting & knobs

### "CUDA out of memory" / the server exits while loading
Cell 2 plans the largest context that fits from a closed-form memory estimate (weights + KV + indexer + compute + vision), then loads the model **once**. If the estimate was too optimistic it walks down a few planned windows and finally a 4K last resort; if nothing fits, the quant is simply too big for the card: re-run Cell 1 with a smaller **MODEL_QUANT** (or leave **AUTO_FIT** on) and then Cell 2.

### Context is smaller than I picked
That is the planner being honest: the GPU-resident weights (≈12.1 GiB for UD-IQ2_XS), the chat memory, the DSA indexer and the compute buffers must fit in VRAM. The printed `context: N tokens (…)` line is the real value. To go bigger: keep **VISION** on `CPU`/`Auto` (a T4 cannot hold the encoder on the GPU *and* a large context), pick **KV_CACHE** `q8_0`/`q4_0`, choose a smaller quant, or use a bigger GPU. On a free 15 GB T4 with UD-IQ2_XS expect ~230K tokens at 4-bit KV (131K at q8_0, 65K at f16), vision on the CPU.

### "Q6_K is 51 GB but shard 2 alone will not load"
Shard 2 contains only the PLE/n-gram table; every weight is in shard 1. `llama-server` is pointed at shard 1 and finds shard 2 in the same folder automatically (`split.count`/`split.no` in the GGUF header). The table is memory-mapped from disk, not copied to VRAM — that is what `--load-mode mmap --lazy-mode on` and `--no-warmup` do in Cell 2. Deleting or moving one shard breaks the model.

### Why is the vision encoder on the CPU (or why does the notebook say vision on CPU)?
On a 15 GB T4, UD-IQ2_XS already takes ≈12.1 GiB of VRAM. The 0.9 GB encoder plus its compute buffer would leave only ~32K tokens of context, so **Auto** keeps the encoder on the CPU and gives you ~230K tokens instead. Images still work — encoding takes longer. Pick **GPU** in Cell 2 if you prefer fast images over context, or use a bigger GPU (Auto keeps it on the GPU there).

### The chat template errors out
Use one of the four **REASONING** levels: Qwen4 only accepts `xhigh`, `high`, `low`, `off`, and `enable_thinking=false` is only valid together with `effort=off`. The notebook sanitises exactly those two conflicting branches of the model's template, so the chat UI's own thinking toggles cannot produce an HTTP 400. If you edited the template file, re-run Cell 2 to restore the one from the GGUF.

### MTP (speculative decoding) shrinks my context or is turned off
Tick **MTP** to draft with the built-in NextN head (`--spec-type draft-mtp`, supported by llama.cpp `b13544`). It costs ~0.5 GB plus one KV layer, so the planned window shrinks; if the build rejects the flag, Cell 2 turns MTP off and restarts without it. Output correctness is unaffected (every draft token is verified by the target model).

### The very first answer is slow
That is the PLE table: the first request faults in n-gram rows from the Colab SSD (`--lazy-mode on`). Warm turns are fast. A smaller quant, a smaller context or more free disk helps; RAM is not the bottleneck for that table because it is never fully resident.

### Which quant should I pick on a T4 / L4 / A100?
* **T4 (15 GB, free):** UD-IQ2_XS (default) or UD-IQ2_XXS for more context room. 4-bit KV + vision on CPU.
* **L4 (24 GB):** UD-IQ3_XXS / UD-IQ3_S / UD-Q3_K_XL, vision stays on the GPU.
* **A100 40 GB / H100 80 GB:** 4-bit and 5-bit quants; 6-bit/8-bit/BF16 need 48–80 GB+ of VRAM and a lot of disk.

### Web search returns 401/403/429
Parallel without a key is rate-limited, and Exa's free tier throttles. Put a key in the form (or in Colab secrets under the same name) and re-run Cell 2. **Off** disables the tools entirely; everything else keeps working. `web_fetch` can fail on pages that block bots or need a login — that is the site, not the notebook.

### The public link doesn't open
Quick tunnels are rate-limited and occasionally take ~30 s. Wait and refresh, or use the inline chat (it always works). Re-running Cell 2 creates a new address; the old one dies.

### Cell 1 is still compiling
That is the fallback, not the fast path. The prebuilt needs **x86_64, glibc ≥ 2.38 (Ubuntu 24.04) and a CUDA 12-capable driver**; on a current 2026.x Colab image you should see `prebuilt b13544 (CUDA 12.8, no compile)`. On an older Ubuntu 22.04 image the notebook compiles once (15–25 min) — keep **USE_DRIVE_CACHE** on to reuse that build in later sessions.

### Disk space
Both shards of the default quant are 24.5 GB, plus the 0.9 GB encoder. Cell 1 deletes older quants from `/content/models` when you switch, but a failed download can leave partial files. To reclaim space: `!rm -rf /content/models /content/llama.cpp/build`.

### Re-running / resetting
* Cell 1 is idempotent: it reuses the prebuilt binary, the source build, the UI and already-downloaded shards (Xet resumes).
* To force a clean build: `!rm -f /content/llama.cpp/build/qwen4_unsloth_build_stamp.txt` and re-run Cell 1.
* Logs: `/content/build.log`, `/content/llama-server.log`, `/content/cf.log`, `/content/tunnel.log`.

### Changing the defaults
The important knobs are at the top of each cell:
* Cell 1 — `MODEL_QUANT`, `AUTO_FIT`, `DOWNLOAD_VISION`, `MMPROJ_QUANT`, `USE_DRIVE_CACHE`.
* Cell 2 — `CONTEXT_WINDOW`, `KV_CACHE`, `REASONING`, `VISION`, `MTP`, `WEB_SEARCH`, `PUBLIC_LINK`, `MAX_TOKENS`, `TEMP/TOP_P/TOP_K`.
"""

# ------------------------------------------------------------------ Cell 1 (code)
c1 = cells[1]

header = r'''#@title 1️⃣ Setup — download Qwen4-35B-A3B (UD-IQ2_XS, 2 shards + vision) and fetch llama.cpp { display-mode: "form" }
MODEL_QUANT = "UD-IQ2_XS · 24.5 GB · default, best balance on a free 15 GB T4" #@param ["UD-IQ2_XS · 24.5 GB · default, best balance on a free 15 GB T4", "UD-IQ1_S · 21.3 GB · smallest, fastest but lowest quality", "UD-IQ1_M · 22.4 GB · tiny, a little better than IQ1_S", "UD-IQ2_XXS · 23.4 GB · smallest 2-bit, most context room", "UD-IQ2_S · 25.5 GB · 2-bit, a bit better than XS", "UD-IQ2_M · 26.6 GB · 2-bit, tighter on a T4", "UD-Q2_K_XL · 27.7 GB · Unsloth Dynamic 2-bit XL", "UD-IQ3_XXS · 28.7 GB · 3-bit, L4 24 GB", "UD-IQ3_S · 29.8 GB · 3-bit, L4 24 GB", "UD-Q3_K_XL · 30.9 GB · 3-bit XL, L4 24 GB", "UD-IQ4_XS · 32.0 GB · 4-bit, L4 24 GB", "UD-IQ4_NL · 33.1 GB · 4-bit, L4 24 GB", "UD-Q4_K_S · 34.2 GB · 4-bit, L4 24 GB", "UD-Q4_K_M · 35.2 GB · 4-bit, 24 GB+ GPU", "UD-Q4_K_XL · 36.2 GB · 4-bit XL, 32 GB GPU", "UD-Q5_K_S · 41.3 GB · 5-bit, 32 GB+ GPU", "UD-Q5_K_M · 42.4 GB · 5-bit, 32 GB+ GPU", "UD-Q5_K_XL · 43.2 GB · 5-bit XL, 32 GB+ GPU", "UD-Q6_K · 51.0 GB · 6-bit, 40 GB GPU", "UD-Q6_K_XL · 52.2 GB · 6-bit XL, 40 GB GPU", "Q8_0 · 60.0 GB · 8-bit, 48 GB+ GPU", "UD-Q8_K_XL · 62.3 GB · 8-bit XL, 48 GB+ GPU", "BF16 · 112.8 GB · full precision, 80 GB+ GPU"]
AUTO_FIT = True #@param {type:"boolean"}
DOWNLOAD_VISION = True #@param {type:"boolean"}
MMPROJ_QUANT = "F16 · 0.9 GB · default, exact Qwen4 vision encoder" #@param ["F16 · 0.9 GB · default, exact Qwen4 vision encoder", "BF16 · 0.9 GB · same size, bfloat16", "F32 · 1.8 GB · full precision, ~0.9 GB more GPU memory"]
USE_DRIVE_CACHE = False #@param {type:"boolean"}
# MODEL_QUANT: unsloth's repo ships pre-quantised Dynamic v3.1 GGUFs - a plain download, no conversion.
#   Every quant is TWO files inside its own folder: shard 1 = weights, shard 2 = only the PLE/n-gram
#   table (per_layer_token_embd.weight), read lazily from SSD (mmap + --lazy-mode on, set in Cell 2).
#   UD-IQ2_XS (T4 default): 12.95 + 11.52 GB on disk; ~12.1 GiB of shard 1 is GPU-resident (the
#   token embedding stays in system RAM). Bigger quants also have bigger PLE shards: 15.36 GB for Q5,
#   21.76 GB for Q6/Q8_0, 40.96 GB for BF16 - and need more VRAM. On a free T4 use UD-IQ2_XS (or
#   UD-IQ2_XXS for more context); the 3-bit files want an L4/A100, the 5-bit+ files want 40 GB+ VRAM.
# AUTO_FIT: if the requested quant's GPU weights cannot fit this GPU, the next smaller quant is used.
# DOWNLOAD_VISION: downloads the ~0.9 GB vision encoder (mmproj) so images work.
# MMPROJ_QUANT: F16 (0.9 GB) is the exact Qwen4 vision encoder; BF16 is the same size; F32 (1.8 GB)
#   costs ~0.9 GB more GPU memory. Ignored when DOWNLOAD_VISION is off.
# USE_DRIVE_CACHE: keeps a compiled llama-server / the prebuilt binary in Drive so a new session skips
#   the CUDA work (the model itself is not cached - it is far too large).
#
# Speed: llama.cpp normally comes from the official prebuilt CUDA 12.8 x64 release (254 MB, no compile).
#   It needs x86_64, glibc >= 2.38 (Ubuntu 24.04) and a CUDA 12-capable driver; on an older image the
#   notebook compiles once from source instead. The model shards and the vision encoder download at the
#   same time through hf_xet (adaptive parallel chunks), and the shards download in parallel too.

'''
anchor = "import os, sys, time, json, shutil, struct, re, subprocess, platform, glob\n"
i = c1.index(anchor)
c1 = header + c1[i:]

# ---- constants
c1 = sub(c1, 'REPO_ID     = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"',
         'REPO_ID     = "unsloth/Qwen4-35B-A3B-GGUF"')
c1 = sub(c1, 'MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-F16.gguf"',
         'MMPROJ_QUANT = MMPROJ_QUANT.split()[0]   # e.g. "F16"\n'
         'MMPROJ_FILE = f"mmproj-{MMPROJ_QUANT}.gguf"      # the vision encoder (repo root)\n'
         'MMPROJ_PREFERENCE = ["F16", "BF16", "F32"]      # fallback order if a file is missing\n'
         'MMPROJ_SIZE_GB = {"F16": 0.90, "BF16": 0.90, "F32": 1.79}')
c1 = sub(c1, 'LLAMA_TAG   = "b12987"          # pinned llama.cpp release (Qwen4/qwen4exp + PLE lazy loading)',
         'LLAMA_TAG   = "b13544"          # pinned llama.cpp release (qwen4exp, PLE lazy loading, MTP, DSA)')
c1 = sub(c1, 'STAMP       = f"{LLAMA_DIR}/build/qwen4_build_stamp.txt"',
         'STAMP       = f"{LLAMA_DIR}/build/qwen4_unsloth_build_stamp.txt"')
c1 = sub(c1, 'CONFIG      = "/content/qwen4_config.json"',
         'CONFIG      = "/content/qwen4_unsloth_config.json"')
c1 = sub(c1, 'CACHE_DIR   = "/content/drive/MyDrive/qwen4_cache"',
         'CACHE_DIR   = "/content/drive/MyDrive/qwen4_unsloth_cache"')
c1 = sub(c1, '# Exact b12987 release-asset sizes', '# Exact b13544 release-asset sizes')
c1 = sub(c1, 'PREBUILT_TGZ_SIZE = 229776480', 'PREBUILT_TGZ_SIZE = 254484565')
c1 = sub(c1, 'CUDART_TGZ_SIZE   = 594379593', 'CUDART_TGZ_SIZE   = 594373580')

old_quants = c1[c1.index("# total GB on disk, rough non-PLE GB"):
                c1.index("ORDER = list(QUANTS)") + len("ORDER = list(QUANTS)")]
new_quants = r'''# total GB on disk (both shards) and approximate GPU-resident GB (shard 1 minus the CPU-resident
# token embedding), biggest first: AUTO_FIT walks this list downwards.
QUANTS = {
    "BF16":       (112.81, 71.55),
    "UD-Q8_K_XL": (62.29, 40.23),
    "Q8_0":       (59.99, 37.93),
    "UD-Q6_K_XL": (52.21, 30.15),
    "UD-Q6_K":    (50.95, 28.89),
    "UD-Q5_K_XL": (43.20, 27.54),
    "UD-Q5_K_M":  (42.38, 26.72),
    "UD-Q5_K_S":  (41.26, 25.60),
    "UD-Q4_K_XL": (36.24, 24.42),
    "UD-Q4_K_M":  (35.18, 23.36),
    "UD-Q4_K_S":  (34.18, 22.36),
    "UD-IQ4_NL":  (33.10, 21.28),
    "UD-IQ4_XS":  (32.04, 20.22),
    "UD-Q3_K_XL": (30.88, 19.06),
    "UD-IQ3_S":   (29.81, 17.99),
    "UD-IQ3_XXS": (28.73, 16.91),
    "UD-Q2_K_XL": (27.68, 15.86),
    "UD-IQ2_M":   (26.61, 14.79),
    "UD-IQ2_S":   (25.54, 13.72),
    "UD-IQ2_XS":  (24.47, 12.65),
    "UD-IQ2_XXS": (23.40, 11.58),
    "UD-IQ1_M":   (22.35, 10.53),
    "UD-IQ1_S":   (21.27, 9.45),
}
ORDER = list(QUANTS)'''
c1 = sub(c1, old_quants, new_quants)

# ---- names / resolver / quant choice
old_names = c1[c1.index("def repo_basename(quant):"):c1.index("# ---------------------------------------------------------------- minimal GGUF tensor reader")]
new_names = r'''def repo_basename(quant):
    return f"Qwen4-35B-A3B-{quant}"

def repo_names(quant):
    """File names when the repo listing is unavailable (every quant lives in its own folder; shard 1 is
    the weights, the last shard is only the PLE/n-gram table; BF16 is split into three files)."""
    base = repo_basename(quant)
    n = 3 if quant == "BF16" else 2
    return [f"{quant}/{base}-0000{i}-of-0000{n}.gguf" for i in range(1, n + 1)]

def resolve_names(files, quant):
    """EXACT .gguf shards of one quant (the repo keeps each quant in its own sub-folder).

    The repo also has mmproj, MTP, engram and imatrix files, and quant names that are prefixes of
    each other (Q6_K vs Q6_K_XL, IQ2_XS vs IQ2_XXS). A startswith() match could download the wrong
    50 GB file, so accept only the exact basename with an optional -00001-of-0000N shard suffix.
    """
    base = repo_basename(quant)
    pat = re.compile(r"(?:^|/)" + re.escape(base) + r"(?:-\d{5}-of-\d{5})?\.gguf$", re.I)
    hits = sorted(f for f in files
                  if pat.search(f.replace("\\", "/"))
                  and not f.lower().startswith(("mmproj", "mtp-", "dflash-"))
                  and "/MTP/" not in f and not f.startswith("MTP/")
                  and "/engram/" not in f and not f.startswith("engram/"))
    return hits or repo_names(quant)

def choose_quant(requested, vram_mib, auto=True):
    """Largest quant (starting at the requested one, going smaller) whose GPU weights fit in VRAM."""
    if not auto or not vram_mib:
        return requested
    order = ORDER[ORDER.index(requested):] if requested in ORDER else ORDER
    for q in order:
        # GPU weights + CUDA/compute overhead + post-load safety margin; vision placement is decided in Cell 2
        need = QUANTS[q][1] * 1e9 / 1048576 + 1400 + 300 + 40
        if need <= vram_mib * 0.98:
            return q
    return order[-1]

'''
c1 = sub(c1, old_names, new_names)

# ---- vision encoder download: preference list + sizes
old_mm = c1[c1.index("def download_mmproj(files, token):"):c1.index("def download_model():")]
new_mm = r'''def download_mmproj(files, token):
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download
    name = ""
    cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
    if MMPROJ_FILE in cands:
        name = MMPROJ_FILE
    else:
        for tag in MMPROJ_PREFERENCE:
            name = next((f for f in cands if tag.lower() in f.lower()), "")
            if name:
                break
        name = name or (cands[0] if cands else MMPROJ_FILE)
    for attempt in range(3):
        try:
            return hf_hub_download(REPO_ID, name, local_dir=MODEL_DIR, token=token if attempt < 2 else None)  # last try tokenless: a stale HF_TOKEN must not fail a public repo
        except Exception as e:
            print(f"⚠️ vision encoder download attempt {attempt + 1}/3 failed: {str(e)[:160]}")
            time.sleep(10 * (attempt + 1))
    for cand in cands:               # an encoder left by an earlier run beats none at all
        p = os.path.join(MODEL_DIR, cand)
        if os.path.exists(p) and os.path.getsize(p) > 100_000_000:
            print(f"vision encoder download failed; reusing the existing {cand}.")
            return p
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""

'''
c1 = sub(c1, old_mm, new_mm)

# ---- recursive cleanup of old quant folders/files
c1 = sub(c1, '''    for old in os.listdir(MODEL_DIR):
        if old.endswith(".gguf") and not old.startswith("mmproj") and old not in names:
            try:
                os.remove(os.path.join(MODEL_DIR, old))
                print(f"   removed old {old}")
            except OSError:
                pass''',
         '''    keep = {os.path.basename(n) for n in names}
    for root, _dirs, old_files in os.walk(MODEL_DIR):     # quant files now live in per-quant folders
        if f"{os.sep}.cache" in root:
            continue
        for old in old_files:
            if old.endswith(".gguf") and not old.startswith("mmproj") and old not in keep:
                try:
                    os.remove(os.path.join(root, old))
                    print(f"   removed old {os.path.relpath(os.path.join(root, old), MODEL_DIR)}")
                except OSError:
                    pass
    for root, _dirs, _old_files in os.walk(MODEL_DIR, topdown=False):   # drop empty quant folders
        if root != MODEL_DIR and f"{os.sep}.cache" not in root and not os.listdir(root):
            try:
                os.rmdir(root)
            except OSError:
                pass''')

# ---- download_job total size uses the real mmproj size table
c1 = sub(c1, '    total = QUANTS[QUANT][0] + (0.9 if DOWNLOAD_VISION else 0)',
         '    total = QUANTS[QUANT][0] + (MMPROJ_SIZE_GB.get(MMPROJ_QUANT, 0.9) if DOWNLOAD_VISION else 0)')

# ---- main(): intro, auto-fit, disk check, cfg, status
c1 = sub(c1, '''    print("ℹ️  Qwen4-35B-A3B-Uncensored: AtomicChat's abliterated Qwen4 build, run natively "
          "as GGUF on this Colab GPU.")''',
         '''    print("ℹ️  Qwen4-35B-A3B: Unsloth's Dynamic GGUF of Qwen4-35B-A3B (35B MoE, 3B active, "
          "1M-token context), run natively as GGUF on this Colab GPU.")''')
c1 = sub(c1, '''    picked = choose_quant(QUANT, VRAM_MIB, DOWNLOAD_VISION, AUTO_FIT)
    if picked != QUANT:
        need = QUANTS[QUANT][1] * 1e9 / 1048576 + 1400 + (1500 if DOWNLOAD_VISION else 0) + 300 + 80''',
         '''    picked = choose_quant(QUANT, VRAM_MIB, AUTO_FIT)
    if picked != QUANT:
        need = QUANTS[QUANT][1] * 1e9 / 1048576 + 1400 + 300 + 40''')
c1 = sub(c1, '''    cfg = {"model": parts[0], "parts": parts, "quant": QUANT, "bin": BIN_PATH,
           "cloudflared": CF_PATH, "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG,
           "webui_src": WEBUI_SRC, "mmproj": mmproj_path,''',
         '''    cfg = {"model": parts[0], "parts": parts, "quant": QUANT, "bin": BIN_PATH,
           "repo": REPO_ID, "cloudflared": CF_PATH, "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG,
           "webui_src": WEBUI_SRC, "mmproj": mmproj_path,''')
# (the downloader itself lists the shards it fetches; no shard count needed here)

# ------------------------------------------------------------------ Cell 2 (code)
c2 = cells[2]

c2 = sub(c2, 'VISION = True #@param {type:"boolean"}',
         'VISION = "Auto · GPU encoder when it still leaves 64K+ context, else CPU (default)" #@param ["Auto · GPU encoder when it still leaves 64K+ context, else CPU (default)", "GPU · fastest image encoding, smaller context", "CPU · slower image encoding, largest context", "Off · text only"]')

old_comments = c2[c2.index("# CONTEXT_WINDOW: \"Max\""):c2.index("# ---------------- advanced (rarely needed) ----------------")]
new_comments = r'''# CONTEXT_WINDOW: "Max" = the biggest window that physically fits this GPU. Qwen4 has a native 1,048,576-token
#   window, but only 10 of its 40 layers keep a KV cache (~20 KiB/token at f16 plus the DSA indexer, ~2.7 KiB/token
#   at q8_0). The ladder walks down until it fits.
# VISION: where the 0.9 GB image encoder runs. "Auto" keeps it on the GPU only when at least 64K tokens of context
#   still fit; otherwise it runs on the CPU (images still work, encoding is slower) and you keep the large context.
#   "GPU"/"CPU" force one placement; "Off" is text only.
# MTP: --spec-type draft-mtp uses the built-in NextN head (nextn_predict_layers=1 in the GGUF; b13544 supports it).
#   Faster generation, but ~0.5 GB VRAM plus that layer's KV cache, so the planned window shrinks. Off by default
#   because this notebook's default (auto KV) spends that memory on context instead.
# KV_CACHE: the chat memory (KV cache for the 10 sparse-attention layers + the DSA indexer). 8-bit is almost
#   lossless; 4-bit doubles the context, slightly less precise.
# REASONING: Qwen4 has native reasoning effort levels (xhigh / high / low / off) in its own chat template.
#   Max = xhigh, no token cap; High/Low also get a hard llama.cpp thinking budget. The reasoning panel in the UI
#   shows the thinking as it happens, and "preserve_thinking" keeps earlier reasoning in the history.
# AUTO_FALLBACK: if the chosen search service is down or rate-limited, the other free ones are tried automatically.
# API keys are hardcoded above (source of truth). Colab secrets named PARALLEL_API_KEY / EXA_API_KEY are only
#   used if the field above is emptied. A Parallel key raises limits and adds a deep "research" tool.
# PUBLIC_LINK: anyone with the link can use your session. Cloudflare needs no account; the address changes each run.
# SHOW_INLINE: also shows the chat right here in the notebook (private, always works).

'''
c2 = sub(c2, old_comments, new_comments)

c2 = sub(c2, '    NAME="Qwen4-35B-A3B-Uncensored",', '    NAME="Qwen4-35B-A3B",')
c2 = sub(c2, '    CONFIG="/content/qwen4_config.json",', '    CONFIG="/content/qwen4_unsloth_config.json",')
c2 = sub(c2, '''    IDENTITY="You are Qwen4-35B-A3B-Uncensored (AtomicChat's abliterated Qwen4 build), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today's date is {today}.",''',
         '''    IDENTITY="You are Qwen4-35B-A3B (Qwen4 by Alibaba), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today's date is {today}.",
    MIN_GPU_VISION_CTX=65536,                        # Auto vision: keep the GPU encoder only if this much context still fits''')

# ---- parse the new VISION dropdown
c2 = sub(c2, '''LINK_MODE = PUBLIC_LINK.split()[0].lower()
if LINK_MODE not in ("cloudflare", "off"):
    LINK_MODE = "cloudflare"''',
         '''LINK_MODE = PUBLIC_LINK.split()[0].lower()
if LINK_MODE not in ("cloudflare", "off"):
    LINK_MODE = "cloudflare"
VISION_MODE = VISION.split()[0].lower()
if VISION_MODE not in ("auto", "gpu", "cpu", "off"):
    VISION_MODE = "auto"''')

# ---- config ownership guard
c2 = sub(c2, '''if QUANT not in ("AD-Q6_K", "AD-Q5_K_M", "AD-Q4_K_M", "AD-IQ4_XS", "AD-IQ3_S", "AD-IQ2_XS", "AD-IQ2_XXS") or "Uncensored-" not in os.path.basename(MODEL_PATH):
    raise RuntimeError(f"This config belongs to another notebook (quant={QUANT!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook's Cell 1 first.")''',
         '''if cfg.get("repo") != "unsloth/Qwen4-35B-A3B-GGUF" or not os.path.basename(MODEL_PATH).startswith("Qwen4-35B-A3B-"):
    raise RuntimeError(f"This config belongs to another notebook (repo={cfg.get('repo')!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook's Cell 1 first.")''')

# ---- vision state from the placement choice
c2 = sub(c2, '''if globals().get("VISION", False) and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "gpu"
elif globals().get("VISION", False):
    print("\\u26a0\\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")''',
         '''if VISION_MODE != "off" and MMPROJ and os.path.exists(MMPROJ):
    VISION_STATE = "cpu" if VISION_MODE == "cpu" else "gpu"     # "auto" starts on GPU; launch_best may move it to the CPU
elif VISION_MODE != "off":
    print("\\u26a0\\ufe0f Vision was requested but the image encoder file is missing - re-run Cell 1 with DOWNLOAD_VISION ticked. Continuing text-only.")''')

# ---- Auto placement: prefer the encoder on the CPU when the GPU encoder would leave a tiny context
c2 = sub(c2, '''def launch_best(target):
    """Fit with vision on GPU first, then vision on CPU, then text-only, and only then drop MTP."""
    global VISION_STATE, MTP_ON
    while True:
        try:
            return launch_best_once(target)''',
         '''def planned_ctx(state, target, avail):
    """Largest context the planner would accept with the image encoder on `state` (gpu / cpu / off)."""
    overhead = (PROFILE["OVERHEAD_MIB"]
                + (PROFILE.get("VISION_MIB", 0) if state == "gpu" else 0)
                + (PROFILE.get("MTP_MIB", 0) if MTP_ON else 0))
    dims = (N_LAYER + (NEXTN_LAYERS if MTP_ON else 0), N_KV_HEAD, HEAD_DIM, PROFILE.get("INDEXER_KIB", 0.0))
    good = [k for k in ("f16", "q8_0", "q4_0") if k not in KV_BAD]
    cands = [(c, kv) for c, kv in plan_candidates(MODEL_MIB, avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,
                                                  overhead, PLAN_FREE_MIB, auto_order=PROFILE.get("KV_AUTO_ORDER"))
             if kv in good]
    return cands[0][0] if cands else 0

def launch_best(target):
    """Fit with vision on GPU first, then vision on CPU, then text-only, and only then drop MTP."""
    global VISION_STATE, MTP_ON
    if VISION_MODE == "auto" and VISION_STATE == "gpu":
        # Auto placement: the 0.9 GB encoder + its compute buffer can eat the memory that makes a long
        # context possible. If it would leave less than MIN_GPU_VISION_CTX tokens, run it on the CPU.
        used0, total = gpu_mem()
        avail = (total - min(used0 or 0, 1024)) if total else 15000
        ctx_gpu, ctx_cpu = planned_ctx("gpu", target, avail), planned_ctx("cpu", target, avail)
        if ctx_gpu < PROFILE.get("MIN_GPU_VISION_CTX", 65536) and ctx_cpu > ctx_gpu:
            VISION_STATE = "cpu"
            print(f"   Vision placement: the encoder on the GPU would leave only {ctx_gpu:,} tokens of context; "
                  f"running it on the CPU instead keeps {ctx_cpu:,} (image encoding is slower, everything else is the same).")
    while True:
        try:
            return launch_best_once(target)''')

# vision memory: weights of the chosen encoder (0.9 GB F16/BF16, 1.8 GB F32) + its compute buffer
c2 = sub(c2, '''    overhead = (PROFILE["OVERHEAD_MIB"]
                + (PROFILE.get("VISION_MIB", 0) if VISION_STATE == "gpu" else 0)
                + (PROFILE.get("MTP_MIB", 0) if MTP_ON else 0))''',
         '''    overhead = (PROFILE["OVERHEAD_MIB"]
                + vision_mib()
                + (PROFILE.get("MTP_MIB", 0) if MTP_ON else 0))''')
c2 = sub(c2, '''def planned_ctx(state, target, avail):
    """Largest context the planner would accept with the image encoder on `state` (gpu / cpu / off)."""
    overhead = (PROFILE["OVERHEAD_MIB"]
                + (PROFILE.get("VISION_MIB", 0) if state == "gpu" else 0)
                + (PROFILE.get("MTP_MIB", 0) if MTP_ON else 0))''',
         '''def vision_mib(state=None):
    """GPU memory the image encoder needs when offloaded: the mmproj file's weights + its compute buffer.
    Follows the encoder the user picked in Cell 1 (F16/BF16 ≈ 1.5 GiB, F32 ≈ 2.3 GiB)."""
    state = VISION_STATE if state is None else state
    if state != "gpu" or not MMPROJ or not os.path.exists(MMPROJ):
        return 0
    return max(PROFILE.get("VISION_MIB", 0), os.path.getsize(MMPROJ) / MiB + 640)

def planned_ctx(state, target, avail):
    """Largest context the planner would accept with the image encoder on `state` (gpu / cpu / off)."""
    overhead = (PROFILE["OVERHEAD_MIB"]
                + vision_mib(state)
                + (PROFILE.get("MTP_MIB", 0) if MTP_ON else 0))''')

c2 = sub(c2, '''    if globals().get("VISION", False) and VISION_STATE == "off":
        print("   \\u2139\\ufe0f Running text-only: image attachments will not work this session.")''',
         '''    if VISION_MODE != "off" and VISION_STATE == "off":
        print("   \\u2139\\ufe0f Running text-only: image attachments will not work this session.")''')

# ------------------------------------------------------------------ assemble
new_cells = [cell0, c1, c2, cell3]
assert len(new_cells) == len(nb["cells"])
for cell, text in zip(nb["cells"], new_cells):
    assert text.endswith("\n"), "cell text must end with a newline"
    cell["source"] = text.splitlines(keepends=True)
    assert "".join(cell["source"]) == text
nb["metadata"]["colab"]["name"] = DST.name
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("wrote", DST)