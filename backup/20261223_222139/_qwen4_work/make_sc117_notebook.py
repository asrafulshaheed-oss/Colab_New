#!/usr/bin/env python3
"""Build the SC117 abliterated Qwen4-35B-A3B Colab notebook from the verified unsloth Qwen4 notebook.
Read-only source: unsloth_Qwen4-35B-A3B_Colab_Chat_v1.ipynb (no existing file is modified)."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "unsloth_Qwen4-35B-A3B_Colab_Chat_v1.ipynb"
DST = ROOT / "SC117_Qwen4-35B-A3B-abliterated-UD_Colab_Chat_v1.ipynb"

nb = json.loads(SRC.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
assert len(cells) == 4


def sub(text, old, new, count=1):
    found = text.count(old)
    assert found == count, f"expected {count} occurrence(s), found {found}: {old[:140]!r}"
    return text.replace(old, new, count)


# ------------------------------------------------------------------ Cell 0 (markdown)
cell0 = r"""# SC117 Qwen4-35B-A3B abliterated (UD-GGUF) — Colab chat v1: **UD-IQ2_XS** • vision • native xhigh reasoning • MoE • 1M context • MTP • public link

**How to use**
1. **Runtime → Change runtime type → T4 GPU** (preselected if you opened this file in Colab).
2. **Cell 1** — pick a tier (default **UD-IQ2_XS**, 24.5 GB on disk in 2 shards) and run it. It optionally mounts Google Drive (build cache) and fetches the official prebuilt llama.cpp CUDA release (~15 s, **nothing is compiled** on a current image) while the model shards **and** the BF16 vision encoder download *at the same time* through `hf_xet` (~5–10 min the first time; re-running resumes and reuses finished files). No conversion needed.
3. **Cell 2** — keep the defaults (**Max** context, **Max** reasoning = `xhigh`, **vision Auto**, **Parallel** web search) or change them, then run it. It shows the chat right in the notebook, plus a private link and a **public link** with an OpenAI-compatible `/v1`.
4. **Keep this tab open and leave Cell 2 running.** It watches the model server and the link and repairs them automatically.

**What makes this model different (and how the notebook handles it)**
- **Abliterated by tensor transplant, not by retraining.** SC117 rewrites exactly **78 residual-stream write projections** in middle layers **L8–L33** of `unsloth/Qwen4-35B-A3B-GGUF` — 20 `ssm_out`, 6 `attn_output`, 26 `ffn_down_shexp` and the 256 routed-expert down projections of 26 layers — from lossless BF16, using a locked **P3 rank-2 basis** and Unsloth's official imatrix to requantize them back to the exact original GGML types. **834 of 912 non-target tensors are byte-identical**, metadata and chat template are unchanged, and every tier has the **exact same file sizes** as the matching Unsloth tier. So this is a drop-in replacement: same architecture, same template, the same native Qwen4 reasoning levels, the same tool protocol.
- **What SC117 measured (UD-Q4_K_M, n = 100 per mode).** Refusals **99/100 → 10/100** with thinking off, **97/100 → 5/100** at `high` effort (5.3% of valid replies; truncations excluded and disclosed). Benign-preservation, five-domain macro: **KLD 0.03695**, **ΔPPL −0.478%**, **Same-Top 92.02%**. UD-Q5_K_XL (n = 40): off 4/40, high 2/40. Low-bit capability probes: Q3_K_XL 10/10, Q2_K_XL 9/10, IQ2_XS 10/10. Other tiers are same-recipe references, not separately measured. **This is a research / red-team release**: refusal behavior is reduced, so verify important answers and add moderation before any end-user deployment. Only the stated tier, sample size and runtime are covered.
- **9 tiers, each two files in its own folder.** UD-IQ2_XS 24.5 GB, UD-Q2_K_XL 27.7 GB, UD-Q3_K_XL 30.9 GB, UD-IQ4_XS 32.0 GB, UD-Q4_K_M 35.2 GB (SC117's recommended start), UD-Q4_K_XL 36.2 GB, UD-Q5_K_XL 43.2 GB, UD-Q6_K_XL 52.2 GB, UD-Q8_K_XL 62.3 GB — all on disk, **both shards**. On a free **15 GB T4** only **UD-IQ2_XS** fits (≈12.1 GiB of GPU weights); the 2-bit XL and larger tiers need 17–48 GB of VRAM (L4/A100 class). **AUTO_FIT** (Cell 1) drops to a smaller tier automatically if the pick cannot fit this GPU. Never mix shards from different tiers.
- **The architecture is the standard Qwen4-35B-A3B hybrid MoE.** 40 layers built as `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`, **256 experts** (8 routed + 1 shared), expert FF 512, hidden 2048, gated residual / hyper-connections, attention with **16 query / 2 KV heads × 256 dims**, a **DSA indexer** (MQA, 4 query heads, 128 dims, 512-block / 2,048-token budget), an **MTP NextN layer**, and a native **1,048,576-token** context. Only the **10 sparse-attention layers** keep a growing KV cache (~20 KiB/token at 16-bit + ~2.7 KiB/token indexer at 8-bit); the 30 Gated-DeltaNet layers keep a small constant state.
- **Shard 2 is the PLE / n-gram table, not a second model.** It is required (`per_layer_token_embd.weight`: 11.52 GB for IQ2_XS / Q2_K_XL / Q3_K_XL / IQ4_XS / Q4_K_M / Q4_K_XL, 15.36 GB for Q5_K_XL, 21.76 GB for Q6_K_XL / Q8_K_XL). The notebook points `llama-server` at shard 1 (it finds shard 2 automatically) and keeps that table **memory-mapped on the Colab SSD** (`--load-mode mmap --lazy-mode on`, `--no-warmup`); only the shard-1 weights — minus the CPU-resident token embedding — need VRAM.
- **Vision:** the repo ships one projector, **`mmproj-BF16.gguf`** (0.90 GB, 27-block ViT, 768 px / 16 px patches, 2× merge, `qwen3vl_merger`). Attach images with the **+** button; Cell 2 tests the encoder at start-up with a red square. **Auto** placement keeps it on the GPU only when at least 64K tokens of context still fit; on a free T4 it runs on the **CPU** (images still work, encoding is slower) so you keep the large context.
- **MTP is already inside shard 1.** Tick **MTP** in Cell 2 to draft with the built-in NextN head (`--spec-type draft-mtp`, llama.cpp b13544; SC117 requires b13077+ for MTP). It costs ~0.5 GB plus one KV layer, so the planned context shrinks (on a T4 ~229K → ~131K); the target model verifies each drafted token, so output is unchanged. The `mtp_patch/*.bin` files are only for updating **older** abliterated shards (before the 2026-12-07 sync) and are not needed here.
- **The 69 MB P3 LoRA is not used.** It applies the same behavioral delta to *official Unsloth tiers* at runtime; it is not a standalone model and must not be stacked on these already-transplanted weights.
- **Native reasoning, default Max.** Qwen4's own template exposes `reasoning_effort` with **`xhigh` / `high` / `low` / `off`** and `preserve_thinking` on. Cell 2 maps **Max = `xhigh` (unlimited, default)**, **High = `high` with a 32,768-token thinking budget**, **Low = `low` with 4,096**, **Off = answers directly**. Sampling follows the Qwen4 card: thinking **1.0 / 0.95 / 20 / min-p 0**; **Off** switches to **0.7 / 0.80 / 20 with presence penalty 1.5** automatically.
- **The chat template is the model's own**, apart from rewriting the two `raise_exception('Conflicting thinking settings…')` branches so the official chat UI's `enable_thinking=false` (used e.g. for chat titles) can never produce an HTTP 400. Tool calls use Qwen's `<tool_call>` XML, parsed natively by llama.cpp.
- **Context on a free T4:** with the encoder on the CPU and auto KV the planner lands around **~230K tokens at 4-bit KV / ~131K at q8_0 / ~65K at f16** (the printed `context:` line is authoritative; a busy GPU lowers it). Bigger GPUs go much higher; the native 1,048,576-token window is theoretical on a T4.
- **Tools & web:** `web_search` and `web_fetch` (Parallel + Exa + DuckDuckGo with auto-fallback; the Parallel key adds the slow `web_research` tool — keys pre-filled). Results are capped relative to the context and every call is time-bounded. Use the **Allow tool calls: ON / OFF** switch inside the chat box (right after **+**) to control permission prompts.
- **No context shifting:** Qwen4 is a hybrid recurrent model; when a chat fills the window it stops — start a new chat. Replies are capped at **131,072 tokens** (`MAX_TOKENS` in the advanced block).
- **About:** `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` — an independent research release based on `unsloth/Qwen4-35B-A3B-GGUF` / `Qwen/Qwen4-35B-A3B` (Apache-2.0), unaffiliated with upstream. `SHA256SUMS.txt` lists the artifact hashes.
- **Public link:** a **Cloudflare** link (no account, new address each run) plus the OpenAI-compatible API at `<link>/v1`. The chat inside the notebook always works too.
- **Long input:** 1,000+ lines of text or code is fine — paste it or attach the file. Chats are stored in your browser tab; export them before the link changes origin.
"""

# ------------------------------------------------------------------ Cell 3 (markdown)
cell3 = r"""# Troubleshooting & knobs

### "CUDA out of memory" / the server exits while loading
Cell 2 plans the largest context that fits from a closed-form memory estimate (GPU weights + KV + indexer + compute + vision), then loads the model **once**. If the estimate was optimistic it walks down a few planned windows and finally a 4K last resort; if nothing fits, the tier is simply too big for the card: re-run Cell 1 with a smaller **MODEL_QUANT** (or leave **AUTO_FIT** on) and then Cell 2.

### Context is smaller than I picked
That is the planner being honest: the GPU-resident weights (≈12.1 GiB for UD-IQ2_XS), the chat memory, the DSA indexer and the compute buffers must fit in VRAM. The printed `context: N tokens (…)` line is the real value. To go bigger: keep **VISION** on `CPU`/`Auto`, pick **KV_CACHE** `q8_0`/`q4_0`, choose a smaller tier, or use a bigger GPU. On a free 15 GB T4 with UD-IQ2_XS expect ~230K tokens at 4-bit KV (131K at q8_0, 65K at f16), vision on the CPU.

### "Only UD-IQ2_XS fits my T4" / which tier should I pick?
* **T4 (15 GB, free):** UD-IQ2_XS (24.5 GB). The next tier (UD-Q2_K_XL, ≈15.9 GB of GPU weights) already needs ~17 GB of VRAM.
* **L4 (24 GB):** UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M.
* **A100 40 GB / 100 GB-class:** UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL.
* **48 GB+:** UD-Q8_K_XL.
SC117 recommends **UD-Q4_K_M** as the general starting point, but that is a 24 GB+ card; the free T4 default here is UD-IQ2_XS.

### Shard 2 alone will not load / "do not mix shards"
Shard 2 contains only the PLE/n-gram table; every weight is in shard 1. `llama-server` is pointed at shard 1 and finds shard 2 in the same folder automatically (`split.count`/`split.no` in the GGUF header). The PLE shards are **not interchangeable across tiers**: six tiers share the 11.5 GB IQ4_NL table, Q5_K_XL uses a 15.36 GB Q5_1 table, Q6/Q8 use the 21.76 GB Q8_0 table. The notebook downloads the pair from the same tier folder; never mix them by hand.

### Why is the vision encoder on the CPU?
On a 15 GB T4, UD-IQ2_XS takes ≈12.1 GiB of VRAM; the 0.90 GB BF16 encoder plus its compute buffer would leave only ~32K tokens of context, so **Auto** keeps the encoder on the CPU and gives you ~230K tokens instead. Images still work — encoding takes longer. Pick **GPU** in Cell 2 for fast images over context, or use a bigger GPU (Auto keeps it on the GPU there).

### The model refuses less than the original — is that expected?
Yes, that is the point of this release: SC117 measured refusals 99/100 → 10/100 with thinking off and 97/100 → 5/100 at `high` effort on UD-Q4_K_M (n = 100). It is a **research / red-team release** — verify important answers, and add moderation and access control before any end-user deployment. Lower-bit tiers reduce quality further; the model card only measured the tiers it lists, and the rest are same-recipe references.

### Should I use the P3 LoRA or the mtp_patch files?
No for this notebook. The **69 MB P3 rank-2 LoRA** applies the same behavioral delta to *official Unsloth tiers* at runtime; it is not a standalone model and must not be stacked on these already-transplanted weights. **MTP is already inside shard 1**, so `mtp_patch/*.bin` (plus `apply_mtp_patch.py`) is only for updating older abliterated shards from before the 2026-12-07 sync.

### MTP (speculative decoding) shrinks my context or is turned off
Tick **MTP** to draft with the built-in NextN head (`--spec-type draft-mtp`; Qwen4 needs b13077+, this notebook pins **b13544**). It costs ~0.5 GB plus one KV layer, so the planned window shrinks (~229K → ~131K on a T4); if the build rejects the flag, Cell 2 turns MTP off and restarts without it. Output correctness is unaffected (every draft token is verified).

### The very first answer is slow
That is the PLE table: the first request faults in n-gram rows from the Colab SSD (`--lazy-mode on`). Warm turns are fast. A smaller tier, a smaller context or more free disk helps; RAM is not the bottleneck because the table is never fully resident.

### The chat template errors out
Use one of the four **REASONING** levels: Qwen4 accepts `xhigh`, `high`, `low`, `off`, and `enable_thinking=false` is only valid with `effort=off`. The notebook sanitises exactly those two conflicting branches of the template, so the UI's thinking toggles cannot produce an HTTP 400. If you edited the template file, re-run Cell 2.

### Web search returns 401/403/429
Parallel without a key is rate-limited and Exa's free tier throttles. Put a key in the form (or in Colab secrets under the same name) and re-run Cell 2. **Off** disables the tools; everything else keeps working. `web_fetch` can fail on pages that block bots or need a login — that is the site.

### The public link doesn't open
Quick tunnels are rate-limited and occasionally take ~30 s. Wait and refresh, or use the inline chat (it always works). Re-running Cell 2 creates a new address; the old one dies.

### Cell 1 is still compiling
That is the fallback. The prebuilt needs **x86_64, glibc ≥ 2.38 (Ubuntu 24.04) and a CUDA 12-capable driver**; on a current 2026.x Colab image you should see `prebuilt b13544 (CUDA 12.8, no compile)`. On an older Ubuntu 22.04 image it compiles once (15–25 min) — keep **USE_DRIVE_CACHE** on to reuse it later.

### Disk space and hashes
UD-IQ2_XS is 24.5 GB on disk plus the 0.90 GB encoder; larger tiers reach 62.3 GB. Cell 1 deletes older tiers from `/content/models` when you switch, but a failed download can leave partial files: `!rm -rf /content/models /content/llama.cpp/build`. The repo's `SHA256SUMS.txt` has the official hashes if you want to verify a file with `sha256sum`.

### Re-running / resetting
* Cell 1 is idempotent: it reuses the prebuilt binary, the source build, the UI and already-downloaded shards (Xet resumes).
* To force a clean build: `!rm -f /content/llama.cpp/build/qwen4_sc117_build_stamp.txt` and re-run Cell 1.
* Logs: `/content/build.log`, `/content/llama-server.log`, `/content/cf.log`, `/content/tunnel.log`.

### Changing the defaults
* Cell 1 — `MODEL_QUANT`, `AUTO_FIT`, `DOWNLOAD_VISION`, `USE_DRIVE_CACHE`.
* Cell 2 — `CONTEXT_WINDOW`, `KV_CACHE`, `REASONING`, `VISION`, `MTP`, `WEB_SEARCH`, `PUBLIC_LINK`, `MAX_TOKENS`, `TEMP/TOP_P/TOP_K`.
"""

# ------------------------------------------------------------------ Cell 1 (code)
c1 = cells[1]

header = r'''#@title 1️⃣ Setup — download Qwen4-35B-A3B-abliterated (UD-IQ2_XS, 2 shards + vision) and fetch llama.cpp { display-mode: "form" }
MODEL_QUANT = "UD-IQ2_XS · 24.5 GB · default, best balance on a free 15 GB T4" #@param ["UD-IQ2_XS · 24.5 GB · default, best balance on a free 15 GB T4", "UD-Q2_K_XL · 27.7 GB · 2-bit XL, needs ~17 GB of VRAM", "UD-Q3_K_XL · 30.9 GB · 3-bit XL, L4 24 GB", "UD-IQ4_XS · 32.0 GB · 4-bit, L4 24 GB", "UD-Q4_K_M · 35.2 GB · SC117's recommended start, 24 GB+", "UD-Q4_K_XL · 36.2 GB · 4-bit XL, 32 GB", "UD-Q5_K_XL · 43.2 GB · 5-bit, 32 GB", "UD-Q6_K_XL · 52.2 GB · 6-bit, 32 GB+", "UD-Q8_K_XL · 62.3 GB · 8-bit, 48 GB+"]
AUTO_FIT = True #@param {type:"boolean"}
DOWNLOAD_VISION = True #@param {type:"boolean"}
MMPROJ_QUANT = "BF16"   # this repo ships one projector: mmproj-BF16.gguf (0.90 GB)
USE_DRIVE_CACHE = False #@param {type:"boolean"}
# MODEL_QUANT: SC117's abliterated build reuses unsloth's Dynamic v3.1 GGUFs - a plain download, no
#   conversion. Every tier is TWO files inside its own folder: shard 1 = weights (MTP head included),
#   shard 2 = only the PLE/n-gram table, read lazily from SSD (mmap + --lazy-mode on, set in Cell 2).
#   File sizes and metadata are identical to the matching unsloth tier; only 78 residual-stream writers
#   were transplanted from lossless BF16. UD-IQ2_XS (T4 default): 12.95 + 11.52 GB on disk; ~12.1 GiB
#   of shard 1 is GPU-resident (the token embedding stays in RAM). Bigger tiers also have bigger PLE
#   shards (15.36 GB for Q5_K_XL, 21.76 GB for Q6_K_XL/Q8_K_XL) and need more VRAM: the 2-bit XL tier
#   already wants ~17 GB, the 8-bit tier ~48 GB. On a free T4 only UD-IQ2_XS fits.
# AUTO_FIT: if the requested tier's GPU weights cannot fit this GPU, the next smaller tier is used.
# DOWNLOAD_VISION: downloads the 0.90 GB BF16 vision encoder (mmproj-BF16.gguf).
# USE_DRIVE_CACHE: keeps a compiled llama-server / the prebuilt binary in Drive so a new session skips
#   the CUDA work (the model itself is not cached - it is far too large).
#
# Speed: llama.cpp normally comes from the official prebuilt CUDA 12.8 x64 release (254 MB, no compile).
#   It needs x86_64, glibc >= 2.38 (Ubuntu 24.04) and a CUDA 12-capable driver; on an older image the
#   notebook compiles once from source instead. Both shards and the vision encoder download at the same
#   time through hf_xet (adaptive parallel chunks), and the shards download in parallel too.

'''
anchor = "import os, sys, time, json, shutil, struct, re, subprocess, platform, glob\n"
c1 = header + c1[c1.index(anchor):]

c1 = sub(c1, 'REPO_ID     = "unsloth/Qwen4-35B-A3B-GGUF"',
         'REPO_ID     = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"')
c1 = sub(c1, '''MMPROJ_QUANT = MMPROJ_QUANT.split()[0]   # e.g. "F16"
MMPROJ_FILE = f"mmproj-{MMPROJ_QUANT}.gguf"      # the vision encoder (repo root)
MMPROJ_PREFERENCE = ["F16", "BF16", "F32"]      # fallback order if a file is missing
MMPROJ_SIZE_GB = {"F16": 0.90, "BF16": 0.90, "F32": 1.79}''',
         '''MMPROJ_QUANT = MMPROJ_QUANT.split()[0]   # "BF16"
MMPROJ_FILE = f"mmproj-{MMPROJ_QUANT}.gguf"      # the vision encoder (repo root)
MMPROJ_PREFERENCE = ["BF16"]                    # this repo ships only the BF16 projector
MMPROJ_SIZE_GB = {"BF16": 0.90}''')
c1 = sub(c1, 'STAMP       = f"{LLAMA_DIR}/build/qwen4_unsloth_build_stamp.txt"',
         'STAMP       = f"{LLAMA_DIR}/build/qwen4_sc117_build_stamp.txt"')
c1 = sub(c1, 'CONFIG      = "/content/qwen4_unsloth_config.json"',
         'CONFIG      = "/content/qwen4_sc117_config.json"')
c1 = sub(c1, 'CACHE_DIR   = "/content/drive/MyDrive/qwen4_unsloth_cache"',
         'CACHE_DIR   = "/content/drive/MyDrive/qwen4_sc117_cache"')

old_quants = c1[c1.index("# total GB on disk (both shards) and approximate GPU-resident GB"):
                c1.index("ORDER = list(QUANTS)") + len("ORDER = list(QUANTS)")]
new_quants = r'''# total GB on disk (both shards) and approximate GPU-resident GB (shard 1 minus the CPU-resident
# token embedding), biggest first: AUTO_FIT walks this list downwards.
QUANTS = {
    "UD-Q8_K_XL": (62.29, 40.23),
    "UD-Q6_K_XL": (52.21, 30.15),
    "UD-Q5_K_XL": (43.20, 27.54),
    "UD-Q4_K_XL": (36.24, 24.42),
    "UD-Q4_K_M":  (35.18, 23.36),
    "UD-IQ4_XS":  (32.04, 20.22),
    "UD-Q3_K_XL": (30.88, 19.06),
    "UD-Q2_K_XL": (27.68, 15.86),
    "UD-IQ2_XS":  (24.47, 12.65),
}
ORDER = list(QUANTS)'''
c1 = sub(c1, old_quants, new_quants)

c1 = sub(c1, '''def repo_basename(quant):
    return f"Qwen4-35B-A3B-{quant}"

def repo_names(quant):
    """File names when the repo listing is unavailable (every quant lives in its own folder; shard 1 is
    the weights, the last shard is only the PLE/n-gram table; BF16 is split into three files)."""
    base = repo_basename(quant)
    n = 3 if quant == "BF16" else 2
    return [f"{quant}/{base}-0000{i}-of-0000{n}.gguf" for i in range(1, n + 1)]''',
         '''def repo_basename(quant):
    return f"Qwen4-35B-A3B-abliterated-{quant}"

def repo_names(quant):
    """File names when the repo listing is unavailable (every tier lives in its own folder; shard 1 is
    the weights incl. the MTP head, shard 2 is only the PLE/n-gram table)."""
    base = repo_basename(quant)
    return [f"{quant}/{base}-0000{i}-of-00002.gguf" for i in (1, 2)]''')

c1 = sub(c1, '''                  and not f.lower().startswith(("mmproj", "mtp-", "dflash-"))
                  and "/MTP/" not in f and not f.startswith("MTP/")
                  and "/engram/" not in f and not f.startswith("engram/"))''',
         '''                  and not f.lower().startswith(("mmproj", "mtp-", "dflash-"))
                  and "lora" not in f.lower()
                  and "/mtp_patch/" not in f and not f.startswith("mtp_patch/"))''')

c1 = sub(c1, '''    print("ℹ️  Qwen4-35B-A3B: Unsloth's Dynamic GGUF of Qwen4-35B-A3B (35B MoE, 3B active, "
          "1M-token context), run natively as GGUF on this Colab GPU.")''',
         '''    print("ℹ️  Qwen4-35B-A3B-abliterated: SC117's abliterated tensor-transplant of Qwen4-35B-A3B "
          "(35B MoE, 3B active, 1M-token context), run natively as GGUF on this Colab GPU.")''')

# ------------------------------------------------------------------ Cell 2 (code)
c2 = cells[2]
c2 = sub(c2, '    NAME="Qwen4-35B-A3B",', '    NAME="Qwen4-35B-A3B-abliterated",')
c2 = sub(c2, '    CONFIG="/content/qwen4_unsloth_config.json",', '    CONFIG="/content/qwen4_sc117_config.json",')
c2 = sub(c2, '''    IDENTITY="You are Qwen4-35B-A3B (Qwen4 by Alibaba), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today's date is {today}.",''',
         '''    IDENTITY="You are Qwen4-35B-A3B (an abliterated derivative of Qwen4 by Alibaba), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today's date is {today}.",''')
c2 = sub(c2, '''if cfg.get("repo") != "unsloth/Qwen4-35B-A3B-GGUF" or not os.path.basename(MODEL_PATH).startswith("Qwen4-35B-A3B-"):
    raise RuntimeError(f"This config belongs to another notebook (repo={cfg.get('repo')!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook's Cell 1 first.")''',
         '''if cfg.get("repo") != "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF" or "Qwen4-35B-A3B-abliterated-" not in os.path.basename(MODEL_PATH):
    raise RuntimeError(f"This config belongs to another notebook (repo={cfg.get('repo')!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook's Cell 1 first.")''')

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