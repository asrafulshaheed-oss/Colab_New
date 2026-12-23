# Qwen4-35B-A3B JANGHT3.0 · Colab Companion (v1)

**The JANG weights are Apple-Silicon-only. This notebook tells you why, then runs the closest thing a free Colab T4 can actually execute: the same base model, Qwen/Qwen4-35B-A3B, in AtomicChat's 2-bit GGUF twin.**

---

## Read this first: JANGHT3.0 cannot run on Colab

`OsaurusAI/Qwen4-35B-A3B-JANGHT3.0` is **not GGUF** and is **not a llama.cpp checkpoint**. It is an Apple-Silicon **MLX** model served by **Osaurus 1.0.17+** on macOS 15+.

| | JANGHT3.0 | Free Colab T4 |
|---|---|---|
| Runtime | MLX + **Metal** kernels, Osaurus | Linux x86_64 + **CUDA** |
| Weight format | `jt_packed`, `jt_scale`, `jt_su`, `tq2_packed` | GGUF / llama.cpp |
| Decode kernels | `mx.fast.metal_kernel` only | no Metal backend |
| Resident RAM | **12.72 GiB** core + vision + KV | 15,360 MiB VRAM, ~12.7 GB host RAM |
| Inactive PLE | **11.92 GiB on SSD**, `pread` per token | possible with mmap + lazy loading |
| Native context | 1,048,576 tokens | 32K–64K at 16-bit KV; ~128K with 4-bit KV (tight) |
| Verdict | **M1+ Mac only** | **cannot execute the JANG weights** |

The blocker is not disk or download size. `jang_tools.jangh.kernels` calls `mx.fast.metal_kernel` for the trellis / Hadamard-32 decode; there is **no CUDA or CPU fallback**. MLX has a Linux CUDA build, but it cannot run Metal kernels. A source port of the custom JANG kernels to CUDA would be a separate research project, and even then the 12.72 GiB core barely fits a 15 GB T4 before KV cache, vision and CUDA overhead.

**If you have an Apple Silicon Mac** (M1 or newer, 16 GB+ unified memory, macOS 15+), run the real thing:

1. Install **Osaurus 1.0.17+** from [osaurus.ai](https://osaurus.ai).
2. Download `OsaurusAI/Qwen4-35B-A3B-JANGHT3.0` (25.6 GB on disk).
3. Load it in Osaurus. It keeps the 12.72 GiB core in unified memory and streams the 11.92 GiB PLE table from the SSD.

That is the only supported path for the exact JANGHT3.0 weights.

---

## What this notebook runs instead

The base checkpoint is **`Qwen/Qwen4-35B-A3B`** — the same architecture and the same MTP head. AtomicChat's GGUF preserves Qwen4's **per-layer-embedding (PLE) table** and reads it lazily from disk, which is the same idea as JANG's SSD-resident inactive parameters.

| | JANGHT3.0 (Mac) | This notebook (T4) |
|---|---|---|
| Base model | Qwen4-35B-A3B | **same** Qwen4-35B-A3B |
| Quant | 2.961 bpw JANG trellis | AD-IQ2_XXS 2-bit GGUF |
| Core resident | 12.72 GiB | **~11.1 GiB** |
| PLE / inactive | 11.92 GiB SSD | **~11.5 GB SSD** |
| Vision | BF16 tower | F16 mmproj (0.9 GB) |
| Context | 1M native | 32K–64K at 16-bit KV; ~128K with 4-bit KV |
| Reasoning / tools | native Qwen4 template | **same template, xhigh** |
| Quality | 87.56% top-1 vs BF16 | lower (2-bit GGUF) |

This is a **companion / twin**, not the JANG file. It is honest about the trade: you get the same model family, the same PLE-on-SSD behaviour, vision, native reasoning and live web tools on a free T4 — with lower quality and much less context than a Mac.

> **Not uncensored.** JANGHT3.0 is built from Qwen's base model, not the uncensored abliteration. If you specifically want the uncensored behaviour, use the earlier `Qwen4-35B-A3B-Uncensored_Colab_Chat_v1.ipynb` instead.

---

## Run it

| Step | Cell | What happens | Typical time |
|---|---|---|---|
| 1 | **1️⃣ Setup** | downloads the prebuilt llama.cpp CUDA binary (**no 15–25 min compile**), the 23.1 GB GGUF and the 0.9 GB vision encoder in parallel | 2–5 min on a fast HF CDN |
| 2 | **2️⃣ Launch** | analytic first-fit context, starts `llama-server`, verifies and prints the public link | 1–3 min model load |

Pick **Runtime → Change runtime type → T4 GPU** first. Keep Cell 2 running; stop it to shut down.

### GPU / quant table

| GPU | VRAM | Auto-picked quant | Typical max context |
|---|---|---|---|
| **T4 (free)** | 16 GB | **AD-IQ2_XXS** (23.1 GB) | **32K–64K** (16-bit KV), ~128K (4-bit, tight) |
| L4 | 24 GB | AD-IQ3_S (31.1 GB) | 128K–256K |
| A100 40 GB | 40 GB | AD-Q6_K (54.1 GB) | 256K–512K |
| A100 80 GB / H100 | 80 GB | AD-Q6_K | **1,048,576** |

On a T4, the auto-fit planner can reach ~128K with 4-bit KV and a tight margin, while 32K–64K with 16-bit KV is the safe, stable range. Pick a KV precision explicitly if you want that trade; the notebook prints the real number it chose.

---

## Why Cell 1 is fast now

The old notebook compiled llama.cpp from source on Colab's **2 vCPUs**. That is an `O(files × CUDA archs × nvcc optimization)` job and dominated Cell 1 (~15–25 min). This version:

* downloads the **official b12987 CUDA 12.8 x64 binary** — 230 MB, no `nvcc`;
* uses it only when `glibc >= 2.38` (Colab 2026.x / Ubuntu 24.04) and the CUDA driver is new enough;
* otherwise falls back to the **exact source build** (same flags, `sm_75` only, server target only);
* runs **model download, prebuilt download, cloudflared and web dependencies in parallel**;
* fetches the **vision encoder on a second connection** while the 23 GB model downloads.

Critical path: `max(model_download, prebuilt_download, tools)`, not `download + compile`.

## Why Cell 2 is fast now

* **Analytic first fit**: compute `model + KV(ctx) + overhead + vision` once, choose the largest ladder entry that fits, and load **once**. The old trial-and-error could reload a 23 GB model several times.
* **Preflight `--help`**: unsupported optional flags are dropped before launch, instead of discovering them by reloading the model.
* **Web probe in parallel** with the model load; its network latency is hidden.
* **Self-tests after the chat is ready**, on a daemon thread; they no longer delay the first token or the public link.
* **Patient tunnel verification**: waits for the public Cloudflare DNS record via DNS-over-HTTPS and checks HTTPS `/health` before showing the link, keeping the tunnel alive instead of restarting it.

---

## What you get

* **Native Qwen4 reasoning** — `reasoning_effort` Max → `xhigh`, High → 32,768 thinking tokens, Low → 4,096, Off → direct answer.
* **Vision** — paste or attach images; F16 encoder on the GPU (CPU fallback if VRAM is tight).
* **Tool calls** — Qwen-style `<function=...>` calls parsed by llama.cpp.
* **Web search + webfetch** — local MCP server with Parallel, Exa or DuckDuckGo and automatic fallback.
* **Public link** — fresh Cloudflare quick tunnel each run. Cell 2 verifies the public DNS record via DNS-over-HTTPS and checks HTTPS `/health` before showing the link; Cloudflare quick-tunnel provisioning can take several minutes, and Cell 2 keeps the tunnel alive while waiting instead of restarting it.

---

## Notes

* **API keys are hardcoded in Cell 2** and are the source of truth; clearing a field falls back to the matching Colab secret (`PARALLEL_API_KEY` / `EXA_API_KEY`).
* **Downloads resume** — re-run Cell 1 after a disconnect; finished files are reused.
* **Disk**: 23.1 GB model + 0.9 GB vision + ~1 GB tools; a free Colab has ~78 GB.
* **Base model behaviour**: it can refuse some requests. That is the model, not a notebook bug.
* **First CUDA init** may JIT the sm_75 PTX for ~20–60 s; the cache is kept in `/content/.nv-compute-cache` for the session.
