# Qwen4-35B-A3B-Uncensored · Colab Chat (v1)

**AD-IQ2_XXS default for free Colab (23.1 GB) · Q6_K selectable · vision · native xhigh reasoning · tool calls · web search + webfetch · public link**

This notebook is a one-click Colab for `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`. It uses the official prebuilt
llama.cpp CUDA binary when the runtime is compatible (no compile), downloads the GGUF exactly as published
(no conversion), starts `llama-server` with the official chat UI, wires the model's own tool-calling + reasoning
template to live web tools, and gives you a private chat plus a public Cloudflare link.

---

## Run it

| Step | Cell | What happens | Time |
|---|---|---|---|
| 1 | **1️⃣ Setup** | downloads the prebuilt llama.cpp CUDA binary (source build only as a fallback), the GGUF shard(s) + vision encoder, the web UI and cloudflared — all in parallel | ~3–10 min first run, download-bound |
| 2 | **2️⃣ Launch** | plans the largest context that fits this GPU, loads the model once, opens the chat, prints the public link | ~1–3 min (model load) |

Pick the GPU first: **Runtime → Change runtime type → GPU**. Keep Cell 2 running; stop it to shut everything down.

### Which GPU gets which quant
Cell 1 defaults to **AD-IQ2_XXS**, the only build that fits a free 16 GB T4 together with the vision encoder. With **AUTO_FIT** ticked it also drops
to a smaller quant than the one you selected if that one cannot fit (it prints exactly what it chose and why):

| GPU | VRAM | Auto-picked quant | Typical max context |
|---|---|---|---|
| T4 (free) | 16 GB | AD-IQ2_XXS (23.1 GB) | 32K–64K at 16-bit KV; ~128K at 4-bit (tight) |
| L4 | 24 GB | AD-IQ3_S (31.1 GB) | ~128K–256K |
| A100 40 GB | 40 GB | AD-Q6_K | ~256K–512K |
| A100 80 GB / H100 | 80 GB | AD-Q6_K | **1,048,576** |

> **Q6_K cannot run on a free T4**: its GPU-resident weights alone are ~32.4 GB. Untick AUTO_FIT only if you know the
> card can hold the file.

> **On a free T4** (the default): expect a ~23 GB download, a noticeably degraded 2-bit model and a context of
> 32K–64K at 16-bit KV (the auto planner can reach ~128K with 4-bit KV, at a tight margin). The notebook prints
> the real number. The 9B notebook in this series is still a far better fit for 16 GB; this 35B wants 24 GB (L4)
> or more, where the auto-pick becomes IQ3_S / Q6_K.

---

## About the model files (read this once)

* **The default AD-IQ2_XXS is a single 23.1 GB file** (~11 GiB of GPU-resident weights + an 11.5 GB PLE table
  read lazily from disk), so it fits a free 16 GB T4 and a ~78 GB Colab disk.
* The repo ships **pre-quantised GGUF files** — nothing is converted here, Cell 1 is a plain resumable download.
* **AD-Q6_K is split into two files**: `...-00001-of-00002.gguf` (**44.79 GB**) and `...-00002-of-00002.gguf`
  (**9.35 GB**). The "~10 GB" file is only shard 2 — it is not a usable model on its own. Both are downloaded, and
  `llama-server` is pointed at shard 1, which finds shard 2 automatically.
* **21.8 GB of the 54.1 GB is the per-layer-embedding (PLE) table.** It stays on the Colab SSD and is read lazily
  (`--load-mode mmap --lazy-mode on`); only **~32.4 GB** is loaded into GPU memory. That is why Q6_K fits a 40 GB card.
* The vision encoder (`mmproj-...-F16.gguf`, 0.9 GB) is downloaded too, so you can paste or attach images.
* Downloads resume: if Colab disconnects, re-run Cell 1 and it continues where it stopped.
* **Fast download:** the notebook installs `hf_xet` when it is missing, so the 23 GB file uses Xet's adaptive
  parallel chunks; the model, vision encoder, prebuilt binary, UI and cloudflared are fetched concurrently, so
  Cell 1's critical path is the download itself, not a source compile.

---

## What you get

* **Native reasoning** — Qwen4's own chat template exposes `reasoning_effort`; the form maps Max → `xhigh` (no cap),
  High → 32,768 thinking tokens, Low → 4,096, Off → answers directly. Thinking streams into the UI's reasoning panel;
  earlier reasoning is preserved in the history.
* **Vision** — images are understood in the same chat (the encoder runs on the GPU, or on the CPU if memory is tight).
* **Tool calls** — the model writes Qwen-style `<function=...>` calls, which llama.cpp parses natively; the UI runs them
  and feeds the results back.
* **Web search + webfetch** — a local MCP server exposes `web_search`, `web_fetch` and `web_research` (Parallel, Exa or
  DuckDuckGo, with automatic fallback). The **Allow tool calls: ON/OFF** switch sits inside the chat box, right after **+**.
* **Public link** — a fresh Cloudflare quick tunnel every run, no account needed. Anyone with the link can chat, so share
  it deliberately.
* **Inline chat** — the same UI is shown inside the notebook over a private Colab link, always works even if the tunnel doesn't.

---

## Notes

* The **API keys are hardcoded in Cell 2** and are the source of truth. If you clear a field, the matching Colab secret
  (`PARALLEL_API_KEY` / `EXA_API_KEY`) is used instead. Parallel works without a key but has lower limits; Exa's free tier
  is rate-limited.
* This is an **uncensored** model: it will not refuse on its own. You are responsible for what you ask it to do and for
  what you publish through the public link.
* First token can be slow on the very first request while the OS caches the GGUF; later turns are fast.
