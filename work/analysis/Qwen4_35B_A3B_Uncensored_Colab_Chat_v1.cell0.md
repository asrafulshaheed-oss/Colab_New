# Qwen4-35B-A3B-Uncensored · Colab Chat (v1)

**AD-IQ2_XXS default for free Colab (23.1 GB) · Q6_K selectable · vision · native xhigh reasoning · tool calls · web search + webfetch · public link**

This notebook is a one-click Colab for `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`. It uses the official prebuilt
llama.cpp CUDA binary when the runtime is compatible (no compile), downloads the GGUF exactly as published
(no conversion), starts `llama-server` with the official chat UI, wires the model's own tool-calling + reasoning
template to live web tools, and gives you a public Cloudflare link.

---

## Run it

| Step | Cell | What happens | Time |
|---|---|---|---|
| 1 | **1️⃣ Setup** | downloads the prebuilt llama.cpp CUDA binary (source build only as a fallback), the GGUF shard(s) + vision encoder, the web UI and cloudflared — all in parallel | ~3–10 min first run, download-bound |
| 2 | **2️⃣ Launch** | plans the largest context that fits this GPU, loads the model once, starts `llama-server`, verifies and prints the public link | ~1–3 min (model load) |

Pick the GPU first: **Runtime → Change runtime type → GPU**. Keep Cell 2 running; stop it to shut everything down.

### Which GPU gets which quant
Cell 1 defaults to **AD-IQ2_XXS**, the only build that fits a free 16 GB T4 together with the vision encoder. With **AUTO_FIT** ticked it also drops
to a smaller quant than the one you selected if that one cannot fit (it prints exactly what it chose and why):

| GPU | VRAM | Pick this quant | Typical max context (auto KV) |
|---|---|---|---|
| T4 (free) | 16 GB | AD-IQ2_XXS (23.1 GB) | ~163,840 at 4-bit KV; 81,920 at q8_0; 49,152 at f16 |
| L4 | 24 GB | AD-IQ3_S (31.1 GB) | ~229,376 at 4-bit KV |
| A100 40 GB | 40 GB | AD-Q6_K | up to 1,048,576 at 4-bit KV |
| A100 80 GB / H100 | 80 GB | AD-Q6_K | **1,048,576** |

> **Q6_K cannot run on a free T4**: its GPU-resident weights alone are ~32.4 GB. Untick AUTO_FIT only if you know the
> card can hold the file.

> **On a free T4** (the default): expect a ~23 GB download, a noticeably degraded 2-bit model and, with the default
auto KV planner, ~163,840 tokens at 4-bit KV with vision on (81,920 at q8_0). The planner
prints the window it actually fit; ticking **MTP** in Cell 2 trades some of that window
for faster generation. The 9B notebook in this series is still a far better fit for 16 GB; this 35B wants 24 GB (L4)
> or more, where the auto-pick becomes IQ3_S / Q6_K.

---

## About the model files (read this once)

* **Every quant is two shards**: shard 1 holds the weights, shard 2 holds only the n-gram/PLE table
  (`per_layer_token_embd.weight`, read lazily from disk). AD-IQ2_XXS is 11.62 GB + 11.52 GB
  (~10.5 GiB GPU-resident), so it fits a free 16 GB T4 and a ~78 GB Colab disk.
* The repo ships **pre-quantised GGUF files** — nothing is converted here, Cell 1 is a plain resumable download.
* **AD-Q6_K is 32.38 GB + 21.76 GB** (weights + PLE-only shard 2). Shard 2 alone is not a usable model;
  both are downloaded, and `llama-server` is pointed at shard 1, which finds shard 2 automatically.
* **The PLE table grows with the quant** (11.52 GB for IQ2/IQ3, 12.80 GB IQ4_XS, 14.08 GB Q4_K_M,
  15.36 GB Q5_K_M, 21.76 GB Q6_K) and stays on the Colab SSD, read lazily
  (`--load-mode mmap --lazy-mode on`); only the shard-1 weights minus the CPU-resident token
  embedding (~29.7 GiB for Q6_K) go to GPU memory. That is why Q6_K fits a 40 GB card.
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
* **MTP (optional, off by default)** — tick **MTP** in Cell 2 to draft with the model's built-in NextN head
  (`--spec-type draft-mtp`) for faster generation; it costs ~0.5 GB plus that layer's KV cache, so the planned
  context drops (on a T4, ~163,840 → ~98,304 with auto KV).
* **Tool calls** — the model writes Qwen-style `<function=...>` calls, which llama.cpp parses natively; the UI runs them
  and feeds the results back.
* **Web search + webfetch** — a local MCP server exposes `web_search`, `web_fetch` and `web_research` (Parallel, Exa or
  DuckDuckGo, with automatic fallback). The **Allow tool calls: ON/OFF** switch sits inside the chat box, right after **+**.
* **Public link** — a fresh Cloudflare quick tunnel every run, no account needed. Cell 2 verifies the public DNS record
  via DNS-over-HTTPS and checks HTTPS `/health` before showing the link; Cloudflare quick-tunnel provisioning can take
  several minutes, and Cell 2 keeps the tunnel alive while waiting instead of restarting it. Anyone with the link can
  chat, so share it deliberately.

---

## Notes

* The **API keys are hardcoded in Cell 2** and are the source of truth. If you clear a field, the matching Colab secret
  (`PARALLEL_API_KEY` / `EXA_API_KEY`) is used instead. Parallel works without a key but has lower limits; Exa's free tier
  is rate-limited.
* This is an **uncensored** model: it will not refuse on its own. You are responsible for what you ask it to do and for
  what you publish through the public link.
* First token can be slow on the very first request while the OS caches the GGUF; later turns are fast.
