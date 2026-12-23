# Qwen4-35B-A3B-Ora · Colab Companion (2.6 bpw / 3.5 bpw)

**A free-Colab T4 notebook for [`oracomputing/Qwen4-35B-A3B-Ora-GGUF`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) — text, images, maximum reasoning, a huge context window, MTP speed-up, a public Cloudflare link, and an OpenAI-compatible `/v1` endpoint for Crush.**

This is a real GGUF model run by **llama.cpp b13045** (the exact build the model card requires). No conversion, no MLX, no Apple-only kernels: it loads on a Linux/CUDA T4 exactly as shipped.

---

## Pick a quant

| Choice | Weights on disk | What it is | Free T4 16 GB |
|---|---|---|---|
| **2.6 bpw (default)** | **23.4 GB** (11.87 GB weights + 11.52 GB table) | 97.9% of the original model's accuracy | ✅ **Recommended.** Vision + MTP + **~98K context** on a clean stock T4 (163,840 with vision on the CPU or text-only with MTP; up to 262,144 text-only without MTP; the planner prints the window it actually fit) |
| 3.5 bpw | 27.0 GB (15.49 GB weights + 11.52 GB table) | 99.7% of the original accuracy | ❌ **Does not fit a 16 GB T4** with a useful window. Use an L4 24 GB / A100; the notebook auto-switches to 2.6 bpw on a T4 |

The second file (11.52 GB) is the **n-gram / per-layer-embedding (PLE) table**. It is identical for both quants and is **not** loaded into VRAM: llama.cpp keeps it on the Colab SSD and reads rows lazily (`--lazy-mode on` + mmap). That is what lets a 23 GB model run on a 16 GB GPU.

> **Do not pick 3.5 bpw on a T4.** Its 14.5 GB of GPU weights leave essentially no room for the KV cache, even text-only. With `AUTO_FIT` on (default), Cell 1 detects this and downloads 2.6 bpw instead, and says so. With `AUTO_FIT` off, Cell 2 stops with a clear message rather than crashing after a 27 GB download. The 2.6 bpw default is the one tuned for free Colab.

---

## What you get

- **Vision ON by default** — the 0.9 GB BF16 `mmproj` encoder from the same repo (`qwen3vl_merger`), with an automatic GPU → CPU fallback if VRAM is tight.
- **Maximum reasoning by default** — the model's native `reasoning_effort` is set to **`xhigh`** (the highest level this Qwen4 template supports), with an **unlimited** thinking budget. `--reasoning-effort max` is *not* a valid template value and would 400; the notebook maps “Max” to `xhigh`.
- **Maximum context for the hardware** — “Max” in the form means *the largest window that fits after vision and MTP*. The planner reads the real GGUF tensor sizes and the T4's free VRAM, then tries a granular ladder (… → 114,688 → 98,304 → 81,920 → 65,536 …), probes one step above its prediction on Max (keeping it only if the load succeeds with headroom), and keeps the best that fits. Selecting a size explicitly (e.g. 196,608) always tries that size first. On a clean stock free T4 that is **98,304 tokens** with vision and MTP on; it rises to **163,840** with vision on the CPU, or text-only with MTP, and up to **262,144** text-only without MTP. The model card's own T4 measurement is **224K** text-only without MTP. The native limit is 1,048,576 tokens; the model card's T4 measurement is 224K **text-only without MTP**, and vision + MTP reduce that. The notebook tells you the window it actually got.
- **MTP speculative decoding ON by default** — `--spec-type draft-mtp` uses the model's built-in NextN head: +18–36% generation speed for ~0.5 GB VRAM. It is the same head the model card benchmarks.
- **Fast start** — the official prebuilt CUDA 12.8 binary (no 20-minute compile), parallel shard download through `hf_xet` (adaptive parallel chunks), `--no-warmup`, and the PLE table never copied into RAM.
- **Cloudflare quick tunnel** — a public `https://….trycloudflare.com` URL, no account, with automatic reconnect. Cell 2 verifies the public DNS record via DNS-over-HTTPS and checks HTTPS `/health` before showing the link; Cloudflare quick-tunnel provisioning can take several minutes, and Cell 2 keeps the tunnel alive while waiting instead of restarting it.
- **Web search / fetch tools** — a stdio MCP server with Parallel, Exa and DuckDuckGo backends, plus automatic fallback. The hardcoded API keys are preserved.
- **OpenAI-compatible API** — `POST /v1/chat/completions`, streaming, tool calls, vision (`image_url` data URLs), and per-request reasoning via `chat_template_kwargs` (`{"reasoning_effort": "low"}`). Works with Crush, Continue, Open WebUI, the OpenAI SDK, curl, etc.
- **Self-tests** — text generation, tool-call parsing, and a red-PNG vision test run automatically; failures are reported without killing the session.
- **Keep-alive** — restarts the server on a crash and shrinks the context if it ever runs out of memory.

---

## How to run

1. **Runtime → Change runtime type → T4 GPU** (free tier is fine). ~25 GB of free disk is needed for the 2.6 bpw download.
2. Run **Cell 1 (Setup)**. It downloads llama.cpp b13045, the two GGUF shards, the vision encoder, cloudflared, the chat UI and the web-tool dependencies in parallel through `hf_xet`. The 23 GB download is the long part; finished files are reused if you re-run the cell.
3. Run **Cell 2 (Launch)**. Leave the form on its defaults the first time: **Vision ON**, **Context Max**, **KV q8_0**, **Reasoning Max**, **MTP ON**, **Cloudflare**. It prints the context it actually fit, the vision test result, and the verified public link.
4. Open the link and talk to the model.

The first launch is slower: the T4 JITs the CUDA kernels once and the PLE table is faulted in from disk as needed. After that, generation is roughly **50–60 tok/s** for 2.6 bpw with MTP, and prompt processing is roughly **1,000 tok/s** on the card's in-RAM setup; this notebook keeps `--lazy-mode on` for Colab's ~12 GB RAM, so prompt processing is slower until the OS page cache warms up.

> The public link is **unauthenticated**: anyone who has it can use your Colab session. Share it deliberately. The web-tool API keys are embedded in the notebook on purpose; do not publish your copy.

---

## Use it from Crush (agentic coding on your PC)

The model runs on the Colab GPU; Crush, your files, shell, LSP and MCP servers run locally. On your machine:

```bash
# one-time install (Linux/macOS, no Go/Node needed)
mkdir -p crush-colab/bin && cd crush-colab &&
  curl -fsSL -o install.sh "https://github.com/boss-defender/Colab-Crush/raw/main/crush-colab/install.sh" &&
  curl -fsSL -o bin/crush-colab "https://github.com/boss-defender/Colab-Crush/raw/main/crush-colab/bin/crush-colab-$(uname -s | tr A-Z a-z)-$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')" &&
  chmod +x install.sh bin/crush-colab &&
  bash install.sh --binary
```

Then, with Cell 2 running and the public link printed:

```bash
crush-colab model add https://YOUR-ADDRESS.trycloudflare.com
crush-colab
```

`crush-colab` treats the tunnel as an OpenAI-compatible provider and appends `/v1` itself. The notebook also prints the exact command with the current URL. No API key is required; if a client insists on one, use any non-empty string.

**Raw API check** (from your PC):

```bash
curl https://YOUR-ADDRESS.trycloudflare.com/v1/models
curl https://YOUR-ADDRESS.trycloudflare.com/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Ora-2.6bpw","messages":[{"role":"user","content":"Say ready"}],"max_tokens":16}'
```

---

## What is different about this architecture

`qwen4exp` is not a plain transformer. The notebook understands the parts that matter for memory and speed:

- **41 blocks**: 40 decoder layers + **1 NextN/MTP layer**. Only **every 4th** layer keeps a full KV cache; the rest are SSM/recurrent, so the KV cost is roughly **14.6 KiB/token at q8_0** with MTP (13.3 KiB without), indexer included — not the tens of kB a dense 40-layer model would need.
- **DSA indexer** on the full-attention layers (4 heads × 128 dims, top-k 2048) has its own small cache; the planner counts it.
- **Hyper-connections** (4 streams, rank 256) and the **PLE n-gram table** add ~20B lookup parameters (the 11.52 GB file), so the full package is ~55B parameters on disk; the transformer itself is 35B total with ~3B active per token, and the PLE lookup adds only one row per token.
- **Native reasoning template**: `reasoning_effort` accepts `xhigh`, `high`, `low`, `off`; the default is `high`. This notebook uses `xhigh` for “Max”. Two conflict branches in the stock template are patched so the UI and OpenAI clients cannot accidentally trigger HTTP 400 when they toggle thinking.
- **Native tool calls**: Qwen4 XML (`<tool_call><function=…><parameter=…>`), auto-detected by llama.cpp's Qwen3-Coder parser. No Hermes prompt hacking.

---

## Troubleshooting in one line

If something fails, **re-run Cell 1**, then **Cell 2**. Downloads and the prebuilt binary are reused; nothing is compiled twice. The footer at the bottom of the notebook covers the common cases (no GPU, disk full, OOM at launch, 3.5 bpw on a T4, tunnel down, vision fallback, API 400s).
