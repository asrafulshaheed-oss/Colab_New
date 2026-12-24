# Qwen4-35B-A3B-Uncensored-GSQ-RCO · Colab Companion (IQ3_XXS default)

**A free-Colab notebook for [`AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF) — AtomicChat's uncensored 1.8 build with GSQ rounding / RCO layout control, image input, maximum reasoning, a large context window, tested MTP speed-up, a public Cloudflare link, and an OpenAI-compatible `/v1` endpoint for Crush.**

This is a real single-file GGUF run by **llama.cpp b13045** (which includes AtomicChat's tested commit `72a780e`). No conversion, no MLX: it loads on a Linux/CUDA Colab GPU exactly as shipped.

---

## Pick a build

Every option is the same 1.8 uncensored weights in one of 5 quant rungs × 2 variants. **RCO-layout-control** is the recommended control; **GSQ-head-pilot** is the identical tensor layout with 3,317 output-projection rows re-rounded (same size/memory, measured quality within 0.03 points). The PLE/n-gram table (11.52 GB, IQ4_NL) is embedded in the same file for every rung and is read lazily from the SSD — it is not loaded into VRAM.

| Choice (default first) | File | GPU weights* | Free T4 16 GB | L4 24 GB |
|---|---|---|---|---|
| **IQ3_XXS-RCO-layout-control (default)** | 27.1 GB | ~13.5 GiB | ❌ doesn't fit with vision — `AUTO_FIT` (on) switches to IQ1_S | ✅ ~262K context (probes 524K) |
| IQ3_XXS-GSQ-head-pilot | 27.1 GB | ~13.5 GiB | ❌ same as above | ✅ same |
| IQ3_S-RCO / GSQ | 28.1 GB | ~14.5 GiB | ❌ | ✅ ~262K |
| Q2_K_XL-RCO / GSQ | 26.0 GB | ~12.5 GiB | ⚠️ only with vision on CPU (~49K) | ✅ ~524K |
| IQ2_S-RCO / GSQ | 24.9 GB | ~11.5 GiB | ⚠️ tight (~41K, probes 49K) | ✅ ~524K |
| IQ1_S-RCO / GSQ | 21.5 GB | ~8.3 GiB | ✅ **~262K** | ✅ ~524K |

\* measured from the GGUFs (file minus PLE table minus the CPU-resident F16 token embedding); the planner reads the real numbers at runtime and prints what it fit.

> Quality note: the rungs are not equal — AtomicChat's MMLU-200 subset measured IQ1_S at 99/200 vs 136 (IQ3_XXS) and 145 (IQ3_S). IQ1_S is the price of fitting a T4.

> **On a free T4, leave `AUTO_FIT` on.** Cell 1 will say so and download IQ1_S instead of the default IQ3_XXS (which the T4 cannot hold with vision+MTP — Cell 2 would degrade vision to CPU and then drop MTP before it fits at a tiny window). On an L4/A100 the default IQ3_XXS runs as selected.

---

## What you get

- **Vision ON by default** — the 0.9 GB F16 `mmproj` encoder. It is **not in this repo**; Cell 1 downloads it from `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (the stock uncensored release; same base projector). Automatic GPU → CPU fallback if VRAM is tight.
- **Maximum reasoning by default** — `reasoning_effort` **`xhigh`**, unlimited thinking budget. `--reasoning-effort max` is not a valid value in this template and would 400; the notebook maps "Max" to `xhigh`.
- **Maximum context for the hardware** — "Max" means the largest window that fits after vision and MTP. The planner reads the real GGUF tensor sizes and free VRAM, walks a granular ladder, and on Max **probes one step above its prediction** (keeping it only if the load succeeds with headroom). Explicit sizes in the form are always tried first. The native limit is 1,048,576 tokens.
- **MTP ON by default, depth 3** — `--spec-type draft-mtp --spec-draft-n-max 3` is AtomicChat's tested configuration for these builds (A100 measurements: IQ3_XXS 106 → 122 tok/s). The single NextN head drafts autoregressively up to 3 tokens per step; correctness is unaffected (the target model verifies every draft).
- **Fast start** — official prebuilt CUDA 12.8 binary (no compile) when compatible, `--no-warmup`, PLE table never copied into RAM.
- **Cloudflare quick tunnel** — public `https://….trycloudflare.com`, no account, auto-reconnect, prints the Crush command.
- **Inline chat** — the llama.cpp web UI in the notebook, patched so tool calls can be allowed/denied instantly.
- **Web search / fetch tools** — stdio MCP server (Parallel, Exa, DuckDuckGo with fallback). Hardcoded API keys preserved.
- **OpenAI-compatible API** — `/v1/chat/completions`, streaming, tool calls, vision data URLs, per-request `chat_template_kwargs` reasoning. Works with Crush/Continue/Open WebUI/curl.
- **Self-tests** — generation, tool-call parsing, red-PNG vision test (non-fatal).
- **Keep-alive** — restarts on crash, shrinks context on OOM.

---

## How to run

1. **Runtime → Change runtime type → T4 GPU** (or L4 for the default IQ3_XXS). ~22–29 GB free disk depending on rung.
2. Run **Cell 1 (Setup)** — downloads llama.cpp b13045, the GGUF, vision encoder, cloudflared, UI and web deps in parallel. Re-runs reuse finished files.
3. Run **Cell 2 (Launch)** with defaults first time (Vision ON, MTP ON, Context Max, KV q8_0, Reasoning Max). It prints the context it actually fit and the public link.
4. Open the link or use the inline chat.

> The public link is **unauthenticated** — anyone with it can use your session. The web-tool API keys are embedded on purpose; do not publish your copy.

---

## Use it from Crush (agentic coding on your PC)

Run this on your machine once (mirrors the other notebooks in this series), then with Cell 2 running:

```bash
crush-colab model add https://YOUR-ADDRESS.trycloudflare.com
crush-colab
```

`crush-colab` appends `/v1` itself; the notebook prints the exact command with the live URL. Raw check:

```bash
curl https://YOUR-ADDRESS.trycloudflare.com/v1/models
curl https://YOUR-ADDRESS.trycloudflare.com/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS-RCO-layout-control","messages":[{"role":"user","content":"Say ready"}],"max_tokens":16}'
```

## What is different about this build

- **RCO layout:** per-tensor bit allocation follows ISTA's GSQ-RCO allocation (mixed IQ/Q types per tensor, 912 tensors in one file). This is *not* AtomicChat's older AD allocation from the stock uncensored repo, and not Ora's allocation — but it is the same `qwen4exp` skeleton: 41 blocks (40 + 1 NextN), full KV only every 4th layer (~14.6 KiB/token at q8_0 with MTP, DSA indexer included; 13.3 KiB without).
- **GSQ pilot:** only 3,317 rows of `output.weight` are re-rounded per row (best of original/GPTQ/Gumbel codes). Same layout, types and sizes as the RCO control — pick by measured quality, not memory.
- **Embedded PLE:** the 11.52 GB IQ4_NL n-gram table (`per_layer_token_embd.weight`, type Q4_0) lives in the same file, mid-file. `--load-mode mmap --lazy-mode on` keeps it on SSD; Colab's ~12 GB RAM cannot hold it resident (AtomicChat's card notes ~12 GB free RAM would be needed for that mode, at faster prompt processing).
- **F16 token embedding** (1017 MB) in every rung — llama.cpp keeps it in system RAM, which the planner subtracts.
- **Native template** (byte-identical to the other Qwen4 notebooks in this series): `reasoning_effort` ∈ {`xhigh`, `high`, `low`, `off`}; the two conflict branches are patched so UI/API toggles can't 400. Tool calls are native Qwen XML, auto-detected by llama.cpp.

## Troubleshooting in one line

Re-run Cell 1, then Cell 2. The footer covers no-GPU, disk full, OOM, T4 auto-fit, tunnel drops, vision fallback and API 400s.
