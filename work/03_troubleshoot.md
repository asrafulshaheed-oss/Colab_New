## Troubleshooting — read this before changing flags

### "Is this JANGHT3.0 / MLX?"

No. This notebook runs the **GGUF** build from `oracomputing/Qwen4-35B-A3B-Ora-GGUF` with **llama.cpp b13045**. That is the only runtime the model card tests on Linux/CUDA, and the only one that supports `qwen4exp` + PLE lazy loading + MTP. There is no MLX or Metal code here.

### Cell 1 is still compiling

That is the fallback, not the fast path. The official **b13045** CUDA 12.8 x64 binary is used when the runtime has **glibc ≥ 2.38** (Ubuntu 24.04) and a recent driver. On a current Colab 2026.x image you should see:

```
prebuilt b13045 (CUDA 12.8, no compile)
```

If you see `glibc 2.35 < 2.38` or a driver warning, let the source build finish once. The next session can reuse it through the optional Drive cache (`USE_DRIVE_CACHE` in Cell 1). The source build produces the same b13045 code; it is just slower to prepare.

### Cell 1 is slow at the model download

The 2.6 bpw model is **23.4 GB**: 11.87 GB of weights + the **11.52 GB PLE / n-gram table**. 3.5 bpw is 27.0 GB. The two shards, the 0.9 GB vision encoder, the binary and the tools download in parallel through `hf_xet` (adaptive parallel chunks), so the critical path is the Hugging Face CDN. Re-run Cell 1 after a disconnect: `hf_hub_download` resumes completed files. **Do not delete `/content/models`** between retries.

### "CUDA driver version is insufficient" / the prebuilt fails

The notebook checks the prebuilt with `--version` and `--list-devices` before using it, and automatically falls back to the source build. Do not force the prebuilt path on an old image.

### Out of memory at launch

The planner reads the real GGUF tensor sizes, subtracts the PLE table and the CPU-resident token embedding, then estimates **GPU weights + vision + MTP + working space + KV cache**. It walks a granular ladder (… → 114,688 → 98,304 → 81,920 → 65,536 …) and keeps the largest window that fits. On a free T4:

* **2.6 bpw is the only quant that fits with vision.** Expect roughly **98,304 tokens** with vision on the GPU and MTP on a clean stock 15,109 MiB T4 (Max first probes 114,688 and keeps it only if it loads with headroom; selecting 196,608 explicitly tries that first).
* **3.5 bpw does not fit a 16 GB T4** even text-only at a useful context. With `AUTO_FIT` on (default), Cell 1 switches to 2.6 bpw and says so. If you force 3.5 bpw with `AUTO_FIT` off, Cell 2 stops with a clear message instead of pretending it will work.
* If ~98K still OOMs, set **Context window → 65,536** or **32,768**, and **KV cache → q4_0**. q4_0 roughly halves the KV cost at a small quality cost.
* Close other GPU notebooks in the same Colab account. A stale `llama-server` is killed at startup.

### Vision test fails

The notebook retries with the image encoder on the **CPU**, then **text-only**. CPU vision is slow but works. If you need fast image input, lower the context by one step to leave more VRAM for the encoder, or set `VISION = False` in Cell 2.

### Public link does not open

Cloudflare quick-tunnel DNS provisioning can lag several minutes (sometimes 20+ minutes): cloudflared may be connected locally while the public hostname still returns NXDOMAIN. Cell 2 checks DNS through DNS-over-HTTPS and verifies the public HTTPS `/health` endpoint before showing a link, keeps the tunnel alive while waiting, and only restarts it on a real failure. If a displayed link stops opening, wait a minute and refresh; if it stays down, the keep-alive loop reconnects and prints a new address. Re-running Cell 2 also creates a new address; the old one dies. Some corporate networks block `trycloudflare.com`.

### Web tools return nothing

Parallel needs no key but is rate-limited; Exa's free tier is rate-limited; DuckDuckGo can throttle. The MCP server tries the other free backends automatically. Check the `Testing web search` line printed during launch. The **Allow tool calls: ON/OFF** switch is inside the chat box, right after **+**.

### Context is lower than the 1,048,576 native window

The 1M figure is the **trained** limit, not what a 16 GB T4 can hold. The model card's T4 measurement is **224K tokens, text-only, without MTP**. Vision (0.9 GB) and MTP (0.49 GB) each take VRAM away from the KV cache, so the default combination lands at **98,304** on a clean stock T4 (163,840 if you move vision to the CPU or go text-only with MTP; 229,376–262,144 text-only without MTP, depending on free VRAM). The notebook prints the window it actually got, the KV precision, vision placement and MTP state. A 24 GB L4 or 40 GB A100 goes much further.

### "reasoning_effort=max" gives HTTP 400

`max` is **not** a valid value in this Qwen4 template. The accepted values are `xhigh`, `high`, `low` and `off`. The notebook's **Max** option maps to `xhigh`; do not send `max` yourself. For per-request control, use:

```json
{"chat_template_kwargs": {"reasoning_effort": "low"}}
```

The template's two conflict branches (`enable_thinking` vs `reasoning_effort`) are patched in Cell 2, so the web UI and clients that toggle thinking cannot accidentally trigger a 400.

### MTP is off, or generation is slower than expected

If the installed b13045 build lacks `--spec-type`, Cell 2 prints a note and turns MTP off before loading. If MTP causes a load failure, it is disabled automatically and the model restarts without it. 2.6 bpw on a T4 is roughly **50 tok/s without MTP and 59 tok/s with MTP** for generation; prompt processing is roughly **975 tok/s**. The first launch is slower while the T4 JITs the CUDA kernels once. The card's prompt-processing number was measured with the PLE table held in RAM (`--lazy-mode off`, ~12 GB RAM); this notebook keeps `--lazy-mode on` for Colab's ~12 GB, so long-prompt processing is slower at first and improves as pages cache.

### Crush says it cannot reach the model

On your PC, use the exact URL printed by Cell 2:

```bash
crush-colab model add https://YOUR-ADDRESS.trycloudflare.com
crush-colab
```

`crush-colab` appends `/v1` itself. Check the tunnel from the PC first:

```bash
curl https://YOUR-ADDRESS.trycloudflare.com/v1/models
```

No API key is required. If a client insists on one, use any non-empty string. The Cloudflare link is **public**: anyone who has it can use the session.

### Disk full

The 2.6 bpw download needs ~24 GB plus ~8 GB of working room. Delete old files in `/content` (not `/content/models` unless you intend to re-download), or use a runtime with more disk.

### Clean restart

```python
# In a new cell, only for a full reset of the runtime:
!pkill -f llama-server; pkill -f cloudflared
!rm -rf /content/llama.cpp/build /content/llama-prebuilt-b13045 /content/llama-cudart-b13045
```

Then re-run Cell 1. **Keep `/content/models`** to avoid re-downloading 23 GB. To force only the source-build stamp to be rebuilt: `!rm -f /content/llama.cpp/build/qwen4_ora_build_stamp.txt`.
