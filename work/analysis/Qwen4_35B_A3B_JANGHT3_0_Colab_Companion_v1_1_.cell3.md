## Troubleshooting — read this before changing flags

### "Why is this not running JANGHT3.0?"

Because JANGHT3.0 is **MLX + Metal**, not GGUF. Its decode path calls `mx.fast.metal_kernel`; a Linux/CUDA T4 has no Metal backend, and there is no CUDA or CPU fallback in the JANG kernels. The exact JANG weights are only supported by **Osaurus 1.0.17+ on an Apple Silicon Mac** (M1+, macOS 15+, 16 GB+). This notebook runs the same base model as a 2-bit GGUF companion. See the first section of the intro.

### Cell 1 is still compiling

That is the automatic fallback, not the fast path. It happens when the runtime is **Ubuntu 22.04 / glibc 2.35** (the prebuilt needs glibc 2.38) or the driver is too old. The source build is unchanged and correct; it is simply slower. On a current Colab 2026.x Ubuntu 24.04 runtime you should see:

```
prebuilt b12987 (CUDA 12.8, no compile)
```

If you see a `glibc ... < 2.38` message, switch **Runtime → Change runtime type → Runtime version** to the current 2026.x image if available, or let the source build finish once (Drive cache helps on later sessions).

### Cell 1 is slow at the model download

23.1 GB is the floor. The prebuilt binary and tools overlap with it, so the critical path is the HF CDN. Re-run Cell 1 after a disconnect: `hf_hub_download` resumes finished files. Do **not** delete `/content/models` between retries.

### "CUDA driver version is insufficient" / prebuilt fails

The notebook detects this and falls back to the source build automatically. Do not force the prebuilt path on an old image; the source build is the compatible route.

### Out of memory at launch

The planner picks the largest context that fits by an analytic estimate and loads **once**. If that estimate was slightly optimistic it walks down at most four smaller ladder entries. On a T4:

* **AD-IQ2_XXS** is the only comfortable 35B choice with vision.
* If 32K still OOMs, set **Context window → 16,384** and **KV cache → q4_0** in Cell 2.
* Close other GPU notebooks in the same Colab account; a stale `llama-server` is killed at startup.
* Do not enable a second model in the same runtime.

### Vision test fails

The notebook retries with the encoder on the CPU, then text-only. CPU vision is slow but works. If you need fast images, lower the context by one step to leave more VRAM for the encoder.

### Public link does not open

Cloudflare quick-tunnel DNS provisioning can lag several minutes (sometimes 20+ minutes): cloudflared may be connected locally while the public hostname still returns NXDOMAIN. Cell 2 checks DNS through DNS-over-HTTPS and verifies the public HTTPS `/health` endpoint before showing a link, keeps the tunnel alive while waiting, and only restarts it on a real failure. If a displayed link stops opening, wait a minute and refresh; if it stays down, the keep-alive loop reconnects and prints a new address. Re-running Cell 2 also creates a new address; the old one dies. Corporate networks / some regions block `trycloudflare.com`.

### Web tools return nothing

Parallel needs no key but is rate-limited; Exa's free tier is rate-limited; DuckDuckGo can throttle. The MCP server falls back automatically. Check the `Testing web search` line printed during launch. The **Allow tool calls: ON/OFF** switch is inside the chat box, right after **+**.

### Context is lower than the 1M on the model card

The 1,048,576 window is the **native trained** context. On a 15 GB T4, KV cache and CUDA working memory set the real ceiling. The notebook prints the chosen window and the KV precision; auto-fit reaches ~128K with 4-bit KV on a free T4 (tight), and 32K–64K with 16-bit KV is the safe range. Pin **KV cache → f16** or **q4_0** to force that trade. A 24 GB L4 or 40 GB A100 goes much higher.

### The model is more censored than expected

This is Qwen's **base** model. JANGHT3.0 is also based on it, not on the uncensored abliteration. Use the earlier uncensored notebook if that is the requirement.

### Clean restart

```python
# In a new cell, only if you want a full reset:
!pkill -f llama-server; pkill -f cloudflared
!rm -rf /content/llama.cpp/build /content/llama-prebuilt-b12987
```

Then re-run Cell 1. Keep `/content/models` to avoid re-downloading 23 GB.
