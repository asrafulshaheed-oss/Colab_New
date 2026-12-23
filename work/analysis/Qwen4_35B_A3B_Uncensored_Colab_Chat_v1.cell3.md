# Troubleshooting & knobs

### "CUDA out of memory" / the server exits while loading
Cell 2 plans the largest context that fits by a closed-form memory estimate, then loads the model **once**. If the
estimate was too optimistic it tries up to four planned premium windows, then the next-smaller planned window and
a 4K last resort (six loads at worst). If that still fails, the quant is simply too big for the card: re-run Cell 1
with a smaller **MODEL_QUANT** (or leave **AUTO_FIT** on), then re-run Cell 2.

### Context is smaller than I picked
That is the planner being honest: model + vision encoder + KV cache + compute buffers must fit in VRAM. The printed
`context: N tokens (…)` line is the real value. To go bigger: choose a smaller quant (Cell 1), or set **KV_CACHE** to
`q8_0`/`q4_0` (Cell 2), or pick a bigger GPU. On a 16 GB T4 with AD-IQ2_XXS the planner lands around
163,840 tokens with auto (4-bit) KV and vision on, or 81,920 with q8_0 — the printed line is authoritative.

### Q6_K is 54 GB but shard 2 alone will not load
Shard 2 (21.76 GB) contains only the PLE table; all weights are in shard 1 (32.38 GB). llama-server is pointed
at shard 1 and finds shard 2 in the same folder automatically. The PLE table is memory-mapped from disk,
not copied to VRAM.

### Image input is slow, or "vision on CPU"
The notebook tries the encoder on the GPU first and falls back to CPU if the model barely fits. Images still work — just
slower. Free VRAM by choosing a smaller quant or context if you use images a lot.

### The chat template errors out
Use **Off** or **Max** reasoning, not a custom `reasoning_effort` value: Qwen4 only accepts `xhigh`, `high`, `low`, `off`
(and `enable_thinking=false` is only valid together with `effort=off` — the notebook always pairs them). If you edited the
template, re-run Cell 2 to restore the one embedded in the GGUF.

### MTP (speculative decoding) is slower, off, or shrinks my context
Tick **MTP** in Cell 2 to draft with the model's built-in NextN head (`--spec-type draft-mtp`; b12987 supports
it for qwen4exp). It usually speeds generation up but costs ~0.5 GB plus one KV layer, so the planned context
shrinks (on a T4, ~163,840 → ~98,304 with auto KV). If this build rejects it, Cell 2 turns it off automatically
and restarts without it. Output correctness is unaffected either way (the target model verifies every draft token).

### AD-IQ4_XS long-context quality
AtomicChat's card gives a long-context preset for IQ4_XS (`--temp 0.35 --top-p 0.9 --reasoning-effort high`,
tested at 128K/300K). The notebook defaults are the general Qwen4 thinking settings; to use the preset, set
**REASONING** to High and edit the `TEMP/TOP_P/TOP_K/MIN_P` line near the top of Cell 2 to `0.35, 0.9, 20, 0.0`.

### Web search returns 401/403/429
Parallel without a key is rate-limited, and Exa's free tier throttles. Put a key in the form (or in Colab secrets under the
same name) and re-run Cell 2. **Off** disables the tools entirely; everything else keeps working.
`web_fetch` can fail on pages that block bots or need a login — that is the site, not the notebook.

### The public link doesn't open
Cloudflare quick-tunnel DNS provisioning can lag several minutes (sometimes 20+ minutes): cloudflared may be connected locally while the public hostname still returns NXDOMAIN. Cell 2 checks DNS through DNS-over-HTTPS and verifies the public HTTPS `/health` endpoint before showing a link, keeps the tunnel alive while waiting, and only restarts it on a real failure. If a displayed link stops opening, wait a minute and refresh; if it stays down, the keep-alive loop reconnects and prints a new address. Re-running Cell 2 also creates a new address; the old one dies.

### Cell 1 is still compiling
That is the fallback, not the fast path. The prebuilt needs **x86_64, glibc ≥ 2.38 (Ubuntu 24.04) and a CUDA 12-capable
driver**. On a current 2026.x Colab image you should see `prebuilt b12987 (CUDA 12.8, no compile)`. On an older Ubuntu
22.04 image the notebook compiles once; the Drive cache reuses that build on later sessions.

### Re-running / resetting
* Cell 1 is idempotent: it reuses the prebuilt binary, the source build, the UI and already-downloaded shards.
* To reclaim disk: `!rm -rf /content/models /content/llama.cpp/build` (keeps the cloned source).
* To force a clean rebuild: `!rm -f /content/llama.cpp/build/qwen4_build_stamp.txt` and re-run Cell 1.
* Logs: `/content/build.log`, `/content/llama-server.log`, `/content/cf.log`, `/content/tunnel.log`.

### Changing the defaults
The important knobs are at the top of each cell:
* Cell 1 — `MODEL_QUANT`, `AUTO_FIT`, `DOWNLOAD_VISION`, `USE_DRIVE_CACHE`, `LLAMA_TAG`.
* Cell 2 — `CONTEXT_WINDOW`, `KV_CACHE`, `REASONING`, `MTP`, `WEB_SEARCH`, `PUBLIC_LINK`, `MAX_TOKENS`, `TEMP/TOP_P/TOP_K`.
