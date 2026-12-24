# Troubleshooting & knobs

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
