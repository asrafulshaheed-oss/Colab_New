## Troubleshooting — read this before changing flags

### "Is this the stock Uncensored / Ora build?"
No. This notebook runs AtomicChat's **GSQ/RCO** GGUFs (single files, ISTA RCO allocation, IQ4_NL PLE embedded, MTP head). Same `qwen4exp` skeleton and chat template as the other Qwen4 notebooks in this series, different per-tensor quantization. The vision projector comes from the stock `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` repo because the GSQ-RCO repo ships none.

### Cell 1 is still compiling
That is the fallback. The official **b13045** CUDA 12.8 x64 binary is used when the runtime has **glibc ≥ 2.38** (Ubuntu 24.04) — you should see `prebuilt b13045 (CUDA 12.8, no compile)`. On older images the source build of the same tag runs once; the Drive cache reuses it.

### The download is slow / Cell 1 stopped mid-file
Each rung is one 21.5–28.1 GB file; `hf_hub_download` resumes. Do not delete `/content/models` between retries. If you switched rungs, Cell 1 removes the previous rung's file first to reclaim disk.

### "CUDA driver version is insufficient" / the prebuilt fails
Cell 1 checks the prebuilt with `--version` and `--list-devices` and falls back to the source build automatically. Don't force the prebuilt on an old image.

### Out of memory at launch (or "even a 4,096-token window would not fit")
The planner reads the real GGUF tensor sizes, subtracts the PLE table and the CPU-resident token embedding, then estimates weights + vision + MTP + working space + KV. On a free T4:
* **IQ3_XXS / IQ3_S / Q2_K_XL do not fit with vision+MTP.** With `AUTO_FIT` on (default here), Cell 1 switches to IQ1_S on a T4 and says so. If you forced a large rung with `AUTO_FIT` off, Cell 2 degrades vision GPU → CPU → off, then MTP off, and only then gives up with this message — pick IQ1_S/IQ2_S in Cell 1 for a T4.
* With the default rung on an L4 (24 GB), expect ~262,144 tokens at q8_0 with vision+MTP (Max probes 524,288 first).
* **IQ1_S on a T4:** ~262,144 at q8_0 with vision+MTP (planner estimate; the printed line is authoritative).

### Vision test fails
The notebook retries with the encoder on the **CPU**, then text-only. The projector file (`mmproj-…-F16.gguf`) is downloaded from the stock uncensored repo — if Cell 1 logged a vision-download warning, re-run Cell 1.

### Public link does not open
Cloudflare quick tunnels are best-effort; the keep-alive loop reconnects and prints the new address. Wait ~30 s and refresh, or use the inline chat. Some networks block `trycloudflare.com`.

### Web tools return nothing
Parallel (no key, rate-limited), Exa (free tier throttled) and DuckDuckGo (can throttle) auto-fall back to each other. Check the `Testing web search` line. The **Allow tool calls** switch is inside the chat box, right after **+**.

### Context is lower than 1,048,576
1M is the trained limit, not what fits. KV is ~14.6 KiB/token at q8_0 with MTP (13.3 without): every rung carries ~13.5 GiB (IQ3_XXS) to ~8.3 GiB (IQ1_S) of GPU weights, plus ~0.9 GB vision and ~0.5 GB MTP working space. "Max" also probes one step above the prediction and keeps it only if it loads with headroom. An explicit size (e.g. 262144) is always tried first.

### "reasoning_effort=max" gives HTTP 400
`max` is not valid in this template — accepted values are `xhigh`, `high`, `low`, `off`. The form's **Max** maps to `xhigh`. The template's two conflict branches are patched, so UI/API thinking toggles can't accidentally 400.

### MTP is off / generation slower than expected
MTP is **on by default at depth 3** (AtomicChat's tested config; single NextN head drafts autoregressively). If a build rejects `--spec-type`, Cell 2 disables MTP and restarts without it. Measured on A100 by AtomicChat: IQ3_XXS 106 → 122 tok/s. On a T4 expect a smaller gain; the first launch is slower while kernels JIT and PLE pages fault in (prompt processing is slower than the in-RAM numbers until the page cache warms).

### RCO vs GSQ — which should I pick?
Memory, sizes and speed are identical (same layout and tensor types; only 3,317 rows of `output.weight` differ in value). AtomicChat's measurements: MMLU-on-400 IQ3_XXS RCO 286 vs GSQ 286; KL marginally favouring RCO. Pick RCO unless you specifically want to test the GSQ rounding.

### Crush says it cannot reach the model
Use the exact URL printed by Cell 2 (`crush-colab model add <url>`), then check from your PC: `curl <url>/v1/models`. No API key required; any non-empty key string works if a client insists. The link is public — share deliberately.

### Disk full
21.5–28.1 GB per rung plus build working room. Delete old rungs in `/content/models` (Cell 1 does this automatically when you switch rungs) or use a runtime with more disk.

### Clean restart
```python
!pkill -f llama-server; pkill -f cloudflared
!rm -rf /content/llama.cpp/build /content/llama-prebuilt-b13045 /content/llama-cudart-b13045
```
Then re-run Cell 1. Keep `/content/models` to avoid a 27 GB re-download.
