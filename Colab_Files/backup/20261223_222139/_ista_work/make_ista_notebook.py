#!/usr/bin/env python3
"""Build the ISTA-DASLab Qwen4-35B-A3B GSQ-RCO Colab notebook from the verified
unsloth Qwen4 notebook, keeping the same tested scaffolding and patching the
model-specific parts (repo, 8 quants, shared n-gram table + --ple, paths, docs).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "unsloth_Qwen4-35B-A3B_Colab_Chat_v1.ipynb")
OUT = os.path.join(ROOT, "ISTA-DASLab_Qwen4-35B-A3B-GSQ-RCO_Colab_Chat_v1.ipynb")

REPO_ID = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
PREFIX = "Qwen4-35B-A3B-GSQ-RCO-"


def rep(text, old, new, count=1):
    n = text.count(old)
    if n != count:
        raise SystemExit(f"expected {count} occurrence(s), found {n} for:\n{old[:300]}")
    return text.replace(old, new)


def replace_span(text, start, end, new):
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + new + text[j:]


# ---------------------------------------------------------------------------
# Cell 1
# ---------------------------------------------------------------------------
CELL1_TOP = r'''#@title 1️⃣ Setup — download Qwen4-35B-A3B GSQ-RCO (IQ2_S, weights + n-gram + vision) and fetch llama.cpp { display-mode: "form" }
MODEL_QUANT = "IQ2_S · 13.4 GB + n-gram · default, smallest, fits a free 15 GB T4" #@param ["IQ2_S · 13.4 GB + n-gram · default, smallest, fits a free 15 GB T4", "Q2_K_XL · 14.5 GB + n-gram · 96.0% accuracy, fits a free T4", "Q3_K_XXS · 14.5 GB + n-gram · 96.9% accuracy, fits a free T4", "IQ3_XXS · 15.5 GB + n-gram · 100.2% accuracy, L4 24 GB", "IQ3_S · 16.6 GB + n-gram · 98.4% accuracy, L4 24 GB", "Q3_K · 16.6 GB + n-gram · 99.8% accuracy, L4 24 GB", "Q3_K_XL · 18.8 GB + n-gram · 99.6% accuracy, L4 24 GB", "Q4_K_S · 20.9 GB + n-gram · 100.6% accuracy, 24 GB+ GPU"]
NGRAM_TABLE = "BF16 · 40.96 GB · recommended, exact n-gram table (default)" #@param ["BF16 · 40.96 GB · recommended, exact n-gram table (default)", "Q8_0 · 21.76 GB · smaller download, slight quality/speed trade-off"]
AUTO_FIT = True #@param {type:"boolean"}
DOWNLOAD_VISION = True #@param {type:"boolean"}
USE_DRIVE_CACHE = False #@param {type:"boolean"}
# What this cell runs
# -------------------
# Downloads ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF exactly as published and runs it
# with llama.cpp b13544 (qwen4exp, PLE lazy loading, MTP, DSA). Nothing is converted.
# Each quant is ONE weights shard (13-21 GB). The n-gram / PLE table is a SEPARATE
# shared file in the repo's ngram/ folder (40.96 GB BF16 or 21.76 GB Q8_0) and is
# memory-mapped from the Colab SSD (--load-mode mmap --lazy-mode on), so it costs
# disk and RAM, not VRAM.
#
# MODEL_QUANT: IQ2_S is the smallest build and the T4 default (13.39 GB weights,
#   11.88 GB on GPU; 95.3% of the original model's task average). Q2_K_XL / Q3_K_XXS
#   are also T4-sized; the 3-bit and 4-bit builds want an L4 24 GB / A100.
# NGRAM_TABLE: BF16 is what the model was quantized against (recommended; the n-gram
#   table stays on disk, so it adds no VRAM/RAM). Q8_0 halves the download and is the
#   only smaller table the authors allow; smaller tables are not recommended.
# AUTO_FIT: if the selected quant cannot fit this GPU, the next smaller build is used.
# DOWNLOAD_VISION: downloads the 0.90 GB BF16 vision encoder (mmproj) so images work.
# USE_DRIVE_CACHE: optional Google Drive cache for the llama.cpp binary / CUDA runtime.
#   The 13-21 GB weights + n-gram table are deliberately not cached in Drive.
#
# Speed: the official b13544 CUDA 12.8 x64 binary is downloaded when the image has
# glibc >= 2.38 (Colab 2026.x / Ubuntu 24.04). If it cannot load, the cell falls back
# to a source build of the same tag. Prebuilt, weights, n-gram table, vision encoder,
# cloudflared, web deps and UI download in parallel through hf_xet, so the critical
# path is max(download, binary), not the sum.

import os, sys, time, json, shutil, struct, re, subprocess, platform, glob
from concurrent.futures import ThreadPoolExecutor

SCRATCH     = "/content"
QUANT       = MODEL_QUANT.split()[0]
NGRAM_QUANT = NGRAM_TABLE.split()[0]
REPO_ID     = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"
MMPROJ_SIZE_GB = 0.90
NGRAM_SIZE_GB = {"BF16": 40.96, "Q8_0": 21.76}
TOKEN_EMBED_GB = 1.02           # CPU-resident BF16 token embedding (same in every build)
MTP_HEAD_GB = 0.49              # NextN/MTP head, loaded only while MTP is on
LLAMA_TAG   = "b13544"          # pinned llama.cpp release (qwen4exp, PLE lazy loading, MTP, DSA)
LLAMA_DIR   = "/content/llama.cpp"
SOURCE_BIN  = f"{LLAMA_DIR}/build/bin/llama-server"
BIN_PATH    = SOURCE_BIN        # replaced by the prebuilt path when that route wins
STAMP       = f"{LLAMA_DIR}/build/qwen4_ista_build_stamp.txt"
MODEL_DIR   = "/content/models"
CF_PATH     = "/content/cloudflared"
CONFIG      = "/content/qwen4_ista_config.json"
BUILD_LOG   = "/content/build.log"
CF_LOG      = "/content/cf.log"
UI_TGZ      = "/content/llama-ui.tar.gz"
WEBUI_SRC   = "/content/webui_src"
CACHE_DIR   = "/content/drive/MyDrive/qwen4_ista_cache"
WITH_QUANTIZE = False

# Official CUDA 12.8 x64 release. It is built on Ubuntu 24.04 (glibc 2.38), so it is used
# only when the runtime is new enough; otherwise the source build below is the fallback.
PREBUILT_DIR  = f"/content/llama-prebuilt-{LLAMA_TAG}"
PREBUILT_TGZ  = f"/content/.cache/llama-{LLAMA_TAG}-ubuntu-cuda-12.8-x64.tar.gz"
PREBUILT_URL  = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
                 f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz")
CUDART_DIR    = f"/content/llama-cudart-{LLAMA_TAG}"
CUDART_TGZ    = f"/content/.cache/cudart-{LLAMA_TAG}-cuda-12.8-x64.tar.gz"
CUDART_URL    = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
                 f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz")
# Exact b13544 release-asset sizes, used to detect (and refetch) truncated downloads
# instead of a size threshold that a partial file can pass and then poison every rerun.
PREBUILT_TGZ_SIZE = 254484565
CUDART_TGZ_SIZE   = 594373580
LD_LIBRARY_PATH = ""            # written into the config for Cell 2
USE_CACHE   = False             # set in main() after the Drive mount attempt
CACHED_BIN  = ""                # Drive copy of a source build (sm_xx specific)

os.environ["PATH"] += ":/usr/local/cuda/bin"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
# PTX JIT cache: the official release carries sm_75 PTX (T4). The first CUDA init JITs it;
# keeping the cache avoids repeating that work after a restart in the same session.
os.environ.setdefault("CUDA_CACHE_PATH", "/content/.nv-compute-cache")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(2 * 1024 * 1024 * 1024))
os.makedirs(os.environ["CUDA_CACHE_PATH"], exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Quant: (weights shard 1 GB on disk, GPU-resident GB from the model card).
# The model card's "On GPU GB" excludes the CPU-resident token embedding and the
# MTP/NextN layer; the notebook measures the real GGUF header after download.
# Biggest first: AUTO_FIT walks this list downwards.
QUANTS = {
    "Q4_K_S":   (20.92, 19.42),
    "Q3_K_XL":  (18.77, 17.27),
    "Q3_K":     (16.61, 15.11),
    "IQ3_S":    (16.61, 15.11),
    "IQ3_XXS":  (15.54, 14.03),
    "Q2_K_XL":  (14.46, 12.96),
    "Q3_K_XXS": (14.46, 12.96),
    "IQ2_S":    (13.39, 11.88),
}
ORDER = list(QUANTS)

# ==== PURE-BEGIN  (no side effects: unit-tested outside Colab) ====
def repo_basename(quant):
    return f"Qwen4-35B-A3B-GSQ-RCO-{quant}"

def repo_names(quant):
    """File name when the repo listing is unavailable (weights are one root shard)."""
    return [f"{repo_basename(quant)}-00001-of-00002.gguf"]

def ngram_name(table=None):
    """Repo-relative path of the shared n-gram / PLE table."""
    return f"ngram/Qwen4-35B-A3B-ngram-{table or NGRAM_QUANT}.gguf"

def resolve_names(files, quant):
    """EXACT root weights shard for one quant.

    The n-gram table lives under ngram/ and the repo also has mmproj, mtp-patch and
    tensor-allocation files, so accept only the exact root shard-1 name.
    """
    base = repo_basename(quant)
    want = f"{base}-00001-of-00002.gguf"
    hits = sorted(f for f in files if f == want)
    return hits or [want]

def choose_quant(requested, vram_mib, auto=True):
    """Largest quant (starting at the requested one, going smaller) whose GPU weights fit in VRAM."""
    if not auto or not vram_mib:
        return requested
    order = ORDER[ORDER.index(requested):] if requested in ORDER else ORDER
    for q in order:
        # GPU weights + CUDA/compute overhead + post-load safety margin; vision placement is decided in Cell 2
        need = QUANTS[q][1] * 1e9 / 1048576 + 1400 + 300 + 40
        if need <= vram_mib * 0.98:
            return q
    return order[-1]

'''

CELL1_DOWNLOAD = r'''def download_mmproj(files, token):
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download
    name = MMPROJ_FILE
    if files and name not in files:
        cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
        if cands:
            name = cands[0]
    for attempt in range(3):
        try:
            return hf_hub_download(REPO_ID, name, local_dir=MODEL_DIR, token=token if attempt < 2 else None)  # last try tokenless: a stale HF_TOKEN must not fail a public repo
        except Exception as e:
            print(f"⚠️ vision encoder download attempt {attempt + 1}/3 failed: {str(e)[:160]}")
            time.sleep(10 * (attempt + 1))
    p = os.path.join(MODEL_DIR, name)
    if os.path.exists(p) and os.path.getsize(p) > 100_000_000:
        print(f"vision encoder download failed; reusing the existing {name}.")
        return p
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""

def download_model():
    """Download the weights shard, the shared n-gram table and the vision encoder concurrently.
    Returns (parts=[shard1, ngram], mmproj path, ngram path, shard-2 symlink path)."""
    try:
        import huggingface_hub  # noqa
    except ImportError:
        pip_install(["huggingface_hub"], timeout=180)
    ensure_fast_downloads()
    from huggingface_hub import hf_hub_download, list_repo_files
    token = hf_token() or None
    files = []
    try:
        files = list_repo_files(REPO_ID, token=token)
    except Exception as e:
        print(f"   (could not list repo files: {e}; using the known file names)")
    names = resolve_names(files, QUANT)
    ngram_rel = ngram_name(NGRAM_QUANT)
    if files and ngram_rel not in files:
        raise RuntimeError(f"{ngram_rel} is missing from {REPO_ID}; pick another NGRAM_TABLE or check the repo.")
    print(f"   files: {', '.join(names + [ngram_rel])}")
    keep = {os.path.basename(n) for n in names} | {os.path.basename(ngram_rel)}
    for root, _dirs, old_files in os.walk(MODEL_DIR):
        if f"{os.sep}.cache" in root:
            continue
        for old in old_files:
            p = os.path.join(root, old)
            if (old.endswith(".gguf") or os.path.islink(p)) and not old.startswith("mmproj") and old not in keep:
                try:
                    os.remove(p)
                    print(f"   removed old {os.path.relpath(p, MODEL_DIR)}")
                except OSError:
                    pass
    for root, _dirs, _old_files in os.walk(MODEL_DIR, topdown=False):   # drop empty old folders
        if root != MODEL_DIR and f"{os.sep}.cache" not in root and not os.listdir(root):
            try:
                os.rmdir(root)
            except OSError:
                pass

    def fetch(name):
        last = None
        for attempt in range(4):
            try:
                return hf_hub_download(REPO_ID, name, local_dir=MODEL_DIR, token=token if attempt < 3 else None)  # last try tokenless (stale-token guard)
            except Exception as e:
                last = e
                print(f"⚠️ {name} attempt {attempt + 1}/4 failed: {str(e)[:180]}")
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"Download of {name} failed after 4 tries: {last}")

    # The weights shard, the shared n-gram table and the vision encoder are independent
    # files: fetch all three at once (hf_xet keeps several streams busy), so total time
    # is max(), not sum().
    with ThreadPoolExecutor(max_workers=3) as ex:
        mm_fut = ex.submit(download_mmproj, files, token)
        shard_fut = ex.submit(fetch, names[0])
        ngram_fut = ex.submit(fetch, ngram_rel)
        shard_path = shard_fut.result()
        ngram_path = ngram_fut.result()
        try:
            mmproj = mm_fut.result()
        except Exception as e:                  # text-only is a valid fallback, not a setup failure
            print(f"⚠️ Vision encoder download raised ({str(e)[:120]}); continuing text-only.")
            mmproj = ""

    # llama.cpp's loader auto-discovers <base>-00002-of-00002.gguf beside shard 1 as the
    # PLE-only split. Point that name at the shared n-gram file, AND pass --ple in Cell 2:
    # the loader skips this PLE-only split when --ple is given, so both together are safe
    # and either one is a fallback for the other.
    link_path = os.path.join(MODEL_DIR, repo_basename(QUANT) + "-00002-of-00002.gguf")
    try:
        if os.path.lexists(link_path):
            os.remove(link_path)
        os.symlink(os.path.relpath(ngram_path, MODEL_DIR), link_path)
    except OSError as e:
        print(f"⚠️ Could not create the shard-2 symlink ({str(e)[:120]}); --ple will still load the n-gram table.")
        link_path = ""
    return [shard_path, ngram_path], mmproj, ngram_path, link_path

def download_job():
    total = (QUANTS[QUANT][0] + NGRAM_SIZE_GB[NGRAM_QUANT]
             + (MMPROJ_SIZE_GB if DOWNLOAD_VISION else 0))
    hb = Heartbeat("download", MODEL_DIR, True, 15, int(total * 1e9))
    hb.start()
    try:
        return download_model()
    finally:
        hb.stop()

def main():
    global ARCH, USE_CACHE, CACHED_BIN, QUANT
    print("ℹ️  Qwen4-35B-A3B GSQ-RCO: ISTA-DASLab's non-uniform GGUF of Qwen4-35B-A3B "
          "(35B MoE, 3B active, 1M-token context), run natively as GGUF on this Colab GPU.")
    mount_drive()
    USE_CACHE = USE_DRIVE_CACHE
    ARCH, VRAM_MIB = gpu_check()
    CACHED_BIN = f"{CACHE_DIR}/llama-server-{LLAMA_TAG}-sm{ARCH}"

    picked = choose_quant(QUANT, VRAM_MIB, AUTO_FIT)
    if picked != QUANT:
        need = QUANTS[QUANT][1] * 1e9 / 1048576 + 1400 + 300 + 40
        print(f"⚠️ {QUANT} needs ~{need/1024:.1f} GB of GPU memory; this GPU has {VRAM_MIB/1024:.1f} GB. "
              f"Using {picked} instead (untick AUTO_FIT to force {QUANT}).")
        QUANT = picked
    free_gb = shutil.disk_usage(SCRATCH).free / 1e9
    need_gb = (QUANTS[QUANT][0] + NGRAM_SIZE_GB[NGRAM_QUANT]
               + (MMPROJ_SIZE_GB if DOWNLOAD_VISION else 0) + 8)
    if free_gb < need_gb:
        print(f"⚠️ Only {free_gb:.0f} GB of disk free; this quant + n-gram table + build need ~{need_gb:.0f} GB. "
              "Delete old files in /content, pick Q8_0 n-gram, or pick a smaller quant.")

    if USE_CACHE:
        os.makedirs(CACHE_DIR, exist_ok=True)

    t0 = time.time()
    print(f"⏳ Preparing llama.cpp {LLAMA_TAG} and downloading {REPO_ID} ({QUANT} + {NGRAM_QUANT} n-gram) at the same time...")
    def prepare_webui_job():
        try:
            return prepare_webui()
        except Exception as e:                  # Cell 2 can fetch the UI again
            return f"will be fetched by Cell 2 ({str(e)[:80]})"
    with ThreadPoolExecutor(max_workers=5) as ex:
        jobs = {"build": ex.submit(build_job), "download": ex.submit(download_job),
                "tunnel tool": ex.submit(get_cloudflared), "web tools": ex.submit(get_web_deps),
                "chat UI": ex.submit(prepare_webui_job)}
        wait_jobs(jobs, t0)
    build_status = jobs["build"].result()
    parts, mmproj_path, ngram_path, link_path = jobs["download"].result()
    try:
        cf_status = jobs["tunnel tool"].result()
    except Exception as e:                      # optional: the chat still works without a public link
        cf_status = f"FAILED ({str(e)[:120]}) - no public link; re-run Cell 1 or set PUBLIC_LINK to Off"
        print("\u26a0\ufe0f cloudflared could not be prepared: the public link will be skipped (inline chat still works).")
    web_status = jobs["web tools"].result()
    ui_status = jobs["chat UI"].result()

    try:
        total_bytes, ple_bytes, tok_bytes, mtp_bytes = measure_model(parts)
    except Exception as e:                      # header layout changed / buffer too small - fall back to the table
        print(f"   (GGUF header scan failed: {str(e)[:120]}; using the published size table)")
        total_bytes = int(sum(os.path.getsize(x) for x in parts))
        ple_bytes = int(NGRAM_SIZE_GB[NGRAM_QUANT] * 1e9)
        tok_bytes = int(TOKEN_EMBED_GB * 1e9)
        mtp_bytes = int(MTP_HEAD_GB * 1e9)
    if ple_bytes <= 0:                          # tensor naming changed: use the published table size
        ple_bytes = int(NGRAM_SIZE_GB[NGRAM_QUANT] * 1e9)
    nonple_mib = max(0.0, (total_bytes - ple_bytes) / 1048576)
    # token_embd.weight is deliberately CPU-resident in llama.cpp; the n-gram table is lazy on SSD.
    # The NextN/MTP block is skipped when MTP is off and loaded when it is on, so it is stored
    # separately (mtp_mib) and Cell 2 adds it only while MTP speculative decoding is enabled.
    mtp_mib = mtp_bytes / 1048576
    gpu_mib = max(0.0, (total_bytes - ple_bytes - tok_bytes - mtp_bytes) / 1048576)
    if gpu_mib <= 0:
        gpu_mib = QUANTS[QUANT][1] * 1e9 / 1048576
    if nonple_mib <= 0:
        nonple_mib = QUANTS[QUANT][1] * 1e9 / 1048576
    ple_gb = ple_bytes / 1e9

    cfg = {"model": parts[0], "parts": parts, "quant": QUANT, "bin": BIN_PATH,
           "repo": REPO_ID, "cloudflared": CF_PATH, "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG,
           "webui_src": WEBUI_SRC, "mmproj": mmproj_path,
           "ple": ngram_path, "shard2": link_path, "ngram_quant": NGRAM_QUANT,
           "ld_library_path": LD_LIBRARY_PATH,
           "nonple_mib": nonple_mib, "gpu_mib": gpu_mib, "mtp_mib": mtp_mib,
           "ple_gb": ple_gb, "total_gb": total_bytes / 1e9}
    with open(CONFIG, "w") as f:
        json.dump(cfg, f)
    print(f"\n✅ Server:      {build_status} (llama.cpp {LLAMA_TAG})")
    if not build_status.startswith("prebuilt"):
        print("   (on this image the source build was required; later sessions reuse it through the Drive cache)")
    print(f"✅ Model:       {os.path.basename(parts[0])} + {os.path.basename(ngram_path)} "
          f"({total_bytes/1e9:.1f} GB on disk, {QUANT} + {NGRAM_QUANT} n-gram)")
    print(f"✅ GPU weights: {gpu_mib/1024:.1f} GiB trunk + {mtp_mib:.0f} MiB MTP head when MTP is on "
          f"(token embedding stays in RAM; the {ple_gb:.1f} GB n-gram/PLE table stays on SSD, read lazily)")
    print("✅ Vision:      " + (f"{os.path.basename(mmproj_path)} ({os.path.getsize(mmproj_path)/1e9:.2f} GB)" if mmproj_path else "not downloaded (text-only)"))
    print(f"✅ Tunnel tool: {cf_status}")
    print(f"✅ Web tools:   {web_status}")
    print(f"✅ Chat UI:     {ui_status}")
    print(f"⏱  {int(time.time() - t0)//60} min {int(time.time() - t0)%60} s.  👉 Now run Cell 2.")
'''


NEW_MEASURE = r'''def measure_model(paths):
    """(total_on_disk, ple_bytes, token_embd_bytes, mtp_bytes) for a model split across shard files.

    llama.cpp keeps `token_embd.weight` on the CPU by design (llama-model.cpp sets
    dev_input to the CPU backend), while `output.weight` is offloaded with the last layer.
    The NextN/MTP block (the `blk.<last>` block holding the `.nextn.` tensors) is skipped
    entirely when MTP is off and loaded when it is on, so it is measured separately.
    Subtracting the PLE table, token embedding and MTP block gives the trunk GPU size.
    """
    total = ple = tok = mtp = 0
    for p in paths:
        total += os.path.getsize(p)
        tensors = gguf_tensor_bytes(p)
        mtp_blocks = {n.split(".")[1] for n, _ in tensors
                      if n.startswith("blk.") and ".nextn." in n and len(n.split(".")) > 2}
        for name, nbytes in tensors:
            if "per_layer_token_embd" in name:
                ple += nbytes
            elif name == "token_embd.weight":
                tok += nbytes
            elif mtp_blocks and name.startswith("blk.") and name.split(".")[1] in mtp_blocks:
                mtp += nbytes
    return total, ple, tok, mtp
'''


def patch_cell1(src):
    # Top block + PURE helpers up to the GGUF tensor reader: replace everything before
    # the minimal GGUF reader with the ISTA constants and repo/quant/ngram helpers.
    marker = "# ---------------------------------------------------------------- minimal GGUF tensor reader"
    src = CELL1_TOP + src[src.index(marker):]
    # Measure the NextN/MTP block separately so Cell 2 only counts it while MTP is on.
    src = replace_span(src, "def measure_model(paths):", "# ==== PURE-END ====", NEW_MEASURE)
    # download_mmproj .. download_job .. main
    src = replace_span(src, "def download_mmproj(files, token):", "if __name__ == \"__main__\":", CELL1_DOWNLOAD)
    # ensure no stale refs
    for stale in ("unsloth/Qwen4", "MMPROJ_QUANT", "qwen4_unsloth", "unsloth's"):
        if stale in src:
            raise SystemExit(f"stale cell1 token: {stale}")
    return src


# ---------------------------------------------------------------------------
# Cell 2
# ---------------------------------------------------------------------------
CELL2_FORM_COMMENTS = r'''# CONTEXT_WINDOW: "Max" = the biggest window that physically fits this GPU. Qwen4 has a native 1,048,576-token
#   window, but only 10 of its 40 layers keep a KV cache (~20 KiB/token at f16 plus the DSA indexer, ~2.7 KiB/token
#   at q8_0). The ladder walks down until it fits.
# VISION: where the 0.90 GB image encoder runs. "Auto" keeps it on the GPU only when at least 256K tokens of context
#   still fit; otherwise it runs on the CPU (images still work, encoding is slower) and you keep the large context.
#   "GPU"/"CPU" force one placement; "Off" is text only.
# MTP: --spec-type draft-mtp uses the built-in NextN head (nextn_predict_layers=1 in the GGUF; b13544 supports it).
#   Faster generation, but ~0.5 GB VRAM plus that layer's KV cache, so the planned window shrinks. Off by default
#   because this notebook's default (max context, auto KV) spends that memory on context instead.
# KV_CACHE: the chat memory (KV cache for the 10 sparse-attention layers + the DSA indexer). 8-bit is almost
#   lossless; 4-bit doubles the context, slightly less precise.
# REASONING: Qwen4 has native reasoning effort levels (xhigh / high / low / off) in its own chat template.
#   Max = xhigh, no token cap; High/Low also get a hard llama.cpp thinking budget. The reasoning panel in the UI
#   shows the thinking as it happens, and "preserve_thinking" keeps earlier reasoning in the history.
# AUTO_FALLBACK: if the chosen search service is down or rate-limited, the other free ones are tried automatically.
# API keys are hardcoded above (source of truth). Colab secrets named PARALLEL_API_KEY / EXA_API_KEY are only
#   used if the field above is emptied. A Parallel key raises limits and adds a deep "research" tool.
# PUBLIC_LINK: anyone with the link can use your session. Cloudflare needs no account; the address changes each run.
# SHOW_INLINE: also shows the chat right here in the notebook (private, always works).
# N-gram table: Cell 1 stores the shared PLE table in ngram/ and points a shard-2 symlink at it; Cell 2 also
#   passes --ple so either mechanism loads it. It is mmap'd from SSD (lazy mode on), never copied to VRAM/RAM.
'''

CONFIG_GUARD_NEW = r'''BIN, MODEL_PATH, CF, QUANT = cfg["bin"], cfg["model"], cfg["cloudflared"], cfg["quant"]
PLE_PATH = cfg.get("ple", "")
SHARD2 = cfg.get("shard2", "")
if cfg.get("repo") != "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" or not os.path.basename(MODEL_PATH).startswith("Qwen4-35B-A3B-GSQ-RCO-"):
    raise RuntimeError(f"This config belongs to another notebook (repo={cfg.get('repo')!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook's Cell 1 first.")
LD_PATH = cfg.get("ld_library_path", "")
if LD_PATH:
    os.environ["LD_LIBRARY_PATH"] = LD_PATH + (":" + os.environ["LD_LIBRARY_PATH"]
                                               if os.environ.get("LD_LIBRARY_PATH") else "")
for _p in (BIN, MODEL_PATH):
    if not os.path.exists(_p):
        raise RuntimeError(f"Missing {_p}. Run Cell 1 again.")
if not PLE_PATH or not os.path.exists(PLE_PATH):
    raise RuntimeError("Missing the shared n-gram / PLE table. Run Cell 1 again.")
if not SHARD2 and MODEL_PATH.endswith("-00001-of-00002.gguf"):
    SHARD2 = MODEL_PATH[:-len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf"
if SHARD2:
    try:
        if os.path.islink(SHARD2) and os.path.realpath(SHARD2) != os.path.realpath(PLE_PATH):
            os.remove(SHARD2)
        if not os.path.lexists(SHARD2):
            os.symlink(os.path.relpath(PLE_PATH, os.path.dirname(MODEL_PATH)), SHARD2)
    except OSError as e:
        print(f"\u26a0\ufe0f Could not refresh the shard-2 symlink ({str(e)[:100]}); --ple will still load the n-gram table.")
'''


def patch_cell2(src):
    # Form defaults: keep Max context, Max reasoning, Auto vision, MTP off, auto KV.
    src = rep(src,
        'VISION = "Auto · GPU encoder when it still leaves 64K+ context, else CPU (default)" #@param ["Auto · GPU encoder when it still leaves 64K+ context, else CPU (default)", "GPU · fastest image encoding, smaller context", "CPU · slower image encoding, largest context", "Off · text only"]',
        'VISION = "Auto · GPU encoder when it still leaves 256K+ context, else CPU (default)" #@param ["Auto · GPU encoder when it still leaves 256K+ context, else CPU (default)", "GPU · fastest image encoding, smaller context", "CPU · slower image encoding, largest context", "Off · text only"]')
    # Replace form comment block
    src = replace_span(src, "# CONTEXT_WINDOW: \"Max\" =", "# ---------------- advanced (rarely needed) ----------------", CELL2_FORM_COMMENTS + "\n")
    # PROFILE fields
    src = rep(src, '    NAME="Qwen4-35B-A3B",', '    NAME="Qwen4-35B-A3B-GSQ-RCO",')
    src = rep(src, '    CONFIG="/content/qwen4_unsloth_config.json",', '    CONFIG="/content/qwen4_ista_config.json",')
    src = rep(src,
        '    IDENTITY="You are Qwen4-35B-A3B (Qwen4 by Alibaba), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today\'s date is {today}.",\n    MIN_GPU_VISION_CTX=65536,                        # Auto vision: keep the GPU encoder only if this much context still fits',
        '    IDENTITY="You are Qwen4-35B-A3B GSQ-RCO (ISTA-DASLab\'s non-uniform GGUF of Qwen\'s Qwen4-35B-A3B, run by llama.cpp on a Colab GPU), a highly capable multimodal assistant with a large context window. You can read images, use web tools and think carefully before answering. Today\'s date is {today}.",\n    MIN_GPU_VISION_CTX=262144,                       # Auto vision: keep the GPU encoder only if this much context still fits (else keep max context)')
    # MTP head weights are measured separately (mtp_mib) and only counted while MTP is on.
    src = rep(src,
        '    MTP_MIB=500,                                     # NextN head working space when MTP is on (weights are in gpu_mib)',
        '    MTP_MIB=500,                                     # NextN head working space when MTP is on (its weights are measured separately in mtp_mib)')
    src = rep(src,
        'MTP_ON = bool(globals().get("MTP", False))\nMODEL_MIB = float(cfg.get("gpu_mib") or cfg.get("nonple_mib") or (os.path.getsize(MODEL_PATH) / MiB))   # PLE table stays on SSD',
        'MTP_ON = bool(globals().get("MTP", False))\nTRUNK_MIB = float(cfg.get("gpu_mib") or cfg.get("nonple_mib") or (os.path.getsize(MODEL_PATH) / MiB))   # PLE table stays on SSD\nMTP_MIB = float(cfg.get("mtp_mib") or 0)        # NextN/MTP head weights (loaded only while MTP is on)\ndef model_mib():\n    """GPU-resident weights: trunk + the MTP head only while MTP speculative decoding is on."""\n    return TRUNK_MIB + (MTP_MIB if MTP_ON else 0.0)')
    src = rep(src,
        '    cands = [(c, kv) for c, kv in plan_candidates(MODEL_MIB, avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,',
        '    cands = [(c, kv) for c, kv in plan_candidates(model_mib(), avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,')
    src = rep(src,
        '    cands = [(c, kv) for c, kv in plan_candidates(\n        MODEL_MIB, avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,',
        '    cands = [(c, kv) for c, kv in plan_candidates(\n        model_mib(), avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,')
    src = rep(src,
        '    floor = MODEL_MIB + overhead + PLAN_FREE_MIB',
        '    floor = model_mib() + overhead + PLAN_FREE_MIB')
    src = rep(src,
        'f"The GPU-resident part of this model ({MODEL_MIB/1024:.1f} GiB, PLE excluded) is too large for the {avail/1024:.1f} GiB GPU: even a "',
        'f"The GPU-resident part of this model ({model_mib()/1024:.1f} GiB, PLE excluded) is too large for the {avail/1024:.1f} GiB GPU: even a "')
    src = rep(src,
        'print(f"   plan: up to {upper:,} tokens, model {MODEL_MIB/1024:.1f} GiB',
        'print(f"   plan: up to {upper:,} tokens, model {model_mib()/1024:.1f} GiB')
    src = rep(src,
        'print(f"   vision: {vision_txt}  |  MTP: {mtp_txt}  |  GPU weights: {MODEL_MIB/1024:.1f} GiB")',
        'print(f"   vision: {vision_txt}  |  MTP: {mtp_txt}  |  GPU weights: {model_mib()/1024:.1f} GiB")')
    # Config guard + PLE validation/self-heal
    src = replace_span(src,
        'BIN, MODEL_PATH, CF, QUANT = cfg["bin"], cfg["model"], cfg["cloudflared"], cfg["quant"]',
        'if LINK_MODE == "cloudflare" and not os.path.exists(CF):',
        CONFIG_GUARD_NEW + '\n')
    # OPTIONAL_FLAGS add --ple
    src = rep(src,
        'OPTIONAL_FLAGS = {"--fit", "--cache-ram",',
        'OPTIONAL_FLAGS = {"--ple", "--fit", "--cache-ram",')
    # server_command: pass --ple; add comment; bump draft-n-max to card value 3
    src = rep(src,
        '    # Qwen4\'s 11.5-21.8 GB per-layer-embedding (PLE) table must stay on disk: mmap + lazy row reads.\n    opt("--load-mode", "mmap")',
        '    # The shared 21.8-41.0 GB n-gram / per-layer-embedding (PLE) table must stay on disk:\n    # mmap + lazy row reads. Pass --ple explicitly; the shard-2 symlink beside shard 1 is the fallback.\n    if PLE_PATH:\n        opt("--ple", PLE_PATH)\n    opt("--load-mode", "mmap")')
    src = rep(src,
        '        opt("--spec-type", "draft-mtp")\n        opt("--spec-draft-n-max", 1)',
        '        opt("--spec-type", "draft-mtp")\n        opt("--spec-draft-n-max", 3)   # depth 3 (model card value): the NextN head drafts autoregressively')
    # Status line: mention the n-gram file
    src = rep(src,
        '    if PLE_GB >= 1:\n        print(f"   PLE table: {PLE_GB:.1f} GB on SSD, read lazily (mmap); the token embedding stays in system RAM")',
        '    if PLE_GB >= 1:\n        print(f"   PLE table: {PLE_GB:.1f} GB on SSD ({os.path.basename(PLE_PATH)}), read lazily (mmap); the token embedding stays in system RAM")')
    # Muse-style public link: pkill_wait, tunnel opened in a background thread while the model
    # loads (metrics /ready proves the tunnel is connected before /health answers), link dict.
    src = rep(src,
        'def pkill(name):\n    subprocess.run(["pkill", "-x", name], stderr=subprocess.DEVNULL)\n\ndef stop(proc):',
        'def pkill(name):\n    subprocess.run(["pkill", "-x", name], stderr=subprocess.DEVNULL)\n\n'
        'def pkill_wait(name, timeout=5.0):\n'
        '    """Stop leftover processes and continue the moment they are gone (no fixed sleep)."""\n'
        '    pkill(name)\n'
        '    t = time.time()\n'
        '    while time.time() - t < timeout:\n'
        '        if subprocess.run(["pgrep", "-x", name], capture_output=True).returncode != 0:\n'
        '            return\n'
        '        time.sleep(0.1)\n\n'
        'def stop(proc):')
    src = rep(src,
        '        if url:\n'
        '            for _ in range(10):   # wait until the link actually answers (max 20 s)\n'
        '                if p.poll() is not None:\n'
        '                    break\n'
        '                if tunnel_ready() and url_answers(url):\n'
        '                    return p, url\n'
        '                time.sleep(2)\n'
        '            if p.poll() is None and tunnel_ready():\n'
        '                return p, url          # connected; the edge may just need a few more seconds\n',
        '        if url:\n'
        '            # The tunnel can be started while the model is still loading: as soon as cloudflared is\n'
        '            # connected to the edge (metrics /ready) the address is valid, even if 127.0.0.1:PORT\n'
        '            # does not answer /health yet. So do not burn the 3 attempts waiting for the model.\n'
        '            for _ in range(15):   # give the edge a moment to register the route\n'
        '                if p.poll() is not None:\n'
        '                    break\n'
        '                if url_answers(url):\n'
        '                    return p, url\n'
        '                if tunnel_ready():\n'
        '                    time.sleep(1)\n'
        '                    if p.poll() is None:\n'
        '                        return p, url\n'
        '                time.sleep(2)\n'
        '            if p.poll() is None and tunnel_ready():\n'
        '                return p, url\n')
    src = rep(src,
        '    pkill("llama-server")\n    pkill("cloudflared")\n    time.sleep(2)\n'
        '    PORT, METRICS_PORT = free_port(8090), free_port(20241)',
        '    pkill_wait("llama-server")\n    pkill_wait("cloudflared")\n'
        '    PORT, METRICS_PORT = free_port(8090), free_port(20241)')
    src = rep(src,
        '    learn_optional_flags()\n\n'
        '    print(f"\\u23f3 Loading {PROFILE[\'NAME\']} {QUANT} - target: " +',
        '    learn_optional_flags()\n\n'
        '    # The public tunnel is a pure network wait: open it while the model loads instead of after it.\n'
        '    link = {}\n'
        '    def link_job():\n'
        '        try:\n'
        '            link["handle"], link["url"] = start_cloudflare()\n'
        '        except Exception as e:                  # noqa: BLE001\n'
        '            print(f"\\u26a0\\ufe0f Public link setup failed: {str(e)[:160]}")\n'
        '    link_thread = threading.Thread(target=link_job, daemon=True)\n'
        '    if LINK_MODE != "off":\n'
        '        link_thread.start()\n\n'
        '    print(f"\\u23f3 Loading {PROFILE[\'NAME\']} {QUANT} - target: " +')
    src = rep(src,
        '        if LINK_MODE != "off":\n'
        '            print(f"\\u23f3 Opening the public link ({LINK_MODE})...")\n'
        '            tunnel, public_url = start_cloudflare()\n'
        '            if public_url:\n',
        '        if LINK_MODE != "off":\n'
        '            if link_thread.is_alive():\n'
        '                print(f"\\u23f3 Waiting for the public link ({LINK_MODE})...")\n'
        '            link_thread.join()\n'
        '            tunnel, public_url = link.get("handle"), link.get("url")\n'
        '            if public_url:\n')
    # KV fallbacks: an unsupported KV type is tracked in KV_BAD; continue down the ladder
    # (for example q4_0 rejected on this GPU -> try the q8_0 candidate) instead of stopping.
    src = rep(src,
        'STOP_REASONS = ("model failed to load", "chat template error",\n'
        '                "model architecture not supported by this llama.cpp build", "vision (mmproj) error",\n'
        '                "kv type unsupported", "flash-attention / KV-quantization problem")',
        'STOP_REASONS = ("model failed to load", "chat template error",\n'
        '                "model architecture not supported by this llama.cpp build", "vision (mmproj) error")')
    # Public-link keep-alive: a dead cloudflared process is detected at once, and a DNS-dead
    # / stale public URL triggers a fresh tunnel after 3 failed ticks while the model is healthy.
    src = rep(src,
        '            if LINK_MODE != "off":\n'
        '                bad_ticks = 0 if link_alive(tunnel) else bad_ticks + 1\n'
        '                if tunnel is None or bad_ticks >= 3:\n'
        '                    tunnel_restarts += 1\n'
        '                    print(f"\\u26a0\\ufe0f Public link dropped - reconnecting (#{tunnel_restarts})...")\n'
        '                    stop(tunnel)\n'
        '                    tunnel, new_url = start_cloudflare()\n'
        '                    bad_ticks = 0\n'
        '                    if new_url and new_url != public_url:\n'
        '                        public_url = new_url\n'
        '                        show_link(public_url, "\\U0001F30D NEW public link (the old one no longer works):")\n'
        '                        print(f"   Crush on your PC:      crush-colab model add {public_url}")\n'
        '                    elif new_url:\n'
        '                        print("\\u2705 Public link reconnected (same address).")',
        '            if LINK_MODE != "off":\n'
        '                proc_dead = tunnel is None or tunnel.poll() is not None\n'
        '                public_ok = (not proc_dead and link_alive(tunnel)\n'
        '                             and (not public_url or bad_health > 0 or url_answers(public_url)))\n'
        '                bad_ticks = 0 if public_ok else bad_ticks + 1\n'
        '                if proc_dead or bad_ticks >= 3:\n'
        '                    tunnel_restarts += 1\n'
        '                    print(f"\\u26a0\\ufe0f Public link dropped - reconnecting (#{tunnel_restarts})...")\n'
        '                    stop(tunnel)\n'
        '                    tunnel, new_url = start_cloudflare()\n'
        '                    bad_ticks = 0\n'
        '                    if new_url and new_url != public_url:\n'
        '                        public_url = new_url\n'
        '                        show_link(public_url, "\\U0001F30D NEW public link (the old one no longer works):")\n'
        '                        print(f"   OpenAI-compatible API: {public_url}/v1")\n'
        '                        print(f"   Crush on your PC:      crush-colab model add {public_url}")\n'
        '                    elif new_url:\n'
        '                        print("\\u2705 Public link reconnected (same address).")\n'
        '                    else:\n'
        '                        print("\\u26a0\\ufe0f Public link still unavailable - keeping the inline chat; retrying below.")')
    # stale identity checks
    for stale in ("unsloth/Qwen4", "qwen4_unsloth", "unsloth's", "Qwen4-35B-A3B\""):
        if stale in src:
            raise SystemExit(f"stale cell2 token: {stale}")
    return src


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
MD0 = r'''# Qwen4-35B-A3B GSQ-RCO (ISTA-DASLab) — Colab chat v1: **IQ2_S** • vision • native xhigh reasoning • tool calls • 1M-context hybrid MoE • public link

**A free-Colab T4 notebook for [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — a non-uniform GSQ-RCO quantization of Qwen4-35B-A3B, with its shared n-gram / PLE table, vision, maximum reasoning, the largest context the T4 can hold, web tools, and a public Cloudflare link.**

This is a real GGUF model run by **llama.cpp b13544** (`qwen4exp`, PLE lazy loading, MTP, DSA). Nothing is converted or re-quantized.

---

## Pick a quant

The repo ships **8 builds** (one weights shard each, 13–21 GB). All share the same **n-gram / PLE table** in `ngram/`, downloaded separately: **BF16 (40.96 GB, recommended)** or **Q8_0 (21.76 GB, smaller)**. The table stays memory-mapped on the Colab SSD, so it costs **disk, not VRAM or RAM**.

| Choice | Weights (shard 1) | On GPU | Accuracy* | Free T4 16 GB |
|---|---|---|---|---|
| **IQ2_S (default)** | **13.39 GB** | **11.88 GB** | 95.3% | ✅ **Smallest; fits a T4** with the largest context |
| Q2_K_XL | 14.46 GB | 12.96 GB | 96.0% | ✅ Fits a T4 (less context room) |
| Q3_K_XXS | 14.46 GB | 12.96 GB | 96.9% | ✅ Fits a T4 (less context room) |
| IQ3_XXS | 15.54 GB | 14.03 GB | **100.2%** | ❌ Needs L4 24 GB (AUTO_FIT drops to a T4 build) |
| IQ3_S | 16.61 GB | 15.11 GB | 98.4% | ❌ L4 24 GB |
| Q3_K | 16.61 GB | 15.11 GB | 99.8% | ❌ L4 24 GB |
| Q3_K_XL | 18.77 GB | 17.27 GB | 99.6% | ❌ L4 24 GB |
| Q4_K_S | 20.92 GB | 19.42 GB | **100.6%** | ❌ 24 GB+ GPU |

\*Mean of five benchmark ratios vs the original model (model card). The card recommends **Q3_K** when VRAM allows; **IQ2_S** is the smallest and the sensible free-T4 default. `AUTO_FIT` in Cell 1 picks the next smaller build if the selected one cannot fit your GPU.

**On a free T4**, Cell 2 defaults to **Max context**, **Max reasoning (`xhigh`)**, **Auto vision**, **auto KV**, and **MTP off** (MTP trades ~0.5 GB + working space for a smaller window). For IQ2_S expect the planner to put the vision encoder on the CPU and land around **262K tokens at 4-bit KV** (or ~164K at q8_0; the printed `context:` line is authoritative). Tick **MTP** for faster generation at a smaller window. `Q8_0` n-gram halves the download; **BF16** is what the model was quantized against and is recommended.

---

## What makes this model different (and how the notebook handles it)

- **Qwen4-35B-A3B** (Alibaba/Qwen): 40 layers, 30 Gated DeltaNet + 10 Qwen Sparse Attention (3:1), 256 routed experts (8 active + 1 shared), 1,048,576-token native context, MTP NextN layer in shard 1. Only the 10 attention layers keep a growing KV cache; the 30 DeltaNet layers keep a small constant state.
- **Two files, not two ordinary shards.** Shard 1 holds all the weights (`...-00001-of-00002.gguf`). The second file is the **shared n-gram / PLE table** (`ngram/Qwen4-35B-A3B-ngram-{BF16|Q8_0}.gguf`, one `per_layer_token_embd.weight` tensor). Cell 1 downloads shard 1, the chosen n-gram table, and the vision encoder **at the same time** via `hf_xet`, cleans up old quants/tables, and creates a shard-2 symlink (`<ID>-00002-of-00002.gguf`) beside shard 1. Cell 2 passes `--ple <table>` **and** keeps that symlink: the b13544 loader ignores the PLE-only split when `--ple` is given and auto-discovers the symlink otherwise, so both together are safe and either is a fallback.
- **The n-gram table stays on SSD.** `--load-mode mmap --lazy-mode on --no-warmup` keeps it lazy; only shard-1 weights minus the CPU-resident token embedding go to VRAM. The model card's GPU sizes exclude the token embedding and the MTP layer; the notebook measures the real GGUF header after download.
- **Native reasoning, default Max.** Qwen4's own template exposes `reasoning_effort`: **`xhigh` / `high` / `low` / `off`** (plus `preserve_thinking`). Cell 2 maps **Max = `xhigh` (unlimited, default)**, **High = `high` with a 32,768-token budget**, **Low = `low` with 4,096**, **Off = answers directly**. Sampling follows the model card: thinking **1.0 / 0.95 / 20 / min-p 0**; **Off** switches to **0.7 / 0.80 / 20 with presence penalty 1.5**.
- **The model's own template is used**, apart from rewriting the two `raise_exception('Conflicting thinking settings…')` branches so the chat UI's own thinking toggles cannot cause HTTP 400. Tool calls use Qwen's `<tool_call>` XML parsed natively by llama.cpp.
- **Vision, placed automatically.** The encoder is `mmproj-Qwen4-35B-A3B-BF16.gguf` (0.90 GB, 27-block ViT, 768 px, 16 px patches, 2× merge, `qwen3vl_merger`). Cell 2 tests it with a red square. **Auto** keeps it on the GPU only if at least **256K tokens** of context still fit; otherwise it runs on the CPU so you keep the large context. Pick **GPU** for faster images or **CPU** to force the larger window.
- **MTP (optional, off by default).** Every quant already contains the NextN head (`nextn_predict_layers=1`). Tick **MTP** for `--spec-type draft-mtp --spec-draft-n-max 3`; it costs ~0.5 GB plus one KV layer, so the planned context shrinks. The target verifies every drafted token.
- **Tools & web:** `web_search` + `web_fetch` (Parallel + Exa + DuckDuckGo auto-fallback; the pre-filled Parallel key adds `web_research`). Results are capped relative to context and each call is time-bounded. The **Allow tool calls: ON/OFF** switch is inside the chat box, right after **+**.
- **No context shifting:** hybrid recurrent + sparse-attention models cannot drop old turns. If a chat fills the window, start a new chat. Replies are capped at 131,072 tokens.
- **Public link:** a **Cloudflare** link (no account, new address each run) plus an OpenAI-compatible API at `<link>/v1` (shown with a `crush-colab` line). The tunnel opens in the background while the model loads, so the link is ready as soon as the model is. The in-notebook chat always works too.
- **Community notes:** BF16 n-gram is recommended; Q8_0 is allowed but may degrade slightly; smaller n-gram tables are not recommended. The n-gram table is interchangeable with Unsloth's. Community reports favor `q8_0` KV as the safe choice (lower-bit KV is a trade-off, especially with low-bit weights); loops have been reported with very low quants, Strata, or aggressive tool-call loops. b13544 is the pinned build here because it is verified to support `qwen4exp`, `--ple`/`--shard`, `--load-mode`, `--lazy-mode`, `--spec-type draft-mtp`, `--reasoning-effort` and `--mmproj`.

**How to use**
1. **Runtime → Change runtime type → T4 GPU** (preselected if opened in Colab).
2. **Cell 1** — keep the defaults (**IQ2_S**, **BF16 n-gram**, vision on), then run it. It fetches llama.cpp b13544 (prebuilt, no compile on a current image), the weights, the n-gram table, vision encoder and tools in parallel. First download is large (13.4 GB + 40.96 GB BF16, or 21.76 GB Q8_0); re-running resumes.
3. **Cell 2** — keep the defaults (**Max** context, **Max** reasoning `xhigh`, **Auto** vision, **Parallel** web search) or change them, then run it. Keep the cell running; it watches the model server and the public link and repairs them.
4. Chats are stored in your browser tab. If the public link changes, it is a new origin, so export chats you care about from the UI settings.
'''

MD3 = r'''## Troubleshooting & knobs

### "Missing the shared n-gram / PLE table" or shard 2 error
Cell 1 downloads the table from `ngram/` and creates the symlink `<ID>-00002-of-00002.gguf` beside shard 1. Cell 2 passes `--ple` and also self-heals the symlink. If you deleted `/content/models` or the table, re-run Cell 1 (downloads resume). Do not delete the `ngram/` folder while the server is running.

### "CUDA out of memory" / the server exits while loading
Cell 2 plans the largest context that fits (weights + KV + DSA indexer + compute + vision), tries it, and walks down the ladder if the estimate was optimistic. If nothing fits, pick a smaller **MODEL_QUANT** (or leave **AUTO_FIT** on) in Cell 1 and re-run. On a T4 use **IQ2_S**, **Q2_K_XL** or **Q3_K_XXS**; the 3-bit/4-bit builds want an L4/A100.

### Context is smaller than I picked
The printed `context: N tokens (…)` line is the real value. On a free T4 with IQ2_S, **Auto** vision puts the encoder on the CPU to preserve context; **q4_0** KV gives the biggest window, **q8_0** is higher quality with less context. **MTP** costs ~0.5 GB plus a KV layer. To go bigger: turn MTP off, keep vision Auto/CPU, pick q4_0 KV, or use a bigger GPU. The native 1,048,576-token window is theoretical on a T4 and is never expected to fit.

### Which n-gram table should I use?
**BF16** is recommended: the model was quantized assuming BF16, and because the table is mmap'd from disk it costs only disk space, not VRAM/RAM. **Q8_0** is allowed if disk is tight (21.76 GB vs 40.96 GB) and may lose a little quality/speed. Smaller tables are not recommended. The table is interchangeable with Unsloth's. The token embedding stays in system RAM; the table stays lazy on SSD.

### Why is vision on the CPU?
The 0.90 GB encoder plus its compute buffer would eat the memory that gives IQ2_S its ~262K context. Auto keeps it on the GPU only when at least 256K tokens still fit; otherwise CPU encoding is slower but works. Force **GPU** in Cell 2 if you prefer fast images over context. Cell 2 tests vision at startup and falls back GPU → CPU → text-only automatically.

### MTP is off, or shrinks my context
MTP is **off by default** to maximize context. Tick **MTP** for `--spec-type draft-mtp --spec-draft-n-max 3` (the model card's usage): generation is faster, but ~0.5 GB plus one KV layer shrinks the window. If the build rejects `--spec-type`, Cell 2 disables MTP automatically; output correctness is unchanged because drafts are verified.

### "reasoning_effort=max" gives HTTP 400
`max` is not a valid template value. Use **`xhigh`**, `high`, `low` or `off`. The notebook's **Max** option maps to `xhigh`. For per-request control:

```json
{"chat_template_kwargs": {"reasoning_effort": "low"}}
```

The two conflict branches (`enable_thinking` vs `reasoning_effort`) are patched in Cell 2 so UI/client toggles cannot trigger 400.

### The very first answer is slow / loops
The first request faults n-gram rows in from the Colab SSD (`--lazy-mode on`); warm turns are faster. Loops have been reported with very low quants, Strata, or aggressive tool-call loops; try a smaller temperature/context, **High** instead of **Max**, or disable web tools. Community reports favor **q8_0** KV as the safe choice; q4_0 is a context/size trade-off.

### Cell 1 is still compiling or downloading
The prebuilt path needs **x86_64, glibc ≥ 2.38 (Ubuntu 24.04)** and a CUDA 12 driver; on an older image Cell 1 compiles b13544 once (use `USE_DRIVE_CACHE` to reuse it). Downloads use `hf_xet`; re-run Cell 1 after a disconnect — finished files are reused. The BF16 n-gram table is 40.96 GB, so the default total is ~54.4 GB + vision + build; **Q8_0** reduces that by ~19 GB. Disk check in Cell 1 warns if space is tight.

### Web search / public link
Parallel without a key is rate-limited; Exa's free tier throttles; DuckDuckGo can block. The MCP server falls back automatically. Check the `Testing web search` line. **Allow tool calls: ON/OFF** is inside the chat box right after **+**. Cloudflare quick tunnels are best-effort: the tunnel opens in the background while the model loads, so the link is ready with the model; wait ~30 s and refresh if it says it can't be reached. The keep-alive loop reconnects and prints a new address if the tunnel drops. The inline Colab chat always works.

### Disk space / clean restart
Default BF16 setup uses ~54.4 GB (13.4 GB weights + 40.96 GB n-gram + 0.9 GB vision) plus ~8 GB working room; switch `NGRAM_TABLE` to **Q8_0** to save ~19 GB. Cell 1 removes old quants and old n-gram tables from `/content/models` when you switch. To force a clean rebuild: `!rm -f /content/llama.cpp/build/qwen4_ista_build_stamp.txt`; to remove everything: `!rm -rf /content/models /content/llama.cpp/build /content/llama-prebuilt-b13544 /content/llama-cudart-b13544`. Logs: `/content/build.log`, `/content/llama-server.log`, `/content/cf.log`, `/content/tunnel.log`.

### Changing the defaults
* **Cell 1** — `MODEL_QUANT`, `NGRAM_TABLE`, `AUTO_FIT`, `DOWNLOAD_VISION`, `USE_DRIVE_CACHE`.
* **Cell 2** — `CONTEXT_WINDOW`, `KV_CACHE`, `REASONING`, `VISION`, `MTP`, `WEB_SEARCH`, `PUBLIC_LINK`, `MAX_TOKENS`, `TEMP/TOP_P/TOP_K`.
'''


def main():
    nb = json.load(open(BASE))
    cells = nb["cells"]
    assert len(cells) == 4, len(cells)
    c0, c1, c2, c3 = [("".join(c["source"])) for c in cells]
    n1 = patch_cell1(c1)
    n2 = patch_cell2(c2)
    cells[0]["source"] = MD0.splitlines(keepends=True)
    cells[1]["source"] = n1.splitlines(keepends=True)
    cells[2]["source"] = n2.splitlines(keepends=True)
    cells[3]["source"] = MD3.splitlines(keepends=True)
    # metadata: unique notebook name for Colab
    nb.setdefault("metadata", {}).setdefault("colab", {})["name"] = os.path.basename(OUT)
    nb["metadata"]["colab"]["gpuType"] = "T4"
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", OUT)
    print("cell lengths:", [len("".join(c["source"])) for c in cells])


if __name__ == "__main__":
    main()
