#@title 1️⃣ Setup — Qwen4-35B-A3B-Ora (2.6 / 3.5 bpw) + llama.cpp b13045 { display-mode: "form" }
MODEL_QUANT = "2.6bpw · 23.4 GB · free Colab T4 default" #@param ["2.6bpw · 23.4 GB · free Colab T4 default", "3.5bpw · 27.0 GB · L4/A100 only (T4 auto-switches to 2.6)"]
AUTO_FIT = True #@param {type:"boolean"}
DOWNLOAD_VISION = True #@param {type:"boolean"}
USE_DRIVE_CACHE = False #@param {type:"boolean"}
# What this cell runs
# -------------------
# This downloads oracomputing/Qwen4-35B-A3B-Ora-GGUF exactly as published and runs it with
# llama.cpp b13045 (the build the model card requires for qwen4exp + PLE lazy loading).
# Nothing is converted or re-quantized. Each quant is a two-shard GGUF:
#   shard 1 = the model weights, shard 2 = the 11.52 GB n-gram / PLE table.
# The PLE table is never copied into RAM or VRAM: llama.cpp mmaps it and reads rows lazily,
# which is what makes a 23.4 GB model usable on a 16 GB T4.
#
# MODEL_QUANT: 2.6bpw is the T4 default (11.87 GB shard 1 + 11.52 GB table; 11.1 GB on GPU).
#   3.5bpw is 15.49 GB + 11.52 GB (14.0 GB on GPU): it fits an L4 24 GB / A100, but on a 16 GB
#   T4 the weights leave no room for a useful KV cache, so AUTO_FIT switches to 2.6bpw instead.
# AUTO_FIT: if the selected quant cannot fit this GPU with vision, use 2.6bpw.
# DOWNLOAD_VISION: downloads the 0.90 GB BF16 vision encoder (mmproj) so images work.
# USE_DRIVE_CACHE: optional Google Drive cache for the llama.cpp binary / CUDA runtime.
#   The 23-27 GB model is deliberately not cached in Drive.
#
# Speed: the official b13045 CUDA 12.8 x64 binary is downloaded when the image has
# glibc >= 2.38 (Colab 2026.x / Ubuntu 24.04). If it cannot load, the cell falls back to a
# source build of the same tag. Downloads (prebuilt, model shards, mmproj, cloudflared,
# web deps, UI) run in parallel through hf_xet (adaptive parallel chunks for the big files),
# so the critical path is max(download, binary), not the sum.

import os, sys, time, json, shutil, struct, re, subprocess, platform, glob
from concurrent.futures import ThreadPoolExecutor

SCRATCH     = "/content"
QUANT       = MODEL_QUANT.split()[0]
REPO_ID     = "oracomputing/Qwen4-35B-A3B-Ora-GGUF"
MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"
PLE_TABLE_GB = 11.52           # shared n-gram / PLE table (shard 2), stays on SSD
MTP_HEAD_GB = 0.49             # NextN/MTP head, loaded only while MTP is on
TOKEN_EMBED_GB = {"2.6bpw": 0.29, "3.5bpw": 1.02}   # CPU-resident token embedding
LLAMA_TAG   = "b13045"          # model card requires b13045+ (qwen4exp, PLE lazy loading, MTP)
LLAMA_DIR   = "/content/llama.cpp"
SOURCE_BIN  = f"{LLAMA_DIR}/build/bin/llama-server"
BIN_PATH    = SOURCE_BIN        # replaced by the prebuilt path when that route wins
STAMP       = f"{LLAMA_DIR}/build/qwen4_ora_build_stamp.txt"
MODEL_DIR   = "/content/models"
CF_PATH     = "/content/cloudflared"
CONFIG      = "/content/qwen4_ora_config.json"
BUILD_LOG   = "/content/build.log"
CF_LOG      = "/content/cf.log"
UI_TGZ      = "/content/llama-ui.tar.gz"
WEBUI_SRC   = "/content/webui_src"
CACHE_DIR   = "/content/drive/MyDrive/qwen4_ora_cache"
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
# Exact b13045 release-asset sizes, used to detect (and refetch) truncated downloads
# instead of a size threshold that a partial file can pass and then poison every rerun.
PREBUILT_TGZ_SIZE = 230306732
CUDART_TGZ_SIZE   = 594373621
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

# (total GB on disk, GPU-resident trunk GB from the model card). The card's GPU weights
# exclude the CPU-resident token embedding and the MTP/NextN head, which Cell 1 measures
# separately from the real GGUF header. Best first.
QUANTS = {
    "3.5bpw": (27.01, 14.0),
    "2.6bpw": (23.39, 11.1),
}
ORDER = list(QUANTS)

# ==== PURE-BEGIN  (no side effects: unit-tested outside Colab) ====
def repo_basename(quant):
    return f"Qwen4-35B-A3B-Ora-{quant}"

def repo_names(quant):
    """File names when the repo listing is unavailable (every quant ships two shards)."""
    base = repo_basename(quant)
    return [f"{base}-00001-of-00002.gguf", f"{base}-00002-of-00002.gguf"]

def resolve_names(files, quant):
    """EXACT .gguf shards of one quant.

    Match the exact prefix and the standard -00001-of-0000N shard suffix only, so a
    similarly named quant (2.6bpw vs 3.5bpw) or the mmproj can never be picked up.
    """
    base = repo_basename(quant)
    hits = sorted(f for f in files
                  if (f == base + ".gguf" or f.startswith(base + "-0000"))
                  and f.lower().endswith(".gguf") and "/" not in f
                  and "mmproj" not in f.lower())
    return hits or repo_names(quant)

def choose_quant(requested, vram_mib, vision=True, auto=True):
    """Largest quant (starting at the requested one, going smaller) whose GPU-resident trunk weights fit in VRAM."""
    if not auto or not vram_mib:
        return requested
    order = ORDER[ORDER.index(requested):] if requested in ORDER else ORDER
    for q in order:
        need = QUANTS[q][1] * 1e9 / 1048576 + 1400 + (1500 if vision else 0) + 300 + 80
        if need <= vram_mib * 0.98:
            return q
    return order[-1]

# ---------------------------------------------------------------- minimal GGUF tensor reader
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# ggml_type -> (block elements, bytes per block)
_GGML = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
         9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
         21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
         27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (32, 54), 35: (32, 66), 39: (32, 17)}

def gguf_tensor_bytes(path, buf_mb=64):
    """[(tensor name, byte size)] from the GGUF header. Raises ValueError on anything unexpected."""
    with open(path, "rb") as f:
        buf = f.read(buf_mb << 20)
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = 4

    def rd(fmt):
        nonlocal pos
        val = struct.unpack_from(fmt, buf, pos)[0]
        pos += struct.calcsize(fmt)
        return val

    def rstr():
        nonlocal pos
        n = rd("<Q")
        s = buf[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def skip(t):
        nonlocal pos
        if t in _SCALARS:
            pos += struct.calcsize(_SCALARS[t])
        elif t == 8:
            n = rd("<Q"); pos += n
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos); pos += 12
            if et in _SCALARS:
                pos += cnt * struct.calcsize(_SCALARS[et])
            else:
                for _ in range(cnt):
                    skip(et)
        else:
            raise ValueError(f"bad GGUF value type {t}")

    ver = rd("<I")
    if ver < 2:
        raise ValueError(f"unsupported GGUF version {ver}")
    n_tensors, n_kv = rd("<Q"), rd("<Q")
    for _ in range(n_kv):
        rstr()
        skip(rd("<I"))
    out, max_end, file_size = [], 0, os.path.getsize(path)
    for _ in range(n_tensors):
        name = rstr()
        nd = rd("<I")
        dims = [rd("<Q") for _ in range(nd)]
        t = rd("<I")
        offset = rd("<Q")             # data offset in this shard
        numel = 1
        for d in dims:
            numel *= d
        if t not in _GGML:
            raise ValueError(f"unknown ggml type {t} for tensor {name!r}")
        bs, ts = _GGML[t]
        nbytes = (numel // bs) * ts
        out.append((name, nbytes))
        max_end = max(max_end, offset + nbytes)
    if max_end > file_size:          # header parses, but the tensor data itself is truncated
        raise ValueError(f"truncated GGUF: tensors end at {max_end} bytes, file is {file_size}")
    return out

def measure_model(paths):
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
# ==== PURE-END ====


# ======================= shared helpers (same as the previous notebook in this series) =======================
import threading
SRC_LOCK = threading.Lock()
BUILD_STATE = {"done": threading.Event(), "ok": False, "err": ""}

def run(cmd, log, env=None, retries=1):
    for attempt in range(retries):
        with open(log, "a") as f:
            f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if p.returncode == 0:
            return
        if attempt + 1 < retries:
            time.sleep(5)
    tail = open(log, errors="replace").read()[-4000:]
    raise RuntimeError(f"Command failed: {' '.join(cmd)}\n\n{tail}")

def binary_ok(path):
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
        return out.returncode == 0
    except Exception:
        return False

def find_libcuda():
    paths = []
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout or ""
        for line in out.splitlines():
            if "libcuda.so" in line and "=>" in line:
                paths.append(line.rsplit("=> ", 1)[-1].strip())
    except Exception:
        pass
    paths += ["/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1",
              "/usr/local/cuda/compat/libcuda.so.1",
              "/usr/local/cuda/lib64/stubs/libcuda.so",
              "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so"]
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""

def ensure_cuda_driver_link():
    need = [d for d in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib")
            if os.path.isdir(d) and not os.path.exists(f"{d}/libcuda.so")]
    if not need:
        return ""
    drv = find_libcuda()
    if not drv:
        return ""
    for d in need:
        try:
            os.symlink(drv, f"{d}/libcuda.so")
            print(f"🔧 linked {drv} → {d}/libcuda.so (CUDA::cuda_driver fix)")
        except OSError:
            pass
    return drv

def prebuilt_cached():
    """A Drive copy of the extracted prebuilt (survives session restarts; same glibc gate)."""
    return f"{CACHE_DIR}/llama-{LLAMA_TAG}-ubuntu-cuda-12.8-x64" if USE_CACHE else ""

def save_prebuilt_cache():
    """Persist the prebuilt binary so a later session skips the 230 MB download."""
    src = prebuilt_cached()
    if not src:
        return
    try:
        if not os.path.exists(f"{src}/llama-server"):
            shutil.rmtree(src, ignore_errors=True)
            shutil.copytree(PREBUILT_DIR, src)
            print(f"   cached the prebuilt binary in Drive ({os.path.basename(src)})")
    except OSError as e:
        print(f"   (could not cache the prebuilt binary on Drive: {str(e)[:100]})")

def save_cudart_cache(cudart):
    """Cache only the three libraries the prebuilt links (libcudart, libcublas, libcublasLt)."""
    src = prebuilt_cached()
    # Only cache a runtime we downloaded; Colab's /usr/local/cuda libs are already there.
    if not src or not cudart or not cudart.startswith(CUDART_DIR):
        return
    dst = f"{src}-cudart"
    keep = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
    try:
        for stem in keep:
            for lib in glob.glob(os.path.join(cudart, stem + "*")):
                if not os.path.exists(os.path.join(dst, os.path.basename(lib))):
                    os.makedirs(dst, exist_ok=True)
                    shutil.copy(lib, dst)
    except OSError:
        pass

def ensure_llama_source():
    with SRC_LOCK:
        marker = f"{LLAMA_DIR}/.pinned_tag"
        ok = (os.path.exists(f"{LLAMA_DIR}/CMakeLists.txt") and os.path.exists(marker)
              and open(marker).read().strip() == LLAMA_TAG)
        if ok:
            return "already there"
        shutil.rmtree(LLAMA_DIR, ignore_errors=True)
        open(BUILD_LOG, "a").close()
        run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
             "https://github.com/ggml-org/llama.cpp", LLAMA_DIR], BUILD_LOG, retries=3)
        open(marker, "w").write(LLAMA_TAG)
        return "cloned"

def prepare_webui():
    if os.path.isfile(f"{WEBUI_SRC}/index.html"):
        return "already there"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-ui.tar.gz"
    run(["wget", "-q", "--tries=3", "-O", UI_TGZ, url], BUILD_LOG)
    extract_ui(UI_TGZ, WEBUI_SRC)
    return "downloaded"

def extract_ui(tgz, dest):
    import tarfile
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(tgz) as t:
        try:
            t.extractall(tmp, filter="data")
        except TypeError:
            t.extractall(tmp)
    root, best = None, 10**6
    for r, _dirs, files in os.walk(tmp):
        if "index.html" in files:
            depth = os.path.relpath(r, tmp).count(os.sep)
            if depth < best:
                best, root = depth, r
    if root is None:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("the UI archive has no index.html")
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest

def build_parallelism():
    """nvcc can take ~4 GB per job; free Colab has ~12.7 GB of RAM, so 4 jobs can OOM the build."""
    try:
        mem_gb = int(re.search(r"MemAvailable:\s+(\d+) kB", open("/proc/meminfo").read()).group(1)) / 1048576
    except Exception:
        mem_gb = 8.0
    return max(1, min(os.cpu_count() or 2, 4, int(mem_gb // 3.5)))

# ------------------------------------------------------------------ prebuilt CUDA route
# Compiling llama.cpp on Colab's 2 vCPUs is the single most expensive step (~15-25 min).
# The official release ships a CUDA 12.8 x64 build, so when the runtime is compatible we
# download 230 MB instead of invoking nvcc. The glibc gate matters: the release is built on
# Ubuntu 24.04 (glibc 2.38); Ubuntu 22.04 (glibc 2.35) cannot load it. If the gate fails,
# the exact source build below still runs, so this is a fast path and never a dead end.
_ORIG_LD = os.environ.get("LD_LIBRARY_PATH", "")

def glibc_version():
    try:
        s = platform.libc_ver()[1] or (os.confstr("CS_GNU_LIBC_VERSION") or "").split()[-1]
        return tuple(int(x) for x in s.split(".")[:2])
    except Exception:
        return (0, 0)

def driver_major():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                       "--format=csv,noheader"], text=True, timeout=20).strip()
        return int(out.splitlines()[0].split(".")[0])
    except Exception:
        return 0

def find_cudart():
    """A directory that has cudart AND cuBLAS/cuBLASLt (the prebuilt links all three)."""
    dirs = ["/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib",
            "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"]
    dirs += glob.glob("/usr/local/lib/python3.*/dist-packages/nvidia/cuda_runtime/lib")
    dirs += glob.glob("/usr/local/lib/python3.*/dist-packages/nvidia/cublas/lib")
    for d in dirs:
        if (glob.glob(os.path.join(d, "libcudart.so.12*")) and
                glob.glob(os.path.join(d, "libcublas.so.12*")) and
                glob.glob(os.path.join(d, "libcublasLt.so.12*"))):
            return d
    return ""

def _tgz_complete(path, expected):
    return bool(expected) and os.path.exists(path) and os.path.getsize(path) == expected

def fetch_tgz(url, path, expected):
    """Download `url` to `path` until it has exactly the pinned release size.

    A wrong-size file is a truncated earlier download: delete and refetch it rather
    than letting it poison every later run (the old "< 200 MB" / "< 500 MB" heuristics
    kept partial files above those thresholds forever)."""
    for attempt in range(2):
        if _tgz_complete(path, expected):
            return True
        if os.path.exists(path):
            os.remove(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            run(["wget", "-q", "--tries=3", "-O", path, url], BUILD_LOG, retries=3)
        except Exception:
            if os.path.exists(path):
                os.remove(path)
            if attempt == 1:
                raise
            continue
        if _tgz_complete(path, expected):
            return True
        if os.path.exists(path):
            os.remove(path)          # wget finished but short: refetch once
    return False

def extract_tgz(tgz, dest, url, expected):
    """Download (verified) if needed, then extract; a corrupt archive is refetched once."""
    for attempt in range(2):
        if not _tgz_complete(tgz, expected) and not fetch_tgz(url, tgz, expected):
            raise RuntimeError(f"could not download a complete {os.path.basename(tgz)}")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(dest, exist_ok=True)
        try:
            run(["tar", "-xzf", tgz, "-C", dest, "--strip-components=1"], BUILD_LOG)
            return
        except Exception:
            if os.path.exists(tgz):
                os.remove(tgz)       # right size but corrupt: force a refetch
            if attempt == 1:
                raise

def ensure_cudart():
    d = find_cudart()
    if d:
        return d
    cached = f"{prebuilt_cached()}-cudart" if prebuilt_cached() else ""
    if (cached and glob.glob(f"{cached}/libcudart.so.12*") and glob.glob(f"{cached}/libcublas.so.12*")
            and glob.glob(f"{cached}/libcublasLt.so.12*")):
        return cached
    try:
        if not os.path.exists(f"{CUDART_DIR}/libcudart.so.12"):
            extract_tgz(CUDART_TGZ, CUDART_DIR, CUDART_URL, CUDART_TGZ_SIZE)
    except Exception as e:
        print(f"\u26a0\ufe0f  Could not prepare the CUDA runtime ({str(e)[:120]}); using the source build.")
        return ""
    complete = all(glob.glob(f"{CUDART_DIR}/{stem}*") for stem in
                   ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"))
    if not complete:
        print("\u26a0\ufe0f  The CUDA runtime archive is incomplete (cudart/cuBLAS/cuBLASLt); using the source build.")
        return ""
    return CUDART_DIR

def set_ld(dirs):
    global LD_LIBRARY_PATH
    parts = [d for d in dirs if d]
    if _ORIG_LD:
        parts.append(_ORIG_LD)
    LD_LIBRARY_PATH = ":".join(parts)
    os.environ["LD_LIBRARY_PATH"] = LD_LIBRARY_PATH

def prebuilt_reason():
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return "not x86_64"
    if glibc_version() < (2, 38):
        return f"glibc {'.'.join(map(str, glibc_version()))} < 2.38 (Ubuntu 22.04 image)"
    dm = driver_major()
    if dm and dm < 525:
        return f"driver {dm} is older than CUDA 12 minor-version compatibility"
    return ""

def prebuilt_gpu_ok(bin_path):
    """--list-devices proves the CUDA backend loads and sees the T4 before we commit to it."""
    try:
        p = subprocess.run([bin_path, "--list-devices"], capture_output=True, text=True, timeout=90,
                           env=dict(os.environ))
        txt = (p.stdout or "") + (p.stderr or "")
        return p.returncode == 0 and "CUDA" in txt.upper()
    except Exception:
        return False

def install_prebuilt():
    """Download/extract the official CUDA build. Returns a status string, or '' to fall back."""
    global BIN_PATH
    why = prebuilt_reason()
    if why:
        print(f"\u2139\ufe0f  Prebuilt CUDA binary skipped ({why}); using the source build.")
        return ""
    cudart = ensure_cudart()
    if not cudart:
        print("\u2139\ufe0f  No libcudart.so.12 found; using the source build.")
        return ""
    save_cudart_cache(cudart)
    try:
        if not os.path.exists(f"{PREBUILT_DIR}/llama-server"):
            if not _tgz_complete(PREBUILT_TGZ, PREBUILT_TGZ_SIZE):
                print("\u23f3 Downloading the prebuilt llama.cpp CUDA binary (230 MB, no compile)...")
            extract_tgz(PREBUILT_TGZ, PREBUILT_DIR, PREBUILT_URL, PREBUILT_TGZ_SIZE)
            os.chmod(f"{PREBUILT_DIR}/llama-server", 0o755)
        set_ld([PREBUILT_DIR, cudart])
        if not binary_ok(f"{PREBUILT_DIR}/llama-server"):
            print("\u26a0\ufe0f  The prebuilt binary did not start; falling back to the source build.")
            set_ld([]); BIN_PATH = SOURCE_BIN
            return ""
        if not prebuilt_gpu_ok(f"{PREBUILT_DIR}/llama-server"):
            print("\u26a0\ufe0f  The prebuilt CUDA backend did not see the GPU; falling back to the source build.")
            set_ld([]); BIN_PATH = SOURCE_BIN
            return ""
    except Exception as e:
        print(f"\u26a0\ufe0f  Prebuilt setup failed ({str(e)[:140]}); falling back to the source build.")
        set_ld([]); BIN_PATH = SOURCE_BIN
        return ""
    BIN_PATH = f"{PREBUILT_DIR}/llama-server"
    return f"prebuilt {LLAMA_TAG} (CUDA 12.8, no compile)"

def restore_prebuilt_from_drive(cudart):
    """Reuse the prebuilt binary cached by an earlier session (no 230 MB download)."""
    global BIN_PATH
    src = prebuilt_cached()
    if not src or not os.path.exists(f"{src}/llama-server"):
        return ""
    try:
        if not os.path.exists(f"{PREBUILT_DIR}/llama-server"):
            shutil.rmtree(PREBUILT_DIR, ignore_errors=True)
            shutil.copytree(src, PREBUILT_DIR)
        os.chmod(f"{PREBUILT_DIR}/llama-server", 0o755)
        real = bool(cudart) and not PREBUILT_DIR in cudart and not cudart.startswith(PREBUILT_DIR)
        dirs = [PREBUILT_DIR] + ([cudart] if real else [])
        set_ld(dirs)
        if binary_ok(f"{PREBUILT_DIR}/llama-server") and prebuilt_gpu_ok(f"{PREBUILT_DIR}/llama-server"):
            BIN_PATH = f"{PREBUILT_DIR}/llama-server"
            return f"prebuilt {LLAMA_TAG} (restored from Drive, no compile)"
    except OSError:
        pass
    set_ld([])
    return ""

def install_prebuilt_marked():
    status = install_prebuilt()
    if status:
        save_prebuilt_cache()
    return status

def build_server():
    global BIN_PATH
    want = f"{LLAMA_TAG} sm{ARCH}"
    BIN_PATH = SOURCE_BIN
    def good(path=SOURCE_BIN):
        return os.path.exists(path) and binary_ok(path)
    # 1) reuse a source build cached from an earlier session (fastest, sm_75-specific SASS)
    if good() and os.path.exists(STAMP) and open(STAMP).read().strip() == want:
        set_ld([])
        return "already built"
    if USE_CACHE:
        os.makedirs(os.path.dirname(SOURCE_BIN), exist_ok=True)
        if os.path.exists(CACHED_BIN):
            shutil.copy(CACHED_BIN, SOURCE_BIN); os.chmod(SOURCE_BIN, 0o755)
        if good():
            open(STAMP, "w").write(want)
            set_ld([])
            return "restored from Drive cache"
    # 2) official prebuilt CUDA binary: 230 MB download instead of a 15-25 min nvcc build
    if USE_CACHE and not prebuilt_reason():
        cudart = ensure_cudart()
        pre = restore_prebuilt_from_drive(cudart) if cudart else ""
        if pre:
            return pre
    pre = install_prebuilt_marked()
    if pre:
        return pre
    # 3) self-built fallback for older images / unusual drivers
    BIN_PATH = SOURCE_BIN
    set_ld([])
    ensure_llama_source()
    env = dict(os.environ)
    drv = ensure_cuda_driver_link()
    cmake_cmd = ["cmake", "-S", LLAMA_DIR, "-B", f"{LLAMA_DIR}/build",
                 "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={ARCH}",
                 "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF",
                 "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                 "-DCMAKE_BUILD_TYPE=Release"]
    try:
        run(cmake_cmd, BUILD_LOG, env=env)
    except RuntimeError as e:
        if not (drv and "cuda_driver" in str(e)):
            raise
        run(cmake_cmd + [f"-DCUDA_DRIVER_LIBRARY={drv}"], BUILD_LOG, env=env)
    run(["cmake", "--build", f"{LLAMA_DIR}/build", "--config", "Release",
         "--target", "llama-server", "-j", str(build_parallelism())], BUILD_LOG, env=env)
    if not binary_ok(BIN_PATH):
        raise RuntimeError(f"The server was built but does not start. See {BUILD_LOG}")
    open(STAMP, "w").write(want)
    if USE_CACHE:
        try:
            shutil.copy(BIN_PATH, CACHED_BIN)
        except OSError as e:
            print(f"⚠️ could not save the build to Drive ({e}) - continuing")
    return "built from source"

def build_job():
    try:
        res = build_server()
        BUILD_STATE["ok"] = True
        return res
    except BaseException as e:
        BUILD_STATE["err"] = str(e)[:500]
        raise
    finally:
        BUILD_STATE["done"].set()

def get_cloudflared():
    if os.path.exists(CF_PATH) and os.path.getsize(CF_PATH) > 1_000_000 and binary_ok(CF_PATH):
        return "already there"
    run(["wget", "-q", "--tries=3", "-O", CF_PATH,
         "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
        CF_LOG, retries=3)
    os.chmod(CF_PATH, 0o755)
    if os.path.getsize(CF_PATH) < 1_000_000 or not binary_ok(CF_PATH):
        os.remove(CF_PATH)
        raise RuntimeError("cloudflared download looks broken; run this cell again.")
    return "downloaded"

PIP_LOCK = threading.Lock()

def pip_install(pkgs, timeout=600):
    with PIP_LOCK:
        try:
            p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + pkgs,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "pip timed out"
    return p.returncode == 0, (p.stderr or p.stdout or "").strip()[-200:]

def get_web_deps():
    try:
        ok, _err = pip_install(["ddgs", "trafilatura"])
        return "installed" if ok else "skipped (pip failed; Parallel/Exa still work)"
    except Exception as e:                      # never let an optional package abort the setup
        return f"skipped ({str(e)[:80]}; Parallel/Exa still work)"

def hf_token():
    try:
        from google.colab import userdata
        return (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        return ""

class Heartbeat(threading.Thread):
    def __init__(self, label, watch, is_dir, interval=10, total_bytes=0):
        super().__init__(daemon=True)
        self.label, self.watch, self.is_dir = label, watch, is_dir
        self.interval, self.total = interval, total_bytes
        self.t0 = time.time()
        self.stop_event = threading.Event()

    def _size(self):
        try:
            if self.is_dir:
                total = 0
                for root, _, files in os.walk(self.watch):
                    for name in files:
                        try:
                            total += os.path.getsize(os.path.join(root, name))
                        except OSError:
                            pass
                return total
            return os.path.getsize(self.watch) if os.path.exists(self.watch) else 0
        except OSError:
            return 0

    def run(self):
        while not self.stop_event.wait(self.interval):
            cur = self._size()
            el = int(time.time() - self.t0)
            msg = f"   [{self.label}] {el // 60}:{el % 60:02d} | {cur/1e9:5.1f} GB"
            if self.total:
                msg += f" / ~{self.total/1e9:.0f} GB"
            try:
                msg += f" | {shutil.disk_usage(SCRATCH).free/1e9:5.1f} GB free"
            except OSError:
                pass
            print(msg, flush=True)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)

def gpu_check():
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
                                       "--format=csv,noheader"], text=True).strip().splitlines()[0]
        name, cap, vram = [x.strip() for x in gpu.split(",")]
        total = int(vram.replace("MiB", "").strip())
        print(f"✅ GPU: {name} (sm_{cap.replace('.', '')}, {total} MiB VRAM)")
        return cap.replace(".", ""), total
    except Exception:
        raise RuntimeError("❌ No GPU found. Runtime → Change runtime type → T4 GPU → Save, then run this cell again.")

def mount_drive():
    global USE_DRIVE_CACHE
    if USE_DRIVE_CACHE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            print("✅ Google Drive mounted (build cache)")
        except Exception as e:
            USE_DRIVE_CACHE = False
            print(f"⚠️ Could not mount Google Drive ({e}); continuing without the build cache.")
    return USE_DRIVE_CACHE

def wait_jobs(jobs, t0):
    last = -1
    while not all(j.done() for j in jobs.values()):
        time.sleep(5)
        mins = int((time.time() - t0) // 60)
        if mins != last:
            last = mins
            print(f"   {mins:>2} min | " + " | ".join(f"{k}: {'done' if j.done() else '…'}" for k, j in jobs.items()))
    errors = [f"[{k}] {j.exception()}" for k, j in jobs.items()
              if j.exception() is not None and k not in ("web tools", "tunnel tool")]
    if errors:
        raise RuntimeError("Setup failed — just run this cell again (finished parts are reused).\n\n" + "\n\n".join(errors))


# ======================= model download =======================
def ensure_fast_downloads():
    """Use HF's Xet backend when possible.

    Xet transfers a large file in adaptive parallel chunks (up to 64 streams in current
    releases, scaled to available memory) instead of one HTTP stream.  It is the official
    Hugging Face accelerator, so it keeps retries/resume/corruption checks correct.
    """
    try:
        import hf_xet  # noqa: F401
        return "hf_xet"
    except Exception:
        pass
    ok, err = pip_install(["hf_xet"], timeout=120)
    if ok:
        try:
            import importlib; importlib.invalidate_caches()   # same-process pip install may be import-invisible
            import hf_xet  # noqa: F401
            return "hf_xet (installed)"
        except Exception as e:
            print(f"   (hf_xet installed but not usable: {str(e)[:80]})")
    else:
        print(f"   (hf_xet install skipped: {err[:100]})")
    print("   (using the standard resumable HTTP download - still correct, just less parallel)")
    return ""

def download_mmproj(files, token):
    if not DOWNLOAD_VISION:
        return ""
    from huggingface_hub import hf_hub_download
    name = ""
    cands = sorted(f for f in files if f.lower().startswith("mmproj") and f.lower().endswith(".gguf") and "/" not in f)
    if MMPROJ_FILE in cands:
        name = MMPROJ_FILE
    else:
        for tag in ("bf16", "f16", "f32"):   # the model card ships the BF16 encoder
            name = next((f for f in cands if tag in f.lower()), "")
            if name:
                break
        name = name or (cands[0] if cands else MMPROJ_FILE)
    for attempt in range(3):
        try:
            return hf_hub_download(REPO_ID, name, local_dir=MODEL_DIR, token=token if attempt < 2 else None)  # last try tokenless: a stale HF_TOKEN must not fail a public repo
        except Exception as e:
            print(f"⚠️ vision encoder download attempt {attempt + 1}/3 failed: {str(e)[:160]}")
            time.sleep(10 * (attempt + 1))
    for cand in cands:               # an encoder left by an earlier run beats none at all
        p = os.path.join(MODEL_DIR, cand)
        if os.path.exists(p) and os.path.getsize(p) > 100_000_000:
            print(f"vision encoder download failed; reusing the existing {cand}.")
            return p
    print("⚠️ Could not download the vision encoder - continuing text-only (re-run Cell 1 to retry).")
    return ""

def download_model():
    """Download every shard of the chosen quant; returns (part paths in order, mmproj path)."""
    try:
        import huggingface_hub  # noqa
    except ImportError:
        pip_install(["huggingface_hub"])
    ensure_fast_downloads()
    from huggingface_hub import hf_hub_download, list_repo_files
    token = hf_token() or None
    files = []
    try:
        files = list_repo_files(REPO_ID, token=token)
    except Exception as e:
        print(f"   (could not list repo files: {e}; using the known file names)")
    names = resolve_names(files, QUANT)
    print(f"   files: {', '.join(names)}")
    keep = set(names)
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

    # Shards are independent files, so fetch them on separate connections at the same time.
    # The 0.9 GB vision encoder runs on a third connection: total time is max(), not sum().
    paths = [None] * len(names)
    with ThreadPoolExecutor(max_workers=max(1, len(names) + 1)) as ex:
        mm_fut = ex.submit(download_mmproj, files, token)
        futs = [ex.submit(fetch, name) for name in names]
        for i, fut in enumerate(futs):
            paths[i] = fut.result()
        try:
            mmproj = mm_fut.result()
        except Exception as e:                  # text-only is a valid fallback, not a setup failure
            print(f"⚠️ Vision encoder download raised ({str(e)[:120]}); continuing text-only.")
            mmproj = ""
    return paths, mmproj

def download_job():
    total = QUANTS[QUANT][0] + (0.9 if DOWNLOAD_VISION else 0)
    hb = Heartbeat("download", MODEL_DIR, True, 15, int(total * 1e9))
    hb.start()
    try:
        return download_model()
    finally:
        hb.stop()

def main():
    global ARCH, USE_CACHE, CACHED_BIN, QUANT
    print("ℹ️  Qwen4-35B-A3B-Ora: official GGUF from oracomputing, run by llama.cpp b13045. "
          "The 11.52 GB PLE table stays on the Colab SSD and is read lazily.")
    mount_drive()
    USE_CACHE = USE_DRIVE_CACHE
    ARCH, VRAM_MIB = gpu_check()
    CACHED_BIN = f"{CACHE_DIR}/llama-server-{LLAMA_TAG}-sm{ARCH}"

    picked = choose_quant(QUANT, VRAM_MIB, DOWNLOAD_VISION, AUTO_FIT)
    if picked != QUANT:
        need = QUANTS[QUANT][1] * 1e9 / 1048576 + 1400 + (1500 if DOWNLOAD_VISION else 0) + 300 + 80
        print(f"⚠️ {QUANT} needs ~{need/1024:.1f} GB of GPU memory with vision; this GPU has {VRAM_MIB/1024:.1f} GB. "
              f"Using {picked} instead (untick AUTO_FIT to force {QUANT}; Cell 2 will then stop and ask you to switch back).")
        QUANT = picked
    free_gb = shutil.disk_usage(SCRATCH).free / 1e9
    need_gb = QUANTS[QUANT][0] + 8
    if free_gb < need_gb:
        print(f"⚠️ Only {free_gb:.0f} GB of disk free; this quant + the build need ~{need_gb:.0f} GB. "
              "Delete old files in /content or pick a smaller quant.")

    if USE_CACHE:
        os.makedirs(CACHE_DIR, exist_ok=True)

    t0 = time.time()
    print(f"⏳ Preparing llama.cpp {LLAMA_TAG} and downloading {REPO_ID} ({QUANT}) at the same time...")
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
    parts, mmproj_path = jobs["download"].result()
    try:
        cf_status = jobs["tunnel tool"].result()
    except Exception as e:                      # optional: the chat still works without a public link
        cf_status = f"FAILED ({str(e)[:120]}) - no public link; re-run Cell 1 or set PUBLIC_LINK to Off"
        print("\u26a0\ufe0f cloudflared could not be prepared: the public link will be skipped.")
    web_status = jobs["web tools"].result()
    ui_status = jobs["chat UI"].result()

    try:
        total_bytes, ple_bytes, tok_bytes, mtp_bytes = measure_model(parts)
    except Exception as e:                      # header layout changed / buffer too small - fall back to the table
        print(f"   (GGUF header scan failed: {str(e)[:120]}; using the published size table)")
        total_bytes = int(sum(os.path.getsize(x) for x in parts))
        ple_bytes = int(PLE_TABLE_GB * 1e9)
        tok_bytes = int(TOKEN_EMBED_GB.get(QUANT, 0.29) * 1e9)
        mtp_bytes = int(MTP_HEAD_GB * 1e9)
    if ple_bytes <= 0:                          # tensor naming changed: use the published split
        ple_bytes = int(PLE_TABLE_GB * 1e9)
    nonple_mib = max(0.0, (total_bytes - ple_bytes) / 1048576)
    # token_embd.weight is deliberately CPU-resident in llama.cpp; PLE is lazy on SSD.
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
           "ld_library_path": LD_LIBRARY_PATH,
           "nonple_mib": nonple_mib, "gpu_mib": gpu_mib, "mtp_mib": mtp_mib, "ple_gb": ple_gb,
           "total_gb": total_bytes / 1e9}
    with open(CONFIG, "w") as f:
        json.dump(cfg, f)
    print(f"\n✅ Server:      {build_status} (llama.cpp {LLAMA_TAG})")
    if not build_status.startswith("prebuilt"):
        print("   (on this image the source build was required; later sessions reuse it through the Drive cache)")
    print(f"✅ Model:       {os.path.basename(parts[0])} + {len(parts) - 1} more shard(s) "
          f"({total_bytes/1e9:.1f} GB on disk, {QUANT})")
    print(f"✅ GPU weights: {gpu_mib/1024:.1f} GiB trunk + {mtp_mib:.0f} MiB MTP head when MTP is on "
          f"(token embedding stays in RAM; the {ple_gb:.1f} GB PLE table stays on SSD, read lazily)")
    print("✅ Vision:      " + (f"{os.path.basename(mmproj_path)} ({os.path.getsize(mmproj_path)/1e9:.2f} GB)" if mmproj_path else "not downloaded (text-only)"))
    print(f"✅ Tunnel tool: {cf_status}")
    print(f"✅ Web tools:   {web_status}")
    print(f"✅ Chat UI:     {ui_status}")
    print(f"⏱  {int(time.time() - t0)//60} min {int(time.time() - t0)%60} s.  👉 Now run Cell 2.")

if __name__ == "__main__":
    main()
