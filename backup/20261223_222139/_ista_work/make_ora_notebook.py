#!/usr/bin/env python3
"""Fix/polish Qwen4_35B_A3B_Ora_Colab_Companion_v1.ipynb in place.

Based on _ista_work/ora_original_backup.ipynb (the untouched original).
Fixes:
  * hf_xet parallel downloads (same as the verified Qwen4/ISTA notebooks)
  * recursive stale-quant cleanup in /content/models
  * unique config/cache/stamp paths for this notebook
  * MTP-aware weight accounting (trunk + MTP head only while MTP is on)
  * Muse-style background Cloudflare link (pkill_wait, link thread started before load,
    join, tunnel /ready check while the model loads, reconnect loop)
  * markdown updates to match the fixed planner and background link
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "ora_original_backup.ipynb")
OUT = os.path.join(ROOT, "Qwen4_35B_A3B_Ora_Colab_Companion_v1.ipynb")


def rep(text, old, new, count=1):
    n = text.count(old)
    if n != count:
        raise SystemExit(f"expected {count} occurrence(s), found {n} for:\n{old[:400]}")
    return text.replace(old, new)


def replace_span(text, start, end, new):
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + new + text[j:]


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
    src = rep(src,
        '# source build of the same tag. Downloads (prebuilt, model shards, mmproj, cloudflared,\n'
        '# web deps, UI) run in parallel, so the critical path is max(download, binary), not the sum.',
        '# source build of the same tag. Downloads (prebuilt, model shards, mmproj, cloudflared,\n'
        '# web deps, UI) run in parallel through hf_xet (adaptive parallel chunks for the big files),\n'
        '# so the critical path is max(download, binary), not the sum.')
    src = rep(src,
        '# MODEL_QUANT: 2.6bpw is the T4 default (11.87 GB weights + 11.52 GB table).\n'
        '#   3.5bpw is 15.49 GB + 11.52 GB: it fits an L4 24 GB / A100, but on a 16 GB T4 the weights\n'
        '#   alone leave no room for a useful KV cache, so AUTO_FIT switches to 2.6bpw instead.\n'
        '# AUTO_FIT: if the selected quant cannot fit this GPU even at a minimal context, use 2.6bpw.',
        '# MODEL_QUANT: 2.6bpw is the T4 default (11.87 GB shard 1 + 11.52 GB table; 11.1 GB on GPU).\n'
        '#   3.5bpw is 15.49 GB + 11.52 GB (14.0 GB on GPU): it fits an L4 24 GB / A100, but on a 16 GB\n'
        '#   T4 the weights leave no room for a useful KV cache, so AUTO_FIT switches to 2.6bpw instead.\n'
        '# AUTO_FIT: if the selected quant cannot fit this GPU with vision, use 2.6bpw.')
    src = rep(src, 'STAMP       = f"{LLAMA_DIR}/build/qwen4_build_stamp.txt"',
              'STAMP       = f"{LLAMA_DIR}/build/qwen4_ora_build_stamp.txt"')
    src = rep(src, 'CONFIG      = "/content/qwen4_config.json"',
              'CONFIG      = "/content/qwen4_ora_config.json"')
    src = rep(src, 'CACHE_DIR   = "/content/drive/MyDrive/qwen4_cache"',
              'CACHE_DIR   = "/content/drive/MyDrive/qwen4_ora_cache"')
    src = rep(src,
        'MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"\n',
        'MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"\n'
        'PLE_TABLE_GB = 11.52           # shared n-gram / PLE table (shard 2), stays on SSD\n'
        'MTP_HEAD_GB = 0.49             # NextN/MTP head, loaded only while MTP is on\n'
        'TOKEN_EMBED_GB = {"2.6bpw": 0.29, "3.5bpw": 1.02}   # CPU-resident token embedding\n')
    src = rep(src,
        '# total GB on disk, rough non-PLE GB (used only if the GGUF header cannot be parsed), best first\n'
        'QUANTS = {\n'
        '    "3.5bpw": (27.01, 15.49),\n'
        '    "2.6bpw": (23.39, 11.87),\n'
        '}',
        '# (total GB on disk, GPU-resident trunk GB from the model card). The card\'s GPU weights\n'
        '# exclude the CPU-resident token embedding and the MTP/NextN head, which Cell 1 measures\n'
        '# separately from the real GGUF header. Best first.\n'
        'QUANTS = {\n'
        '    "3.5bpw": (27.01, 14.0),\n'
        '    "2.6bpw": (23.39, 11.1),\n'
        '}')
    src = rep(src,
        '    """Largest quant (starting at the requested one, going smaller) whose non-PLE weights fit in VRAM."""',
        '    """Largest quant (starting at the requested one, going smaller) whose GPU-resident trunk weights fit in VRAM."""')
    src = replace_span(src, "def measure_model(paths):", "# ==== PURE-END ====", NEW_MEASURE)
    src = rep(src,
        'def pip_install(pkgs):\n'
        '    with PIP_LOCK:\n'
        '        try:\n'
        '            p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + pkgs,\n'
        '                               capture_output=True, text=True, timeout=600)',
        'def pip_install(pkgs, timeout=600):\n'
        '    with PIP_LOCK:\n'
        '        try:\n'
        '            p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + pkgs,\n'
        '                               capture_output=True, text=True, timeout=timeout)')
    src = rep(src,
        '# ======================= model download =======================\n'
        'def download_mmproj(files, token):',
        '# ======================= model download =======================\n'
        'def ensure_fast_downloads():\n'
        '    """Use HF\'s Xet backend when possible.\n\n'
        '    Xet transfers a large file in adaptive parallel chunks (up to 64 streams in current\n'
        '    releases, scaled to available memory) instead of one HTTP stream.  It is the official\n'
        '    Hugging Face accelerator, so it keeps retries/resume/corruption checks correct.\n'
        '    """\n'
        '    try:\n'
        '        import hf_xet  # noqa: F401\n'
        '        return "hf_xet"\n'
        '    except Exception:\n'
        '        pass\n'
        '    ok, err = pip_install(["hf_xet"], timeout=120)\n'
        '    if ok:\n'
        '        try:\n'
        '            import importlib; importlib.invalidate_caches()   # same-process pip install may be import-invisible\n'
        '            import hf_xet  # noqa: F401\n'
        '            return "hf_xet (installed)"\n'
        '        except Exception as e:\n'
        '            print(f"   (hf_xet installed but not usable: {str(e)[:80]})")\n'
        '    else:\n'
        '        print(f"   (hf_xet install skipped: {err[:100]})")\n'
        '    print("   (using the standard resumable HTTP download - still correct, just less parallel)")\n'
        '    return ""\n\n'
        'def download_mmproj(files, token):')
    src = rep(src,
        '    try:\n'
        '        import huggingface_hub  # noqa\n'
        '    except ImportError:\n'
        '        pip_install(["huggingface_hub"])\n'
        '    from huggingface_hub import hf_hub_download, list_repo_files',
        '    try:\n'
        '        import huggingface_hub  # noqa\n'
        '    except ImportError:\n'
        '        pip_install(["huggingface_hub"])\n'
        '    ensure_fast_downloads()\n'
        '    from huggingface_hub import hf_hub_download, list_repo_files')
    src = rep(src,
        '    names = resolve_names(files, QUANT)\n'
        '    print(f"   files: {\', \'.join(names)}")\n'
        '    for old in os.listdir(MODEL_DIR):\n'
        '        if old.endswith(".gguf") and not old.startswith("mmproj") and old not in names:\n'
        '            try:\n'
        '                os.remove(os.path.join(MODEL_DIR, old))\n'
        '                print(f"   removed old {old}")\n'
        '            except OSError:\n'
        '                pass\n'
        '    def fetch(name):',
        '    names = resolve_names(files, QUANT)\n'
        '    print(f"   files: {\', \'.join(names)}")\n'
        '    keep = set(names)\n'
        '    for root, _dirs, old_files in os.walk(MODEL_DIR):\n'
        '        if f"{os.sep}.cache" in root:\n'
        '            continue\n'
        '        for old in old_files:\n'
        '            p = os.path.join(root, old)\n'
        '            if (old.endswith(".gguf") or os.path.islink(p)) and not old.startswith("mmproj") and old not in keep:\n'
        '                try:\n'
        '                    os.remove(p)\n'
        '                    print(f"   removed old {os.path.relpath(p, MODEL_DIR)}")\n'
        '                except OSError:\n'
        '                    pass\n'
        '    for root, _dirs, _old_files in os.walk(MODEL_DIR, topdown=False):   # drop empty old folders\n'
        '        if root != MODEL_DIR and f"{os.sep}.cache" not in root and not os.listdir(root):\n'
        '            try:\n'
        '                os.rmdir(root)\n'
        '            except OSError:\n'
        '                pass\n\n'
        '    def fetch(name):')
    src = rep(src,
        '    try:\n'
        '        total_bytes, ple_bytes, tok_bytes = measure_model(parts)\n'
        '    except Exception as e:                      # header layout changed / buffer too small - fall back to the table\n'
        '        print(f"   (GGUF header scan failed: {str(e)[:120]}; using the published size table)")\n'
        '        total_bytes = int(sum(os.path.getsize(x) for x in parts))\n'
        '        ple_bytes = int((QUANTS[QUANT][0] - QUANTS[QUANT][1]) * 1e9)\n'
        '        tok_bytes = 0\n'
        '    if ple_bytes <= 0:                          # tensor naming changed: use the published split\n'
        '        ple_bytes = int((QUANTS[QUANT][0] - QUANTS[QUANT][1]) * 1e9)\n'
        '    nonple_mib = max(0.0, (total_bytes - ple_bytes) / 1048576)\n'
        '    # token_embd.weight is deliberately CPU-resident in llama.cpp; PLE is lazy on SSD.\n'
        '    gpu_mib = max(0.0, (total_bytes - ple_bytes - tok_bytes) / 1048576)\n'
        '    if gpu_mib <= 0:\n'
        '        gpu_mib = QUANTS[QUANT][1] * 1e9 / 1048576\n'
        '    if nonple_mib <= 0:\n'
        '        nonple_mib = QUANTS[QUANT][1] * 1e9 / 1048576\n'
        '    ple_gb = ple_bytes / 1e9\n\n'
        '    cfg = {"model": parts[0], "parts": parts, "quant": QUANT, "bin": BIN_PATH,\n'
        '           "cloudflared": CF_PATH, "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG,\n'
        '           "webui_src": WEBUI_SRC, "mmproj": mmproj_path,\n'
        '           "ld_library_path": LD_LIBRARY_PATH,\n'
        '           "nonple_mib": nonple_mib, "gpu_mib": gpu_mib, "ple_gb": ple_gb,\n'
        '           "total_gb": total_bytes / 1e9}',
        '    try:\n'
        '        total_bytes, ple_bytes, tok_bytes, mtp_bytes = measure_model(parts)\n'
        '    except Exception as e:                      # header layout changed / buffer too small - fall back to the table\n'
        '        print(f"   (GGUF header scan failed: {str(e)[:120]}; using the published size table)")\n'
        '        total_bytes = int(sum(os.path.getsize(x) for x in parts))\n'
        '        ple_bytes = int(PLE_TABLE_GB * 1e9)\n'
        '        tok_bytes = int(TOKEN_EMBED_GB.get(QUANT, 0.29) * 1e9)\n'
        '        mtp_bytes = int(MTP_HEAD_GB * 1e9)\n'
        '    if ple_bytes <= 0:                          # tensor naming changed: use the published split\n'
        '        ple_bytes = int(PLE_TABLE_GB * 1e9)\n'
        '    nonple_mib = max(0.0, (total_bytes - ple_bytes) / 1048576)\n'
        '    # token_embd.weight is deliberately CPU-resident in llama.cpp; PLE is lazy on SSD.\n'
        '    # The NextN/MTP block is skipped when MTP is off and loaded when it is on, so it is stored\n'
        '    # separately (mtp_mib) and Cell 2 adds it only while MTP speculative decoding is enabled.\n'
        '    mtp_mib = mtp_bytes / 1048576\n'
        '    gpu_mib = max(0.0, (total_bytes - ple_bytes - tok_bytes - mtp_bytes) / 1048576)\n'
        '    if gpu_mib <= 0:\n'
        '        gpu_mib = QUANTS[QUANT][1] * 1e9 / 1048576\n'
        '    if nonple_mib <= 0:\n'
        '        nonple_mib = QUANTS[QUANT][1] * 1e9 / 1048576\n'
        '    ple_gb = ple_bytes / 1e9\n\n'
        '    cfg = {"model": parts[0], "parts": parts, "quant": QUANT, "bin": BIN_PATH,\n'
        '           "repo": REPO_ID, "cloudflared": CF_PATH, "tag": LLAMA_TAG, "ui_tag": LLAMA_TAG,\n'
        '           "webui_src": WEBUI_SRC, "mmproj": mmproj_path,\n'
        '           "ld_library_path": LD_LIBRARY_PATH,\n'
        '           "nonple_mib": nonple_mib, "gpu_mib": gpu_mib, "mtp_mib": mtp_mib, "ple_gb": ple_gb,\n'
        '           "total_gb": total_bytes / 1e9}')
    src = rep(src,
        '    print(f"✅ GPU weights: {gpu_mib/1024:.1f} GiB on the T4 (token embedding stays in RAM; "\n'
        '          f"the {ple_gb:.1f} GB PLE table stays on SSD, read lazily)")',
        '    print(f"✅ GPU weights: {gpu_mib/1024:.1f} GiB trunk + {mtp_mib:.0f} MiB MTP head when MTP is on "\n'
        '          f"(token embedding stays in RAM; the {ple_gb:.1f} GB PLE table stays on SSD, read lazily)")')
    for stale in ("qwen4_config.json", "qwen4_cache", "qwen4_build_stamp"):
        if stale in src:
            raise SystemExit(f"stale cell1 token: {stale}")
    return src


def patch_cell2(src):
    src = rep(src,
        '    MTP_MIB=500,                                     # NextN head weights (~0.49 GB) + its small cache',
        '    MTP_MIB=500,                                     # NextN head working space when MTP is on (its weights are measured separately in mtp_mib)')
    src = rep(src, '    CONFIG="/content/qwen4_config.json",',
              '    CONFIG="/content/qwen4_ora_config.json",')
    src = rep(src,
        'if QUANT not in ("2.6bpw", "3.5bpw") or "Ora-" not in os.path.basename(MODEL_PATH):\n'
        '    raise RuntimeError(f"This config belongs to another notebook (quant={QUANT!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook\'s Cell 1 first.")',
        'if cfg.get("repo") != "oracomputing/Qwen4-35B-A3B-Ora-GGUF" or QUANT not in ("2.6bpw", "3.5bpw") or "Ora-" not in os.path.basename(MODEL_PATH):\n'
        '    raise RuntimeError(f"This config belongs to another notebook (repo={cfg.get(\'repo\')!r}, quant={QUANT!r}, model={os.path.basename(MODEL_PATH)!r}). Run this notebook\'s Cell 1 first.")')
    src = rep(src,
        'for _p in (BIN, MODEL_PATH):\n'
        '    if not os.path.exists(_p):\n'
        '        raise RuntimeError(f"Missing {_p}. Run Cell 1 again.")',
        'for _p in dict.fromkeys([BIN, MODEL_PATH] + list(cfg.get("parts") or [])):\n'
        '    if not os.path.exists(_p):\n'
        '        raise RuntimeError(f"Missing {_p}. Run Cell 1 again.")')
    src = rep(src,
        'MTP_ON = bool(globals().get("MTP", True))\n'
        '# The NextN/MTP layer is a full-attention block with its own small cache; it is added to the\n'
        '# planner\'s dimensions inside launch_best_once(), where MTP can still be turned off by a fallback.\n'
        'MODEL_MIB = float(cfg.get("gpu_mib") or cfg.get("nonple_mib") or (os.path.getsize(MODEL_PATH) / MiB))',
        'MTP_ON = bool(globals().get("MTP", True))\n'
        '# The NextN/MTP layer is a full-attention block with its own small cache; it is added to the\n'
        '# planner\'s dimensions inside launch_best_once(), where MTP can still be turned off by a fallback.\n'
        'TRUNK_MIB = float(cfg.get("gpu_mib") or cfg.get("nonple_mib") or (os.path.getsize(MODEL_PATH) / MiB))   # PLE table stays on SSD\n'
        'MTP_MIB = float(cfg.get("mtp_mib") or 0)        # NextN/MTP head weights (loaded only while MTP is on)\n'
        'def model_mib():\n'
        '    """GPU-resident weights: trunk + the MTP head only while MTP speculative decoding is on."""\n'
        '    return TRUNK_MIB + (MTP_MIB if MTP_ON else 0.0)')
    src = rep(src,
        '        MODEL_MIB, avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,',
        '        model_mib(), avail, PROFILE["CTX_LADDER"], target, KV_PREF, dims,')
    src = rep(src, '    floor = MODEL_MIB + overhead + PLAN_FREE_MIB + kv_mib(PROFILE["CTX_LADDER"][-1], good[-1] if good else "f16", *dims)',
              '    floor = model_mib() + overhead + PLAN_FREE_MIB + kv_mib(PROFILE["CTX_LADDER"][-1], good[-1] if good else "f16", *dims)')
    src = rep(src,
        'f"The GPU-resident part of this model ({MODEL_MIB/1024:.1f} GiB, PLE excluded) is too large for the {avail/1024:.1f} GiB GPU: even a "',
        'f"The GPU-resident part of this model ({model_mib()/1024:.1f} GiB, PLE excluded) is too large for the {avail/1024:.1f} GiB GPU: even a "')
    src = rep(src, '            _need = MODEL_MIB + kv_mib(_probe_ctx, _top_kv, *dims) + overhead + PLAN_FREE_MIB',
              '            _need = model_mib() + kv_mib(_probe_ctx, _top_kv, *dims) + overhead + PLAN_FREE_MIB')
    src = rep(src, '    print(f"   plan: up to {upper:,} tokens, model {MODEL_MIB/1024:.1f} GiB + chat memory + {overhead} MiB working space"',
              '    print(f"   plan: up to {upper:,} tokens, model {model_mib()/1024:.1f} GiB + chat memory + {overhead} MiB working space"')
    src = rep(src, '    print(f"   vision: {vision_txt}  |  MTP: {mtp_txt}  |  GPU weights: {MODEL_MIB/1024:.1f} GiB")',
              '    print(f"   vision: {vision_txt}  |  MTP: {mtp_txt}  |  GPU weights: {model_mib()/1024:.1f} GiB")')
    # PLE table line with the actual file name
    src = rep(src,
        '    if PLE_GB >= 1:\n'
        '        print(f"   PLE table: {PLE_GB:.1f} GB on SSD, read lazily (mmap); the token embedding stays in system RAM")',
        '    if PLE_GB >= 1:\n'
        '        _ple_file = os.path.basename(cfg["parts"][1]) if len(cfg.get("parts") or []) > 1 else "shard 2"\n'
        '        print(f"   PLE table: {PLE_GB:.1f} GB on SSD ({_ple_file}), read lazily (mmap); the token embedding stays in system RAM")')
    # Muse-style background Cloudflare link (pkill_wait, link dict/thread started before load, join).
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
    # Public-link keep-alive: immediate reconnect when cloudflared is dead, and end-to-end URL
    # health checks while the model is healthy so a stale DNS name gets a fresh tunnel.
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
    src = rep(src,
        '        opt("--spec-draft-n-max", 3)   # depth 3: the single NextN head drafts autoregressively (llama.cpp default; AtomicChat-tested)',
        '        opt("--spec-draft-n-max", 3)   # depth 3: the single NextN head drafts autoregressively (model card value)')
    # Enforce the 3.5bpw warning: on a 16 GB T4 even the 4K text-only floor is pointless; stop
    # with a clear message instead of silently launching a tiny window (or crashing after loading).
    src = rep(src,
        'def launch_best(target):\n'
        '    """Fit with vision on GPU first, then vision on CPU, then text-only, and only then drop MTP."""\n'
        '    global VISION_STATE, MTP_ON\n'
        '    while True:',
        'def launch_best(target):\n'
        '    """Fit with vision on GPU first, then vision on CPU, then text-only, and only then drop MTP."""\n'
        '    global VISION_STATE, MTP_ON\n'
        '    if QUANT.startswith("3.5"):\n'
        '        _used0, _total = gpu_mem()\n'
        '        if _total and _total < 20000:\n'
        '            raise RuntimeError(\n'
        '                f"3.5bpw is for 24 GB+ GPUs: its ~14.0 GB of GPU weights leave no useful context on this "\n'
        '                f"{_total/1024:.1f} GiB GPU. In Cell 1 pick 2.6bpw (or leave AUTO_FIT on), run Cell 1 again, then this cell.")\n'
        '    while True:')
    for stale in ("MODEL_MIB", "qwen4_config.json"):
        if stale in src:
            raise SystemExit(f"stale cell2 token: {stale}")
    return src


def main():
    nb = json.load(open(SRC))
    cells = nb["cells"]
    assert len(cells) == 4, len(cells)
    c0, c1, c2, c3 = [("".join(c["source"])) for c in cells]
    n1 = patch_cell1(c1)
    n2 = patch_cell2(c2)

    # ---------------------------------------------------------------- markdown 0
    c0 = rep(c0,
        '- **Fast start** — the official prebuilt CUDA 12.8 binary (no 20-minute compile), parallel shard download, `--no-warmup`, and the PLE table never copied into RAM.',
        '- **Fast start** — the official prebuilt CUDA 12.8 binary (no 20-minute compile), parallel shard download through `hf_xet` (adaptive parallel chunks), `--no-warmup`, and the PLE table never copied into RAM.')
    c0 = rep(c0,
        '- **Cloudflare quick tunnel** — a public `https://….trycloudflare.com` URL, no account, with automatic reconnect.',
        '- **Cloudflare quick tunnel** — a public `https://….trycloudflare.com` URL, no account, with automatic reconnect. The tunnel opens in the background while the model loads, so the link is ready with the model.')
    c0 = rep(c0,
        '| **2.6 bpw (default)** | **23.4 GB** (11.87 GB weights + 11.52 GB table) | 97.9% of the original model\'s accuracy | ✅ **Recommended.** Vision + MTP + **~98K context** on a clean stock T4 (163,840 with vision on the CPU or text-only; the planner prints the window it actually fit) |',
        '| **2.6 bpw (default)** | **23.4 GB** (11.87 GB weights + 11.52 GB table) | 97.9% of the original model\'s accuracy | ✅ **Recommended.** Vision + MTP + **~98K context** on a clean stock T4 (163,840 with vision on the CPU or text-only with MTP; up to 262,144 text-only without MTP; the planner prints the window it actually fit) |')
    c0 = rep(c0,
        'On a clean stock free T4 that is **98,304 tokens** with vision and MTP on; it rises to **163,840** with vision on the CPU, or text-only with MTP (**229,376** text-only without MTP).',
        'On a clean stock free T4 that is **98,304 tokens** with vision and MTP on; it rises to **163,840** with vision on the CPU, or text-only with MTP, and up to **262,144** text-only without MTP. The model card\'s own T4 measurement is **224K** text-only without MTP.')
    c0 = rep(c0,
        'It downloads llama.cpp b13045, the two GGUF shards, the vision encoder, cloudflared, the chat UI and the web-tool dependencies in parallel.',
        'It downloads llama.cpp b13045, the two GGUF shards, the vision encoder, cloudflared, the chat UI and the web-tool dependencies in parallel through `hf_xet`.')

    # ---------------------------------------------------------------- markdown 3
    c3 = rep(c3,
        'The two shards, the 0.9 GB vision encoder, the binary and the tools download in parallel, so the critical path is the Hugging Face CDN. Re-run Cell 1 after a disconnect: `hf_hub_download` resumes completed files.',
        'The two shards, the 0.9 GB vision encoder, the binary and the tools download in parallel through `hf_xet` (adaptive parallel chunks), so the critical path is the Hugging Face CDN. Re-run Cell 1 after a disconnect: `hf_hub_download` resumes completed files.')
    c3 = rep(c3,
        'Cloudflare quick tunnels are best-effort. The in-notebook chat always works through Colab\'s private proxy. Wait 30 s and refresh; the keep-alive loop reconnects a dropped tunnel and prints the new address.',
        'Cloudflare quick tunnels are best-effort. The tunnel opens in the background while the model loads, so the link is ready with the model; wait 30 s and refresh if it says it can\'t be reached. The in-notebook chat always works through Colab\'s private proxy. The keep-alive loop reconnects a dropped tunnel and prints the new address.')
    c3 = rep(c3,
        'The model card\'s T4 measurement is **224K tokens, text-only, without MTP**. Vision (0.9 GB) and MTP (0.49 GB) each take VRAM away from the KV cache, so the default combination lands at **98,304** on a clean stock T4 (163,840 if you move vision to the CPU or go text-only with MTP; 229,376 text-only without MTP).',
        'The model card\'s T4 measurement is **224K tokens, text-only, without MTP**. Vision (0.9 GB) and MTP (0.49 GB) each take VRAM away from the KV cache, so the default combination lands at **98,304** on a clean stock T4 (163,840 if you move vision to the CPU or go text-only with MTP; 229,376–262,144 text-only without MTP, depending on free VRAM).')
    c3 = rep(c3,
        'Then re-run Cell 1. **Keep `/content/models`** to avoid re-downloading 23 GB.',
        'Then re-run Cell 1. **Keep `/content/models`** to avoid re-downloading 23 GB. To force only the source-build stamp to be rebuilt: `!rm -f /content/llama.cpp/build/qwen4_ora_build_stamp.txt`.')

    cells[0]["source"] = c0.splitlines(keepends=True)
    cells[1]["source"] = n1.splitlines(keepends=True)
    cells[2]["source"] = n2.splitlines(keepends=True)
    cells[3]["source"] = c3.splitlines(keepends=True)
    nb.setdefault("metadata", {}).setdefault("colab", {})["name"] = os.path.basename(OUT)
    nb["metadata"]["colab"]["gpuType"] = "T4"
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", OUT)
    print("cell lengths:", [len("".join(c["source"])) for c in cells])


if __name__ == "__main__":
    main()
