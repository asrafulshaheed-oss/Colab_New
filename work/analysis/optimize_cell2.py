"""Apply the approved safe Cell 2 startup optimizations to an extracted cell2 source.

This script only edits the working copies under work/analysis/.  The notebooks are
rebuilt separately, after the optimized source parses and the planner tests pass.
"""
import ast
import re
import sys


def replace_function(src, name, new_text):
    tree = ast.parse(src)
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        raise KeyError(f"function {name} not found")
    lines = src.splitlines(keepends=True)
    start = node.lineno - 1
    end = node.end_lineno
    new_lines = new_text.splitlines(keepends=True)
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] += "\n"
    return "".join(lines[:start]) + "".join(new_lines) + "".join(lines[end:])


def replace_once(src, old, new):
    n = src.count(old)
    if n != 1:
        raise ValueError(f"expected 1 occurrence, found {n}: {old[:100]!r}")
    return src.replace(old, new)


def replace_all(src, old, new, expected):
    n = src.count(old)
    if n != expected:
        raise ValueError(f"expected {expected} occurrences, found {n}: {old[:100]!r}")
    return src.replace(old, new)


READ_GGUF = r'''def read_gguf_meta(path, want_prefixes=("general.", "tokenizer.chat_template"), buf_mb=96):
    """Return {key: value} for the small metadata keys (scalars + strings); big arrays are skipped.
    Pure python, no dependency. Raises ValueError if the file is not a GGUF."""
    with open(path, "rb") as f:
        buf = f.read(buf_mb << 20)
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    ver = struct.unpack_from("<I", buf, 4)[0]
    if ver < 2:
        raise ValueError(f"unsupported GGUF version {ver}")
    n_kv = struct.unpack_from("<Q", buf, 16)[0]
    pos, out = 24, {}

    def rstr(p):
        n = struct.unpack_from("<Q", buf, p)[0]
        return buf[p + 8:p + 8 + n].decode("utf-8", "replace"), p + 8 + n

    def skip(t, p):
        if t in _SCALARS:
            return p + struct.calcsize(_SCALARS[t])
        if t == 8:
            n = struct.unpack_from("<Q", buf, p)[0]
            return p + 8 + n
        if t == 9:
            et, cnt = struct.unpack_from("<IQ", buf, p)
            p += 12
            if et in _SCALARS:
                return p + cnt * struct.calcsize(_SCALARS[et])
            for _ in range(cnt):
                p = skip(et, p)
            return p
        raise ValueError(f"bad GGUF value type {t}")

    for _ in range(n_kv):
        key, pos = rstr(pos)
        t = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        keep = key.startswith(want_prefixes) or key.endswith((".block_count", ".context_length",
               ".head_count_kv", ".head_count", ".embedding_length", ".key_length",
               ".compress_ratios"))
        if keep and t in _SCALARS:
            out[key] = struct.unpack_from(_SCALARS[t], buf, pos)[0]
            pos += struct.calcsize(_SCALARS[t])
        elif keep and t == 8:
            out[key], pos = rstr(pos)
        elif keep and t == 9:
            # The planner only needs to know whether the indexer stores raw|pooled rows.
            # Do not keep the (large) array itself.
            out[key] = True
            pos = skip(t, pos)
        else:
            pos = skip(t, pos)
    return out
'''


KV_PLAN = r'''def kv_mib(ctx, kv, n_layer, n_kv_head, head_dim, indexer_dim=0, indexer_row=1):
    """MiB for the attention KV cache plus the sparse-attention indexer key cache.

    n_layer is the number of full-attention layers. The indexer cache holds one key
    per token per full-attention layer (raw key, or raw|pooled when the model uses
    QSA compression). It is easy to forget and makes the planner optimistic.
    """
    b = KV_BYTES_PER_ELEM[kv]
    main = 2 * n_layer * n_kv_head * head_dim * b * ctx / 1048576
    idx = n_layer * indexer_dim * indexer_row * b * ctx / 1048576
    return main + idx

def plan_candidates(model_mib, total_mib, ladder, target, kv_pref, dims, overhead_mib, min_free_mib, auto_order=None):
    """Ordered (ctx, kv) launch attempts, largest context first.

    At equal context the best KV precision that fits comes first. Only candidates that the
    closed-form memory model predicts will fit are returned; if nothing fits at all, the
    smallest window with the most compact KV is returned as the last-resort attempt.
    The caller bounds how many of these are actually tried.
    """
    kv_order = {"auto": auto_order or ["q8_0", "q4_0"], "f16": ["f16"], "q8_0": ["q8_0"], "q4_0": ["q4_0"]}[kv_pref]
    sizes = [c for c in ladder if c <= target]
    fit = []
    for c in sizes:
        for kv in kv_order:
            need = model_mib + kv_mib(c, kv, *dims) + overhead_mib + min_free_mib
            if need <= total_mib:
                fit.append((c, kv))
    if fit:
        return fit
    # Nothing is predicted to fit: try only the smallest window with the most compact KV.
    # A "maybe it fits" larger window costs a full model load and cannot help after a real OOM.
    return [(min(sizes) if sizes else ladder[-1], kv_order[-1])]
'''


GPU_MEM = r'''def gpu_mem():
    """(used MiB, total MiB) summed over GPUs, or (None, None)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        used = total = 0
        for line in out.strip().splitlines():
            u, t = line.split(",")
            used += int(u); total += int(t)
        return (used, total) if total else (None, None)
    except Exception:
        return None, None

def wait_vram_free(timeout=None, reserve_mib=1024):
    """Wait until the previous server has actually released its VRAM.

    `pkill` + sleep(2) is not enough for a 23 GB model: the old process can still be
    unmapping when the next load starts, which looks like a phantom OOM and costs a
    whole extra load. Poll nvidia-smi instead, with a bounded timeout.
    """
    timeout = VRAM_FREE_TIMEOUT if timeout is None else timeout
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        used, _total = gpu_mem()
        last = used
        if used is None or used <= reserve_mib:
            return True
        time.sleep(0.5)
    if last is not None:
        print(f"   (GPU still shows {last} MiB used after {timeout}s; continuing)")
    return False
'''


ENSURE_WEBUI = r'''def ensure_webui(cfg):
    """Copy the official chat UI (prepared by Cell 1, or downloaded now) and add the Allow-tool-calls switch.

    The copy is cached by UI tag: a rerun in the same Colab session reuses the already
    patched directory instead of deleting and copying it again.
    """
    src = cfg.get("webui_src") or "/content/webui_src"
    dest = "/content/webui"                 # fixed destination: reruns after a failure must recover
    tag = cfg.get("ui_tag") or cfg.get("tag") or ""
    marker = os.path.join(dest, ".qwen4_ui_tag")
    try:
        if tag and os.path.isfile(os.path.join(dest, "index.html")):
            try:
                with open(marker, encoding="utf-8") as f:
                    cached_tag = f.read().strip()
            except OSError:
                cached_tag = ""
            try:
                with open(os.path.join(dest, "index.html"), encoding="utf-8", errors="replace") as f:
                    cached_html = f.read()
            except OSError:
                cached_html = ""
            if cached_tag == tag and TOGGLE_JS in cached_html:
                print("\u2705 Chat UI ready (cached, with the Allow tool calls switch)")
                return dest
        if not os.path.isfile(os.path.join(src, "index.html")):
            tag = tag or cfg.get("tag") or "unknown"
            print(f"\u23f3 Downloading the chat UI ({tag})...")
            r = requests.get(f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-ui.tar.gz", timeout=180)
            r.raise_for_status()
            with open("/content/webui.tar.gz", "wb") as f:
                f.write(r.content)
            extract_ui("/content/webui.tar.gz", src)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(src, dest)
        if patch_webui(os.path.join(dest, "index.html")):
            print("\u2705 Chat UI ready (with the Allow tool calls switch)")
            try:
                with open(marker, "w", encoding="utf-8") as f:
                    f.write(tag)
            except OSError:
                pass
        else:
            print("\u26a0\ufe0f Chat UI ready, but the Allow tool calls switch could not be added (the UI asks per tool call instead).")
        return dest
    except Exception as e:                      # noqa: BLE001
        # Never let a UI download failure cost a 23 GB model load: the API still starts,
        # and the next run of this cell retries the UI download.
        print(f"\u26a0\ufe0f Could not prepare the chat UI ({str(e)[:120]}). "
              "The model API will still start; re-run this cell to retry the UI.")
        return ""
'''


VISION_SMOKE = r'''VISION_FATAL_MARKERS = ("mmproj", "clip", "image encoder", "failed to load image",
                        "image input", "multimodal", "vision encoder", "image processing")

def vision_error_is_fatal(ans):
    """True only for errors that mean the image path itself is broken.

    A transient HTTP 500 or a timeout is not worth stopping a loaded 23 GB model
    and paying for another full load; the first real image will confirm it.
    """
    low = str(ans).lower()
    return any(m in low for m in VISION_FATAL_MARKERS)

def vision_test():
    """Send a tiny solid-red PNG and ask for its colour. -> (server_ok, answer_text_or_error)."""
    import base64
    b64 = base64.b64encode(make_png_solid(128, 128, (220, 20, 20))).decode()
    try:
        r = LOCAL.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=60, json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": "What is the main colour of this image? Answer with one word."}]}],
            "max_tokens": 32, "temperature": 0, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}})
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:160]}"
        return True, (r.json()["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:                      # noqa: BLE001
        return False, str(e)[:160]

# ---------------- self tests (non-fatal) ----------------
def smoke_test(ctx):
    base = f"http://127.0.0.1:{PORT}"
    s = requests.Session()
    s.trust_env = False       # same proxy bypass as LOCAL, but safe to use from this thread
    try:
        p = s.get(base + "/props", timeout=10).json()
        n_ctx = (p.get("default_generation_settings") or {}).get("n_ctx")
        if n_ctx:
            print(f"   server reports a {n_ctx:,}-token window" + ("" if n_ctx >= ctx else f" (asked for {ctx:,})"))
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not read /props: {str(e)[:80]})")
    if WEB_BACKEND != "off":
        try:
            names = [t.get("tool") or t.get("name") for t in s.get(base + "/tools", timeout=15).json()]
            web = [n for n in names if n and n.startswith("web_")]
            print(("   \u2705 web tools exposed to the model: " + ", ".join(sorted(web))) if web else
                  "   \u26a0\ufe0f the server lists no web_* tools - see /content/llama-server.log")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f could not list tools: {str(e)[:100]}")
    if not SMOKE_GENERATIONS:
        # The first real chat message is the generation test. Running two generations here
        # would queue the user's first message behind the self-test (--parallel 1).
        return
    try:
        t0 = time.time()
        r = s.post(base + "/v1/chat/completions", timeout=180, json={
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 24, "temperature": 0, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}})
        r.raise_for_status()
        u = r.json().get("usage", {})
        print(f"   \u2705 generation works ({u.get('completion_tokens', '?')} tokens in {time.time()-t0:.1f} s)")
    except Exception as e:                      # noqa: BLE001
        print(f"   \u26a0\ufe0f test generation failed: {str(e)[:160]}")
        return
    if WEB_BACKEND != "off":
        try:
            tools = [{"type": "function", "function": {"name": "web_search", "description": "search the web",
                      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
            r = s.post(base + "/v1/chat/completions", timeout=180, json={
                "messages": [{"role": "user", "content": "Find the newest llama.cpp release."}],
                "tools": tools, "tool_choice": "required", "max_tokens": 160, "temperature": 0,
                "reasoning_effort": "off",
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}})
            r.raise_for_status()
            calls = (r.json()["choices"][0]["message"].get("tool_calls") or [])
            print("   \u2705 tool-call parsing works" if calls else
                  "   \u26a0\ufe0f the model answered without a parsed tool call in the self-test (usually still fine in chat)")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f tool-call self-test failed: {str(e)[:200]}")
'''


LEARN_FLAGS = r'''def save_flags_cache():
    try:
        with open(FLAGS_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(sorted(DROPPED), f)
    except OSError:
        pass

def remember_dropped(flag):
    DROPPED.add(flag)
    save_flags_cache()

def learn_optional_flags():
    """Drop flags this build does not accept BEFORE the 23 GB load, in one cheap call.

    The result is cached per llama.cpp tag: a rerun in the same Colab session does not
    need to execute `llama-server --help` again.
    """
    try:
        with open(FLAGS_CACHE_FILE, encoding="utf-8") as f:
            cached = json.load(f)
        if isinstance(cached, list):
            DROPPED.update(str(x) for x in cached)
            return
    except (OSError, ValueError):
        pass
    text = ""
    for flags in (["--help"], ["--list-devices"]):
        try:
            p = subprocess.run([BIN] + flags, capture_output=True, text=True, timeout=60)
            out = (p.stdout or "") + (p.stderr or "")
            if "--model" in out and "--parallel" in out:      # a real usage listing, not an error page
                text = out
                break
        except Exception:
            text = ""
    if not text:
        return
    for flag in OPTIONAL_FLAGS:
        if flag not in text:
            DROPPED.add(flag)
    save_flags_cache()
    if DROPPED:
        print(f"   (this build lacks {len(DROPPED)} optional flag(s); continuing without them)")
'''


LAUNCH_CACHE = r'''class StartupLimit(RuntimeError):
    """Raised when Cell 2 has spent its full model-load budget without a usable server."""

# ---------------- launch cache (learn from the last successful load) ----------------
LAUNCH_CACHE_FILE = "/content/qwen4_launch_cache.json"

def load_launch_cache():
    try:
        with open(LAUNCH_CACHE_FILE, encoding="utf-8") as f:
            cached = json.load(f)
        return cached if isinstance(cached, dict) else None
    except (OSError, ValueError):
        return None

def save_launch_cache(ctx, kv, total_mib, overhead_mib):
    try:
        with open(LAUNCH_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "quant": QUANT, "total_mib": int(total_mib or 0),
                       "vision": VISION_STATE, "ctx": int(ctx), "kv": kv,
                       "overhead_mib": int(overhead_mib)}, f)
    except OSError:
        pass

def clear_launch_cache():
    try:
        os.remove(LAUNCH_CACHE_FILE)
    except OSError:
        pass

def launch_best_once(target):
    global STARTUP_LOADS
    wait_vram_free()
    used0, total = gpu_mem()
    # Subtract at most 1 GiB of "already used" memory: right after a crash the old process may still show up in
    # nvidia-smi for a moment. If something really does hog the GPU, the load fails and the next step is tried.
    avail = (total - min(used0 or 0, 1024)) if total else 15000
    overhead = PROFILE["OVERHEAD_MIB"] + (PROFILE.get("VISION_MIB", 0) if VISION_STATE == "gpu" else 0)
    good = [k for k in ("f16", "q8_0", "q4_0") if k not in KV_BAD]
    cached = load_launch_cache()
    cached_pair = None
    plan_overhead = overhead
    if cached and cached.get("quant") == QUANT and cached.get("vision") == VISION_STATE:
        try:
            cached_overhead = max(overhead, int(cached.get("overhead_mib") or 0))
            cctx, ckv = int(cached["ctx"]), str(cached["kv"])
            ctotal = int(cached.get("total_mib") or 0)
        except (KeyError, TypeError, ValueError):
            cached = None
        else:
            # Only trust a measurement from the same GPU size. The context may be a
            # half-window fallback from the previous run, so it need not be in the ladder.
            if not total or abs(ctotal - total) <= 1024:
                plan_overhead = cached_overhead
                if ckv in good and PROFILE["CTX_LADDER"][-1] <= cctx <= target:
                    # It already loaded on this GPU size, so only the post-load safety
                    # margin is required. Using the planning reserve here would let a
                    # noisy measurement reject the configuration that just worked.
                    need = MODEL_MIB + kv_mib(cctx, ckv, *DIMS) + cached_overhead + MIN_FREE_MIB
                    if not total or need <= avail:
                        cached_pair = (cctx, ckv)
    cands = [(c, kv) for c, kv in plan_candidates(
        MODEL_MIB, avail, PROFILE["CTX_LADDER"], target, KV_PREF, DIMS,
        plan_overhead, PLAN_FREE_MIB, auto_order=PROFILE.get("KV_AUTO_ORDER")) if kv in good]
    if not cands:
        cands = [(PROFILE["CTX_LADDER"][-1], good[-1] if good else "f16")]
    # The floor check uses the profile overhead, not the learned one: a single noisy
    # measurement must not make a GPU that can run 4K look unusable.
    floor = MODEL_MIB + overhead + PLAN_FREE_MIB + kv_mib(PROFILE["CTX_LADDER"][-1], good[-1] if good else "f16", *DIMS)
    if total and floor > avail:
        raise RuntimeError(
            f"The GPU-resident part of this model ({MODEL_MIB/1024:.1f} GiB, PLE excluded) is too large for the {avail/1024:.1f} GiB GPU: even a "
            f"{PROFILE['CTX_LADDER'][-1]:,}-token window would not fit. In Cell 1 pick a smaller quant, run Cell 1 again, then this cell. "
            f"On a T4, select AD-IQ2_XXS (AD-IQ2_XS needs about 20 GB of VRAM).")

    def best_kv():
        return next((k for k in ("f16", "q8_0", "q4_0") if k not in KV_BAD), "f16")

    def compact_kv():
        return next((k for k in ("q4_0", "q8_0", "f16") if k not in KV_BAD), "f16")

    # The last known-good configuration is tried first: it is the fastest path on a
    # rerun. Otherwise the planner's best prediction goes first. Fallbacks are
    # geometric: half the window, then the smallest window with the most compact KV.
    first_pair = cached_pair or (cands[0] if cands else (PROFILE["CTX_LADDER"][-1], compact_kv()))
    first_ctx = first_pair[0]
    cached_note = " (last known-good configuration)" if cached_pair else ""
    print(f"   plan: first try {first_ctx:,} tokens{cached_note}, model {MODEL_MIB/1024:.1f} GiB + chat memory + {plan_overhead} MiB working space"
          f"{' (incl. the image encoder)' if VISION_STATE == 'gpu' else ''} on a {avail/1024:.1f} GiB GPU"
          f" ({MAX_STARTUP_LOADS} load attempt(s) at most)")
    ctx, kv = first_pair
    for attempt in range(MAX_STARTUP_LOADS):
        if kv in KV_BAD:                       # a previous attempt proved it unsupported
            kv = best_kv()
        if STARTUP_LOADS >= MAX_STARTUP_LOADS:
            raise StartupLimit(
                f"Stopped after {MAX_STARTUP_LOADS} full model loads without a usable server. "
                "Pick a smaller quant in Cell 1 (on a T4, AD-IQ2_XXS) or a smaller context, then run this cell again.")
        STARTUP_LOADS += 1
        is_cached = (ctx, kv) == cached_pair
        extra = f", YaRN \u00d7{ctx / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and ctx > PROFILE["YARN_BASE"] else ""
        print(f"   trying {ctx:>7,} tokens ({mem_label(kv)}{extra}) ... ", end="", flush=True)
        proc, reason = try_launch(ctx, kv)
        if proc is not None and not fully_on_gpu():
            stop(proc); proc, reason = None, "model did not fully fit on the GPU"
        if proc is not None:
            used, tot = gpu_mem()
            if used is not None and tot and tot - used < MIN_FREE_MIB:
                print(f"\u26a0\ufe0f only {tot-used} MiB free; keeping this load (long chats may hit OOM and restart smaller)")
            else:
                print("\u2705")
            # Learn the real non-model, non-KV overhead for the next run.
            observed = plan_overhead
            if used is not None and tot:
                observed = max(0, tot - used - MODEL_MIB - kv_mib(ctx, kv, *DIMS))
                if abs(observed - overhead) > 256:
                    print(f"   (measured working space: {observed} MiB)")
            save_launch_cache(ctx, kv, tot or 0, observed)
            return proc, ctx, kv
        print(f"\u274c ({reason})")
        if is_cached:
            clear_launch_cache()
        if attempt == MAX_STARTUP_LOADS - 1:
            break
        if reason.startswith("bad argument"):
            break
        if reason in ("kv type unsupported", "flash-attention / KV-quantization problem"):
            order = ["f16", "q8_0", "q4_0"]
            lower = None
            if kv in order:
                lower = next((k for k in order[order.index(kv) + 1:] if k not in KV_BAD), None)
            if lower:
                kv = lower                     # same window, cheaper cache
            else:
                ctx = PROFILE["CTX_LADDER"][-1]
                kv = compact_kv()
        elif reason in STOP_REASONS:
            break
        else:
            if attempt == MAX_STARTUP_LOADS - 2:
                # The next attempt is the last one: go straight to the smallest window.
                ctx = PROFILE["CTX_LADDER"][-1]
                kv = compact_kv()
            else:
                new_ctx = max(PROFILE["CTX_LADDER"][-1], ctx // 2)
                if new_ctx == ctx and kv not in KV_BAD:
                    break                  # already at the smallest window; another load cannot help
                ctx = new_ctx
                if kv in KV_BAD:
                    kv = compact_kv()
        wait_vram_free()
    print(log_text()[-3000:])
    if STARTUP_LOADS >= MAX_STARTUP_LOADS:
        raise StartupLimit(
            f"Stopped after {MAX_STARTUP_LOADS} full model loads without a usable server. "
            "Pick a smaller quant in Cell 1 (on a T4, AD-IQ2_XXS) or a smaller context, then run this cell again.")
    raise RuntimeError("Could not start the model - see the log above.")
'''


LAUNCH_BEST = r'''def launch_best(target):
    """launch_best_once(), but if nothing fits with the image encoder on the GPU, move it to the CPU / drop it."""
    global VISION_STATE
    while True:
        try:
            return launch_best_once(target)
        except StartupLimit:
            raise
        except RuntimeError:
            if VISION_STATE == "off":
                raise
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print("   Nothing fit with the image encoder on the GPU - trying again with " +
                  ("the encoder on the CPU." if VISION_STATE == "cpu" else "vision OFF (text only)."))
'''


CLOUDFLARE = r'''def spawn_cloudflare():
    """Start cloudflared now. The handshake overlaps the model load instead of adding to it."""
    try:
        out = open(TLOG, "w")
        p = subprocess.Popen([CF, "tunnel", "--url", f"http://127.0.0.1:{PORT}",
                              "--protocol", "http2", "--no-autoupdate",
                              "--metrics", f"127.0.0.1:{METRICS_PORT}"],
                             stdout=out, stderr=subprocess.STDOUT)
        out.close()                         # the child keeps its descriptor
        return p
    except Exception as e:                  # missing/broken binary: the inline chat still works
        print(f"\u26a0\ufe0f cloudflared could not start ({str(e)[:120]}) - continuing without a public link.")
        return None

def wait_cloudflare(p, timeout=60):
    """Read the quick-tunnel URL and wait until it answers. `timeout` is only for URL discovery."""
    if p is None:
        return None, None
    url = None
    deadline = time.time() + timeout
    while time.time() < deadline:
        if p.poll() is not None:
            break
        try:
            with open(TLOG, errors="replace") as f:
                found = [u for u in re.findall(r"https://[-a-z0-9]+\.trycloudflare\.com", f.read())
                         if not u.startswith("https://api.")]
        except OSError:
            found = []
        if found:
            url = found[0]
            break
        time.sleep(1)
    if not url:
        stop(p)
        return None, None
    for _ in range(10):   # wait until the link actually answers (max 20 s)
        if p.poll() is not None:
            break
        if tunnel_ready() and url_answers(url):
            return p, url
        time.sleep(2)
    if p.poll() is None and tunnel_ready():
        return p, url          # connected; the edge may just need a few more seconds
    stop(p)
    return None, None

def start_cloudflare():
    pkill("cloudflared")
    time.sleep(1)
    for _ in range(3):
        p = spawn_cloudflare()
        if p is None:
            return None, None
        tunnel, url = wait_cloudflare(p, timeout=60)
        if url:
            return tunnel, url
        time.sleep(3)
    return None, None
'''


MAIN = r'''def main():
    global PORT, METRICS_PORT, SYSTEM_MSG, VISION_STATE, WEBUI_DIR, WEB_BACKEND, SHOW_INLINE, STARTUP_LOADS
    STARTUP_LOADS = 0
    pkill("llama-server")
    pkill("cloudflared")
    wait_vram_free()
    time.sleep(1)                  # let the old quick tunnel release its metrics port
    PORT, METRICS_PORT = free_port(8090), free_port(20241)
    SYSTEM_MSG = build_system_message()
    WEBUI_DIR = ensure_webui(cfg)
    if not WEBUI_DIR:
        SHOW_INLINE = False
        print("\u2139\ufe0f The chat page is unavailable, but the model API is still served at "
              f"http://127.0.0.1:{PORT}/v1 (OpenAI-compatible).")
    server = tunnel = tunnel_proc = None
    try:
        # The tunnel handshake is independent of the 23 GB model load. Start it now and
        # verify it after the server is ready, so its 10-60 s no longer add to startup.
        if LINK_MODE != "off":
            tunnel_proc = spawn_cloudflare()
        try:
            web_env = write_mcp_config(TARGET_CONTEXT) if WEB_BACKEND != "off" else {}
        except OSError as e:
            print(f"\u26a0\ufe0f Web tools off this session (could not write {MCP_CONFIG}: {str(e)[:80]})")
            WEB_BACKEND, web_env = "off", {}
            SYSTEM_MSG = build_system_message()
        if WEB_BACKEND != "off":
            # The search probe is independent of the 23 GB model load. Run it on a daemon
            # thread so its network latency overlaps the load instead of adding to it.
            threading.Thread(target=probe_web, args=(web_env,), daemon=True).start()
        learn_optional_flags()

        print(f"\u23f3 Loading {PROFILE['NAME']} {QUANT} - target: " +
              ("the largest context that fits" if CONTEXT_WINDOW.strip().lower().startswith("max") else f"{TARGET_CONTEXT:,} tokens") + "...")
        print(f"   chat template: {TEMPLATE_NOTE}")
        server, CTX, KV = launch_best(TARGET_CONTEXT)

        used, total = gpu_mem()
        think_txt = ("OFF" if REASONING_KEY == "off" else
                     "xhigh (unlimited)" if REASONING_BUDGET < 0 else
                     f"{REASONING_EFFORT} (up to {REASONING_BUDGET:,} tokens)")
        yarn = f", YaRN \u00d7{CTX / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"] else ""
        print(f"\n\u2705 Model ready  |  model: {QUANT}  |  context: {CTX:,} tokens ({mem_label(KV)}{yarn})  |  reasoning: {think_txt}")
        if PLE_GB >= 1:
            print(f"   PLE table: {PLE_GB:.1f} GB on SSD, read lazily (mmap); the {MODEL_MIB/1024:.1f} GiB above is what lives on the GPU")
        if MODE_NOTE:
            print("   " + MODE_NOTE)
        if "Max" not in CONTEXT_WINDOW and CTX < TARGET_CONTEXT:
            print(f"   \u2139\ufe0f {TARGET_CONTEXT:,} didn't fit in GPU memory; using {CTX:,}.")
        if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"]:
            print(f"   \u2139\ufe0f Above {PROFILE['YARN_BASE']:,} tokens this model uses YaRN extension (quality at the far end of the window is slightly lower). "
                  f"Pick {PROFILE['YARN_BASE']:,} in the form for the best quality.")
        web_txt = "OFF"
        if WEB_BACKEND != "off":
            web_txt = "ON \u00b7 " + WEB_BACKEND + (" + auto-fallback" if AUTO_FALLBACK else "")
        cap_txt = f"  |  one web result is capped at {tool_cap_chars(CTX):,} characters" if WEB_BACKEND != "off" else ""
        print(f"   web search: {web_txt}{cap_txt}  |  GPU memory: {used} / {total} MiB")
        while VISION_STATE != "off":
            print(f"\u23f3 Testing image input (vision on the {'GPU' if VISION_STATE == 'gpu' else 'CPU'})... ", end="", flush=True)
            ok, ans = vision_test()
            if ok:
                print(f"\u2705  the model sees images (test answer: \u201c{ans[:40]}\u201d)" +
                      ("" if "red" in ans.lower() else "  (unexpected answer - check with a real image)"))
                break
            print(f"\u26a0\ufe0f failed ({ans})")
            if server.poll() is None and not vision_error_is_fatal(ans):
                print("   (keeping vision on; a transient error is not worth another full model load. "
                      "If a real image fails, re-run this cell with VISION off.)")
                break
            stop(server)
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print("   Restarting with " + ("the encoder on the CPU (slower image encoding)..." if VISION_STATE == "cpu" else "vision OFF (text only)..."))
            STARTUP_LOADS = 0          # a genuine vision fallback gets its own bounded load budget
            server, CTX, KV = launch_best(TARGET_CONTEXT)
        if globals().get("VISION", False) and VISION_STATE == "off":
            print("   \u2139\ufe0f Running text-only: image attachments will not work this session.")
        print()

        tunnel, public_url = None, None
        try:
            from google.colab import output
            # Colab's private new-tab links (*.prod.colab.dev) return 404 in modern browsers,
            # so only the in-notebook view is shown; use the public link for a full tab.
            if SHOW_INLINE:
                print("\U0001F4AC Chat inside the notebook (private, only you):")
                try:
                    output.serve_kernel_port_as_iframe(PORT, height=850)
                except Exception as e:              # an iframe failure must not take the server down
                    print(f"\u26a0\ufe0f The inline view could not be shown ({str(e)[:100]}). "
                          "Use the public link below, or open the Colab port tab.")
            if LINK_MODE != "off":
                print(f"\u23f3 Opening the public link ({LINK_MODE})...")
                if tunnel_proc is not None:
                    tunnel, public_url = wait_cloudflare(tunnel_proc, timeout=15)
                if not public_url:
                    stop(tunnel_proc)
                    tunnel, public_url = start_cloudflare()
                if public_url:
                    show_link(public_url, "\U0001F30D Public link:")
                    print("   (If it says it can't be reached, wait 30 s and refresh, or open it in an incognito window.)")
                else:
                    print("\u26a0\ufe0f The public link didn't start yet - it keeps retrying below. The chat above works meanwhile.")

            print("\nHow to use: open a link \u2192 type your message. Long text/code (1,000+ lines) is fine: paste it or attach the file.")
            if WEB_BACKEND != "off":
                print("Web search: use the \u201cAllow tool calls: ON / OFF\u201d switch inside the chat box, right after the + button, to control whether searches ask for permission (applies instantly, no reload).")
            print("Keep this cell running. Press \u25a0 (stop) to shut everything down.\n")

            # Non-fatal self-tests run after the chat/link is already usable. Their only effect
            # is printed diagnostics, so they must not delay first token or the public link.
            threading.Thread(target=smoke_test, args=(CTX,), daemon=True).start()

            start, last_report = time.time(), 0
            server_restarts = tunnel_restarts = bad_ticks = bad_health = 0
            while True:
                time.sleep(20)

                # 1) model server: restart on crash (smaller context if it ran out of memory) or if it stops answering
                crashed = server.poll() is not None
                if not crashed:
                    bad_health = 0 if server_healthy() else bad_health + 1
                hung = bad_health >= 6                   # ~2 minutes without a single /health answer
                if crashed or hung:
                    # KeyError: the thread had already died - the handle pointed at a dead process.
                    if server_restarts >= MAX_SERVER_RESTARTS:
                        print("\u274c Model server keeps failing. Last log lines:\n")
                        print(log_text()[-3000:])
                        break
                    server_restarts += 1
                    reason = "hung (no answer for ~2 min)" if hung else fail_reason()
                    stop(server)
                    target = CTX
                    if reason == "out of memory":
                        smaller = [c for c in PROFILE["CTX_LADDER"] if c < CTX]
                        if smaller:
                            target = smaller[0]
                            print(f"\u26a0\ufe0f Ran out of GPU memory at {CTX:,} tokens - restarting with at most {target:,}.")
                    print(f"\u26a0\ufe0f Model server stopped ({reason}) - restarting ({server_restarts}/{MAX_SERVER_RESTARTS})...")
                    try:
                        STARTUP_LOADS = 0          # a runtime restart gets its own bounded startup budget
                        server, CTX, KV = launch_best(target)
                        bad_health = 0
                        print("\u2705 Model server is back. Your chats are kept in your browser; just resend the last message.")
                    except RuntimeError as e:
                        print(f"\u274c {e}")
                        if server_restarts >= MAX_SERVER_RESTARTS:
                            break                # do not print the same fatal error on every tick
                    continue

                # 2) public link
                if LINK_MODE != "off":
                    bad_ticks = 0 if link_alive(tunnel) else bad_ticks + 1
                    if tunnel is None or bad_ticks >= 3:
                        tunnel_restarts += 1
                        print(f"\u26a0\ufe0f Public link dropped - reconnecting (#{tunnel_restarts})...")
                        stop(tunnel)
                        tunnel, new_url = start_cloudflare()
                        bad_ticks = 0
                        if new_url and new_url != public_url:
                            public_url = new_url
                            show_link(public_url, "\U0001F30D NEW public link (the old one no longer works):")
                        elif new_url:
                            print("\u2705 Public link reconnected (same address).")

                # 3) heartbeat every 10 min
                mins = int((time.time() - start) // 60)
                if mins - last_report >= 10:
                    last_report = mins
                    print(f"\u23f1 Up {mins} min | server restarts: {server_restarts} | link restarts: {tunnel_restarts}")
        except KeyboardInterrupt:
            print("Stopping...")
        except Exception as e:                      # e.g. KeyError from a thread killed by a Colab timeout
            print(f"\u26a0\ufe0f The keep-alive loop ended unexpectedly ({type(e).__name__}: {str(e)[:160]}). "
                  "The model server was stopped; run Cell 2 again.")
    except StartupLimit as e:
        print(f"\u274c {e}")
    except KeyboardInterrupt:
        print("Stopping...")
    except Exception as e:
        print(f"\u26a0\ufe0f Cell 2 ended unexpectedly ({type(e).__name__}: {str(e)[:160]}). "
              "The model server was stopped; run Cell 2 again.")
    finally:
        stop(tunnel_proc)
        stop(tunnel)
        stop(server)
        print("Shut down.")
'''


def optimize(src):
    src = replace_once(
        src,
        "MIN_FREE_MIB     = 300         # GPU memory that must stay free after loading, so long chats never crash later\n"
        "PLAN_FREE_MIB    = 512         # what the context planner reserves (extra headroom over the post-load check)\n"
        "MAX_SERVER_RESTARTS = 5\n",
        "MIN_FREE_MIB     = 300         # GPU memory that should stay free after loading (warn below this; do not reload)\n"
        "PLAN_FREE_MIB    = 1024        # what the context planner reserves (matches llama.cpp's own --fit default)\n"
        "MAX_SERVER_RESTARTS = 5\n"
        "MAX_STARTUP_LOADS = 3          # hard cap on full model loads per startup attempt (cached try + fallbacks)\n"
        "STARTUP_LOADS = 0              # reset by main(); counts the full model loads of this attempt\n"
        "VRAM_FREE_TIMEOUT = 30         # seconds to wait for the old server to release its VRAM\n"
        "SMOKE_GENERATIONS = False      # run two real generations after startup? The first chat message is the real test.\n",
    )
    src = replace_once(
        src,
        "    FULL_ATTN_INTERVAL=4,                            # -> 10 attention layers x 2 KV heads x 256 dims = ~20 KiB/token at f16\n",
        "    FULL_ATTN_INTERVAL=4,                            # -> 10 attention layers x 2 KV heads x 256 dims = ~20 KiB/token at f16\n"
        "                                                     #    + 10 indexer key caches x 128 dims = ~2.5 KiB/token at f16\n",
    )
    src = replace_function(src, "read_gguf_meta", READ_GGUF)
    src = replace_function(src, "kv_mib", KV_PLAN.split("\n\ndef plan_candidates", 1)[0] + "\n")
    src = replace_function(src, "plan_candidates", "def plan_candidates" + KV_PLAN.split("\n\ndef plan_candidates", 1)[1])
    src = replace_function(src, "gpu_mem", GPU_MEM)
    src = replace_function(src, "ensure_webui", ENSURE_WEBUI)
    src = replace_function(src, "vision_test", VISION_SMOKE.split("\n\n# ---------------- self tests (non-fatal) ----------------\n", 1)[0] + "\n")
    src = replace_function(src, "smoke_test", VISION_SMOKE.split("\n\n# ---------------- self tests (non-fatal) ----------------\n", 1)[1])
    src = replace_function(src, "learn_optional_flags", LEARN_FLAGS)
    src = replace_function(src, "launch_best_once", LAUNCH_CACHE)
    src = replace_function(src, "launch_best", LAUNCH_BEST)
    src = replace_function(src, "start_cloudflare", CLOUDFLARE)
    src = replace_function(src, "main", MAIN)
    src = replace_once(
        src,
        "BIN, MODEL_PATH, CF, QUANT = cfg[\"bin\"], cfg[\"model\"], cfg[\"cloudflared\"], cfg[\"quant\"]\n",
        "BIN, MODEL_PATH, CF, QUANT = cfg[\"bin\"], cfg[\"model\"], cfg[\"cloudflared\"], cfg[\"quant\"]\n"
        "FLAGS_CACHE_FILE = f\"/content/.qwen4_flags_{cfg.get('tag') or 'unknown'}.json\"\n",
    )
    src = replace_once(
        src,
        "DIMS = (N_LAYER, N_KV_HEAD, HEAD_DIM)\n",
        "_ARCH = META.get(\"general.architecture\", \"\")\n"
        "INDEXER_DIM = int(META.get(f\"{_ARCH}.attention.indexer.key_length\") or 0)\n"
        "# QSA stores raw|pooled keys when the GGUF declares compress_ratios; otherwise one raw key.\n"
        "INDEXER_ROW = 2 if any(k.endswith(\".compress_ratios\") for k in META) else 1\n"
        "DIMS = (N_LAYER, N_KV_HEAD, HEAD_DIM, INDEXER_DIM, INDEXER_ROW)\n",
    )
    # The old PREMIUM_LEVELS ladder is gone: MAX_STARTUP_LOADS is the one hard cap now.
    src = re.sub(r"^PREMIUM_LEVELS = 4[^\n]*\n", "", src, count=1, flags=re.M)
    # Persist every runtime-discovered unsupported flag, not just the pre-flight set.
    src = replace_once(
        src,
        "        DROPPED.add(flag)\n        SERVICE_FALLBACK = True\n",
        "        remember_dropped(flag)\n        SERVICE_FALLBACK = True\n",
    )
    src = replace_once(
        src,
        "                DROPPED.add(flag)\n                print(f\"\\n   (this llama.cpp build does not know {flag} - continuing without it) \"",
        "                remember_dropped(flag)\n                print(f\"\\n   (this llama.cpp build does not know {flag} - continuing without it) \"",
    )
    return src


if __name__ == "__main__":
    path = sys.argv[1]
    out = sys.argv[2]
    with open(path, encoding="utf-8") as f:
        src = f.read()
    new = optimize(src)
    ast.parse(new)
    with open(out, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"wrote {out} ({len(new.splitlines())} lines)")
