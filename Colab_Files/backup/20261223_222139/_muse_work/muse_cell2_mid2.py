# ---------------- model server ----------------
OPTIONAL_FLAGS = {"--fit", "--cache-ram", "--keep", "--sse-ping-interval", "--cors-origins", "--repeat-penalty",
                  "--min-p", "--reasoning-effort", "--context-shift", "--chat-template-file", "--ui-config",
                  "--presence-penalty", "--rope-scaling", "--rope-scale", "--yarn-orig-ctx", "--top-k",
                  "--top-p", "--temp", "--image-max-tokens"}
DROPPED = set()          # optional flags this llama.cpp build rejected (learned at runtime)
TEMPLATE_OK = [True]

def pkill(name):
    subprocess.run(["pkill", "-x", name], stderr=subprocess.DEVNULL)

def pkill_wait(name, timeout=5.0):
    """Stop leftover processes and continue the moment they are gone (no fixed sleep)."""
    pkill(name)
    t = time.time()
    while time.time() - t < timeout:
        if subprocess.run(["pgrep", "-x", name], capture_output=True).returncode != 0:
            return
        time.sleep(0.1)

def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()

def server_command(ctx, kv):
    ui_config = json.dumps({"systemMessage": SYSTEM_MSG, "agenticMaxTurns": 100, "max_tokens": MAX_TOKENS,
                            "showThoughtInProgress": True})
    cmd = [BIN, "-m", MODEL_PATH, "--host", "127.0.0.1", "--port", str(PORT), "--alias", ALIAS,
           "-ngl", "99", "-c", str(ctx), "--parallel", "1", "-fa", "on", "-ctk", kv, "-ctv", kv, "--jinja"]
    def opt(flag, *vals):
        if flag not in DROPPED:
            cmd.extend([flag] + [str(v) for v in vals])
    opt("--fit", "off")
    opt("--cache-ram", 2048)
    if PROFILE.get("CONTEXT_SHIFT", False):       # hybrid SWA models: disabled
        opt("--context-shift")
        opt("--keep", KEEP_TOKENS)
    opt("--sse-ping-interval", 10)
    opt("--cors-origins", "*")                  # MCP tools default CORS to localhost-only; the tunnel/iframe origins differ
    if USE_TEMPLATE_FILE and TEMPLATE_OK[0]:
        opt("--chat-template-file", TEMPLATE_FILE)
    opt("--ui-config", ui_config)
    opt("--temp", TEMP); opt("--top-p", TOP_P); opt("--top-k", TOP_K); opt("--min-p", MIN_P)
    opt("--repeat-penalty", REPEAT_PENALTY)
    if PRESENCE_PENALTY > 0:
        opt("--presence-penalty", PRESENCE_PENALTY)
    opt("--reasoning-effort", REASONING_EFFORT)
    y = yarn_args(ctx, PROFILE["YARN_BASE"])
    for i in range(0, len(y), 2):
        opt(y[i], y[i + 1])
    if VISION_STATE != "off":
        cmd += ["--mmproj", MMPROJ]
        if VISION_STATE == "cpu":
            cmd += ["--no-mmproj-offload"]
        opt("--image-max-tokens", IMAGE_MAX_TOKENS)
    if WEB_BACKEND != "off":
        cmd += ["--mcp-servers-config", MCP_CONFIG]
    cmd += ["--path", WEBUI_DIR]
    return cmd

def start_server(ctx, kv):
    if WEB_BACKEND != "off":
        write_mcp_config(ctx)
    return subprocess.Popen(server_command(ctx, kv), stdout=open(LOG, "w"), stderr=subprocess.STDOUT)

def wait_ready(proc, timeout=600):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        try:
            if LOCAL.get(f"http://127.0.0.1:{PORT}/health", timeout=3).status_code == 200:
                time.sleep(0.5)
                return proc.poll() is None
        except requests.RequestException:
            pass
        time.sleep(0.5)          # poll twice a second: the model is ready the moment /health answers
    return False

def log_text():
    try:
        return open(LOG, errors="replace").read()
    except OSError:
        return ""

def unknown_flag():
    for line in log_text().splitlines():
        l = line.lower()
        if "invalid argument" in l or "error while handling argument" in l or "unknown argument" in l:
            m = re.search(r"(--?[a-z][a-z0-9-]*)", line)
            if m:
                return m.group(1)
    return ""

def fail_reason():
    log = log_text().lower()
    if any(s in log for s in ("out of memory", "cudamalloc failed", "failed to allocate", "unable to allocate",
                              "cuda error: out of memory", "alloc failed")):
        return "out of memory"
    if "unknown model architecture" in log:
        return "model architecture not supported by this llama.cpp build"
    if "couldn't bind" in log or "address already in use" in log:
        return "port busy"
    if unknown_flag():
        return "bad argument: " + unknown_flag()
    for line in log.splitlines():
        if "template" in line and any(w in line for w in ("error", "failed", "exception", "invalid", "unable")):
            return "chat template error"
    for line in log.splitlines():
        if any(w in line for w in ("mmproj", "clip_", "clip:", "mtmd")) and any(w in line for w in ("error", "failed", "unable", "cannot")):
            return "vision (mmproj) error"
    if "flash" in log and ("not supported" in log or "requires" in log):
        return "flash-attention / KV-quantization problem"
    if "failed to load model" in log or "error loading model" in log:
        return "model failed to load"
    if "no space left on device" in log:
        return "out of memory"
    return "see log"

def fully_on_gpu():
    m = re.search(r"offloaded (\d+)/(\d+) layers to gpu", log_text().lower())
    return m is None or m.group(1) == m.group(2)

def mem_label(kv):
    return {"q8_0": "8-bit chat memory", "q4_0": "4-bit chat memory"}.get(kv, "16-bit chat memory")

def vision_gpu_mib():
    """GPU memory used by the vision encoder when offloaded: weights (mmproj file size) + compute buffer."""
    if VISION_STATE != "gpu" or not MMPROJ or not os.path.exists(MMPROJ):
        return 0.0
    return os.path.getsize(MMPROJ) / MiB + PROFILE.get("VISION_COMPUTE_MIB", 0)

FIT_INFO = None
def probe_fit_params(ctx, kv="f16"):
    """Measure the text model's GPU model/context/compute memory with the prebuilt's llama-fit-params
    (metadata-only: it does not allocate the model weights). Returns (model_mib, context_mib, compute_mib) or None."""
    fit_bin = os.path.join(os.path.dirname(BIN), "llama-fit-params")
    if not os.path.exists(fit_bin):
        return None
    cmd = [fit_bin, "-m", MODEL_PATH, "-c", str(int(ctx)), "-ngl", "99", "-np", "1",
           "-b", "2048", "-ub", str(int(PROFILE.get("SWA_UBATCH", 512))),
           "-ctk", kv, "-ctv", kv, "-fa", "on", "--fit-print", "on"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return None
        vals = parse_fit_params((p.stdout or "") + "\n" + (p.stderr or ""))
        if vals:
            return vals["model"], vals["context"], vals["compute"]
    except Exception:                           # noqa: BLE001
        pass
    return None

def try_launch(ctx, kv):
    """Start the server for one (context, kv) choice, repairing recoverable start-up problems on the way."""
    global PORT, VISION_STATE
    for _ in range(8):
        proc = start_server(ctx, kv)
        if wait_ready(proc):
            return proc, ""
        reason = fail_reason()
        stop(proc)
        if reason.startswith("bad argument"):
            flag = reason.split(": ", 1)[1]
            if flag in OPTIONAL_FLAGS and flag not in DROPPED:
                DROPPED.add(flag)
                print(f"\n   (this llama.cpp build does not know {flag} - continuing without it) ", end="", flush=True)
                continue
        if reason == "port busy":
            PORT = free_port(PORT + 1)
            print(f"\n   (port was busy, switching to {PORT}) ", end="", flush=True)
            continue
        if reason == "vision (mmproj) error" and VISION_STATE != "off":
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print(f"\n   (the image encoder failed - continuing with {'the encoder on the CPU' if VISION_STATE == 'cpu' else 'vision OFF, text only'}) ", end="", flush=True)
            continue
        if reason == "chat template error" and USE_TEMPLATE_FILE and TEMPLATE_OK[0]:
            TEMPLATE_OK[0] = False
            print("\n   (the bundled chat template was rejected - using the model's own template) ", end="", flush=True)
            continue
        return None, reason
    return None, "too many start-up retries"

def launch_best(target):
    """launch_best_once(), but if nothing fits with the image encoder on the GPU, move it to the CPU / drop it."""
    global VISION_STATE
    while True:
        try:
            return launch_best_once(target)
        except RuntimeError:
            if VISION_STATE == "off":
                raise
            VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
            print("   Nothing fit with the image encoder on the GPU - trying again with " +
                  ("the encoder on the CPU." if VISION_STATE == "cpu" else "vision OFF (text only)."))

def launch_best_once(target):
    global FIT_INFO
    used0, total = gpu_mem()
    # Subtract at most 1 GiB of "already used" memory: right after a crash the old process may still show up in
    # nvidia-smi for a moment. If something really does hog the GPU, the load fails and the next step is tried.
    avail = (total - min(used0 or 0, 1024)) if total else 15000
    probe_ctx = max(PROFILE["CTX_LADDER"][-1], min(int(target or 0), PROFILE["CTX_LADDER"][0], 131072))
    if FIT_INFO is None:
        fit = probe_fit_params(probe_ctx, "f16")
        FIT_INFO = fit if fit else ()
        if fit:
            print(f"   measured with llama-fit-params at {probe_ctx:,} tokens: model {fit[0]} MiB, text compute {fit[2]} MiB")
    model_mib = MODEL_MIB
    kv_scale = 1.0
    text_overhead_mib = PROFILE["OVERHEAD_MIB"]
    if FIT_INFO:
        f_model, f_ctx, f_compute = FIT_INFO
        if f_model > 0:
            model_mib = float(f_model)
        pred = kv_mib(probe_ctx, "f16", DIMS, swa_cache_cells(probe_ctx, SWA_WINDOW, SWA_UBATCH))
        if f_ctx > 0 and pred > 0:
            kv_scale = max(0.5, min(2.0, f_ctx / pred))
        text_overhead_mib = f_compute + PROFILE.get("DRIVER_MIB", 0)
    overhead = text_overhead_mib + vision_gpu_mib()
    cands = plan_candidates(model_mib, avail, PROFILE["CTX_LADDER"], target, KV_PREF, DIMS,
                            overhead, MIN_FREE_MIB, auto_order=PROFILE.get("KV_AUTO_ORDER"),
                            swa_window=SWA_WINDOW, swa_ubatch=SWA_UBATCH, kv_scale=kv_scale)
    min_ctx = PROFILE["CTX_LADDER"][-1]
    if not cands:
        cands = [(min_ctx, "q4_0")]
    swa_cells_min = swa_cache_cells(min_ctx, SWA_WINDOW, SWA_UBATCH)
    floor = model_mib + overhead + MIN_FREE_MIB + kv_mib(min_ctx, "q4_0", DIMS, swa_cells_min, kv_scale=kv_scale)
    if total and floor > avail:
        raise RuntimeError(
            f"This model file ({model_mib/1024:.1f} GiB) is too large for the {avail/1024:.1f} GiB GPU: even a "
            f"{min_ctx:,}-token window would not fit. In Cell 1 pick a smaller quant or the Q4_K_M vision encoder, run Cell 1 again, then this cell.")
    print(f"   plan: model {model_mib/1024:.1f} GiB + chat memory ({N_GLOBAL} global + {N_SWA} SWA layers, "
          f"fixed {swa_cache_cells(min_ctx, SWA_WINDOW, SWA_UBATCH):,}-cell SWA cache) + {overhead:.0f} MiB working space"
          f"{' (incl. the image encoder)' if VISION_STATE == 'gpu' else ''} on a {avail/1024:.1f} GiB GPU")
    for ctx, kv in cands[:12]:
        extra = f", YaRN \u00d7{ctx / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and ctx > PROFILE["YARN_BASE"] else ""
        print(f"   trying {ctx:>7,} tokens ({mem_label(kv)}{extra}) ... ", end="", flush=True)
        proc, reason = try_launch(ctx, kv)
        if proc is not None and not fully_on_gpu():
            stop(proc); proc, reason = None, "model did not fully fit on the GPU"
        if proc is not None:
            used, tot = gpu_mem()
            if used is not None and tot - used < MIN_FREE_MIB:
                stop(proc); proc, reason = None, f"fits, but only {tot-used} MiB GPU memory left (unsafe for long chats)"
        if proc is not None:
            print("\u2705")
            return proc, ctx, kv
        print(f"\u274c ({reason})")
        if reason.startswith("bad argument") or reason in ("model failed to load", "chat template error",
                "model architecture not supported by this llama.cpp build", "vision (mmproj) error"):
            break
        time.sleep(3)
    print(log_text()[-3000:])
    raise RuntimeError("Could not start the model - see the log above.")

# ---------------- vision self-test ----------------
def vision_test():
    """Send a tiny solid-red PNG and ask for its colour. -> (server_ok, answer_text_or_error)."""
    import base64
    b64 = base64.b64encode(make_png_solid(128, 128, (220, 20, 20))).decode()
    try:
        r = LOCAL.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": "What is the main colour of this image? Answer with one word."}]}],
            "max_tokens": 512, "temperature": 0, "reasoning_effort": "low"})
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:160]}"
        return True, (r.json()["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:                      # noqa: BLE001
        return False, str(e)[:160]

# ---------------- self tests (non-fatal) ----------------
def smoke_test(ctx):
    base = f"http://127.0.0.1:{PORT}"
    try:
        p = LOCAL.get(base + "/props", timeout=10).json()
        n_ctx = (p.get("default_generation_settings") or {}).get("n_ctx")
        if n_ctx:
            print(f"   server reports a {n_ctx:,}-token window" + ("" if n_ctx >= ctx else f" (asked for {ctx:,})"))
    except Exception as e:                      # noqa: BLE001
        print(f"   (could not read /props: {str(e)[:80]})")
    if WEB_BACKEND != "off":
        try:
            names = [t.get("tool") or t.get("name") for t in LOCAL.get(base + "/tools", timeout=15).json()]
            web = [n for n in names if n and n.startswith("web_")]
            print(("   \u2705 web tools exposed to the model: " + ", ".join(sorted(web))) if web else
                  "   \u26a0\ufe0f the server lists no web_* tools - see /content/llama-server.log")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f could not list tools: {str(e)[:100]}")
    try:
        t0 = time.time()
        r = LOCAL.post(base + "/v1/chat/completions", timeout=240, json={
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 256, "temperature": 0, "reasoning_effort": "low"})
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
            r = LOCAL.post(base + "/v1/chat/completions", timeout=240, json={
                "messages": [{"role": "user", "content": "Find the newest llama.cpp release."}],
                "tools": tools, "tool_choice": "required", "max_tokens": 512, "temperature": 0,
                "reasoning_effort": "low"})
            r.raise_for_status()
            calls = (r.json()["choices"][0]["message"].get("tool_calls") or [])
            print("   \u2705 tool-call parsing works" if calls else
                  "   \u26a0\ufe0f the model answered without a parsed tool call in the self-test (usually still fine in chat)")
        except Exception as e:                  # noqa: BLE001
            print(f"   \u26a0\ufe0f tool-call self-test failed: {str(e)[:200]}")
