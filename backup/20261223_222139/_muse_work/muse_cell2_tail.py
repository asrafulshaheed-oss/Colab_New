# ================= main =================
def main():
    global PORT, METRICS_PORT, SYSTEM_MSG, VISION_STATE
    pkill_wait("llama-server")
    pkill_wait("cloudflared")
    PORT, METRICS_PORT = free_port(8090), free_port(20241)
    SYSTEM_MSG = build_system_message()
    ensure_webui(cfg)
    web_env = write_mcp_config(TARGET_CONTEXT) if WEB_BACKEND != "off" else {}

    # Both jobs are pure network waits: run them while the model loads instead of before/after it.
    def web_probe_job():
        if WEB_BACKEND != "off":
            probe_web(web_env)
    web_probe = threading.Thread(target=web_probe_job, daemon=True)
    web_probe.start()

    link = {}
    def link_job():
        try:
            link["handle"], link["url"] = start_cloudflare()
        except Exception as e:                  # noqa: BLE001
            print(f"\u26a0\ufe0f Public link setup failed: {str(e)[:160]}")
    link_thread = threading.Thread(target=link_job, daemon=True)
    if LINK_MODE != "off":
        link_thread.start()

    print(f"\u23f3 Loading {PROFILE['NAME']} {QUANT} - target: " +
          ("the largest context that fits" if CONTEXT_WINDOW.strip().lower().startswith("max") else f"{TARGET_CONTEXT:,} tokens") + "...")
    print(f"   chat template: {TEMPLATE_NOTE}")
    server, CTX, KV = launch_best(TARGET_CONTEXT)

    used, total = gpu_mem()
    think_txt = f"{REASONING.split()[0]} (reasoning effort: {REASONING_EFFORT}, strength {REASONING_STRENGTH})"
    yarn = f", YaRN \u00d7{CTX / PROFILE['YARN_BASE']:.1f}" if PROFILE["YARN_BASE"] and CTX > PROFILE["YARN_BASE"] else ""
    print(f"\n\u2705 Model ready  |  model: {QUANT}  |  context: {CTX:,} tokens ({mem_label(KV)}{yarn}, hybrid SWA: {N_GLOBAL} global + {N_SWA} local layers)  |  reasoning: {think_txt}")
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
        stop(server)
        VISION_STATE = "cpu" if VISION_STATE == "gpu" else "off"
        print("   Restarting with " + ("the encoder on the CPU (slower image encoding)..." if VISION_STATE == "cpu" else "vision OFF (text only)..."))
        server, CTX, KV = launch_best(TARGET_CONTEXT)
    if globals().get("VISION", False) and VISION_STATE == "off":
        print("   \u2139\ufe0f Running text-only: image/video attachments will not work this session.")
    smoke_test(CTX)
    print()

    tunnel, public_url = None, None
    try:
        from google.colab import output
        # Colab's private new-tab links (*.prod.colab.dev) return 404 in modern browsers,
        # so only the in-notebook view is shown; use the public link for a full tab.
        if SHOW_INLINE:
            print("\U0001F4AC Chat inside the notebook (private, only you):")
            output.serve_kernel_port_as_iframe(PORT, height=850)
        if LINK_MODE != "off":
            if link_thread.is_alive():
                print(f"\u23f3 Waiting for the public link ({LINK_MODE})...")
            link_thread.join()
            tunnel, public_url = link.get("handle"), link.get("url")
            if public_url:
                show_link(public_url, "\U0001F30D Public link:")
                print("   (If it says it can't be reached, wait 30 s and refresh, or open it in an incognito window.)")
            else:
                print("\u26a0\ufe0f The public link didn't start yet - it keeps retrying below. The chat above works meanwhile.")

        print("\nHow to use: open a link \u2192 type your message. Long text/code (1,000+ lines) is fine: paste it or attach the file.")
        print("Images and short videos (MP4/MOV/WebM) can be attached with the + button; the vision encoder handles both.")
        if WEB_BACKEND != "off":
            print("Web search: use the \u201cAllow tool calls: ON / OFF\u201d switch inside the chat box, right after the + button, to control whether searches ask for permission (applies instantly, no reload).")
        print("Reasoning: Muse Glimmer 1.5 has native strengths low/medium/high/xhigh; the UI's Default uses this notebook's picker (xhigh = Max). Its Off option does not disable Muse reasoning - pick Low for shorter thinking.")
        print("Keep this cell running. Press \u25a0 (stop) to shut everything down.\n")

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
                    server, CTX, KV = launch_best(target)
                    bad_health = 0
                    print("\u2705 Model server is back. Your chats are kept in your browser; just resend the last message.")
                except RuntimeError as e:
                    print(f"\u274c {e}")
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
    finally:
        stop(tunnel)
        stop(server)
        print("Shut down.")

if __name__ == "__main__":
    main()
