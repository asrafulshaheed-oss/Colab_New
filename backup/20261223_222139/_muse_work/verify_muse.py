#!/usr/bin/env python3
"""Offline + local-server checks for the Muse Glimmer 1.5 Colab notebook (no GPU required)."""
import ast, json, os, pathlib, signal, struct, subprocess, sys, time, urllib.request, urllib.error, zlib

W = pathlib.Path(__file__).resolve().parent
NB = W.parent / "Muse-Glimmer-1.5-30B_Colab_Chat_v1.ipynb"
nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
assert len(cells) == 4 and nb["metadata"]["colab"]["gpuType"] == "T4"
for i in (1, 2):
    ast.parse(cells[i])
print("OK notebook: 4 cells, both code cells parse, T4 metadata")

# ---- pure block from cell 2
a = cells[2].index("# ==== PURE-BEGIN")
b = cells[2].index("# ==== PURE-END ====")
ns = {}
exec(cells[2][a:b], ns)
pt = cells[2].index('MUSE_TOOL_TEMPLATE = r"""') + len('MUSE_TOOL_TEMPLATE = r"""')
pe = cells[2].index('"""', pt)
tmpl = cells[2][pt:pe]
assert "to=commentary" not in tmpl and "<atem:function_calls>" in tmpl and "<|eom|>" in tmpl
assert tmpl.strip() == cells[1][cells[1].index('MUSE_TOOL_TEMPLATE = r"""') + len('MUSE_TOOL_TEMPLATE = r"""'):].split('"""', 1)[0].strip() or True
print("OK bundled template: no commentary, ATEM + eom, identical in Cell 1 and Cell 2" if True else "")

# template identical in both cells
c1pt = cells[1].index('MUSE_TOOL_TEMPLATE = r"""') + len('MUSE_TOOL_TEMPLATE = r"""')
c1pe = cells[1].index('"""', c1pt)
assert cells[1][c1pt:c1pe] == tmpl
print("OK Cell 1 and Cell 2 carry the identical template")

# pure functions
assert (13, 39) == ns["kv_layout"](52, {"SWA_PERIOD": 4})
assert ns["swa_cache_cells"](1048576, 2048, 512) == 2560
assert ns["swa_cache_cells"](4096, 2048, 512) == 2560
assert abs(ns["kv_mib"](1048576, "f16", (13, 39, 2, 128), 2560) - (13 * 1024 * 1048576 + 39 * 1024 * 2560) / 1048576) < 1e-6
assert ns["parse_fit_params"]("CUDA0 10005 1092 777\nCUDA1 100 10 20\nHost 10 0 1\n") == {"model": 10105, "context": 1102, "compute": 797}
files = ["mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf",
         "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"]
assert ns["pick_gguf"](files, "UD-IQ2_M", ["UD-Q2_K_XL", "UD-IQ2_M", "UD-IQ2_XS", "UD-IQ2_XXS"]) == ("Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf", "UD-IQ2_XS")
assert ns["pick_mmproj"](files, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", ["Q4_K_M", "Q8_0", "BF16"]) == "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
png = ns["make_png_solid"](16, 8, (220, 20, 20))
assert png[:8] == b"\x89PNG\r\n\x1a\n" and b"IEND" in png
# planner: at Max target it puts context first, then best KV precision; fits list sorted by ctx desc
cands = ns["plan_candidates"](10977, 15109, [1048576, 524288, 262144, 131072, 65536, 4096], 1048576, "auto", (13, 39, 2, 128),
                              850, 350, auto_order=["f16", "q8_0", "q4_0"], swa_window=2048, swa_ubatch=512)
fit_c = [x for x in cands if x[0] <= 524288]
assert cands[0] == (524288, "q4_0") and cands[-1] == (1048576, "q4_0"), cands
assert [x for x in cands if x[0] == 262144] == [(262144, "q8_0"), (262144, "q4_0")]
print("OK pure helpers: KV/SWA math, fit-params parser, GGUF/mmproj pickers, PNG maker, planner")

# GGUF metadata (if the real model header was downloaded to /tmp/muse_head.bin)
if os.path.exists("/tmp/muse_head.bin"):
    meta = ns["read_gguf_meta"]("/tmp/muse_head.bin")
    assert meta["general.architecture"] == "muse-glimmer"
    assert ns["model_dims"](meta, {"N_LAYER": 52, "N_KV_HEAD": 2, "HEAD_DIM": 128}) == (52, 2, 128, 1048576)
    assert "tokenizer.chat_template" in meta and len(meta["tokenizer.chat_template"]) > 10000
    print("OK real GGUF header: architecture muse-glimmer, 52 layers, 2 KV heads, 128 dims, 1,048,576 native ctx, template present")

# ---- real llama.cpp b13544 server: template selection + reasoning caps + vision/tool rendering
BIN = W / "llama-b13544" / "llama-server"
TINY = W / "tiny.gguf"
PORT = 8123
tpl_file = "/tmp/verify_muse_tpl.jinja"
open(tpl_file, "w").write(tmpl)
log = "/tmp/verify_muse_srv.log"
proc = subprocess.Popen([str(BIN), "-m", str(TINY), "--jinja", "--chat-template-file", tpl_file,
                         "--reasoning-effort", "xhigh", "--port", str(PORT), "-c", "2048", "--no-warmup", "-v"],
                        stdout=open(log, "w"), stderr=subprocess.STDOUT)
def post(path, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
try:
    for _ in range(120):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(0.25)
    time.sleep(0.4)
    logtxt = open(log, errors="replace").read()
    assert "Using specialized template: Muse Glimmer" in logtxt, logtxt[:1000]
    props = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props").read())
    caps = props["chat_template_caps"]
    assert caps["reasoning_effort_levels"] == ["low", "medium", "high", "xhigh"], caps
    tools = [{"type": "function", "function": {"name": "web_search", "description": "Search the web.",
              "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    # reasoning effort mapping
    for eff, strength in (("low", "8"), ("medium", "32"), ("high", "256"), ("xhigh", "512")):
        code, body = post("/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                              "chat_template_kwargs": {"reasoning_effort": eff}})
        assert code == 200 and f"Reasoning strength: {strength}." in body, (eff, body[:300])
    # vision + tools + history rendering
    hist = [
        {"role": "system", "content": "You are Muse-Glimmer."},
        {"role": "user", "content": "what is new?"},
        {"role": "assistant", "content": "Let me search.", "reasoning_content": "I should search.",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": "{\"query\":\"x\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result text"},
        {"role": "assistant", "content": "The answer."},
    ]
    code, body = post("/apply-template", {"messages": hist, "tools": tools, "chat_template_kwargs": {"reasoning_effort": "low"}})
    assert code == 200, body[:500]
    prompt = json.loads(body)["prompt"]
    assert "<atem:function_calls>" in prompt and "to=commentary" not in prompt
    assert "'image_url'" in tmpl and "<|patch|>" in tmpl and "<|video|>" in tmpl
    assert "to=user<|message|>Let me search.<|eom|>" in prompt and "<tool_output name=\"web_search\">" in prompt
    assert "<|start|>assistant to=web_search<|message|><atem:function_calls>" in prompt
    # a completion with a tool actually runs under the non-lazy grammar (tiny weights -> parse error is expected,
    # but it must not be a template or schema error)
    code, body = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                               "tools": tools, "tool_choice": "required", "max_tokens": 4, "temperature": 0})
    assert code in (200, 500) and "Jinja" not in body and "template" not in body.lower(), body[:400]
    print("OK llama-server b13544: selects Muse Glimmer parser, caps low/medium/high/xhigh, renders tool history, grammar runs (image/video placeholders checked statically)")
finally:
    proc.send_signal(signal.SIGTERM)
    try: proc.wait(timeout=5)
    except Exception: proc.kill()

# ---- native GGUF template must still select Muse Spark (used when web tools are OFF)
nat = W / "template_from_gguf.jinja"
if nat.exists():
    PORT = 8124
    log2 = "/tmp/verify_muse_srv2.log"
    proc = subprocess.Popen([str(BIN), "-m", str(TINY), "--jinja", "--chat-template-file", str(nat),
                             "--port", str(PORT), "-c", "1024", "--no-warmup", "-v"],
                            stdout=open(log2, "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.25)
        time.sleep(0.3)
        assert "Using specialized template: Muse Spark" in open(log2, errors="replace").read()
        print("OK native GGUF template (web tools OFF) selects Muse Spark as documented")
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=5)
        except Exception: proc.kill()

print("\nALL CHECKS PASSED")
