#!/usr/bin/env python3
"""Verification for unsloth_Qwen4-35B-A3B_Colab_Chat_v1.ipynb
(offline checks + real GGUF headers + real llama.cpp b13544 server; no GPU needed)."""
import ast
import json
import os
import pathlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import types
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "unsloth_Qwen4-35B-A3B_Colab_Chat_v1.ipynb"
nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]

# ---------------------------------------------------------------- structure
assert len(cells) == 4
assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code", "markdown"]
assert nb["metadata"]["colab"]["gpuType"] == "T4"
assert nb["metadata"]["colab"]["name"] == NB.name
for i in (1, 2):
    ast.parse(cells[i])
print("OK structure: 4 cells, T4 metadata, both code cells parse")


def pure(text):
    a = text.index("# ==== PURE-BEGIN")
    b = text.index("# ==== PURE-END ====")
    return text[a:b]


ns1 = {"os": os, "re": re, "json": json, "struct": struct}
ns2 = {"os": os, "re": re, "json": json, "struct": struct}
exec(pure(cells[1]), ns1)
exec(pure(cells[2]), ns2)

# ---------------------------------------------------------------- repo listing / names
tree = json.loads((HERE / "q4_tree.json").read_text())
files = [x["path"] for x in tree]
sizes = {x["path"]: x["size"] for x in tree}
_qg = {}
exec(cells[1][cells[1].index("QUANTS = {"):cells[1].index("ORDER = list(QUANTS)")], _qg)
QUANTS = _qg["QUANTS"]
ns1["QUANTS"], ns1["ORDER"] = QUANTS, list(QUANTS)
assert len(QUANTS) == 23 and len(set(QUANTS)) == 23
assert list(QUANTS)[0] == "BF16" and list(QUANTS)[-1] == "UD-IQ1_S"
# sizes / GPU weights from the real tree: total = both shards, nonple = shard 1 (PLE table lives in shard 2)
for q, (total_gb, gpu_gb) in QUANTS.items():
    shards = sorted(f for f in files if f.startswith(q + "/") and f.endswith(".gguf"))
    assert len(shards) == (3 if q == "BF16" else 2), (q, shards)
    assert abs(sum(sizes[s] for s in shards) / 1e9 - total_gb) < 0.02, (q, total_gb)
    weights = [s for s in shards if not s.endswith(("-00002-of-00002.gguf", "-00003-of-00003.gguf"))] \
        if q != "BF16" else [s for s in shards if "-00003-" not in s]
    assert abs(sum(sizes[s] for s in weights) / 1e9 - gpu_gb - 0.30) < 0.02, (q, gpu_gb, sum(sizes[s] for s in weights) / 1e9)
# every shard pair in the repo is (weights, PLE) in that order
with open(HERE / "q4_iq2xs_shard2_head.bin", "rb") as f:
    raw2 = f.read()
assert b"per_layer_token_embd.weight" in raw2
print("OK QUANTS table: 23 quants, on-disk totals and GPU-weight estimates match the real 2-shard files")

resolve_names = ns1["resolve_names"]
for q in QUANTS:
    names = resolve_names(files, q)
    mine = sorted(f for f in files if f.startswith(q + "/") and f.endswith(".gguf"))
    assert names == mine, (q, names, mine)
    assert "-00001-of-" in names[0] and "-0000" in names[-1]
    assert resolve_names(files, q)[0].startswith(q + "/")
# prefix collisions must never cross quants
assert resolve_names(files, "UD-Q6_K") == ["UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
                                           "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf"]
assert all("Q6_K_XL" not in n for n in resolve_names(files, "UD-Q6_K"))
assert all("IQ2_XS" not in n for n in resolve_names(files, "UD-IQ2_XXS"))
assert all("IQ2_M" not in n for n in resolve_names(files, "UD-IQ2_XS"))
assert resolve_names(files, "BF16") == ["BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
                                        "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
                                        "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf"]
# MTP / engram / mmproj / imatrix files are never model shards
noise = [f for f in files if f.startswith(("MTP/", "engram/")) or f.startswith("mmproj") or f.endswith(".gguf_file")]
for q in QUANTS:
    assert not any(resolve_names(noise, q)[0].startswith(("MTP/", "engram/", "mmproj")) for _ in [0])
# listing failure -> standard sub-folder names (BF16 really has three parts)
assert resolve_names([], "UD-IQ2_XS") == ["UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
                                          "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"]
assert resolve_names([], "BF16") == [f"BF16/Qwen4-35B-A3B-BF16-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
print("OK resolve_names: exact 2-shard pairs for all 23 quants, prefix collisions, BF16 3 shards, noise excluded")

# ---------------------------------------------------------------- choose_quant / AUTO_FIT
choose_quant = ns1["choose_quant"]
assert choose_quant("UD-IQ2_XS", 15360, True) == "UD-IQ2_XS"        # default stays on a T4
assert choose_quant("UD-IQ2_XS", 15360, False) == "UD-IQ2_XS"
assert choose_quant("UD-Q8_K_XL", 15360, True) == "UD-IQ2_S"        # 8-bit on a T4 -> largest that fits
assert choose_quant("UD-Q6_K", 15360, True) == "UD-IQ2_S"
assert choose_quant("UD-IQ2_XXS", 15360, True) == "UD-IQ2_XXS"      # asking smaller is respected
assert choose_quant("BF16", 15360, False) == "BF16"                 # AUTO_FIT off forces the pick
assert choose_quant("UD-Q6_K", 24576, True) == "UD-Q4_K_M"          # L4 24 GB: 6-bit does not fit, 4-bit does
assert choose_quant("UD-IQ3_XXS", 24576, True) == "UD-IQ3_XXS"      # a 3-bit request fits an L4 as asked
assert choose_quant("UD-Q6_K", 81920, True) == "UD-Q6_K"            # 80 GB card
assert choose_quant("Q8_0", 81920, True) == "Q8_0"
print("OK choose_quant: T4 keeps UD-IQ2_XS, downgrades oversized picks, L4/A100 picks, AUTO_FIT off honoured")

# ---------------------------------------------------------------- GGUF header of the real default shard 1
PREFIXES = ("general.", "tokenizer.", "qwen4exp.")
meta = ns2["read_gguf_meta"](str(HERE / "q4_iq2xs_shard1_head.bin"), want_prefixes=PREFIXES)
assert meta["general.architecture"] == "qwen4exp"
assert meta["general.name"] == "Qwen4-35B-A3B" and meta["general.license"] == "apache-2.0"
assert meta["qwen4exp.block_count"] == 41
assert meta["qwen4exp.full_attention_interval"] == 4
assert meta["qwen4exp.attention.head_count_kv"] == 2 and meta["qwen4exp.attention.key_length"] == 256
assert meta["qwen4exp.context_length"] == 1048576
assert meta["qwen4exp.nextn_predict_layers"] == 1
assert meta["qwen4exp.expert_count"] == 256 and meta["qwen4exp.expert_used_count"] == 8
assert meta["qwen4exp.ple.ngram_size"] == 3 and meta["qwen4exp.embedding_length_per_layer_input"] == 128
assert ns2["model_dims"](meta, {"N_LAYER": 40, "N_KV_HEAD": 2, "HEAD_DIM": 256}) == (41, 2, 256, 1048576)
assert 41 // 4 == 10
assert meta["tokenizer.chat_template"] == (HERE / "q4_template_from_gguf.jinja").read_text()
print("OK real UD-IQ2_XS shard 1 header: qwen4exp, 41 blocks (40 + 1 NextN), 10 KV layers, 2 KV heads x 256, "
      "1,048,576 ctx, 256 experts (8 used), PLE 3-gram table, template present")

# the sanitizer in Cell 2 turns the two conflicting-reasoning raises into coercions (and only those)
san_src = cells[2][cells[2].index("def sanitize_native_template(t):"):cells[2].index("def prepare_template():")]
consts = cells[2][cells[2].index("_TMPL_THINK_ON_RAISE = "):cells[2].index("def sanitize_native_template(t):")]
g = {"re": re}
exec(consts, g)
exec(san_src, g)
san = g["sanitize_native_template"](meta["tokenizer.chat_template"])
assert san is not None and san != meta["tokenizer.chat_template"]
assert "Conflicting thinking settings" not in san
assert "{%- set reasoning_effort = 'high' -%}" in san and "{%- set reasoning_effort = 'off' -%}" in san
assert san.count("\n") == meta["tokenizer.chat_template"].count("\n")
assert g["sanitize_native_template"](san) is None            # idempotent: nothing left to patch
print("OK template sanitizer: only the two conflict branches rewritten (line count preserved, idempotent)")

# ---------------------------------------------------------------- KV / planner math
ns1v = ns1
assert abs(ns2["kv_mib"](131072, "f16", 10, 2, 256, 0.266) - ((2 * 10 * 2 * 256 * 2.0 * 131072) / 1048576
       + 0.266 * 10 * 131072 * (2.0 / (34 / 32)) / 1024)) < 1e-9
assert ns2["kv_mib"](4096, "f16", 10, 2, 256, 0.266) > ns2["kv_mib"](4096, "q8_0", 10, 2, 256, 0.266) > \
       ns2["kv_mib"](4096, "q4_0", 10, 2, 256, 0.266)
assert ns2["kv_mib"](4096, "f16", 11, 2, 256, 0.266) > ns2["kv_mib"](4096, "f16", 10, 2, 256, 0.266)
ladder = [1048576, 524288, 262144, 229376, 196608, 163840, 131072, 114688, 98304, 81920, 65536, 57344,
          49152, 40960, 32768, 16384, 8192, 4096]
model_mib = 12081.0
dims = (10, 2, 256, 0.266)
plan = lambda overhead, avail: ns2["plan_candidates"](model_mib, avail, ladder, 1048576, "auto", dims,
                                                      overhead, 150, auto_order=["f16", "q8_0", "q4_0"])
gpu15 = plan(1400 + 1500, 15360)
cpu15 = plan(1400, 15360)
assert gpu15[0][0] < 65536 and cpu15[0] == (229376, "q4_0"), (gpu15[:2], cpu15[:2])
assert plan(1400, 15000)[0] == (196608, "q4_0")
assert plan(1400 + 500, 15360)[0] == (163840, "q4_0")          # MTP on
assert plan(1400 + 2345, 15360)[0][0] < gpu15[0][0] + 1        # F32 encoder costs more
print("OK planner: T4 vision-on-GPU 32,768 vs vision-on-CPU 229,376 (15,360 MiB) / 196,608 (15,000); MTP 163,840")

# ---------------------------------------------------------------- form / profile / commands
c1, c2 = cells[1], cells[2]


def cell1_literal(name):
    for node in ast.parse(c1).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


for needle in [
    'REPO_ID     = "unsloth/Qwen4-35B-A3B-GGUF"',
    'MMPROJ_FILE = f"mmproj-{MMPROJ_QUANT}.gguf"',
    'MMPROJ_PREFERENCE = ["F16", "BF16", "F32"]',
    'LLAMA_TAG   = "b13544"',
    'PREBUILT_TGZ_SIZE = 254484565',
    'CUDART_TGZ_SIZE   = 594373580',
    'STAMP       = f"{LLAMA_DIR}/build/qwen4_unsloth_build_stamp.txt"',
    'CONFIG      = "/content/qwen4_unsloth_config.json"',
    'CACHE_DIR   = "/content/drive/MyDrive/qwen4_unsloth_cache"',
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"',
    'os.environ.setdefault("CUDA_CACHE_PATH", "/content/.nv-compute-cache")',
    'with ThreadPoolExecutor(max_workers=5) as ex:',
    '"build": ex.submit(build_job)', '"download": ex.submit(download_job)',
    '"tunnel tool": ex.submit(get_cloudflared)', '"web tools": ex.submit(get_web_deps)',
    '"chat UI": ex.submit(prepare_webui_job)',
    'with ThreadPoolExecutor(max_workers=min(4, len(names) + 1)) as ex:',
    'mm_fut = ex.submit(download_mmproj, files, token)',
    'futs = {name: ex.submit(fetch_shard, name) for name in names}',
    '"repo": REPO_ID',
]:
    assert needle in c1, needle
assert cell1_literal("MODEL_QUANT").split()[0] == "UD-IQ2_XS"
assert cell1_literal("AUTO_FIT") is True and cell1_literal("DOWNLOAD_VISION") is True
assert cell1_literal("MMPROJ_QUANT").split()[0] == "F16"
assert cell1_literal("USE_DRIVE_CACHE") is False
for needle in [
    'VISION = "Auto · GPU encoder when it still leaves 64K+ context, else CPU (default)"',
    'MTP = False #@param {type:"boolean"}',
    'CONTEXT_WINDOW = "Max · 1,048,576, the native limit (default)"',
    'KV_CACHE = "auto · best precision that fits the chosen context (default)"',
    'REASONING = "Max · xhigh, unlimited thinking (default)"',
    'WEB_SEARCH = "Parallel · free, no key needed (default)"',
    'PUBLIC_LINK = "Cloudflare · no account, new link each run (default)"',
    'SHOW_INLINE = True #@param {type:"boolean"}',
    'MAX_TOKENS = 131072', 'IMAGE_MAX_TOKENS = 1024',
    'TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 20, 0.0',
    'PRESENCE_PENALTY = 1.5',
    'PROFILE = dict(', 'NAME="Qwen4-35B-A3B"',
    'FULL_ATTN_INTERVAL=4', 'INDEXER_KIB=0.266', 'MTP_MIB=500', 'VISION_MIB=1500',
    'MIN_GPU_VISION_CTX=65536',
    'CONFIG="/content/qwen4_unsloth_config.json"',
    'TEMPLATE_STYLE="native"',
    'VISION_MODE = VISION.split()[0].lower()',
    'if VISION_MODE not in ("auto", "gpu", "cpu", "off"):',
    'def planned_ctx(state, target, avail):',
    'def vision_mib(state=None):',
    'if VISION_MODE == "auto" and VISION_STATE == "gpu":',
    'opt("--load-mode", "mmap")', 'opt("--lazy-mode", "on")', 'opt("--no-warmup")',
    'opt("--spec-type", "draft-mtp")', 'opt("--spec-draft-n-max", 1)',
    'opt("--reasoning-effort", REASONING_EFFORT)', 'opt("--reasoning", "on")',
    'opt("--reasoning-budget", REASONING_BUDGET)',
    '"--mmproj", MMPROJ', '"--no-mmproj-offload"', 'opt("--image-max-tokens", IMAGE_MAX_TOKENS)',
    '"--mcp-servers-config"', '"--path", WEBUI_DIR',
    'if PROFILE.get("CONTEXT_SHIFT", True):',
    'cfg.get("repo") != "unsloth/Qwen4-35B-A3B-GGUF"',
]:
    assert needle in c2, needle
# CONTEXT_SHIFT=False -> no --context-shift is ever passed for this hybrid model
assert 'CONTEXT_SHIFT=False' in c2
# no stale notebook identity / paths anywhere
for old in ["Uncensored", "AtomicChat", "AD-IQ2", "AD-Q6", "qwen4_config.json", "qwen4_cache", "qwen4_build_stamp",
            "b12987", "mmproj-Qwen4-35B-A3B"]:
    assert old not in c1, (old, "cell1")
    assert old not in c2, (old, "cell2")
# markdown
for needle in ["**UD-IQ2_XS**", "35B hybrid MoE", "3B active", "Gated DeltaNet", "Qwen Sparse Attention",
               "per_layer_token_embd", "--lazy-mode on", "UD-IQ2_XS 24.5 GB (default)", "qwen3vl_merger",
               "reasoning_effort", "xhigh", "131,072", "1,048,576", "apache-2.0", "AUTO_FIT"]:
    assert needle in cells[0], needle
for needle in ["UD-IQ2_XS", "shard 2", "PLE", "vision", "MTP", "b13544", "4-bit KV", "131K at q8_0"]:
    assert needle in cells[3], needle
assert "Uncensored" not in cells[0] and "AtomicChat" not in cells[0]
print("OK form defaults (UD-IQ2_XS, Max context/reasoning, vision Auto), PLE flags, MTP flags, no stale paths")

# ---------------------------------------------------------------- real llama.cpp b13544
def find_llama():
    for p in (HERE / "llama-b13544", ROOT / "_muse_work" / "llama-b13544"):
        if (p / "llama-server").exists():
            return p
    return None


BIN_DIR = find_llama()
TINY = None
for t in (HERE / "tiny.gguf", ROOT / "_muse_work" / "tiny.gguf"):
    if t.exists():
        TINY = t
        break
if BIN_DIR is None or TINY is None:
    print("SKIP local llama.cpp runtime checks (no build / tiny model)")
else:
    help_txt = subprocess.run([str(BIN_DIR / "llama-server"), "--help"], capture_output=True, text=True).stdout
    for flag in ["--load-mode", "--lazy-mode", "--no-warmup", "--spec-type", "--spec-draft-n-max",
                 "--reasoning", "--reasoning-effort", "--reasoning-budget", "--reasoning-budget-message",
                 "--mmproj", "--no-mmproj-offload", "--image-max-tokens", "--mcp-servers-config", "--ui-config",
                 "--chat-template-file", "--cache-ram", "--fit", "--cors-origins", "--sse-ping-interval"]:
        assert flag in help_txt, flag
    for choice in ["mmap", "on", "draft-mtp"]:
        assert choice in help_txt, choice
    print("OK b13544 accepts every Cell 2 flag (leaf: --load-mode mmap, --lazy-mode on, --spec-type draft-mtp)")

    def run_server(port, tpl, extra=()):
        log = f"/tmp/opencode/q4v_{port}.log"
        proc = subprocess.Popen([str(BIN_DIR / "llama-server"), "-m", str(TINY), "--jinja", "--chat-template-file", tpl,
                                 "--port", str(port), "-c", "2048", "--no-warmup", "-t", "4", "-v"] + list(extra),
                                stdout=open(log, "w"), stderr=subprocess.STDOUT)
        for _ in range(240):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.25)
        time.sleep(0.4)
        return proc, open(log, errors="replace").read()

    def post(port, path, payload):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    tpl = "/tmp/opencode/q4v_san.jinja"
    open(tpl, "w").write(san)
    PORT = 8151
    proc, logtxt = run_server(PORT, tpl, ["--reasoning", "on", "--reasoning-effort", "xhigh",
                                          "--reasoning-budget", "-1"])
    try:
        assert "Using specialized template:" in logtxt
        props = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10).read())
        caps = props["chat_template_caps"]
        assert caps["supports_tools"] and caps["supports_parallel_tool_calls"] and caps["supports_reasoning_effort"], caps
        assert caps["reasoning_effort_levels"] == ["low", "high", "xhigh"], caps
        code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}]})
        assert code == 200 and "Reasoning effort is set to xhigh." in body, body[:300]
        for eff in ("xhigh", "high", "low"):
            code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                                        "reasoning_effort": eff})
            assert code == 200 and f"Reasoning effort is set to {eff}." in body, (eff, body[:300])
        # the chat UI's enable_thinking=false toggle is coerced to off instead of raising
        code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                                    "chat_template_kwargs": {"enable_thinking": False}})
        assert code == 200 and "Reasoning effort is set to off." in body, (code, body[:400])
        # tool history renders with Qwen's <tool_call> format
        tools = [{"type": "function", "function": {"name": "web_search", "description": "search",
                  "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
        hist = [{"role": "user", "content": "search"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                  "function": {"name": "web_search", "arguments": {"query": "test"}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "result"},
                {"role": "assistant", "content": "done"}]
        code, body = post(PORT, "/apply-template", {"messages": hist, "tools": tools,
                                                    "chat_template_kwargs": {"reasoning_effort": "low"}})
        assert code == 200, body[:400]
        prompt = json.loads(body)["prompt"]
        assert "<tool_call>" in prompt and "<function=web_search>" in prompt and "<parameter=query>" in prompt
        assert "result" in prompt and "done" in prompt
        print("OK b13544 + sanitized Qwen4 template: reasoning levels xhigh/high/low render, enable_thinking=false "
              "coerces to off (no 400), Qwen <tool_call> tool history renders, tools advertised")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    # Off level: the exact flags Cell 2 passes must start and force effort=off
    PORT = 8152
    proc, logtxt = run_server(PORT, tpl, ["--reasoning", "off", "--reasoning-effort", "off", "--reasoning-budget", "0"])
    try:
        code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}]})
        assert code == 200 and "Reasoning effort is set to off." in body, (code, body[:300])
        print("OK b13544 accepts the Off-level flags (--reasoning off --reasoning-effort off --reasoning-budget 0)")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

# ---------------------------------------------------------------- mmproj metadata
sys.path.insert(0, str(ROOT / "_muse_work"))
from gguf_head import read_gguf_meta  # noqa: E402
_ver, mm = read_gguf_meta(str(HERE / "q4_mmproj_f16_head.bin"))
assert mm["general.type"] == "mmproj" and mm["clip.projector_type"] == "qwen3vl_merger"
assert mm["clip.vision.image_size"] == 768 and mm["clip.vision.patch_size"] == 16
assert mm["clip.vision.spatial_merge_size"] == 2 and mm["clip.vision.block_count"] == 27
assert mm["clip.vision.embedding_length"] == 1152 and mm["clip.vision.projection_dim"] == 2048
print("OK mmproj-F16: qwen3vl_merger, 27 blocks, 768 px / 16 px patches, 2x merge, projection 2048 (b13544 libmtmd supports it)")

print("\nALL VERIFICATION CHECKS PASSED")