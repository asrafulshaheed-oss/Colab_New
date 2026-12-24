#!/usr/bin/env python3
"""Verification for Qwen4_35B_A3B_Ora_Colab_Companion_v1.ipynb
(offline checks + real Ora GGUF headers + real llama.cpp b13544 template check; no GPU needed)."""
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
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "Qwen4_35B_A3B_Ora_Colab_Companion_v1.ipynb"
REPO = "oracomputing/Qwen4-35B-A3B-Ora-GGUF"
nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]

# ---------------------------------------------------------------- structure
assert len(cells) == 4
assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code", "markdown"]
assert nb["metadata"]["colab"]["gpuType"] == "T4"
assert nb["metadata"]["colab"]["name"] == NB.name
assert nb["nbformat"] == 4
for c in nb["cells"]:
    assert isinstance(c["source"], list)
    assert c.get("metadata", {}).get("id")
for i in (1, 2):
    ast.parse(cells[i])
print("OK structure: 4 cells, T4 metadata, unique Colab name, both code cells parse")


def pure(text):
    a = text.index("# ==== PURE-BEGIN")
    b = text.index("# ==== PURE-END ====")
    return text[a:b]


ns1 = {"os": os, "re": re, "json": json, "struct": struct}
ns2 = {"os": os, "re": re, "json": json, "struct": struct}
exec(pure(cells[1]), ns1)
exec(pure(cells[2]), ns2)
c1, c2 = cells[1], cells[2]


def cell_literal(text, name):
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


# ---------------------------------------------------------------- repo listing / names / quants
tree = json.loads((HERE / "ora_tree.json").read_text())
files = [x["path"] for x in tree if x["type"] == "file"]
sizes = {x["path"]: x["size"] for x in tree if x["type"] == "file"}
QUANTS = cell_literal(c1, "QUANTS")
ns1["QUANTS"], ns1["ORDER"] = QUANTS, list(QUANTS)
assert QUANTS == {"3.5bpw": (27.01, 14.0), "2.6bpw": (23.39, 11.1)}
assert list(QUANTS) == ["3.5bpw", "2.6bpw"]
for q, (disk_gb, gpu_gb) in QUANTS.items():
    names = [f"Qwen4-35B-A3B-Ora-{q}-00001-of-00002.gguf", f"Qwen4-35B-A3B-Ora-{q}-00002-of-00002.gguf"]
    for n in names:
        assert n in sizes, n
    assert abs(sum(sizes[n] for n in names) / 1e9 - disk_gb) < 0.02, (q, sum(sizes[n] for n in names) / 1e9)
assert sizes["Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf"] == 11868602656
assert sizes["Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf"] == 15487172896
assert sizes["Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"] == 11520258240
assert sizes["mmproj-Qwen4-35B-A3B-BF16.gguf"] == 902822144
print("OK QUANTS table: 2 builds, exact root shards and sizes match the real Ora repo tree")

resolve_names = ns1["resolve_names"]
repo_names = ns1["repo_names"]
for q in QUANTS:
    mine = [f"Qwen4-35B-A3B-Ora-{q}-00001-of-00002.gguf", f"Qwen4-35B-A3B-Ora-{q}-00002-of-00002.gguf"]
    assert resolve_names(files, q) == mine, (q, resolve_names(files, q))
    assert repo_names(q) == mine
    assert resolve_names([], q) == mine
noise = [f for f in files if f.startswith(("assets/", "mmproj")) or not f.endswith(".gguf")]
assert resolve_names(noise, "2.6bpw") == ["Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf",
                                          "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"]
assert all("3.5bpw" not in n for n in resolve_names(files, "2.6bpw"))
assert all("2.6bpw" not in n for n in resolve_names(files, "3.5bpw"))
print("OK resolve_names: exact 2-shard pair per quant, no prefix collisions, noise excluded")

# ---------------------------------------------------------------- choose_quant / AUTO_FIT
choose_quant = ns1["choose_quant"]
assert choose_quant("2.6bpw", 15360, True, True) == "2.6bpw"
assert choose_quant("2.6bpw", 15360, False, True) == "2.6bpw"
assert choose_quant("3.5bpw", 15360, True, True) == "2.6bpw"        # T4 -> auto-switch to 2.6
assert choose_quant("3.5bpw", 15360, False, True) == "2.6bpw"       # even text-only on a T4
assert choose_quant("3.5bpw", 15360, False, False) == "3.5bpw"      # AUTO_FIT off forces the pick
assert choose_quant("3.5bpw", 24576, True, True) == "3.5bpw"        # L4 24 GB fits 3.5bpw
assert choose_quant("2.6bpw", 24576, True, True) == "2.6bpw"        # smaller request respected
assert choose_quant("2.6bpw", 8192, True, True) == "2.6bpw"
print("OK choose_quant: T4 switches 3.5bpw -> 2.6bpw, L4 keeps 3.5bpw, AUTO_FIT off honoured")

# ---------------------------------------------------------------- real GGUF headers + tensor measurements
TMP = pathlib.Path("/tmp/opencode/ora_verify_fix")
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)


def sparse_fixture(name, size, head):
    p = TMP / name
    p.write_bytes((HERE / head).read_bytes())
    os.truncate(p, size)
    return str(p)


s26 = sparse_fixture("s26.gguf", sizes["Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf"], "ora_26_head.bin")
s35 = sparse_fixture("s35.gguf", sizes["Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf"], "ora_35_head.bin")
s2 = sparse_fixture("s2.gguf", sizes["Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"], "ora_26_shard2_head.bin")
PREFIXES = ("general.", "tokenizer.", "qwen4exp.", "split.")
for label, path, name in [("2.6", str(HERE / "ora_26_head.bin"), "Qwen4-35B-A3B-Ora-2.6bpw"),
                          ("3.5", str(HERE / "ora_35_head.bin"), "Qwen4-35B-A3B-Ora-3.5bpw")]:
    meta = ns2["read_gguf_meta"](path, want_prefixes=PREFIXES)
    assert meta["general.architecture"] == "qwen4exp"
    assert meta["general.name"] == name
    assert meta["general.basename"] == "Qwen4-35B-A3B" and meta["general.license"] == "apache-2.0"
    assert meta["qwen4exp.block_count"] == 41 and meta["qwen4exp.nextn_predict_layers"] == 1
    assert meta["qwen4exp.full_attention_interval"] == 4
    assert meta["qwen4exp.attention.head_count_kv"] == 2
    assert meta["qwen4exp.attention.key_length"] == 256 and meta["qwen4exp.attention.value_length"] == 256
    assert meta["qwen4exp.context_length"] == 1048576 and meta["qwen4exp.embedding_length"] == 2048
    assert meta["qwen4exp.expert_count"] == 256 and meta["qwen4exp.expert_used_count"] == 8
    assert meta["qwen4exp.ple.ngram_size"] == 3 and meta["qwen4exp.ple.heads_per_ngram"] == 8
    assert meta["qwen4exp.embedding_length_per_layer_input"] == 128
    assert meta["split.no"] == 0 and meta["split.count"] == 2 and meta["split.tensors.count"] == 912
    assert ns2["model_dims"](meta, {"N_LAYER": 40, "N_KV_HEAD": 2, "HEAD_DIM": 256}) == (41, 2, 256, 1048576)
    assert meta["tokenizer.chat_template"] == (HERE / "ista_template_from_gguf.jinja").read_text()
m2 = ns2["read_gguf_meta"](str(HERE / "ora_26_shard2_head.bin"), want_prefixes=PREFIXES)
assert m2["split.no"] == 1 and m2["split.count"] == 2 and m2["split.tensors.count"] == 912
print("OK real Ora headers: 2.6bpw and 3.5bpw are qwen4exp, 41 blocks, 1M ctx, 256 experts, PLE 3-gram, "
      "shard 1 split 0/2 + shared shard 2 split 1/2, native template present")

t26 = ns1["gguf_tensor_bytes"](s26)
t35 = ns1["gguf_tensor_bytes"](s35)
t2 = ns1["gguf_tensor_bytes"](s2)
assert len(t26) == 911 and len(t35) == 911
assert t2 == [("per_layer_token_embd.weight", 11520258048)], t2
assert sum(b for _, b in t26) == 11857595904 and sum(b for _, b in t35) == 15476166144
assert dict(t26)["token_embd.weight"] == 286064640
assert dict(t35)["token_embd.weight"] == 1017118720
for tens in (t26, t35):
    mtp = [(n, b) for n, b in tens if n.startswith("blk.40.")]
    assert len(mtp) == 30 and sum(b for _, b in mtp) == 486792192, (len(mtp), sum(b for _, b in mtp))
    assert any(".nextn." in n for n, _ in mtp)
assert ns1["measure_model"]([s26, s2]) == (23388860896, 11520258048, 286064640, 486792192)
assert ns1["measure_model"]([s35, s2]) == (27007431136, 11520258048, 1017118720, 486792192)
TRUNK26 = (23388860896 - 11520258048 - 286064640 - 486792192) / 1048576
TRUNK35 = (27007431136 - 11520258048 - 1017118720 - 486792192) / 1048576
MTP_MIB = 486792192 / 1048576
assert abs(TRUNK26 - 10581.73) < 0.1 and abs(TRUNK26 * 1048576 / 1e9 - 11.0957) < 0.01
assert abs(TRUNK35 - 13335.48) < 0.1 and abs(TRUNK35 * 1048576 / 1e9 - 13.982) < 0.02
assert abs(MTP_MIB - 464.24) < 0.1 and abs(MTP_MIB * 1048576 / 1e9 - 0.4868) < 0.01
print(f"OK measure_model on real sparse headers: 2.6bpw trunk {TRUNK26:.0f} MiB (11.1 GB), "
      f"3.5bpw trunk {TRUNK35:.0f} MiB (14.0 GB), MTP {MTP_MIB:.0f} MiB (0.49 GB), PLE 11.52 GB")

# ---------------------------------------------------------------- template sanitizer
san_src = c2[c2.index("def sanitize_native_template(t):"):c2.index("def prepare_template():")]
consts = c2[c2.index("_TMPL_THINK_ON_RAISE = "):c2.index("def sanitize_native_template(t):")]
g = {"re": re}
exec(consts, g)
exec(san_src, g)
orig_tpl = ns2["read_gguf_meta"](str(HERE / "ora_26_head.bin"),
                                 want_prefixes=("tokenizer.chat_template",))["tokenizer.chat_template"]
san = g["sanitize_native_template"](orig_tpl)
assert san is not None and san != orig_tpl
assert "Conflicting thinking settings" not in san
assert "{%- set reasoning_effort = 'high' -%}" in san and "{%- set reasoning_effort = 'off' -%}" in san
assert san.count("\n") == orig_tpl.count("\n")
assert g["sanitize_native_template"](san) is None
print("OK template sanitizer: only the two conflict branches rewritten (line count preserved, idempotent)")

# ---------------------------------------------------------------- KV / planner math (MTP-aware)
assert abs(ns2["kv_mib"](131072, "f16", 10, 2, 256, 0.266) - ((2 * 10 * 2 * 256 * 2.0 * 131072) / 1048576
       + 0.266 * 10 * 131072 * (2.0 / (34 / 32)) / 1024)) < 1e-9
assert ns2["kv_mib"](4096, "f16", 10, 2, 256, 0.266) > ns2["kv_mib"](4096, "q8_0", 10, 2, 256, 0.266) > \
       ns2["kv_mib"](4096, "q4_0", 10, 2, 256, 0.266)
assert ns2["kv_mib"](4096, "f16", 11, 2, 256, 0.266) > ns2["kv_mib"](4096, "f16", 10, 2, 256, 0.266)
prof_src = c2[c2.index("PROFILE = dict("):c2.index("\n)\n", c2.index("PROFILE = dict(")) + 3]
prof_ns = {}
exec(prof_src, prof_ns)
PROFILE = prof_ns["PROFILE"]
ladder = [1048576, 524288, 262144, 229376, 196608, 163840, 131072, 114688, 98304, 81920, 65536, 57344,
          49152, 40960, 32768, 16384, 8192, 4096]
assert PROFILE["CTX_LADDER"] == ladder
assert PROFILE["OVERHEAD_MIB"] == 900 and PROFILE["VISION_MIB"] == 1100 and PROFILE["MTP_MIB"] == 500
assert PROFILE["N_LAYER"] == 40 and PROFILE["FULL_ATTN_INTERVAL"] == 4 and PROFILE["INDEXER_KIB"] == 0.266
assert PROFILE["KV_AUTO_ORDER"] == ["f16", "q8_0", "q4_0"] and PROFILE["CONTEXT_SHIFT"] is False
assert PROFILE["CONFIG"] == "/content/qwen4_ora_config.json"
assert "MTP_MIB=500,                                     # NextN head working space when MTP is on (its weights are measured separately in mtp_mib)" in c2


def plan(avail, state, mtp, kv="q8_0", target=1048576, trunk=TRUNK26):
    model = trunk + (MTP_MIB if mtp else 0)
    overhead = PROFILE["OVERHEAD_MIB"] + (PROFILE["VISION_MIB"] if state == "gpu" else 0) + \
        (PROFILE["MTP_MIB"] if mtp else 0)
    n_attn = PROFILE["N_LAYER"] // PROFILE["FULL_ATTN_INTERVAL"]
    dims = (n_attn + (1 if mtp else 0), PROFILE["N_KV_HEAD"], PROFILE["HEAD_DIM"], PROFILE["INDEXER_KIB"])
    cands = ns2["plan_candidates"](model, avail, ladder, target, kv, dims, overhead, 150,
                                   auto_order=PROFILE["KV_AUTO_ORDER"])
    top = cands[0]
    probe = None
    ctx, k = top
    if ctx in ladder and ladder.index(ctx) > 0:
        pctx = ladder[ladder.index(ctx) - 1]
        need = model + ns2["kv_mib"](pctx, k, *dims) + overhead + 150
        if 0 < need - avail <= 1024:
            probe = (pctx, k)
    return top, probe


# Default T4 (q8_0, vision GPU, MTP on) at the README's 15,109 MiB free T4: 98,304 + probe 114,688
assert plan(15109, "gpu", True) == ((98304, "q8_0"), (114688, "q8_0"))
assert plan(15000, "gpu", True) == ((81920, "q8_0"), (98304, "q8_0"))
assert plan(15360, "gpu", True) == ((114688, "q8_0"), (131072, "q8_0"))
# vision on CPU / text-only with MTP: 163,840 (+ probe 196,608)
assert plan(15109, "cpu", True) == ((163840, "q8_0"), (196608, "q8_0"))
assert plan(15109, "off", True) == ((163840, "q8_0"), (196608, "q8_0"))
assert plan(15109, "gpu", False) == ((163840, "q8_0"), (196608, "q8_0"))
# text-only without MTP: MTP head weights no longer counted -> 262,144 at 15,109; 229,376 + probe 262,144 at 15,000
assert plan(15109, "off", False) == ((262144, "q8_0"), None)
assert plan(15000, "off", False) == ((229376, "q8_0"), (262144, "q8_0"))
assert plan(15360, "off", False) == ((262144, "q8_0"), None)
assert plan(15109, "gpu", True)[0][0] < plan(15109, "cpu", True)[0][0] < plan(15109, "off", False)[0][0]
# 3.5bpw fits a 24 GB L4 (not a 16 GB T4)
assert plan(24576, "gpu", True, trunk=TRUNK35)[0][0] >= 131072
# KV per token claims in the markdown: ~14.6 KiB with MTP, ~13.3 KiB without
kv_tok_on = ns2["kv_mib"](1024, "q8_0", 11, 2, 256, 0.266) * 1024 / 1024
kv_tok_off = ns2["kv_mib"](1024, "q8_0", 10, 2, 256, 0.266) * 1024 / 1024
assert abs(kv_tok_on - 14.61) < 0.05 and abs(kv_tok_off - 13.29) < 0.05, (kv_tok_on, kv_tok_off)
print("OK planner: T4 default 98,304 q8_0 (+probe 114,688) at 15,109 MiB, vision CPU/text-only MTP 163,840, "
      "text-only no-MTP 262,144; MTP-aware trunk+head accounting; L4 fits 3.5bpw; KV 14.6/13.3 KiB/token")

# ---------------------------------------------------------------- form / profile / commands
assert cell_literal(c1, "MODEL_QUANT").split()[0] == "2.6bpw"
assert cell_literal(c1, "AUTO_FIT") is True and cell_literal(c1, "DOWNLOAD_VISION") is True
assert cell_literal(c1, "USE_DRIVE_CACHE") is False
assert cell_literal(c1, "LLAMA_TAG") == "b13045"
assert cell_literal(c1, "PREBUILT_TGZ_SIZE") == 230306732 and cell_literal(c1, "CUDART_TGZ_SIZE") == 594373621
assert cell_literal(c1, "PLE_TABLE_GB") == 11.52 and cell_literal(c1, "MTP_HEAD_GB") == 0.49
assert cell_literal(c1, "TOKEN_EMBED_GB") == {"2.6bpw": 0.29, "3.5bpw": 1.02}
for needle in [
    'REPO_ID     = "oracomputing/Qwen4-35B-A3B-Ora-GGUF"',
    'MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"',
    'STAMP       = f"{LLAMA_DIR}/build/qwen4_ora_build_stamp.txt"',
    'CONFIG      = "/content/qwen4_ora_config.json"',
    'CACHE_DIR   = "/content/drive/MyDrive/qwen4_ora_cache"',
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"',
    'os.environ.setdefault("CUDA_CACHE_PATH", "/content/.nv-compute-cache")',
    'def ensure_fast_downloads():',
    'ensure_fast_downloads()',
    'with ThreadPoolExecutor(max_workers=5) as ex:',
    '"build": ex.submit(build_job)', '"download": ex.submit(download_job)',
    '"tunnel tool": ex.submit(get_cloudflared)', '"web tools": ex.submit(get_web_deps)',
    '"chat UI": ex.submit(prepare_webui_job)',
    'with ThreadPoolExecutor(max_workers=max(1, len(names) + 1)) as ex:',
    'mm_fut = ex.submit(download_mmproj, files, token)',
    'futs = [ex.submit(fetch, name) for name in names]',
    'os.walk(MODEL_DIR)',
    'if (old.endswith(".gguf") or os.path.islink(p)) and not old.startswith("mmproj") and old not in keep:',
    'os.rmdir(root)',
    'mtp_bytes = int(MTP_HEAD_GB * 1e9)',
    'gpu_mib = max(0.0, (total_bytes - ple_bytes - tok_bytes - mtp_bytes) / 1048576)',
    '"repo": REPO_ID, "cloudflared": CF_PATH',
    '"nonple_mib": nonple_mib, "gpu_mib": gpu_mib, "mtp_mib": mtp_mib, "ple_gb": ple_gb,',
]:
    assert needle in c1, needle
for needle in [
    'VISION = True #@param {type:"boolean"}',
    'MTP = True #@param {type:"boolean"}',
    'CONTEXT_WINDOW = "Max · largest that fits (native limit 1,048,576, default)"',
    'KV_CACHE = "q8_0 · 8-bit, the model card\'s choice (default)"',
    'REASONING = "Max · xhigh, unlimited thinking (default)"',
    'WEB_SEARCH = "Parallel · free, no key needed (default)"',
    'PUBLIC_LINK = "Cloudflare · no account, new link each run (default)"',
    'SHOW_INLINE = True #@param {type:"boolean"}',
    'MAX_TOKENS = 131072', 'IMAGE_MAX_TOKENS = 1024',
    'TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 20, 0.0',
    'PRESENCE_PENALTY = 1.5',
    'PROFILE = dict(', 'NAME="Qwen4-35B-A3B-Ora"',
    'FULL_ATTN_INTERVAL=4', 'INDEXER_KIB=0.266', 'MTP_MIB=500', 'VISION_MIB=1100',
    'CONFIG="/content/qwen4_ora_config.json"',
    'TEMPLATE_STYLE="native"',
    'MTP_ON = bool(globals().get("MTP", True))',
    'TRUNK_MIB = float(cfg.get("gpu_mib")',
    'MTP_MIB = float(cfg.get("mtp_mib") or 0)',
    'def model_mib():',
    'return TRUNK_MIB + (MTP_MIB if MTP_ON else 0.0)',
    'model_mib(), avail, PROFILE["CTX_LADDER"]',
    'floor = model_mib() + overhead + PLAN_FREE_MIB',
    '_need = model_mib() + kv_mib(_probe_ctx, _top_kv, *dims) + overhead + PLAN_FREE_MIB',
    'plan: up to {upper:,} tokens, model {model_mib()/1024:.1f} GiB',
    'GPU weights: {model_mib()/1024:.1f} GiB',
    'cfg.get("repo") != "oracomputing/Qwen4-35B-A3B-Ora-GGUF"',
    'for _p in dict.fromkeys([BIN, MODEL_PATH] + list(cfg.get("parts") or [])):',
    'if QUANT.startswith("3.5"):',
    '3.5bpw is for 24 GB+ GPUs',
    'opt("--load-mode", "mmap")', 'opt("--lazy-mode", "on")', 'opt("--no-warmup")',
    'opt("--spec-type", "draft-mtp")', 'opt("--spec-draft-n-max", 3)',
    'opt("--reasoning-effort", REASONING_EFFORT)', 'opt("--reasoning", "on")',
    'opt("--reasoning-budget", REASONING_BUDGET)',
    '"--mmproj", MMPROJ', '"--no-mmproj-offload"', 'opt("--image-max-tokens", IMAGE_MAX_TOKENS)',
    '"--mcp-servers-config"', '"--path", WEBUI_DIR',
    'if PROFILE.get("CONTEXT_SHIFT", True):',
    'CONTEXT_SHIFT=False',
    # Muse-style background Cloudflare link
    'def pkill_wait(name, timeout=5.0):',
    'pkill_wait("llama-server")\n    pkill_wait("cloudflared")',
    'out.close()                         # the child keeps its descriptor',
    'return LOCAL.get(url + "/health", timeout=8).status_code == 200',
    'link = {}\n    def link_job():',
    'link["handle"], link["url"] = start_cloudflare()',
    'link_thread = threading.Thread(target=link_job, daemon=True)',
    'if LINK_MODE != "off":\n        link_thread.start()',
    'link_thread.join()',
    'tunnel, public_url = link.get("handle"), link.get("url")',
    'proc_dead = tunnel is None or tunnel.poll() is not None',
    'public_ok = (not proc_dead and link_alive(tunnel)',
    'bad_ticks = 0 if public_ok else bad_ticks + 1',
    'url_answers(public_url)',
    'if proc_dead or bad_ticks >= 3:',
    'tunnel, new_url = start_cloudflare()',
    'NEW public link (the old one no longer works):',
    'PLE table: {PLE_GB:.1f} GB on SSD ({_ple_file})',
]:
    assert needle in c2, needle
assert 'STOP_REASONS = ("model failed to load", "chat template error",\n                "model architecture not supported by this llama.cpp build", "vision (mmproj) error")' in c2
assert 'pkill("llama-server")\n    pkill("cloudflared")\n    time.sleep(2)' not in c2
assert c2.index("link_thread.start()") < c2.index("server, CTX, KV = launch_best(TARGET_CONTEXT)")
assert c2.index("link_thread.join()") < c2.index("show_link(public_url,")
for old in ["MODEL_MIB", "qwen4_config.json", "qwen4_cache", "qwen4_build_stamp.txt",
            "non-PLE weights fit", "rough non-PLE GB"]:
    assert old not in c1, (old, "cell1")
    assert old not in c2, (old, "cell2")
# markdown
for needle in ["**2.6 bpw (default)**", "3.5 bpw", "23.4 GB", "27.0 GB", "98,304", "163,840", "262,144",
               "224K", "hf_xet", "background", "GPU → CPU", "MTP", "q8_0", "xhigh", "1,048,576",
               "qwen3vl_merger", "14.6 KiB/token", "13.3 KiB"]:
    assert needle in cells[0], needle
for needle in ["hf_xet", "background", "98,304", "163,840", "229,376–262,144", "qwen4_ora_build_stamp.txt",
               "3.5 bpw", "b13045", "public"]:
    assert needle in cells[3], needle
print("OK form defaults (2.6bpw, vision ON, MTP ON, Max context, q8_0, xhigh), unique paths, hf_xet, "
      "stale cleanup, MTP-aware model_mib, 3.5bpw T4 guard, background Cloudflare link, markdown claims")

# ---------------------------------------------------------------- real llama.cpp b13544 proxy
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
    optional_flags = cell_literal(c2, "OPTIONAL_FLAGS")
    opt_flags = set(re.findall(r'opt\("(--[a-z0-9-]+)"', c2))
    assert {"--load-mode", "--lazy-mode", "--no-warmup", "--spec-type", "--spec-draft-n-max",
            "--reasoning", "--reasoning-effort", "--reasoning-budget", "--no-mmproj-offload",
            "--image-max-tokens", "--chat-template-file", "--ui-config"} <= opt_flags
    for flag in sorted(optional_flags | opt_flags):
        assert flag in help_txt, flag
    for flag in ["--mmproj", "--mcp-servers-config", "--path", "--jinja", "--parallel", "--host", "--port", "--alias"]:
        assert flag in help_txt, flag
    for choice in ["mmap", "on", "draft-mtp"]:
        assert choice in help_txt, choice
    print(f"OK b13544 (proxy for b13045; same flags) accepts every Ora Cell 2 flag "
          f"({len(optional_flags | opt_flags)} optional/flags)")

    def run_server(port, tpl, extra=()):
        log = f"/tmp/opencode/orav_{port}.log"
        proc = subprocess.Popen([str(BIN_DIR / "llama-server"), "-m", str(TINY), "--jinja",
                                 "--chat-template-file", tpl, "--port", str(port), "-c", "2048",
                                 "--no-warmup", "-t", "4", "-v"] + list(extra),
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

    tpl = "/tmp/opencode/orav_san.jinja"
    open(tpl, "w").write(san)
    PORT = 8181
    proc, logtxt = run_server(PORT, tpl, ["--reasoning", "on", "--reasoning-effort", "xhigh",
                                          "--reasoning-budget", "-1"])
    try:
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
        code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                                    "chat_template_kwargs": {"enable_thinking": False}})
        assert code == 200 and "Reasoning effort is set to off." in body, (code, body[:400])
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
        print("OK sanitized Ora template on b13544: xhigh/high/low render, enable_thinking=false coerces to off, "
              "native Qwen4 tool-call XML renders, tools advertised")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    PORT = 8182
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

shutil.rmtree(TMP, ignore_errors=True)
print("\nALL ORA VERIFICATION CHECKS PASSED")
