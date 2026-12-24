#!/usr/bin/env python3
"""Verification for ISTA-DASLab_Qwen4-35B-A3B-GSQ-RCO_Colab_Chat_v1.ipynb
(offline checks + real ISTA GGUF headers + real llama.cpp b13544 server; no GPU needed)."""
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
NB = ROOT / "ISTA-DASLab_Qwen4-35B-A3B-GSQ-RCO_Colab_Chat_v1.ipynb"
REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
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
tree = json.loads((HERE / "ista_tree_raw.json").read_text())
files = [x["path"] for x in tree]
sizes = {x["path"]: x["size"] for x in tree if x["type"] == "file"}
QUANTS = cell_literal(c1, "QUANTS")
ns1["QUANTS"], ns1["ORDER"] = QUANTS, list(QUANTS)
ns1["NGRAM_QUANT"] = "BF16"
assert len(QUANTS) == 8 and len(set(QUANTS)) == 8
assert list(QUANTS)[0] == "Q4_K_S" and list(QUANTS)[-1] == "IQ2_S"
CARD = {
    "IQ2_S":    (13.39, 11.88),
    "Q2_K_XL":  (14.46, 12.96),
    "Q3_K_XXS": (14.46, 12.96),
    "IQ3_XXS":  (15.54, 14.03),
    "IQ3_S":    (16.61, 15.11),
    "Q3_K":     (16.61, 15.11),
    "Q3_K_XL":  (18.77, 17.27),
    "Q4_K_S":   (20.92, 19.42),
}
assert set(QUANTS) == set(CARD)
for q, (disk_gb, gpu_gb) in QUANTS.items():
    assert (disk_gb, gpu_gb) == CARD[q], (q, disk_gb, gpu_gb)
    name = f"Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"
    assert name in sizes, q
    assert abs(sizes[name] / 1e9 - disk_gb) < 0.02, (q, sizes[name] / 1e9, disk_gb)
    assert sizes[name] > gpu_gb * 1e9, q
    assert not any(f.startswith(q + "/") for f in files), "weights must be root shards"
print("OK QUANTS table: 8 builds, exact root shard names/sizes match the real repo tree and model card")

resolve_names = ns1["resolve_names"]
ngram_name = ns1["ngram_name"]
repo_names = ns1["repo_names"]
assert cell_literal(c1, "REPO_ID") == REPO
assert cell_literal(c1, "MMPROJ_FILE") == "mmproj-Qwen4-35B-A3B-BF16.gguf"
MMPROJ_FILE = cell_literal(c1, "MMPROJ_FILE")
assert MMPROJ_FILE in sizes and abs(sizes[MMPROJ_FILE] / 1e9 - 0.90) < 0.01
NGRAM_SIZE_GB = cell_literal(c1, "NGRAM_SIZE_GB")
assert NGRAM_SIZE_GB == {"BF16": 40.96, "Q8_0": 21.76}
for table, expected in [("BF16", 40.960917696), ("Q8_0", 21.760487616)]:
    rel = ngram_name(table)
    assert rel == f"ngram/Qwen4-35B-A3B-ngram-{table}.gguf", rel
    assert rel in sizes and abs(sizes[rel] / 1e9 - expected) < 0.001, (rel, sizes.get(rel))
assert ngram_name() == "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
for q in QUANTS:
    want = f"Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"
    assert resolve_names(files, q) == [want], (q, resolve_names(files, q))
    assert repo_names(q) == [want]
    assert resolve_names([], q) == [want]
noise = [f for f in files if f.startswith(("ngram/", "mtp-patch/", "tensor-allocation/")) or f.startswith("mmproj")]
for q in QUANTS:
    assert resolve_names(noise, q) == [f"Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"]
print("OK resolve_names / ngram_name / mmproj: exact root shard per quant, ngram/ table path and sizes, noise excluded")

# ---------------------------------------------------------------- choose_quant / AUTO_FIT
choose_quant = ns1["choose_quant"]
assert choose_quant("IQ2_S", 15360, True) == "IQ2_S"
assert choose_quant("IQ2_S", 15360, False) == "IQ2_S"
assert choose_quant("Q4_K_S", 15360, True) == "Q2_K_XL"        # 4-bit on a T4 -> largest that fits
assert choose_quant("Q3_K", 15360, True) == "Q2_K_XL"
assert choose_quant("IQ3_XXS", 15360, True) == "Q2_K_XL"
assert choose_quant("IQ2_S", 8192, True) == "IQ2_S"            # smaller than any: stay at smallest
assert choose_quant("Q4_K_S", 15360, False) == "Q4_K_S"        # AUTO_FIT off forces the pick
assert choose_quant("Q3_K", 24576, True) == "Q3_K"             # L4 24 GB fits 3-bit
assert choose_quant("Q4_K_S", 24576, True) == "Q4_K_S"         # L4 24 GB fits 4-bit
assert choose_quant("IQ3_S", 40960, True) == "IQ3_S"           # A100 40 GB keeps requested
assert choose_quant("Q4_K_S", 81920, True) == "Q4_K_S"
print("OK choose_quant: T4 keeps IQ2_S / drops oversized picks to Q2_K_XL, L4 keeps Q3_K/Q4_K_S, AUTO_FIT off honoured")

# ---------------------------------------------------------------- GGUF headers + tensor measurements
TMP = pathlib.Path("/tmp/opencode/ista_verify_fix")
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)


def sparse_fixture(name, size, head):
    p = TMP / name
    p.write_bytes((HERE / head).read_bytes())
    os.truncate(p, size)
    return str(p)


shard1 = sparse_fixture("iq2s.gguf", sizes["Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"],
                        "ista_iq2s_head.bin")
ng_bf16 = sparse_fixture("ngram_bf16.gguf", sizes["ngram/Qwen4-35B-A3B-ngram-BF16.gguf"],
                         "ista_ngram_bf16_head.bin")
ng_q8 = sparse_fixture("ngram_q8.gguf", sizes["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
                       "ista_ngram_q8_head.bin")

meta = ns2["read_gguf_meta"](str(HERE / "ista_iq2s_head.bin"),
                             want_prefixes=("general.", "tokenizer.", "qwen4exp.", "split."))
assert meta["general.architecture"] == "qwen4exp"
assert meta["general.name"] == "Qwen4 35B A3B GSQ-RCO"
assert meta["general.basename"] == "Qwen4-35B-A3B"
assert meta["general.license"] == "apache-2.0"
assert meta["qwen4exp.block_count"] == 41
assert meta["qwen4exp.nextn_predict_layers"] == 1
assert meta["qwen4exp.full_attention_interval"] == 4
assert meta["qwen4exp.attention.head_count_kv"] == 2 and meta["qwen4exp.attention.key_length"] == 256
assert meta["qwen4exp.attention.value_length"] == 256 and meta["qwen4exp.attention.head_count"] == 16
assert meta["qwen4exp.attention.indexer.head_count"] == 4 and meta["qwen4exp.attention.indexer.key_length"] == 128
assert meta["qwen4exp.attention.indexer.top_k"] == 2048
assert meta["qwen4exp.context_length"] == 1048576 and meta["qwen4exp.embedding_length"] == 2048
assert meta["qwen4exp.expert_count"] == 256 and meta["qwen4exp.expert_used_count"] == 8
assert meta["qwen4exp.ple.ngram_size"] == 3 and meta["qwen4exp.ple.heads_per_ngram"] == 8
assert meta["qwen4exp.embedding_length_per_layer_input"] == 128
assert meta["split.no"] == 0 and meta["split.count"] == 2 and meta["split.tensors.count"] == 912
assert ns2["model_dims"](meta, {"N_LAYER": 40, "N_KV_HEAD": 2, "HEAD_DIM": 256}) == (41, 2, 256, 1048576)
assert 41 // 4 == 10
assert meta["tokenizer.chat_template"] == (HERE / "ista_template_from_gguf.jinja").read_text()
print("OK real IQ2_S shard 1 header: qwen4exp, 41 blocks (40 + 1 NextN), 10 KV layers, 2 KV heads x 256, "
      "1,048,576 ctx, 256 experts (8 used), PLE 3-gram, split 0/2, 912 tensors, native template present")

for table, path, expected in [("BF16", ng_bf16, 40960917504), ("Q8_0", ng_q8, 21760487424)]:
    head = {"BF16": "ista_ngram_bf16_head.bin", "Q8_0": "ista_ngram_q8_head.bin"}[table]
    m = ns2["read_gguf_meta"](str(HERE / head),
                              want_prefixes=("general.", "qwen4exp.", "split."))
    assert m["split.no"] == 1 and m["split.count"] == 2 and m["split.tensors.count"] == 912, m
    tens = ns1["gguf_tensor_bytes"](path)
    assert tens == [("per_layer_token_embd.weight", expected)], (table, tens)
print("OK real n-gram headers: BF16 40.96 GB / Q8_0 21.76 GB, single per_layer_token_embd.weight, split 1/2, 912 tensors")

mm = ns2["read_gguf_meta"](str(HERE / "ista_mmproj_head.bin"), want_prefixes=("general.", "clip."))
assert mm["general.type"] == "mmproj" and mm["clip.projector_type"] == "qwen3vl_merger"
assert mm["clip.vision.image_size"] == 768 and mm["clip.vision.patch_size"] == 16
assert mm["clip.vision.spatial_merge_size"] == 2 and mm["clip.vision.block_count"] == 27
assert mm["clip.vision.embedding_length"] == 1152 and mm["clip.vision.projection_dim"] == 2048
assert mm["clip.vision.feed_forward_length"] == 4304 and mm["clip.vision.attention.head_count"] == 16
print("OK real mmproj header: qwen3vl_merger, 27 blocks, 768 px / 16 px patches, 2x merge, 1152->2048 (b13544 libmtmd)")

tensors = ns1["gguf_tensor_bytes"](shard1)
assert len(tensors) == 911, len(tensors)
td = dict(tensors)
assert td["token_embd.weight"] == 1017118720
mtp_tensors = [(n, b) for n, b in tensors if n.startswith("blk.40.")]
assert len(mtp_tensors) == 30 and sum(b for _, b in mtp_tensors) == 486792192, (len(mtp_tensors), sum(b for _, b in mtp_tensors))
assert any(".nextn." in n for n, _ in mtp_tensors)
assert sum(b for _, b in tensors) == 13375385088
assert ns1["measure_model"]([shard1]) == (13386391840, 0, 1017118720, 486792192)
assert ns1["measure_model"]([shard1, ng_bf16]) == (54347309536, 40960917504, 1017118720, 486792192)
assert ns1["measure_model"]([shard1, ng_q8]) == (35146879456, 21760487424, 1017118720, 486792192)
TRUNK_MIB = (13386391840 - 1017118720 - 486792192) / 1048576
MTP_MIB = 486792192 / 1048576
assert 11300 < TRUNK_MIB < 11360 and abs(TRUNK_MIB - 11332.02) < 0.1, TRUNK_MIB
assert abs(MTP_MIB - 464.24) < 0.1, MTP_MIB
assert abs(TRUNK_MIB / 1024 - 11.066) < 0.02          # 11.88 GB card value incl. alignment
print(f"OK measure_model on real sparse headers: trunk {TRUNK_MIB:.1f} MiB, MTP {MTP_MIB:.1f} MiB (30 tensors), "
      "token_embd 1017 MB, n-gram 40.96 / 21.76 GB")

# ---------------------------------------------------------------- template sanitizer
san_src = c2[c2.index("def sanitize_native_template(t):"):c2.index("def prepare_template():")]
consts = c2[c2.index("_TMPL_THINK_ON_RAISE = "):c2.index("def sanitize_native_template(t):")]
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
assert abs(ns2["kv_mib"](131072, "f16", 10, 2, 256, 0.266) - ((2 * 10 * 2 * 256 * 2.0 * 131072) / 1048576
       + 0.266 * 10 * 131072 * (2.0 / (34 / 32)) / 1024)) < 1e-9
assert ns2["kv_mib"](4096, "f16", 10, 2, 256, 0.266) > ns2["kv_mib"](4096, "q8_0", 10, 2, 256, 0.266) > \
       ns2["kv_mib"](4096, "q4_0", 10, 2, 256, 0.266)
assert ns2["kv_mib"](4096, "f16", 11, 2, 256, 0.266) > ns2["kv_mib"](4096, "f16", 10, 2, 256, 0.266)
ladder = [1048576, 524288, 262144, 229376, 196608, 163840, 131072, 114688, 98304, 81920, 65536, 57344,
          49152, 40960, 32768, 16384, 8192, 4096]
# Extract PROFILE via AST (it is a call to dict(...), not a literal)
prof_src = c2[c2.index("PROFILE = dict("):c2.index("\n)\n", c2.index("PROFILE = dict(")) + 3]
prof_ns = {}
exec(prof_src, prof_ns)
PROFILE = prof_ns["PROFILE"]
assert PROFILE["CTX_LADDER"] == ladder
assert PROFILE["OVERHEAD_MIB"] == 1400 and PROFILE["VISION_MIB"] == 1500 and PROFILE["MTP_MIB"] == 500
assert PROFILE["MIN_GPU_VISION_CTX"] == 262144
assert PROFILE["N_LAYER"] == 40 and PROFILE["FULL_ATTN_INTERVAL"] == 4 and PROFILE["INDEXER_KIB"] == 0.266
MMPROJ_MIB = sizes[MMPROJ_FILE] / 1048576
VISION_GPU_MIB = max(PROFILE["VISION_MIB"], MMPROJ_MIB + 640)
assert 1500 <= VISION_GPU_MIB < 1502


def plan(avail, state, mtp, kv="auto", target=1048576):
    model = TRUNK_MIB + (MTP_MIB if mtp else 0)
    overhead = PROFILE["OVERHEAD_MIB"] + (VISION_GPU_MIB if state == "gpu" else 0) + (PROFILE["MTP_MIB"] if mtp else 0)
    n_attn = PROFILE["N_LAYER"] // PROFILE["FULL_ATTN_INTERVAL"]
    dims = (n_attn + (1 if mtp else 0), PROFILE["N_KV_HEAD"], PROFILE["HEAD_DIM"], PROFILE["INDEXER_KIB"])
    cands = ns2["plan_candidates"](model, avail, ladder, target, kv, dims, overhead, 150,
                                   auto_order=PROFILE["KV_AUTO_ORDER"])
    return cands[0] if cands else None


# Free T4: default = max context, auto KV, MTP off, vision Auto -> CPU (GPU would leave <256K)
assert plan(15360, "cpu", False) == (262144, "q4_0")
assert plan(15109, "cpu", False) == (262144, "q4_0")
assert plan(15360, "cpu", False, "q8_0") == (163840, "q8_0")
assert plan(15109, "cpu", False, "q8_0") == (163840, "q8_0")
assert plan(15360, "cpu", True) == (196608, "q4_0")
assert plan(15109, "cpu", True) == (163840, "q4_0")
assert plan(15360, "gpu", False) == (131072, "q4_0")
assert plan(15109, "gpu", False) == (98304, "q4_0")
assert plan(15360, "gpu", False, "q8_0") == (65536, "q8_0")
assert plan(15360, "gpu", True) == (4096, "q4_0")
assert plan(15360, "gpu", False)[0] < PROFILE["MIN_GPU_VISION_CTX"] <= plan(15360, "cpu", False)[0]
assert plan(24576, "cpu", False) == (1048576, "q4_0")           # L4 24 GB reaches the native 1M window
print("OK planner: T4 IQ2_S default 262,144 (q4_0, vision Auto->CPU), q8_0 163,840, MTP 196,608; "
      "GPU vision 131,072; L4 1,048,576; Auto threshold 262,144")

# ---------------------------------------------------------------- form / profile / commands
c1 = cells[1]
c2 = cells[2]
assert cell_literal(c1, "MODEL_QUANT").split()[0] == "IQ2_S"
assert cell_literal(c1, "NGRAM_TABLE").split()[0] == "BF16"
assert cell_literal(c1, "AUTO_FIT") is True and cell_literal(c1, "DOWNLOAD_VISION") is True
assert cell_literal(c1, "USE_DRIVE_CACHE") is False
assert cell_literal(c1, "MMPROJ_SIZE_GB") == 0.90
assert cell_literal(c1, "LLAMA_TAG") == "b13544"
assert cell_literal(c1, "PREBUILT_TGZ_SIZE") == 254484565 and cell_literal(c1, "CUDART_TGZ_SIZE") == 594373580
for needle in [
    'REPO_ID     = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"',
    'MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"',
    'STAMP       = f"{LLAMA_DIR}/build/qwen4_ista_build_stamp.txt"',
    'CONFIG      = "/content/qwen4_ista_config.json"',
    'CACHE_DIR   = "/content/drive/MyDrive/qwen4_ista_cache"',
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"',
    'os.environ.setdefault("CUDA_CACHE_PATH", "/content/.nv-compute-cache")',
    'with ThreadPoolExecutor(max_workers=5) as ex:',
    '"build": ex.submit(build_job)', '"download": ex.submit(download_job)',
    '"tunnel tool": ex.submit(get_cloudflared)', '"web tools": ex.submit(get_web_deps)',
    '"chat UI": ex.submit(prepare_webui_job)',
    'with ThreadPoolExecutor(max_workers=3) as ex:',
    'mm_fut = ex.submit(download_mmproj, files, token)',
    'shard_fut = ex.submit(fetch, names[0])',
    'ngram_fut = ex.submit(fetch, ngram_rel)',
    'ensure_fast_downloads()',
    'ngram_rel = ngram_name(NGRAM_QUANT)',
    'os.symlink(os.path.relpath(ngram_path, MODEL_DIR), link_path)',
    '"ple": ngram_path, "shard2": link_path, "ngram_quant": NGRAM_QUANT,',
    '"nonple_mib": nonple_mib, "gpu_mib": gpu_mib, "mtp_mib": mtp_mib,',
    '"repo": REPO_ID',
]:
    assert needle in c1, needle

for needle in [
    'VISION = "Auto · GPU encoder when it still leaves 256K+ context, else CPU (default)"',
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
    'PROFILE = dict(', 'NAME="Qwen4-35B-A3B-GSQ-RCO"',
    'FULL_ATTN_INTERVAL=4', 'INDEXER_KIB=0.266', 'MTP_MIB=500', 'VISION_MIB=1500',
    'MIN_GPU_VISION_CTX=262144',
    'CONFIG="/content/qwen4_ista_config.json"',
    'TEMPLATE_STYLE="native"',
    'VISION_MODE = VISION.split()[0].lower()',
    'if VISION_MODE not in ("auto", "gpu", "cpu", "off"):',
    'def planned_ctx(state, target, avail):',
    'def vision_mib(state=None):',
    'if VISION_MODE == "auto" and VISION_STATE == "gpu":',
    'MTP_ON = bool(globals().get("MTP", False))',
    'TRUNK_MIB = float(cfg.get("gpu_mib")',
    'MTP_MIB = float(cfg.get("mtp_mib") or 0)',
    'def model_mib():',
    'return TRUNK_MIB + (MTP_MIB if MTP_ON else 0.0)',
    'plan_candidates(model_mib(), avail',
    'floor = model_mib() + overhead + PLAN_FREE_MIB',
    'if PLE_PATH:\n        opt("--ple", PLE_PATH)',
    'opt("--load-mode", "mmap")', 'opt("--lazy-mode", "on")', 'opt("--no-warmup")',
    'opt("--spec-type", "draft-mtp")', 'opt("--spec-draft-n-max", 3)',
    'opt("--reasoning-effort", REASONING_EFFORT)', 'opt("--reasoning", "on")',
    'opt("--reasoning-budget", REASONING_BUDGET)',
    '"--mmproj", MMPROJ', '"--no-mmproj-offload"', 'opt("--image-max-tokens", IMAGE_MAX_TOKENS)',
    '"--mcp-servers-config"', '"--path", WEBUI_DIR',
    'if PROFILE.get("CONTEXT_SHIFT", True):',
    'CONTEXT_SHIFT=False',
    'cfg.get("repo") != "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"',
    'if not PLE_PATH or not os.path.exists(PLE_PATH):',
    'Missing the shared n-gram / PLE table',
    'if os.path.islink(SHARD2) and os.path.realpath(SHARD2) != os.path.realpath(PLE_PATH):',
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
]:
    assert needle in c2, needle
assert 'STOP_REASONS = ("model failed to load", "chat template error",\n                "model architecture not supported by this llama.cpp build", "vision (mmproj) error")' in c2
assert 'pkill("llama-server")\n    pkill("cloudflared")\n    time.sleep(2)' not in c2
assert c2.index("link_thread.start()") < c2.index("server, CTX, KV = launch_best(TARGET_CONTEXT)")
assert c2.index("link_thread.join()") < c2.index("show_link(public_url,")
assert 'CONTEXT_SHIFT=False' in c2 and 'opt("--context-shift")' in c2

# no stale notebook identity / paths anywhere
for old in ["unsloth/Qwen4", "qwen4_unsloth", "128K", "64K", "131K", "MODEL_MIB", "qwen4_config.json",
            "qwen4_cache", "qwen4_build_stamp", "Uncensored", "AtomicChat", "AD-IQ2", "b12987"]:
    assert old not in c1, (old, "cell1")
    assert old not in c2, (old, "cell2")
# markdown
for needle in ["**IQ2_S (default)**", "Gated DeltaNet", "Qwen Sparse Attention", "per_layer_token_embd",
               "--lazy-mode on", "qwen3vl_merger", "reasoning_effort", "xhigh", "131,072", "1,048,576",
               "AUTO_FIT", "40.96 GB", "21.76 GB", "262K tokens at 4-bit KV", "~164K at q8_0", "256K tokens",
               "background", "--ple", "b13544", "nextn_predict_layers=1", "draft-mtp"]:
    assert needle in cells[0], needle
for needle in ["IQ2_S", "shard 2", "PLE", "vision", "MTP", "b13544", "262K", "Q8_0", "40.96", "--ple",
               "background", "reconnects"]:
    assert needle in cells[3], needle
for old in ["Uncensored", "AtomicChat", "unsloth/Qwen4"]:
    assert old not in cells[0] and old not in cells[3]
print("OK form defaults (IQ2_S, BF16 n-gram, Max context, xhigh, vision Auto 256K, MTP off, auto KV), "
      "n-gram/PLE flags + symlink, MTP-aware model_mib, background Cloudflare link, no stale paths")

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
    optional_flags = cell_literal(c2, "OPTIONAL_FLAGS")
    assert "--ple" in optional_flags and "--no-mmproj-offload" in optional_flags
    opt_flags = set(re.findall(r'opt\("(--[a-z0-9-]+)"', c2))
    assert {"--ple", "--load-mode", "--lazy-mode", "--no-warmup", "--spec-type", "--spec-draft-n-max",
            "--reasoning", "--reasoning-effort", "--reasoning-budget", "--no-mmproj-offload",
            "--image-max-tokens", "--chat-template-file", "--ui-config"} <= opt_flags
    for flag in sorted(optional_flags | opt_flags):
        assert flag in help_txt, flag
    for flag in ["--mmproj", "--mcp-servers-config", "--path", "--jinja", "--parallel", "--host", "--port", "--alias"]:
        assert flag in help_txt, flag
    for choice in ["mmap", "on", "draft-mtp"]:
        assert choice in help_txt, choice
    print(f"OK b13544 accepts every Cell 2 flag ({len(optional_flags | opt_flags)} optional/flags incl. --ple, "
          "--load-mode mmap, --lazy-mode on, --spec-type draft-mtp, --spec-draft-n-max 3)")

    def run_server(port, tpl, extra=()):
        log = f"/tmp/opencode/istav_{port}.log"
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

    tpl = "/tmp/opencode/istav_san.jinja"
    open(tpl, "w").write(san)
    PORT = 8171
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
        # the chat UI's enable_thinking=false toggle is coerced to off instead of raising
        code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                                    "chat_template_kwargs": {"enable_thinking": False}})
        assert code == 200 and "Reasoning effort is set to off." in body, (code, body[:400])
        # tool history renders with Qwen4's native <tool_call>/<function=...> XML format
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
        print("OK b13544 + sanitized ISTA template: xhigh/high/low render, enable_thinking=false coerces to off "
              "(no 400), native Qwen4 <tool_call>/<function=web_search>/<parameter=query> renders, tools advertised")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    # Off level: the exact flags Cell 2 passes must start and force effort=off
    PORT = 8172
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
print("\nALL ISTA VERIFICATION CHECKS PASSED")
