#!/usr/bin/env python3
"""Verification for Kujirachan_Muse-Glimmer-1.5-30B-CHiPS-Abliterated_Colab_Chat_v1.ipynb
(offline + optional live Hugging Face listing + real local llama.cpp b13544 server; no GPU needed)."""
import ast
import json
import os
import pathlib
import re
import struct
import sys
import types
import urllib.error
import urllib.request
import zlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "Kujirachan_Muse-Glimmer-1.5-30B-CHiPS-Abliterated_Colab_Chat_v1.ipynb"
nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]

# ---------------------------------------------------------------- structure / metadata
assert len(cells) == 4
assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code", "markdown"]
assert nb["metadata"]["colab"]["gpuType"] == "T4"
assert nb["metadata"]["colab"]["name"] == NB.name
for i in (1, 2):
    ast.parse(cells[i])
print("OK notebook structure: 4 cells, markdown/code/code/markdown, T4 metadata, both code cells parse")

# ---------------------------------------------------------------- PURE blocks / template
def pure_block(text):
    a = text.index("# ==== PURE-BEGIN")
    b = text.index("# ==== PURE-END ====")
    return text[a:b]


ns1, ns2 = {}, {}
exec(pure_block(cells[1]), ns1)
exec(pure_block(cells[2]), ns2)
assert pure_block(cells[1]) == pure_block(cells[2]), "pure blocks should stay identical in both code cells"
assert ns1["MUSE_TOOL_TEMPLATE"] == ns2["MUSE_TOOL_TEMPLATE"]


def extract_template(text):
    start_tag = 'MUSE_TOOL_TEMPLATE = r"""'
    s = text.index(start_tag) + len(start_tag)
    e = text.index('\n"""', s)
    return text[s:e]


t1, t2 = extract_template(cells[1]), extract_template(cells[2])
assert t1 == t2 and len(t1) > 10000
assert "to=commentary" not in t1 and "<atem:function_calls>" in t1 and "<|eom|>" in t1
ref = json.loads((ROOT / "unsloth_Muse-Glimmer-1.5-30B_Colab_Chat_v1.ipynb").read_text())
ref_c1 = "".join(ref["cells"][1]["source"])
ref_t = extract_template(ref_c1)
assert t1 == ref_t, "the bundled Muse tool template must be unchanged from the verified reference"
print(f"OK MUSE_TOOL_TEMPLATE byte-identical in both cells and in the reference ({len(t1)} chars), ATEM/tool protocol intact")

# ---------------------------------------------------------------- repo listings
chips_tree = json.loads((HERE / "chips_tree.json").read_text())
unsloth_tree = json.loads((HERE / "unsloth_tree.json").read_text())
chips_files = [x["path"] for x in chips_tree]
unsloth_files = [x["path"] for x in unsloth_tree]
chips_sizes = {x["path"]: x["size"] for x in chips_tree if "size" in x}
unsloth_sizes = {x["path"]: x["size"] for x in unsloth_tree if "size" in x}
CHIPS_REPO = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF"
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"


def cell1_literal(name):
    tree = ast.parse(cells[1])
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def all_dropdown_options(name):
    """All strings of the #@param [...] list on the line that assigns `name`."""
    for line in cells[1].splitlines():
        if line.startswith(name + " = ") and "#@param [" in line:
            body = line[line.index("#@param [") + len("#@param ["):line.rindex("]")]
            return ast.literal_eval("[" + body + "]")
    raise KeyError(name)


# ---------------------------------------------------------------- defaults / form
MODEL_OPTS = all_dropdown_options("MODEL_QUANT")
MMPROJ_OPTS = all_dropdown_options("MMPROJ_QUANT")
assert MODEL_OPTS[0] == 'UD-IQ2_XS · 11.51 GB · default, best balance on a 15 GB T4', MODEL_OPTS[0]
assert cell1_literal("MODEL_QUANT") == MODEL_OPTS[0]
assert len(MODEL_OPTS) == 16 and len(set(MODEL_OPTS)) == 16
quant_tokens = [o.split()[0] for o in MODEL_OPTS]
assert quant_tokens[0] == "UD-IQ2_XS"
assert set(quant_tokens) == {"UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-IQ3_M",
                             "UD-Q3_K_XL", "UD-IQ4_XS", "UD-Q4_K_XL", "NVFP4", "UD-Q5_K_M", "UD-Q5_K_L",
                             "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0", "BF16"}
assert len(set(quant_tokens)) == 16
assert MMPROJ_OPTS[0].startswith("Q4_K_M · 1.66 GB") and len(MMPROJ_OPTS) == 3
assert [o.split()[0] for o in MMPROJ_OPTS] == ["Q4_K_M", "Q8_0", "BF16"]

PREF = cell1_literal("PREFERENCE")
SIZE = cell1_literal("SIZE_GB")
assert cell1_literal("MMPROJ_QUANT") == MMPROJ_OPTS[0]
assert cell1_literal("MMPROJ_PREFERENCE") == ["Q4_K_M", "Q8_0", "BF16"]
assert cell1_literal("MMPROJ_SIZE_GB") == {"Q4_K_M": 1.66, "Q8_0": 2.06, "BF16": 3.85}
assert PREF[0] == "UD-IQ2_XS" and set(PREF) == set(SIZE) == set(quant_tokens) and len(PREF) == 16
# sizes in the dropdown labels and in SIZE_GB must match the real repo files (exact same bytes as Unsloth)
for q in PREF:
    f = f"Muse-Glimmer-1.5-30B-CHiPS-Abliterated-{q}.gguf"
    base = f"Muse-Glimmer-1.5-30B-{q}.gguf"
    assert f in chips_files, f
    assert chips_sizes[f] == unsloth_sizes[base], q                       # "exact same size" as Unsloth
    assert abs(SIZE[q] - round(chips_sizes[f] / 1e9, 2)) < 0.011, (q, SIZE[q], chips_sizes[f] / 1e9)
for o in MODEL_OPTS:
    q, gb = o.split()[0], float(o.split("·")[1].split("GB")[0])
    assert abs(gb - SIZE[q]) < 0.02, (q, gb, SIZE[q])
print("OK defaults: MODEL_QUANT=UD-IQ2_XS (16 options, all present in the CHiPS repo with exact Unsloth sizes), "
      "MMPROJ_QUANT=Q4_K_M, PREFERENCE/SIZE_GB consistent")

# ---------------------------------------------------------------- pick_gguf
pick_gguf = ns1["pick_gguf"]
default_name = "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XS.gguf"
assert pick_gguf(chips_files, "UD-IQ2_XS", PREF, exact_name=default_name) == (default_name, "UD-IQ2_XS")
for q in PREF:
    assert pick_gguf(chips_files, q, PREF) == (f"Muse-Glimmer-1.5-30B-CHiPS-Abliterated-{q}.gguf", q), q
# default missing -> next in PREFERENCE = UD-IQ2_XXS (smallest, always fits a T4)
no_default = [f for f in chips_files if not f.endswith("-UD-IQ2_XS.gguf")]
assert pick_gguf(no_default, "UD-IQ2_XS", PREF) == ("Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XXS.gguf", "UD-IQ2_XXS")
assert pick_gguf(no_default, "UD-IQ2_XS", PREF, exact_name=default_name) == (
    "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XXS.gguf", "UD-IQ2_XXS")
# quant-token boundaries: UD-IQ2_XS must not match UD-IQ2_XXS / UD-IQ2_XS_extra, UD-Q2_K_XL must not match Q2_K
assert pick_gguf(["x-UD-IQ2_XXS.gguf"], "UD-IQ2_XS", PREF) == ("x-UD-IQ2_XXS.gguf", "UD-IQ2_XXS")
assert pick_gguf(["x-UD-IQ2_XS_extra.gguf"], "UD-IQ2_XS", PREF) is None, "underscore boundary must reject _extra"
assert pick_gguf(["x-UD-Q2_K_XL.gguf"], "UD-Q2_K_XL", PREF) == ("x-UD-Q2_K_XL.gguf", "UD-Q2_K_XL")
assert pick_gguf(["x-Q4_K_M_extra.gguf"], "UD-Q4_K_XL", PREF) is None
# non-model files are never picked
assert pick_gguf(["mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"], "Q8_0", PREF) is None
assert pick_gguf(["dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "mtp-x-Q8_0.gguf", "m-00001-of-00002.gguf"], "Q8_0", PREF) is None
assert pick_gguf(["Muse-Glimmer-1.5-30B-CHiPS-Abliterated-LoRA.gguf"], "UD-IQ2_XS", PREF) is None
assert pick_gguf(["Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XS-LoRA.gguf", default_name], "UD-IQ2_XS", PREF) == (default_name, "UD-IQ2_XS")
# unsloth's listing does not contain the CHiPS default -> never invent it
assert pick_gguf(unsloth_files, "UD-IQ2_XS", PREF, exact_name=default_name) == ("Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf", "UD-IQ2_XS")
print("OK pick_gguf: exact default UD-IQ2_XS, all 16 quants, token boundaries (incl. _extra), mmproj/dflash/mtp/lora/shard exclusion, fallback")

# ---------------------------------------------------------------- pick_mmproj
pick_mmproj = ns1["pick_mmproj"]
PREF_MM = cell1_literal("MMPROJ_PREFERENCE")
assert pick_mmproj(chips_files, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", PREF_MM) == ""   # CHiPS ships no mmproj
assert not any(f.startswith("mmproj") for f in chips_files), "CHiPS repo unexpectedly ships an mmproj"
assert pick_mmproj(unsloth_files, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
assert pick_mmproj(unsloth_files, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
assert pick_mmproj(unsloth_files, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
only_q8 = [f for f in unsloth_files if "Q4_K_M" not in f]
assert pick_mmproj(only_q8, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
only_bf = [f for f in unsloth_files if f.startswith("mmproj") and "BF16" in f]
assert pick_mmproj(only_bf, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
assert pick_mmproj([], "x", PREF_MM) == ""
for q in PREF_MM:
    assert f"mmproj-Muse-Glimmer-1.5-30B-{q}.gguf" in unsloth_files
print("OK pick_mmproj: CHiPS listing has no projector; Unsloth listing provides Q4_K_M / Q8_0 / BF16 with preference fallback")

# ---------------------------------------------------------------- KV / planner math
assert ns1["kv_layout"](52, {"SWA_PERIOD": 4}) == (13, 39)
assert ns1["swa_cache_cells"](1048576, 2048, 512) == 2560
assert ns1["swa_cache_cells"](262144, 2048, 512) == 2560
assert ns1["swa_cache_cells"](4096, 2048, 512) == 2560
assert ns1["swa_cache_cells"](1024, 2048, 512) == 1024
dims = (13, 39, 2, 128)
ctx, swa = 131072, 2560
expected_f16 = (13 * 2 * 2 * 128 * 2 * ctx + 39 * 2 * 2 * 128 * 2 * swa) / 1048576.0
assert abs(ns1["kv_mib"](ctx, "f16", dims, swa) - expected_f16) < 1e-9 and abs(expected_f16 - 1761.5) < 1e-9
assert abs(ns1["kv_mib"](ctx, "q8_0", dims, swa) - expected_f16 * (34 / 32) / 2) < 1e-9
assert abs(ns1["kv_mib"](ctx, "q4_0", dims, swa) - expected_f16 * (18 / 32) / 2) < 1e-9
assert ns1["yarn_args"](1048576, 0) == []
assert ns1["tool_cap_chars"](131072) == 30000 and ns1["tool_cap_chars"](4096) == 5000
assert ns1["parse_fit_params"]("CUDA0 10975 1762 800\nCUDA1 1024 100 50\nHost 1 2 5\n") == {"model": 11999, "context": 1862, "compute": 850}
assert ns1["parse_fit_params"]("no rows") is None
ladder = [1048576, 524288, 262144, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]
model_mib = chips_sizes[default_name] / 1048576
vis_mib = unsloth_sizes["mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"] / 1048576
overhead = 1300 + vis_mib + 550
kw = dict(auto_order=["f16", "q8_0", "q4_0"], swa_window=2048, swa_ubatch=512)
c15360 = ns1["plan_candidates"](model_mib, 15360, ladder, 1048576, "auto", dims, overhead, 350, **kw)
assert c15360[0] == (131072, "q4_0"), c15360[:5]
c15000 = ns1["plan_candidates"](model_mib, 15000, ladder, 1048576, "auto", dims, overhead, 350, **kw)
assert c15000[0] == (49152, "q4_0"), c15000[:5]
assert c15360[-1][1] == "q4_0"
# smaller default option leaves more room; Max still starts at the top of the ladder
xxs_mib = chips_sizes["Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XXS.gguf"] / 1048576
c_xxs = ns1["plan_candidates"](xxs_mib, 15360, ladder, 1048576, "auto", dims, overhead, 350, **kw)
assert c_xxs[0][0] >= c15360[0][0] and c_xxs[0][1] in ("f16", "q8_0", "q4_0"), c_xxs[:3]
print("OK KV/planner math: 13 global + 39 SWA layers, 2,560 SWA cells, exact f16/q8_0/q4_0 formulas; "
      "default plan 131,072 @ q4_0 on a 15,360 MiB T4 (49,152 @ q4_0 at the 15,000 MiB estimate)")

# ---------------------------------------------------------------- GGUF metadata of the real default file
PREFIXES = ("general.", "tokenizer.", "muse-glimmer.")
meta = ns1["read_gguf_meta"](str(HERE / "chips_iq2xs_head.bin"), want_prefixes=PREFIXES)
assert meta["general.architecture"] == "muse-glimmer"
assert meta["general.name"] == "Muse-Glimmer-1.5-30B" and meta["general.license"] == "apache-2.0"
assert meta["muse-glimmer.block_count"] == 52 and meta["muse-glimmer.attention.head_count_kv"] == 2
assert meta["muse-glimmer.attention.key_length"] == 128 and meta["muse-glimmer.context_length"] == 1048576
assert meta["muse-glimmer.attention.sliding_window"] == 2048
assert ns1["model_dims"](meta, {"N_LAYER": 52, "N_KV_HEAD": 2, "HEAD_DIM": 128}) == (52, 2, 128, 1048576)
assert "reasoning_effort" in meta["tokenizer.chat_template"]
assert meta["tokenizer.chat_template"] == (HERE / "chips_template_from_gguf.jinja").read_text()
# the CHiPS GGUF header is byte-identical to Unsloth's UD-IQ2_XS header (metadata, tokenizer info, template)
assert (HERE / "chips_iq2xs_head.bin").read_bytes() == (HERE / "unsloth_iq2xs_head.bin").read_bytes()
assert meta["tokenizer.chat_template"] == (HERE / "unsloth_template_from_gguf.jinja").read_text()
print("OK real CHiPS UD-IQ2_XS GGUF header: muse-glimmer, 52 layers, 2 KV heads, head dim 128, native ctx 1,048,576, "
      "sliding window 2,048; first 32 MB byte-identical to Unsloth's UD-IQ2_XS (metadata/tokenizer/template)")

# ---------------------------------------------------------------- tiny PNG
png = ns1["make_png_solid"](128, 128, (220, 20, 20))
assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (128, 128)
assert b"IDAT" in png and png.endswith(b"IEND\xaeB`\x82")
assert zlib.decompress(png[png.index(b"IDAT") + 4:png.index(b"IDAT") + 4 + struct.unpack(">I", png[png.index(b"IDAT") - 4:png.index(b"IDAT")])[0]])[:4] == b"\x00\xdc\x14\x14"
print("OK make_png_solid produces a valid 128x128 red PNG")

# ---------------------------------------------------------------- form defaults / constants / parallel system
c1, c2 = cells[1], cells[2]
for needle in [
    'REPO_ID   = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF"',
    'MMPROJ_REPO_ID = "unsloth/Muse-Glimmer-1.5-30B-GGUF"',
    'FILENAME  = f"Muse-Glimmer-1.5-30B-CHiPS-Abliterated-{QUANT}.gguf"',
    'MMPROJ_FILE = f"mmproj-Muse-Glimmer-1.5-30B-{MMPROJ_QUANT}.gguf"',
    'STAMP     = f"{LLAMA_DIR}/build/muse_chips_build_stamp.txt"',
    'CONFIG    = "/content/muse_chips_config.json"',
    'CACHE_DIR = "/content/drive/MyDrive/muse_chips_cache"',
    'LLAMA_TAG = "b13544"',
    'os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"',
    'from concurrent.futures import ThreadPoolExecutor',
    'with ThreadPoolExecutor(max_workers=5) as ex:',
    '"build": ex.submit(build_job)', '"download": ex.submit(download_job)',
    '"tunnel tool": ex.submit(get_cloudflared)', '"web tools": ex.submit(get_web_deps)',
    '"chat UI": ex.submit(ui_job)',
    'with ThreadPoolExecutor(max_workers=2) as ex:',
    'mmproj = ex.submit(download_mmproj, files, token)',
    'fast = threading.Thread(target=ensure_fast_download, daemon=True)',
    'def ensure_fast_download',
    'if __name__ == "__main__":\n    main()',
]:
    assert needle in c1, needle
assert 'CONFIG="/content/muse_chips_config.json"' in c2
for needle in [
    'VISION = True #@param {type:"boolean"}',
    'CONTEXT_WINDOW = "Max · 1048576, the native limit (default)"',
    'KV_CACHE = "auto · best precision that fits the chosen context (default)"',
    'REASONING = "Max · xhigh, strength 512 (default)"',
    'WEB_SEARCH = "Parallel · free, no key needed (default)"',
    'AUTO_FALLBACK = True #@param {type:"boolean"}',
    'PUBLIC_LINK = "Cloudflare · no account, new link each run (default)"',
    'SHOW_INLINE = True #@param {type:"boolean"}',
    'MAX_TOKENS = 81920', 'IMAGE_MAX_TOKENS = 1024',
    'TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 64, 0.0', 'REPEAT_PENALTY   = 1.0',
    'USE_BUNDLED_TEMPLATE = True', 'N_LAYER=52, N_KV_HEAD=2, HEAD_DIM=128', 'SWA_PERIOD=4',
    'SWA_WINDOW=2048', 'SWA_UBATCH=512', 'YARN_BASE=0',
    'CTX_LADDER=[1048576, 524288, 262144, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]',
    'KV_AUTO_ORDER=["f16", "q8_0", "q4_0"]', 'OVERHEAD_MIB=1300', 'DRIVER_MIB=350',
    'VISION_COMPUTE_MIB=550', 'CONTEXT_SHIFT=False', 'NATIVE_REASONING=True', 'TEMPLATE_STYLE="muse"',
    'opt("--fit", "off")', 'opt("--reasoning-effort", REASONING_EFFORT)', '"-fa", "on", "-ctk", kv, "-ctv", kv, "--jinja"',
    '"--mcp-servers-config"', '"--path", WEBUI_DIR', '"--image-max-tokens", IMAGE_MAX_TOKENS', '"--mmproj", MMPROJ', '"--no-mmproj-offload"',
]:
    assert needle in c2, needle
# nothing stale from the unsloth notebook's own paths may leak in (apart from the intended Unsloth projector repo)
for old in ["muse_glimmer_config", "muse_glimmer_cache", "muse_glimmer_build", "MyDrive/muse_glimmer_cache",
            "muse_glimmer_build_stamp.txt", "AtomicChat", "Kujirachan/Muse-Glimmer-1.5-30B-GGUF"]:
    assert old not in c1 and old not in c2, old
assert c1.count("MMPROJ_REPO_ID") >= 3 and c2.count("MMPROJ_REPO_ID") == 0
assert c1.count("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF") == 1  # only REPO_ID in the code
assert c1.count("muse_chips_config.json") == 1 and c2.count("muse_chips_config.json") == 1
assert cells[1].count('unsloth/Muse-Glimmer-1.5-30B-GGUF') == 3   # comment header + MMPROJ_REPO_ID + docstring
print("OK form defaults (Max context, Max reasoning, Parallel web search, vision on), unique paths, 5-job + 2-worker parallel download, hf_xet")

# ---------------------------------------------------------------- markdown checks
cell0, cell3 = cells[0], cells[3]
for needle in ["**UD-IQ2_XS**", "CHiPS-Abliterated", "Kujirachan", "0 of 90", "75 of 90", "30 of 30", "+10.9%",
               "13 of 731", "1,048,576", "xhigh", "Q4_K_M", "mmproj", "no `mmproj`", "Unsloth",
               "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XS.gguf", "11.51 GB", "apache-2.0", "PR #35153"]:
    assert needle in cell0, needle
for needle in ["Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF", "no `mmproj`", "unsloth/Muse-Glimmer-1.5-30B-GGUF",
               "Q4_K_M", "Q8_0", "BF16", "0/90", "75/90", "+10.9%", "byte-identical", "64K–131K"]:
    assert needle in cell3, needle
assert "Cluster" not in cell0
assert "**UD-IQ2_XS**" in cell0.splitlines()[0]
print("OK markdown: CHiPS facts, default quant, cross-repo projector, troubleshooting entries")

# ---------------------------------------------------------------- download_mmproj with a stub huggingface_hub
fn_srcs = {}
tree = ast.parse(c1)
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("download_mmproj", "_download_mmproj_from"):
        fn_srcs[node.name] = ast.get_source_segment(c1, node)
assert set(fn_srcs) == {"download_mmproj", "_download_mmproj_from"}
stub = types.ModuleType("huggingface_hub")
calls, list_calls = [], []


def run_download(chips_listing, list_fn_, download_fn, q="Q4_K_M", vision=True):
    calls.clear(); list_calls.clear()
    stub.list_repo_files = list_fn_
    stub.hf_hub_download = download_fn
    sys.modules["huggingface_hub"] = stub
    g = {"DOWNLOAD_VISION": vision, "MMPROJ_QUANT": q, "MMPROJ_PREFERENCE": PREF_MM,
         "MMPROJ_FILE": f"mmproj-Muse-Glimmer-1.5-30B-{q}.gguf", "REPO_ID": CHIPS_REPO, "MMPROJ_REPO_ID": UNSLOTH_REPO,
         "MODEL_DIR": "/content/models", "time": types.SimpleNamespace(sleep=lambda s: None),
         "pick_mmproj": pick_mmproj, "print": lambda *a, **k: None}
    exec(fn_srcs["_download_mmproj_from"], g)
    exec(fn_srcs["download_mmproj"], g)
    return g["download_mmproj"](chips_listing, None)


def list_fn(repo, token=None):
    list_calls.append(repo)
    if repo == UNSLOTH_REPO:
        return unsloth_files
    if repo == CHIPS_REPO:
        return chips_files
    raise RuntimeError("unexpected repo " + repo)


def dl_fn(repo, name, local_dir=None, token=None):
    calls.append((repo, name, local_dir))
    return f"{local_dir}/{name}"


# default: CHiPS listing has no mmproj -> Unsloth listing -> Q4_K_M
out = run_download(chips_files, list_fn, dl_fn)
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", out
assert list_calls == [UNSLOTH_REPO], list_calls
assert calls == [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "/content/models")], calls
print("OK download_mmproj: CHiPS listing has no projector -> lists Unsloth -> downloads Q4_K_M into /content/models")

# download vision off -> nothing listed, nothing downloaded
out = run_download(chips_files, list_fn, dl_fn, vision=False)
assert out == "" and not calls and not list_calls
print("OK download_mmproj: DOWNLOAD_VISION=False returns '' without listing or downloading")

# all 3 projector options
for q in PREF_MM:
    out = run_download(chips_files, list_fn, dl_fn, q=q)
    assert out == f"/content/models/mmproj-Muse-Glimmer-1.5-30B-{q}.gguf" and calls == [(UNSLOTH_REPO, f"mmproj-Muse-Glimmer-1.5-30B-{q}.gguf", "/content/models")], (q, out, calls)
print("OK download_mmproj: Q4_K_M / Q8_0 / BF16 all resolve to the Unsloth projector")

# listing without Q4_K_M -> preference fallback Q8_0; only BF16 -> BF16
no_q4 = [f for f in unsloth_files if "Q4_K_M" not in f]
out = run_download(chips_files, lambda repo, token=None: (list_calls.append(repo), no_q4)[1], dl_fn, q="Q4_K_M")
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", out
out = run_download(chips_files, lambda repo, token=None: (list_calls.append(repo), only_bf)[1], dl_fn, q="Q4_K_M")
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", out
print("OK download_mmproj: missing Q4_K_M falls back to Q8_0, then BF16 (from the Unsloth listing)")

# a projector added to the CHiPS repo later is used first
chips_with_mm = chips_files + ["mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"]
out = run_download(chips_with_mm, list_fn, dl_fn)
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
assert calls == [(CHIPS_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "/content/models")] and list_calls == [], (calls, list_calls)
print("OK download_mmproj: if the CHiPS repo ever ships a projector it is used first (no Unsloth listing)")

# CHiPS projector listed but its download fails 3 times -> falls through to Unsloth
def dl_fail_chips(repo, name, local_dir=None, token=None):
    calls.append((repo, name, local_dir))
    if repo == CHIPS_REPO:
        raise RuntimeError("simulated CHiPS failure")
    return f"{local_dir}/{name}"
out = run_download(chips_with_mm, list_fn, dl_fail_chips)
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", out
assert calls[:3] == [(CHIPS_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "/content/models")] * 3, calls
assert calls[3] == (UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "/content/models") and list_calls == [UNSLOTH_REPO]
print("OK download_mmproj: CHiPS projector failure (3 tries) falls back to the Unsloth projector")

# Unsloth listing fails -> direct attempt of the standard name; success and failure paths
def list_fail(repo, token=None):
    list_calls.append(repo); raise RuntimeError("offline")
out = run_download(chips_files, list_fail, dl_fn)
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" and list_calls == [UNSLOTH_REPO]
assert calls == [(UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "/content/models")], calls


def dl_fail_all(repo, name, local_dir=None, token=None):
    calls.append((repo, name, local_dir)); raise RuntimeError("offline")
out = run_download(chips_files, list_fail, dl_fail_all)
assert out == "" and len(calls) == 3, (out, calls)
out = run_download(chips_files, list_fn, dl_fail_all)
assert out == "" and len(calls) == 3, (out, calls)   # only Unsloth is attempted (CHiPS has no projector)
print("OK download_mmproj: listing failure -> standard-name direct try; all failures -> '' (text-only, never fatal)")

# ---------------------------------------------------------------- download_model (model + mmproj in parallel, stale quant cleanup)
import tempfile
import threading
dm_src = None
for node in ast.parse(c1).body:
    if isinstance(node, ast.FunctionDef) and node.name == "download_model":
        dm_src = ast.get_source_segment(c1, node)
assert dm_src and 'with ThreadPoolExecutor(max_workers=2) as ex:' in dm_src
tmp_models = tempfile.mkdtemp(prefix="chips_models_")
open(os.path.join(tmp_models, "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XXS.gguf"), "wb").write(b"old")
open(os.path.join(tmp_models, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"), "wb").write(b"keep")
model_started, mm_started = threading.Event(), threading.Event()
events = []


def stub_list(repo, token=None):
    return list_fn(repo, token)


def stub_dl(repo, name, local_dir=None, token=None):
    events.append(("start", repo, name))
    if name.startswith("mmproj"):
        mm_started.set()
        assert model_started.wait(5), "mmproj download did not overlap the model download"
    else:
        model_started.set()
        assert mm_started.wait(5), "model download did not overlap the mmproj download"
    p = os.path.join(local_dir, name)
    open(p, "wb").write(b"x")
    events.append(("done", repo, name))
    return p


stub.list_repo_files = stub_list
stub.hf_hub_download = stub_dl
sys.modules["huggingface_hub"] = stub
g = {"os": os, "time": types.SimpleNamespace(sleep=lambda s: None), "ThreadPoolExecutor": __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor,
     "pick_gguf": pick_gguf, "pick_mmproj": pick_mmproj, "PREFERENCE": PREF, "REPO_ID": CHIPS_REPO, "MMPROJ_REPO_ID": UNSLOTH_REPO,
     "FILENAME": default_name, "QUANT": "UD-IQ2_XS", "MODEL_DIR": tmp_models,
     "DOWNLOAD_VISION": True, "MMPROJ_QUANT": "Q4_K_M", "MMPROJ_PREFERENCE": PREF_MM,
     "MMPROJ_FILE": "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
     "pip_install": lambda pk: (True, ""), "hf_token": lambda: "", "print": lambda *a, **k: None}
exec(fn_srcs["_download_mmproj_from"], g)
exec(fn_srcs["download_mmproj"], g)
exec(dm_src, g)
mpath, quant_used, mmproj_path = g["download_model"]()
assert mpath == os.path.join(tmp_models, default_name) and quant_used == "UD-IQ2_XS"
assert mmproj_path == os.path.join(tmp_models, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
starts = [e for e in events if e[0] == "start"]
assert ("start", CHIPS_REPO, default_name) in starts and ("start", UNSLOTH_REPO, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf") in starts, events
assert not os.path.exists(os.path.join(tmp_models, "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ2_XXS.gguf")), "stale quant should be removed"
assert os.path.exists(os.path.join(tmp_models, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")), "mmproj must not be deleted"
print("OK download_model: CHiPS model + Unsloth mmproj download CONCURRENTLY (2-worker pool), stale quant removed, mmproj kept")

# ---------------------------------------------------------------- real llama.cpp b13544 (local CPU build + tiny.gguf)
import shutil
import signal
import subprocess
import time


def find_llama():
    for p in (HERE / "llama-b13544", ROOT / "_muse_work" / "llama-b13544"):
        if (p / "llama-server").exists() and (p / "llama-fit-params").exists():
            return p
    return None


BIN_DIR = find_llama()
TINY = None
for t in (HERE / "tiny.gguf", ROOT / "_muse_work" / "tiny.gguf"):
    if t.exists():
        TINY = t
        break
if BIN_DIR is None or TINY is None:
    print("SKIP local llama.cpp runtime checks (no b13544 build / tiny.gguf here)")
else:
    srv_help = subprocess.run([str(BIN_DIR / "llama-server"), "--help"], capture_output=True, text=True).stdout
    fit_help = subprocess.run([str(BIN_DIR / "llama-fit-params"), "--help"], capture_output=True, text=True).stdout
    for flag in ["--fit", "--cache-ram", "--sse-ping-interval", "--cors-origins", "--ui-config", "--chat-template-file",
                 "--temp", "--top-p", "--top-k", "--min-p", "--repeat-penalty", "--presence-penalty", "--reasoning-effort",
                 "--mmproj", "--mmproj-offload", "--no-mmproj-offload", "--image-max-tokens", "--mcp-servers-config",
                 "--context-shift", "--keep", "--path", "--jinja", "-ctk", "-ctv", "-fa", "-ngl", "--alias", "--host", "--port"]:
        assert flag in srv_help, flag
    for flag in ["-ngl", "-np", "-b", "-ub", "-ctk", "-ctv", "-fa", "--fit-print"]:
        assert flag in fit_help, flag
    print("OK llama.cpp b13544 binaries accept every flag Cell 2 / the fit probe passes")

    # llama-fit-params probe command runs and prints the (device, model, context, compute) rows
    p = subprocess.run([str(BIN_DIR / "llama-fit-params"), "-m", str(TINY), "-c", "4096", "-ngl", "99", "-np", "1",
                        "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16", "-fa", "on", "--fit-print", "on"],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "device, model, context, compute" in (p.stdout + p.stderr), (p.stdout + p.stderr)[-500:]
    print("OK llama-fit-params probe command runs and prints device/model/context/compute rows")

    def run_server(port, tpl, extra=()):
        log = f"/tmp/opencode/verify_chips_{port}.log"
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

    tpl_file = "/tmp/opencode/verify_chips_tpl.jinja"
    open(tpl_file, "w").write(t1)
    PORT = 8133
    proc, logtxt = run_server(PORT, tpl_file, ["--reasoning-effort", "xhigh"])
    try:
        assert "Using specialized template: Muse Glimmer" in logtxt, logtxt[:800]
        props = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=10).read())
        caps = props["chat_template_caps"]
        assert caps["reasoning_effort_levels"] == ["low", "medium", "high", "xhigh"], caps
        assert caps["supports_tools"] and caps["supports_parallel_tool_calls"] and caps["supports_reasoning_effort"], caps
        for eff, strength in (("low", "8"), ("medium", "32"), ("high", "256"), ("xhigh", "512")):
            code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                                        "chat_template_kwargs": {"reasoning_effort": eff}})
            assert code == 200 and f"Reasoning strength: {strength}." in body, (eff, body[:300])
        code, body = post(PORT, "/apply-template", {"messages": [{"role": "user", "content": "hi"}]})
        assert code == 200 and "Reasoning strength: 512." in body, body[:300]   # server default = xhigh (Max)
        tools = [{"type": "function", "function": {"name": "web_search", "description": "Search the web.",
                  "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
        hist = [
            {"role": "system", "content": "You are Muse-Glimmer."},
            {"role": "user", "content": "what is new?"},
            {"role": "assistant", "content": "Let me search.", "reasoning_content": "I should search.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": "{\"query\":\"x\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "result text"},
            {"role": "assistant", "content": "The answer."},
        ]
        code, body = post(PORT, "/apply-template", {"messages": hist, "tools": tools, "chat_template_kwargs": {"reasoning_effort": "low"}})
        assert code == 200, body[:500]
        prompt = json.loads(body)["prompt"]
        assert "<atem:function_calls>" in prompt and "to=commentary" not in prompt
        assert "to=user<|message|>Let me search.<|eom|>" in prompt and '<tool_output name="web_search">' in prompt
        assert "<|start|>assistant to=web_search<|message|><atem:function_calls>" in prompt
        assert "'image_url'" in t1 and "<|patch|>" in t1 and "<|video|>" in t1
        # a tool-forced completion runs under the non-lazy grammar (tiny weights -> a parse error is expected, but
        # never a template / schema / bad-request error)
        code, body = post(PORT, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": tools,
                                                         "tool_choice": "required", "max_tokens": 4, "temperature": 0})
        assert code in (200, 500) and "Jinja" not in body and "template" not in body.lower(), (code, body[:400])
        # the reasoning_effort request field used by vision_test / smoke_test is accepted (500 here only because the
        # 260K tiny model's output does not match the Muse parser; a 400 would mean the field was rejected)
        code, body = post(PORT, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                         "max_tokens": 3, "temperature": 0, "reasoning_effort": "low"})
        assert code != 400 and "reasoning_effort" not in body, (code, body[:300])
        print("OK llama-server b13544 + bundled template: Muse Glimmer parser, xhigh default (512), low/medium/high/xhigh caps, "
              "tool history + inform-then-act rendering, image/video placeholders, reasoning_effort request field accepted")
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=5)
        except Exception: proc.kill()

    # native CHiPS template (from the real GGUF header) -> Muse Spark parser (used when web tools are OFF)
    PORT = 8134
    proc, logtxt2 = run_server(PORT, str(HERE / "chips_template_from_gguf.jinja"))
    try:
        assert "Using specialized template: Muse Spark" in logtxt2, logtxt2[:800]
        print("OK native CHiPS GGUF template (web tools OFF) selects the Muse Spark parser as documented")
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=5)
        except Exception: proc.kill()

print("\nALL VERIFICATION CHECKS PASSED")
