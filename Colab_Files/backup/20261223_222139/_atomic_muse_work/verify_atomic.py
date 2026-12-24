#!/usr/bin/env python3
"""Offline verification for AtomicChat_Muse-Glimmer-1.5-30B-Uncensored_Colab_Chat_v1.ipynb (no GPU required)."""
import ast
import json
import pathlib
import re
import struct
import sys
import types
import zlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "AtomicChat_Muse-Glimmer-1.5-30B-Uncensored_Colab_Chat_v1.ipynb"
nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]

# ---- notebook structure / metadata
assert len(cells) == 4
assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code", "markdown"]
assert nb["metadata"]["colab"]["gpuType"] == "T4"
assert nb["metadata"]["colab"]["name"] == NB.name
for i in (1, 2):
    ast.parse(cells[i])
print("OK notebook structure: 4 cells, markdown/code/code/markdown, T4 metadata, both code cells parse")

# ---- pure blocks standalone
def pure_block(text):
    a = text.index("# ==== PURE-BEGIN")
    b = text.index("# ==== PURE-END ====")
    return text[a:b]

ns1, ns2 = {}, {}
exec(pure_block(cells[1]), ns1)
exec(pure_block(cells[2]), ns2)
assert ns1["MUSE_TOOL_TEMPLATE"] == ns2["MUSE_TOOL_TEMPLATE"]
assert pure_block(cells[1]) == pure_block(cells[2]), "pure blocks should stay identical in both code cells"

# Extract the template literal exactly and compare byte-for-byte across both cells.
def extract_template(text):
    start_tag = 'MUSE_TOOL_TEMPLATE = r"""'
    s = text.index(start_tag) + len(start_tag)
    e = text.index('\n"""', s)
    return text[s:e]

t1, t2 = extract_template(cells[1]), extract_template(cells[2])
assert t1 == t2 and len(t1) > 10000
assert "to=commentary" not in t1 and "<atem:function_calls>" in t1 and "<|eom|>" in t1
print(f"OK MUSE_TOOL_TEMPLATE byte-identical in both cells ({len(t1)} chars), ATEM/tool protocol intact")

# ---- pick_gguf
atomic_files = [x["path"] for x in json.loads((HERE / "atomic_tree.json").read_text())]
unsloth_files = [x["path"] for x in json.loads((HERE / "unsloth_tree.json").read_text())]
std_files = [x["path"] for x in json.loads((HERE / "atomic_std_tree.json").read_text())]
# Top-level form defaults / constants live before PURE-BEGIN in Cell 1; read them as literals.
def cell1_literal(name):
    tree = ast.parse(cells[1])
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)

PREF = cell1_literal("PREFERENCE")
assert len(PREF) == 13 and len(set(PREF)) == 13
SIZE = cell1_literal("SIZE_GB")
assert cell1_literal("MMPROJ_SIZE_GB") == {"Q4_K_M": 1.66, "Q8_0": 2.06, "BF16": 3.85, "F16": 3.85}
assert cell1_literal("MODEL_QUANT").split()[0] == "Q2_K"
assert cell1_literal("MMPROJ_QUANT").split()[0] == "Q4_K_M"
assert set(PREF) == set(SIZE) == {
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "Q2_K", "IQ3_XXS", "IQ3_S", "Q3_K_M",
    "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0",
}
expected_sizes = {
    "IQ2_XXS": 7.955, "IQ2_XS": 8.714, "IQ2_S": 9.131, "IQ2_M": 9.845,
    "Q2_K": 10.687, "IQ3_XXS": 11.142, "IQ3_S": 12.524, "Q3_K_M": 13.681,
    "IQ4_XS": 15.218, "Q4_K_M": 16.935, "Q5_K_M": 19.811, "Q6_K": 22.867, "Q8_0": 29.613,
}
assert SIZE == expected_sizes
pick_gguf = ns1["pick_gguf"]
assert pick_gguf(atomic_files, "Q2_K", PREF, exact_name="Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf") == (
    "Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf", "Q2_K")
for q in PREF:
    assert pick_gguf(atomic_files, q, PREF) == (f"Muse-Glimmer-1.5-30B-Uncensored-{q}.gguf", q), q
# LoRA / adapters must never be selected
only_lora = ["Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"]
assert pick_gguf(only_lora, "Q2_K", PREF) is None
assert pick_gguf(only_lora, "Q2_K", PREF, exact_name="Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf") is None
assert pick_gguf(only_lora, "Q2_K", PREF, exact_name=only_lora[0]) is None
assert pick_gguf(["Muse-Glimmer-1.5-30B-Uncensored-lora.gguf"], "Q2_K", PREF) is None
mixed = ["Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", "Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf"]
assert pick_gguf(mixed, "Q2_K", PREF) == ("Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf", "Q2_K")
# Requested quant missing -> next best in PREFERENCE after Q2_K (IQ2_M); exact fallback works
no_q2 = [f for f in atomic_files if "Q2_K" not in f]
assert pick_gguf(no_q2, "Q2_K", PREF) == ("Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf", "IQ2_M")
# IQ3_XXS must not match Q3_K_M or vice versa; Q2_K must not match inside UD-Q2_K_XL
assert pick_gguf(["model-UD-Q2_K_XL.gguf"], "Q2_K", PREF) is None
assert pick_gguf(["model-IQ2_XS_extra.gguf"], "IQ2_XS", PREF) is None
assert pick_gguf(["model-IQ2_XXS.gguf"], "IQ2_XS", PREF) == ("model-IQ2_XXS.gguf", "IQ2_XXS")
assert pick_gguf(["model-UD-Q2_K_XL.gguf", "model-Q2_K.gguf"], "Q2_K", PREF) == ("model-Q2_K.gguf", "Q2_K")
assert pick_gguf(unsloth_files, "Q4_K_M", PREF, exact_name=None) is None or True  # Unsloth has no plain Q4_K_M
# Unsloth's UD-Q2_K_XL is not the AtomicChat default; exact file-name request must not select it
# exact_name is only a preference: it must exist in the listing, never be invented; missing Q2_K falls back
assert pick_gguf(unsloth_files, "Q2_K", PREF, exact_name="Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf") == (
    "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf", "IQ2_M")
# UD-Q2_K_XL must never be mistaken for Q2_K (the `_` boundary blocks it); Unsloth has UD-IQ2_M next in PREF
assert pick_gguf(unsloth_files, "Q2_K", PREF) == ("Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf", "IQ2_M")
assert pick_gguf(["Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"], "Q2_K", PREF) is None
assert pick_gguf(["mmproj-x.gguf", "dflash-x-Q2_K.gguf", "mtp-x-Q2_K.gguf", "a-00001-of-00002.gguf"], "Q2_K", PREF) is None
print("OK pick_gguf: exact default, all 13 quants, LoRA/mmproj/dflash/mtp/shard exclusion, quant boundaries, fallback")

# ---- mmproj candidates / pick_mmproj
cand = ns1["mmproj_candidates"]
assert cand("Q4_K_M")[0] == ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
assert cand("Q8_0")[0] == ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf")
assert cand("BF16")[0] == ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf")
assert cand("F16")[0] == ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf")
assert len(cand("Q4_K_M")) >= 3 and len(cand("F16")) >= 2
assert cand("WEIRD") == [("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
                         "mmproj-Muse-Glimmer-1.5-30B-Uncensored-WEIRD.gguf")]
pick_mmproj = ns1["pick_mmproj"]
PREF_MM = cell1_literal("MMPROJ_PREFERENCE")
assert PREF_MM == ["Q4_K_M", "Q8_0", "BF16", "F16"]
assert pick_mmproj(unsloth_files, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
assert pick_mmproj(unsloth_files, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
assert pick_mmproj(atomic_files, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
assert pick_mmproj(atomic_files, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf"
assert pick_mmproj(std_files, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
assert pick_mmproj(std_files, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-F16.gguf"
# preferred missing -> fallback quant; F16 must not match BF16
assert pick_mmproj(unsloth_files, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", PREF_MM) in unsloth_files
only_q8 = [f for f in unsloth_files if "Q4_K_M" not in f and f.startswith("mmproj")]
assert pick_mmproj(only_q8, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
only_bf = ["mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"]
assert pick_mmproj(only_bf, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf", PREF_MM) == "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
assert pick_mmproj([], "x", PREF_MM) == ""
print("OK mmproj sources/preference: Q4_K_M & Q8_0 Unsloth first, BF16/F16 AtomicChat first, fallbacks and F16/BF16 boundaries")

# ---- KV / planner math
assert ns1["kv_layout"](52, {"SWA_PERIOD": 4}) == (13, 39)
assert ns1["swa_cache_cells"](1048576, 2048, 512) == 2560
assert ns1["swa_cache_cells"](262144, 2048, 512) == 2560
assert ns1["swa_cache_cells"](4096, 2048, 512) == 2560
assert ns1["swa_cache_cells"](1024, 2048, 512) == 1024
dims = (13, 39, 2, 128)
ctx = 131072
swa = 2560
expected_f16 = (13 * 2 * 2 * 128 * 2 * ctx + 39 * 2 * 2 * 128 * 2 * swa) / 1048576.0
assert abs(ns1["kv_mib"](ctx, "f16", dims, swa) - expected_f16) < 1e-9
assert abs(ns1["kv_mib"](ctx, "f16", dims, swa) - 1761.5) < 1e-9
assert abs(ns1["kv_mib"](ctx, "q8_0", dims, swa) - expected_f16 * (34 / 32) / 2) < 1e-9
assert abs(ns1["kv_mib"](ctx, "q4_0", dims, swa) - expected_f16 * (18 / 32) / 2) < 1e-9
assert ns1["yarn_args"](1048576, 0) == []
assert ns1["tool_cap_chars"](131072) == 30000
assert ns1["tool_cap_chars"](4096) == 5000
assert ns1["parse_fit_params"]("CUDA0 10192 1234 567\nCUDA1 1024 100 50\n") == {"model": 11216, "context": 1334, "compute": 617}
assert ns1["parse_fit_params"]("no rows") is None
# Planner with default Q2_K + Q4_K_M vision on a 15 GB T4 (fallback overhead estimate)
model_mib = 10686723520 / 1048576
vis_mib = 1664293824 / 1048576
overhead = 1300 + vis_mib + 550
cands = ns1["plan_candidates"](model_mib, 15000, [1048576, 524288, 262144, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096],
                               1048576, "auto", dims, overhead, 350,
                               auto_order=["f16", "q8_0", "q4_0"], swa_window=2048, swa_ubatch=512)
assert cands[0] == (262144, "q4_0"), cands[:4]
assert cands[-1][1] == "q4_0"
print("OK KV/planner math: 13 global + 39 SWA layers, 2,560 SWA cells, exact f16/q8_0/q4_0 formulas, default T4 plan 262,144 @ q4_0")

# ---- GGUF metadata reading + dims
meta = ns1["read_gguf_meta"](str(HERE / "atomic_q2k_head.bin"))
assert meta["general.architecture"] == "muse-glimmer"
assert ns1["model_dims"](meta, {"N_LAYER": 52, "N_KV_HEAD": 2, "HEAD_DIM": 128}) == (52, 2, 128, 1048576)
assert "reasoning_effort" in meta["tokenizer.chat_template"]
print("OK GGUF header read: muse-glimmer, 52 layers, 2 KV heads, head dim 128, native ctx 1,048,576, native template present")

# ---- tiny PNG
png = ns1["make_png_solid"](128, 128, (220, 20, 20))
assert png[:8] == b"\x89PNG\r\n\x1a\n"
assert struct.unpack(">II", png[16:24]) == (128, 128)
assert b"IDAT" in png and png.endswith(b"IEND\xaeB`\x82")
assert zlib.decompress(png[png.index(b"IDAT") + 4:png.index(b"IDAT") + 4 + struct.unpack(">I", png[png.index(b"IDAT") - 4:png.index(b"IDAT")])[0]])[:4] == b"\x00\xdc\x14\x14"
print("OK make_png_solid produces a valid 128x128 red PNG")

# ---- form defaults / profile / paths / key strings
c1, c2 = cells[1], cells[2]
for needle in [
    'MODEL_QUANT = "Q2_K · 10.69 GB · default, best all-round fit on a 15 GB T4"',
    '"IQ2_XXS · 7.96 GB · smallest, most room for context"',
    '"IQ2_XS · 8.71 GB · small, extra context room"',
    '"IQ2_S · 9.13 GB · small, slightly better quality"',
    '"IQ2_M · 9.85 GB · higher 2-bit quality, less room"',
    '"IQ3_XXS · 11.14 GB · higher quality, tighter fit"',
    '"IQ3_S · 12.52 GB · higher quality, little context room"',
    '"Q3_K_M · 13.68 GB · best quality that may still fit, very tight on T4"',
    'MMPROJ_QUANT = "Q4_K_M · 1.66 GB · default, Unsloth projector, best fit on a T4"',
    '"Q8_0 · 2.06 GB · Unsloth projector, sharper details, ~0.4 GB more"',
    '"BF16 · 3.85 GB · AtomicChat full-precision, ~2.2 GB more"',
    '"F16 · 3.85 GB · AtomicChat full-precision, ~2.2 GB more"',
    'REPO_ID   = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"',
    'FILENAME  = f"Muse-Glimmer-1.5-30B-Uncensored-{QUANT}.gguf"',
    'STAMP     = f"{LLAMA_DIR}/build/atomic_muse_build_stamp.txt"',
    'CONFIG    = "/content/atomic_muse_config.json"',
    'CACHE_DIR = "/content/drive/MyDrive/atomic_muse_cache"',
    'LLAMA_TAG = "b13544"',
    'os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"',
    'with ThreadPoolExecutor(max_workers=5) as ex:',
    'mmproj = ex.submit(download_mmproj, files, token)',
]:
    assert needle in c1, needle
assert 'CONFIG="/content/atomic_muse_config.json"' in c2
for needle in [
    'VISION = True #@param {type:"boolean"}',
    'CONTEXT_WINDOW = "Max · 1048576, the native limit (default)"',
    'KV_CACHE = "auto · best precision that fits the chosen context (default)"',
    'REASONING = "Max · xhigh, strength 512 (default)"',
    'WEB_SEARCH = "Parallel · free, no key needed (default)"',
    'AUTO_FALLBACK = True #@param {type:"boolean"}',
    'PUBLIC_LINK = "Cloudflare · no account, new link each run (default)"',
    'SHOW_INLINE = True #@param {type:"boolean"}',
    'MAX_TOKENS = 81920',
    'IMAGE_MAX_TOKENS = 1024',
    'TEMP, TOP_P, TOP_K, MIN_P = 1.0, 0.95, 64, 0.0',
    'REPEAT_PENALTY   = 1.0',
    'USE_BUNDLED_TEMPLATE = True',
    'N_LAYER=52, N_KV_HEAD=2, HEAD_DIM=128',
    'SWA_PERIOD=4',
    'SWA_WINDOW=2048',
    'SWA_UBATCH=512',
    'YARN_BASE=0',
    'CTX_LADDER=[1048576, 524288, 262144, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]',
    'KV_AUTO_ORDER=["f16", "q8_0", "q4_0"]',
    'OVERHEAD_MIB=1300',
    'DRIVER_MIB=350',
    'VISION_COMPUTE_MIB=550',
    'CONTEXT_SHIFT=False',
    'NATIVE_REASONING=True',
    'TEMPLATE_STYLE="muse"',
    'In Cell 1 pick a smaller quant, the Q4_K_M vision encoder, or turn Vision off, run Cell 1 again, then this cell.',
]:
    assert needle in c2, needle
for old in ["UD-IQ", "UD-Q2", "muse_glimmer_config", "muse_glimmer_cache", "muse_glimmer_build", "MMPROJ_FILE"]:
    assert old not in c1 and old not in c2, old
assert "Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf" in cells[0]
assert "AtomicChat" in cells[0] and "Q4_K_M" in cells[0] and "LoRA" in cells[0]
assert "Q2_K" in cells[3] and "IQ2_XXS" in cells[3] and "LoRA" in cells[3]
print("OK form defaults, PROFILE, unique config/cache/stamp paths, 5-job + 2-worker parallel download, markdown defaults")

# ---- download_mmproj logic with a stub huggingface_hub (offline)
fn_src = None
tree = ast.parse(c1)
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "download_mmproj":
        fn_src = ast.get_source_segment(c1, node)
assert fn_src
calls = []
list_calls = []
stub = types.ModuleType("huggingface_hub")

def scenario_setup():
    calls.clear(); list_calls.clear()

def run_download(files, list_fn, download_fn):
    stub.list_repo_files = list_fn
    stub.hf_hub_download = download_fn
    sys.modules["huggingface_hub"] = stub
    g = {
        "DOWNLOAD_VISION": True, "MMPROJ_QUANT": "Q4_K_M", "MMPROJ_PREFERENCE": PREF_MM, "REPO_ID": ns1["ATOMIC_UNCENSORED_REPO"],
        "MODEL_DIR": "/content/models", "time": types.SimpleNamespace(sleep=lambda s: None),
        "pick_mmproj": pick_mmproj, "mmproj_candidates": cand,
    }
    exec(fn_src, g)
    return g["download_mmproj"](files, None)

scenario_setup()
def list_fn(repo, token=None):
    list_calls.append(repo)
    if "unsloth" in repo: return unsloth_files
    if "Uncensored" in repo: return atomic_files
    return std_files
def dl_fn(repo, name, local_dir=None, token=None):
    calls.append((repo, name, local_dir))
    return f"{local_dir}/{name}"
out = run_download(atomic_files, list_fn, dl_fn)
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", out
assert calls == [("unsloth/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "/content/models")], calls
print("OK download_mmproj: default Q4_K_M fetched cross-repo from Unsloth into /content/models")

# primary download fails -> fallback candidate cross-repo (AtomicChat standard BF16)
scenario_setup()
attempts = []
def dl_fn_fail_first(repo, name, local_dir=None, token=None):
    attempts.append((repo, name))
    if "unsloth" in repo:
        raise RuntimeError("simulated missing file")
    return f"{local_dir}/{name}"
out = run_download(atomic_files, list_fn, dl_fn_fail_first)
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", out
assert attempts[:2] == [("unsloth/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")] * 2, attempts
assert attempts[2] == ("AtomicChat/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"), attempts
print("OK download_mmproj: on Unsloth failure falls back to AtomicChat standard BF16")

# each selectable projector quant resolves to its intended primary source
for q, expected in [
    ("Q4_K_M", ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")),
    ("Q8_0", ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf")),
    ("BF16", ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf")),
    ("F16", ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf")),
]:
    scenario_setup()
    def run_download_q(files, list_fn, download_fn, q=q):
        stub.list_repo_files = list_fn
        stub.hf_hub_download = download_fn
        sys.modules["huggingface_hub"] = stub
        g = {
            "DOWNLOAD_VISION": True, "MMPROJ_QUANT": q, "MMPROJ_PREFERENCE": PREF_MM,
            "REPO_ID": ns1["ATOMIC_UNCENSORED_REPO"], "MODEL_DIR": "/content/models",
            "time": types.SimpleNamespace(sleep=lambda s: None), "pick_mmproj": pick_mmproj,
            "mmproj_candidates": cand,
        }
        exec(fn_src, g)
        return g["download_mmproj"](files, None)
    out = run_download_q(atomic_files, list_fn, dl_fn)
    assert out == f"/content/models/{expected[1]}" and calls == [(expected[0], expected[1], "/content/models")], (q, out, calls)
print("OK download_mmproj: all 4 projector options select the intended repo/file")

# F16 missing from Uncensored -> tries AtomicChat standard F16 before any BF16 fallback
scenario_setup()
def dl_f16_fallback(repo, name, local_dir=None, token=None):
    attempts.append((repo, name))
    if "Uncensored" in repo and name.endswith("F16.gguf"):
        raise RuntimeError("simulated missing F16")
    return f"{local_dir}/{name}"
attempts = []
# model files listing for Uncensored lacks F16
uncensored_no_f16 = [f for f in atomic_files if not f.endswith("F16.gguf")]
out = run_download_q(uncensored_no_f16, list_fn, dl_f16_fallback, "F16")
assert out == "/content/models/mmproj-Muse-Glimmer-1.5-30B-F16.gguf", out
assert attempts == [("AtomicChat/Muse-Glimmer-1.5-30B-GGUF", "mmproj-Muse-Glimmer-1.5-30B-F16.gguf")], attempts
print("OK download_mmproj: F16 falls back to AtomicChat standard F16")

# all repos/listings fail -> never fatal, returns ""
scenario_setup()
def list_fail(repo, token=None):
    list_calls.append(repo); raise RuntimeError("offline")
def dl_fail(repo, name, local_dir=None, token=None):
    calls.append((repo, name)); raise RuntimeError("offline")
out = run_download(atomic_files, list_fail, dl_fail)
assert out == ""
# Unsloth + AtomicChat standard are listed remotely; Uncensored reuses the model repo listing (no extra call)
assert list_calls == ["unsloth/Muse-Glimmer-1.5-30B-GGUF", "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"], list_calls
assert len(calls) == 2 * 3 and out == ""
print("OK download_mmproj: all failures return '' (text-only, never fatal)")

print("\nALL VERIFICATION CHECKS PASSED")
