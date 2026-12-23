"""Simulate launch_best_once() with a fake GPU to verify the bounded fallback ladder."""
import ast
import sys

SRC = sys.argv[1]
source = open(SRC, encoding="utf-8").read()
tree = ast.parse(source)

nodes = []
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "KV_BYTES_PER_ELEM" for t in node.targets
    ):
        nodes.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name in {"kv_mib", "plan_candidates"}:
        nodes.append(node)
    elif isinstance(node, ast.ClassDef) and node.name == "StartupLimit":
        nodes.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name == "launch_best_once":
        nodes.append(node)

ns = {}
exec(compile(ast.Module(body=nodes, type_ignores=[]), SRC, "exec"), ns)

LADDER = [1048576, 524288, 262144, 196608, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]


def run(fail_ctx=None, bad_kv=None, cache=None, vision="gpu", model_mib=11072, total=15360,
        kv_pref="auto"):
    attempts = []
    saved = []
    cleared = []

    def gpu_mem():
        return 0, total

    def wait_vram_free(*a, **k):
        return True

    def try_launch(ctx, kv):
        attempts.append((ctx, kv))
        if bad_kv and kv == bad_kv:
            ns["KV_BAD"].add(kv)
            return None, "kv type unsupported"
        if fail_ctx is not None and ctx > fail_ctx:
            return None, "out of memory"
        return object(), ""

    def fully_on_gpu():
        return True

    def stop(proc):
        pass

    def mem_label(kv):
        return kv

    def log_text():
        return ""

    def load_launch_cache():
        return cache

    def save_launch_cache(ctx, kv, total_mib, overhead_mib):
        saved.append((ctx, kv, total_mib, overhead_mib))

    def clear_launch_cache():
        cleared.append(True)

    ns.update({
        "STARTUP_LOADS": 0,
        "MAX_STARTUP_LOADS": 3,
        "VRAM_FREE_TIMEOUT": 30,
        "MIN_FREE_MIB": 300,
        "PLAN_FREE_MIB": 1024,
        "MODEL_MIB": model_mib,
        "DIMS": (10, 2, 256, 128, 1),
        "QUANT": "AD-IQ2_XXS",
        "VISION_STATE": vision,
        "KV_PREF": kv_pref,
        "KV_BAD": set(),
        "STOP_REASONS": ("model failed to load", "chat template error",
                         "model architecture not supported by this llama.cpp build", "vision (mmproj) error",
                         "kv type unsupported", "flash-attention / KV-quantization problem"),
        "PROFILE": {
            "CTX_LADDER": LADDER,
            "OVERHEAD_MIB": 1400,
            "VISION_MIB": 1500,
            "KV_AUTO_ORDER": ["f16", "q8_0", "q4_0"],
            "YARN_BASE": 0,
        },
        "gpu_mem": gpu_mem,
        "wait_vram_free": wait_vram_free,
        "try_launch": try_launch,
        "fully_on_gpu": fully_on_gpu,
        "stop": stop,
        "mem_label": mem_label,
        "log_text": log_text,
        "load_launch_cache": load_launch_cache,
        "save_launch_cache": save_launch_cache,
        "clear_launch_cache": clear_launch_cache,
    })
    error = None
    try:
        result = ns["launch_best_once"](1048576)
    except Exception as e:  # noqa: BLE001
        error = e
        result = None
    return attempts, saved, cleared, result, error


# 1) one failed load, then a half-context success
a, s, c, r, e = run(fail_ctx=30000)
assert a == [(49152, "q4_0"), (24576, "q4_0")], a
assert e is None and r[1:] == (24576, "q4_0"), (r, e)
assert s and s[0][:2] == (24576, "q4_0"), s

# 2) two failures, then the 4K last resort
a, s, c, r, e = run(fail_ctx=10000)
assert a == [(49152, "q4_0"), (24576, "q4_0"), (4096, "q4_0")], a
assert e is None and r[1:] == (4096, "q4_0"), (r, e)

# 3) all loads fail: exactly three attempts, then StartupLimit
a, s, c, r, e = run(fail_ctx=0)
assert a == [(49152, "q4_0"), (24576, "q4_0"), (4096, "q4_0")], a
assert isinstance(e, ns["StartupLimit"]), e
assert ns["STARTUP_LOADS"] == 3, ns["STARTUP_LOADS"]

# 4) f16 unsupported: same window, cheaper cache
a, s, c, r, e = run(bad_kv="f16", kv_pref="f16")
assert a[0] == (16384, "f16"), a
assert a[1] == (16384, "q8_0"), a
assert e is None, e

# 5) a cached known-good configuration is tried first and only once
cache = {"quant": "AD-IQ2_XXS", "vision": "gpu", "ctx": 16384, "kv": "f16",
         "total_mib": 15360, "overhead_mib": 2900}
a, s, c, r, e = run(cache=cache)
assert a == [(16384, "f16")], a
assert e is None and r[1:] == (16384, "f16"), (r, e)
assert not c, c

# 6) a failing cached configuration is cleared and the geometric fallback runs
a, s, c, r, e = run(fail_ctx=10000, cache=cache)
assert a == [(16384, "f16"), (8192, "f16")], a
assert c, c
assert e is None and r[1:] == (8192, "f16"), (r, e)

# 7) a slightly inflated learned overhead must not reject the known-good pair:
#    it already loaded here, so only the post-load safety margin is required.
cache_high = {"quant": "AD-IQ2_XXS", "vision": "gpu", "ctx": 49152, "kv": "q4_0",
              "total_mib": 15360, "overhead_mib": 3200}
a, s, c, r, e = run(cache=cache_high)
assert a == [(49152, "q4_0")], a
assert e is None and r[1:] == (49152, "q4_0"), (r, e)

print("launch fallback tests passed")
print("  OOM ladder:", [(49152, "q4_0"), (24576, "q4_0"), (4096, "q4_0")])
print("  KV fallback:", [(16384, "f16"), (16384, "q8_0")])
print("  cached rerun:", [(16384, "f16")])
