"""Simulate launch_best_once() with a fake GPU using the current Cell 2 code."""
import ast
import sys
import types

SRC = sys.argv[1]
source = open(SRC, encoding="utf-8").read()
tree = ast.parse(source)

wanted_assigns = {"KV_BYTES_PER_ELEM", "PREMIUM_LEVELS"}
wanted_funcs = {"kv_mib", "plan_candidates", "mem_label", "launch_best_once"}
nodes = []
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets
    ):
        nodes.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
        nodes.append(node)

ns = {"time": types.SimpleNamespace(sleep=lambda s: None)}
exec(compile(ast.Module(body=nodes, type_ignores=[]), SRC, "exec"), ns)

LADDER = [1048576, 524288, 262144, 196608, 131072, 98304, 65536, 57344, 49152, 40960,
          32768, 16384, 8192, 4096]


def run(fail_first=0, fail_reason="out of memory", total=15360, model_mib=12081.0,
        vision="gpu", target=1048576):
    attempts = []

    def gpu_mem():
        return 0, total

    def try_launch(ctx, kv):
        attempts.append((ctx, kv))
        if len(attempts) <= fail_first:
            return None, fail_reason
        return object(), ""

    ns.update({
        "MODEL_MIB": model_mib,
        "N_LAYER": 40,
        "N_KV_HEAD": 2,
        "HEAD_DIM": 256,
        "NEXTN_LAYERS": 1,
        "MTP_ON": False,
        "KV_PREF": "auto",
        "KV_BAD": set(),
        "VISION_STATE": vision,
        "MIN_FREE_MIB": 300,
        "PLAN_FREE_MIB": 150,
        "STOP_REASONS": ("model failed to load", "chat template error",
                         "model architecture not supported by this llama.cpp build",
                         "vision (mmproj) error", "kv type unsupported",
                         "flash-attention / KV-quantization problem"),
        "PROFILE": {
            "CTX_LADDER": LADDER,
            "OVERHEAD_MIB": 1400,
            "VISION_MIB": 1500,
            "MTP_MIB": 500,
            "INDEXER_KIB": 0.266,
            "KV_AUTO_ORDER": ["f16", "q8_0", "q4_0"],
            "YARN_BASE": 0,
        },
        "gpu_mem": gpu_mem,
        "try_launch": try_launch,
        "fully_on_gpu": lambda: True,
        "stop": lambda proc: None,
        "log_text": lambda: "",
    })
    error = None
    result = None
    try:
        result = ns["launch_best_once"](target)
    except Exception as e:  # noqa: BLE001
        error = e
    return attempts, result, error


# 1) first planned candidate works on a clean T4
a, r, e = run()
assert e is None and len(a) == 1 and r[1:] == a[0], (a, r, e)

# 2) one failed load falls back to the next planned candidate
a, r, e = run(fail_first=1)
assert e is None and len(a) == 2 and r[1:] == a[1], (a, r, e)

# 3) all loads fail: bounded ladder, clear RuntimeError (no unbounded reload loop)
a, r, e = run(fail_first=100)
assert r is None and isinstance(e, RuntimeError), (r, e)
assert 1 <= len(a) <= ns["PREMIUM_LEVELS"] + 2, a

# 4) a non-recoverable reason stops after one load
a, r, e = run(fail_first=100, fail_reason="chat template error")
assert len(a) == 1 and isinstance(e, RuntimeError), (a, e)

# 5) an explicitly chosen smaller window is probed first
a, r, e = run(target=32768)
assert e is None and a[0][0] == 32768, (a, e)

print("launch fallback tests passed")
print("  clean T4 first try:", a[0] if False else run()[0][0])
print("  one-failure fallback:", run(fail_first=1)[0])
print("  bounded worst-case attempts:", len(run(fail_first=100)[0]))
