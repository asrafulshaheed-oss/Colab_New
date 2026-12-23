"""Unit tests for the current Cell 2 planner (pure functions only)."""
import ast
import inspect
import math
import sys

SRC = sys.argv[1]
source = open(SRC, encoding="utf-8").read()
tree = ast.parse(source)
wanted = {"KV_BYTES_PER_ELEM", "kv_mib", "plan_candidates"}
nodes = []
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "KV_BYTES_PER_ELEM" for t in node.targets
    ):
        nodes.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name in wanted:
        nodes.append(node)

ns = {}
exec(compile(ast.Module(body=nodes, type_ignores=[]), SRC, "exec"), ns)
kv_mib = ns["kv_mib"]
plan_candidates = ns["plan_candidates"]

# Current Qwen4 Cell 2 carries the DSA indexer factor; older/JANGHT3 variants may not.
has_indexer = len(inspect.signature(kv_mib).parameters) >= 6
DIMS = (10, 2, 256, 0.266) if has_indexer else (10, 2, 256)
LADDER = [1048576, 524288, 262144, 196608, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]


def expected_kv(ctx, kv):
    bpe = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}[kv]
    main = 2 * 10 * 2 * 256 * bpe * ctx / 1048576
    if has_indexer:
        main += 0.266 * 10 * ctx * (bpe / (34 / 32)) / 1024
    return main


# 1) KV math: monotonic in precision/context/layers
for ctx, kv in [(98304, "f16"), (98304, "q8_0"), (98304, "q4_0"), (131072, "f16")]:
    assert math.isclose(kv_mib(ctx, kv, *DIMS), expected_kv(ctx, kv), rel_tol=1e-12), (ctx, kv)
assert kv_mib(4096, "f16", *DIMS) > kv_mib(4096, "q8_0", *DIMS) > kv_mib(4096, "q4_0", *DIMS)
assert kv_mib(8192, "q8_0", *DIMS) > kv_mib(4096, "q8_0", *DIMS)

# 2) Planner chooses memory-ascending candidates that fit, best KV first at equal context
model_mib, total_mib = 12081.0, 15360.0
cands = plan_candidates(model_mib, total_mib, LADDER, 1048576, "auto", DIMS, 2900, 150,
                        auto_order=["f16", "q8_0", "q4_0"])
assert cands, "planner returned no candidates"
assert all(model_mib + kv_mib(c, kv, *DIMS) + 2900 + 150 <= total_mib + 1e-9 for c, kv in cands)
assert all(cands[i][0] >= cands[i + 1][0] for i in range(len(cands) - 1))
# At a given context, the better KV precision comes first.
seen = {}
for c, kv in cands:
    seen.setdefault(c, []).append(kv)
for kvs in seen.values():
    order = ["f16", "q8_0", "q4_0"]
    assert [order.index(k) for k in kvs] == sorted(order.index(k) for k in kvs), kvs

# 3) Vision on CPU frees 1.5 GiB and therefore allows at least as much context
cands_cpu = plan_candidates(model_mib, total_mib, LADDER, 1048576, "auto", DIMS, 1400, 150,
                            auto_order=["f16", "q8_0", "q4_0"])
assert cands_cpu[0][0] >= cands[0][0], (cands[0], cands_cpu[0])

# 4) Nothing fits: only the smallest window with the most compact KV is returned
none = plan_candidates(50000, total_mib, LADDER, 1048576, "auto", DIMS, 2900, 150,
                       auto_order=["f16", "q8_0", "q4_0"])
assert none == [(4096, "q4_0")], none

# 5) Fixed KV preference honours the requested precision
f16 = plan_candidates(model_mib, total_mib, LADDER, 1048576, "f16", DIMS, 1400, 150)
assert all(kv == "f16" for _, kv in f16)

print("planner tests passed")
print("  first candidate (vision on):", cands[0])
print("  first candidate (vision off):", cands_cpu[0])
print("  no-fit fallback:", none[0])
