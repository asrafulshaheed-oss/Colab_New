"""Unit tests for the optimized Cell 2 planner (pure functions only)."""
import ast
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

DIMS = (10, 2, 256, 128, 1)
LADDER = [1048576, 524288, 262144, 196608, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]

# 1) KV math: main cache + indexer cache
assert math.isclose(kv_mib(98304, "f16", *DIMS), 2160.0), kv_mib(98304, "f16", *DIMS)
assert math.isclose(kv_mib(98304, "q4_0", *DIMS), 607.5), kv_mib(98304, "q4_0", *DIMS)
assert math.isclose(kv_mib(524288, "f16", *DIMS), 11520.0), kv_mib(524288, "f16", *DIMS)
assert math.isclose(kv_mib(524288, "q4_0", *DIMS), 3240.0), kv_mib(524288, "q4_0", *DIMS)
assert math.isclose(kv_mib(98304, "f16", 10, 2, 256), 1920.0), kv_mib(98304, "f16", 10, 2, 256)

# 2) T4 + vision on GPU: the first predicted fit is 49,152 tokens at q4_0
cands = plan_candidates(11072, 15360, LADDER, 1048576, "auto", DIMS, 2900, 1024,
                        auto_order=["f16", "q8_0", "q4_0"])
assert cands[0] == (49152, "q4_0"), cands[:5]
assert all(11072 + kv_mib(c, kv, *DIMS) + 2900 + 1024 <= 15360 for c, kv in cands)
assert all(cands[i][0] >= cands[i + 1][0] for i in range(len(cands) - 1))

# 3) T4 + vision off: a 262,144-token q4_0 window is predicted to fit
cands_off = plan_candidates(11072, 15360, LADDER, 1048576, "auto", DIMS, 1400, 1024,
                            auto_order=["f16", "q8_0", "q4_0"])
assert cands_off[0] == (262144, "q4_0"), cands_off[:5]

# 4) IQ2_XS on a T4: even 4K does not fit, so the planner returns a last resort
#    and launch_best_once's floor check raises the explicit "pick IQ2_XXS" error.
xs = plan_candidates(12111, 15360, LADDER, 1048576, "auto", DIMS, 2900, 1024,
                     auto_order=["f16", "q8_0", "q4_0"])
assert xs == [(4096, "q4_0")], xs

# 5) f16-only preference still respects the indexer cache
f16 = plan_candidates(11072, 15360, LADDER, 1048576, "f16", DIMS, 1400, 1024)
assert all(kv == "f16" for _, kv in f16)
assert all(11072 + kv_mib(c, "f16", *DIMS) + 1400 + 1024 <= 15360 for c, _ in f16)

print("planner tests passed")
print("  vision-on first candidate:", cands[0])
print("  vision-off first candidate:", cands_off[0])
print("  IQ2_XS last resort:", xs[0])
