"""Compare the original and optimized Cell 2 sources at the API/feature level."""
import ast
import sys

orig_path, opt_path = sys.argv[1], sys.argv[2]
orig = open(orig_path, encoding="utf-8").read()
opt = open(opt_path, encoding="utf-8").read()
a = ast.parse(orig)
b = ast.parse(opt)


def top_names(tree):
    funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    assigns = set()
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    assigns.add(t.id)
    return funcs, classes, assigns


of, oc, oa = top_names(a)
nf, nc, na = top_names(b)

missing_funcs = sorted(of - nf)
missing_classes = sorted(oc - nc)
missing_assigns = sorted(oa - na)
new_funcs = sorted(nf - of)
new_classes = sorted(nc - oc)
new_assigns = sorted(na - oa)

print("missing functions:", missing_funcs)
print("missing classes:", missing_classes)
print("missing globals:", missing_assigns)
print("new functions:", new_funcs)
print("new classes:", new_classes)
print("new globals:", new_assigns)

# Intentional removals/additions
assert missing_funcs == [], missing_funcs
assert missing_classes == [], missing_classes
assert set(missing_assigns) <= {"PREMIUM_LEVELS", "SHOW_INLINE"}, missing_assigns
assert set(new_classes) <= {"StartupLimit"}, new_classes

# Form parameters must be untouched.
import re
param_re = re.compile(r"^([A-Z][A-Z0-9_]*)\s*=.*#@param", re.M)
op = param_re.findall(orig)
np = param_re.findall(opt)
op_cmp = [p for p in op if p != "SHOW_INLINE"]
np_cmp = [p for p in np if p != "SHOW_INLINE"]
assert op_cmp == np_cmp, (op_cmp, np_cmp)
print("form params:", np)

# Branding must be preserved.
for key in ("NAME=", "IDENTITY="):
    assert orig.count(key) == opt.count(key), key
print("branding assignments preserved")

# Inline chat must be gone from the optimized source.
for legacy in ("SHOW_INLINE", "serve_kernel_port_as_iframe", "google.colab import output",
               "Off · private Colab link only", "tunnel/iframe"):
    assert legacy not in opt, legacy

# Every original function name is still present; the optimized file must parse.
assert isinstance(b, ast.Module)
print("feature check passed")
