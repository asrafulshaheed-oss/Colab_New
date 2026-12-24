#!/usr/bin/env python3
"""Assemble the Muse Glimmer 1.5 notebook in _muse_work and write the .ipynb next to the reference notebook."""
import ast, json, pathlib

W = pathlib.Path(__file__).resolve().parent
OUT = W.parent / "Muse-Glimmer-1.5-30B_Colab_Chat_v1.ipynb"

def read(p):
    return (W / p).read_text(encoding="utf-8")

tmpl = read("muse_glimmer_colab.jinja")
assert '"""' not in tmpl
assert "to=commentary" not in tmpl
assert "<atem:function_calls>" in tmpl and "<|eom|>" in tmpl
pure = read("muse_pure_block.py").replace("__MUSE_TOOL_TEMPLATE__", 'r"""' + tmpl + '"""')
assert "__MUSE_TOOL_TEMPLATE__" not in pure

# ---- Cell 1: reference shared helpers + new Muse head/pure/tail
ref1 = read("qwen_cell1.py")
i1 = ref1.index("# ======================= shared helpers")
i2 = ref1.index("# ======================= Qwen3.5-9B specific")
shared1 = ref1[i1:i2].rstrip() + "\n\n"
cell1 = read("muse_cell1_head.py").rstrip() + "\n\n" + pure.rstrip() + "\n\n\n" + shared1 + read("muse_cell1_tail.py")
ast.parse(cell1)

# ---- Cell 2: reference shared UI/MCP/public-link segments + new Muse sections
ref2 = read("qwen_cell2.py")
a = ref2.index('LOG, TLOG = "/content/llama-server.log"')
b = ref2.index("# ---------------- system prompt")
segA = ref2[a:b].rstrip() + "\n\n"
c = ref2.index("# ---------------- web tools (stdio MCP server)")
d = ref2.index("# ---------------- model server")
segB = ref2[c:d].rstrip() + "\n\n"
e = ref2.index("# ---------------- public link")
f = ref2.index("# ================= main")
segC = ref2[e:f].rstrip() + "\n\n"
cell2 = (read("muse_cell2_head.py").rstrip() + "\n\n" + pure.rstrip() + "\n\n\n" + segA
         + read("muse_cell2_mid1.py").rstrip() + "\n\n" + segB
         + read("muse_cell2_mid2.py").rstrip() + "\n\n" + segC
         + read("muse_cell2_tail.py"))
ast.parse(cell2)

(W / "muse_cell1.py").write_text(cell1, encoding="utf-8")
(W / "muse_cell2.py").write_text(cell2, encoding="utf-8")

def md(text):
    return text.splitlines(keepends=True)

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": md(read("muse_md0.md"))},
        {"cell_type": "code", "metadata": {}, "source": md(cell1), "execution_count": None, "outputs": []},
        {"cell_type": "code", "metadata": {}, "source": md(cell2), "execution_count": None, "outputs": []},
        {"cell_type": "markdown", "metadata": {}, "source": md(read("muse_md3.md"))},
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": [], "name": OUT.name},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("wrote", OUT, OUT.stat().st_size, "bytes; cell1 lines:", cell1.count("\n"), "cell2 lines:", cell2.count("\n"))
