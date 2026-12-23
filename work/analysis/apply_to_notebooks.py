"""Apply/verify the Cell 2 snapshots under work/analysis against the current notebooks.

The extracted cell files are exact snapshots of the fixed notebooks.  Re-running this
script is idempotent: it checks Cells 0, 1 and 3 against their snapshots, applies
Cell 2 from the optimized snapshot when needed, preserves the notebook's JSON style,
and verifies the result from disk.
"""
import hashlib
import json
import os
import sys

ROOT = "/mnt/shared/All-Projects/Github_Projects/Series-C/Colab_New"
ANALYSIS = os.path.join(ROOT, "work/analysis")

# (notebook filename, snapshot prefix, Cell 2 snapshot filename)
PAIRS = [
    ("Qwen4_35B_A3B_Uncensored_Colab_Chat_v1.ipynb",
     "Qwen4_35B_A3B_Uncensored_Colab_Chat_v1",
     "Qwen4_35B_A3B_Uncensored_Colab_Chat_v1.cell2.optimized.py"),
    ("Qwen4_35B_A3B_JANGHT3_0_Colab_Companion_v1 (1).ipynb",
     "Qwen4_35B_A3B_JANGHT3_0_Colab_Companion_v1_1_",
     "Qwen4_35B_A3B_JANGHT3_0_Colab_Companion_v1_1_.cell2.optimized.py"),
    ("Gemma-4-E4B-Uncensored_Colab_Chat_v1.ipynb",
     "Gemma-4-E4B-Uncensored_Colab_Chat_v1",
     "Gemma-4-E4B-Uncensored_Colab_Chat_v1.cell2.py"),
    ("Qwen3.5-9B-Uncensored_Colab_Chat_v1.ipynb",
     "Qwen3.5-9B-Uncensored_Colab_Chat_v1",
     "Qwen3.5-9B-Uncensored_Colab_Chat_v1.cell2.py"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_like(raw, nb):
    """Serialize nb using the exact JSON style of the original raw notebook text."""
    for indent in (1, 2):
        for trailing in ("", "\n"):
            if json.dumps(json.loads(raw), ensure_ascii=False, indent=indent) + trailing == raw:
                return json.dumps(nb, ensure_ascii=False, indent=indent) + trailing
    raise AssertionError("could not reproduce the notebook's JSON formatting")


def snapshot(prefix, suffix):
    with open(os.path.join(ANALYSIS, prefix + "." + suffix), encoding="utf-8") as f:
        return f.read()


def main():
    for nb_name, prefix, cell2_name in PAIRS:
        nb_path = os.path.join(ROOT, nb_name)
        raw = open(nb_path, encoding="utf-8").read()
        nb = json.loads(raw)
        assert len(nb["cells"]) == 4
        assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code", "markdown"]

        for index, suffix in ((0, "cell0.md"), (1, "cell1.py"), (3, "cell3.md")):
            expected = snapshot(prefix, suffix)
            actual = "".join(nb["cells"][index]["source"])
            assert actual == expected, f"cell {index} differs from work/analysis/{prefix}.{suffix}"

        source = open(os.path.join(ANALYSIS, cell2_name), encoding="utf-8").read()
        assert source.endswith("\n")
        assert "".join(source.splitlines(keepends=True)) == source
        assert "SHOW_INLINE" not in source and "serve_kernel_port_as_iframe" not in source
        assert "LINK_DNS_WAIT" in source and "def doh_record(host):" in source

        old_src = "".join(nb["cells"][2]["source"])
        changed = old_src != source
        if changed:
            nb["cells"][2]["source"] = source.splitlines(keepends=True)
            out = dump_like(raw, nb)
            with open(nb_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(out)

        check = json.loads(open(nb_path, encoding="utf-8").read())
        assert "".join(check["cells"][2]["source"]) == source
        for index, suffix in ((0, "cell0.md"), (1, "cell1.py"), (3, "cell3.md")):
            assert "".join(check["cells"][index]["source"]) == snapshot(prefix, suffix)

        print(f"{nb_name}:")
        print(f"  Cell 2 {'replaced' if changed else 'already matches'} from {cell2_name} "
              f"({len(nb['cells'][2]['source'])} source lines)")
        print(f"  Cells 0, 1, 3 match their snapshots; new sha256: {sha256(nb_path)}")

    print("done")


if __name__ == "__main__":
    sys.exit(main())
