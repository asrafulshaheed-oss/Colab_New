"""Replace only Cell 2 in both notebooks with the optimized source.

The backup is the source of truth. The script is safe to re-run: it refuses to
touch a notebook whose Cells 0, 1 or 3 (or metadata) differ from the backup.
"""
import hashlib
import json
import os
import sys

ROOT = "/mnt/shared/All-Projects/Github_Projects/Series-C/Colab_New"
BACKUP = os.path.join(ROOT, "backup/20261207_122652")
ANALYSIS = os.path.join(ROOT, "work/analysis")

PAIRS = [
    ("Qwen4_35B_A3B_Uncensored_Colab_Chat_v1.ipynb",
     "Qwen4_35B_A3B_Uncensored_Colab_Chat_v1.cell2.optimized.py"),
    ("Qwen4_35B_A3B_JANGHT3_0_Colab_Companion_v1 (1).ipynb",
     "Qwen4_35B_A3B_JANGHT3_0_Colab_Companion_v1_1_.cell2.optimized.py"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for nb_name, opt_name in PAIRS:
        nb_path = os.path.join(ROOT, nb_name)
        bak_path = os.path.join(BACKUP, nb_name)
        opt_path = os.path.join(ANALYSIS, opt_name)

        raw = open(nb_path, encoding="utf-8").read()
        bak_raw = open(bak_path, encoding="utf-8").read()
        nb = json.loads(raw)
        bak = json.loads(bak_raw)

        assert len(nb["cells"]) == 4 and len(bak["cells"]) == 4
        assert [c["cell_type"] for c in nb["cells"]] == [c["cell_type"] for c in bak["cells"]]
        for i in (0, 1, 3):
            assert nb["cells"][i] == bak["cells"][i], f"cell {i} was edited outside this workflow"
        assert nb["metadata"] == bak["metadata"]
        assert nb["nbformat"] == bak["nbformat"]
        assert nb["nbformat_minor"] == bak["nbformat_minor"]

        old_src = "".join(nb["cells"][2]["source"])
        assert old_src == "".join(bak["cells"][2]["source"]) or "MAX_STARTUP_LOADS = 3" in old_src, \
            "cell 2 is neither the original nor a previous optimized version"

        source = open(opt_path, encoding="utf-8").read()
        assert source.endswith("\n")
        assert "".join(source.splitlines(keepends=True)) == source

        nb["cells"][2]["source"] = source.splitlines(keepends=True)
        out = json.dumps(nb, ensure_ascii=False, indent=2)
        assert out == json.dumps(json.loads(out), ensure_ascii=False, indent=2)

        with open(nb_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)

        # Independent verification from disk.
        check = json.loads(open(nb_path, encoding="utf-8").read())
        assert check["cells"][2]["source"] == source.splitlines(keepends=True)
        for i in (0, 1, 3):
            assert check["cells"][i] == bak["cells"][i], f"cell {i} changed"
        assert "".join(check["cells"][2]["source"]) == source

        # Strongest check: restoring the backup Cell 2 must reproduce the backup file byte for byte.
        clone = json.loads(open(nb_path, encoding="utf-8").read())
        clone["cells"][2]["source"] = bak["cells"][2]["source"]
        assert json.dumps(clone, ensure_ascii=False, indent=2) == bak_raw

        print(f"{nb_name}:")
        print(f"  cell 2 replaced: {len(bak['cells'][2]['source'])} -> "
              f"{len(check['cells'][2]['source'])} source lines")
        print(f"  cells 0, 1, 3 and metadata identical to the backup")
        print(f"  restoring the backup Cell 2 reproduces the backup file byte for byte")
        print(f"  new sha256: {sha256(nb_path)}")

    print("done")


if __name__ == "__main__":
    sys.exit(main())
