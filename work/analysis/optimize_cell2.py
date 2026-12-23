"""Normalize/verify an extracted Qwen4-style Cell 2 source.

The one-time startup optimizations (bounded load attempts, launch cache, planner,
DoH/public-health Cloudflare wait, inline-chat removal) are already baked into the
current notebooks and the work/analysis snapshots.  This script is kept as an
idempotent utility: it validates that a Cell 2 source has the current patient
public-link block and no inline chat, parses it, and writes the same source out.
"""
import ast
import sys


REQUIRED = (
    "def doh_record(host):",
    "LINK_DNS_WAIT = 1500",
    "def link_alive(handle, url=None):",
)
FORBIDDEN = (
    "SHOW_INLINE",
    "serve_kernel_port_as_iframe",
    "google.colab import output",
    "Off · private Colab link only",
    "tunnel/iframe",
)


def optimize(src):
    for needle in REQUIRED:
        if needle not in src:
            raise ValueError(f"missing current Cell 2 feature: {needle}")
    for needle in FORBIDDEN:
        if needle in src:
            raise ValueError(f"inline-chat legacy code still present: {needle}")
    ast.parse(src)
    return src


if __name__ == "__main__":
    path = sys.argv[1]
    out = sys.argv[2]
    with open(path, encoding="utf-8") as f:
        src = f.read()
    new = optimize(src)
    with open(out, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"wrote {out} ({len(new.splitlines())} lines; already optimized)")
