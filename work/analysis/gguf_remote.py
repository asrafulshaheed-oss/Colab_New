"""Read a GGUF header over HTTP Range and summarize tensor bytes by category.

No full model download: only the metadata/header is fetched.  Used to size the
per-layer-embedding (PLE) table and the embedded MTP/next-N head, which decide
whether speculative decoding fits next to the model on a 16 GB T4.
"""
import json
import struct
import sys
import urllib.request

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
GGML = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
        8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
        13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
        18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
        23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
        29: (256, 56), 30: (1, 2), 34: (32, 54), 35: (32, 66), 39: (32, 17)}


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def parse(buf):
    if buf[:4] != b"GGUF":
        raise ValueError("not GGUF")
    pos = 4
    ver = struct.unpack_from("<I", buf, pos)[0]; pos += 4
    n_tensors, n_kv = struct.unpack_from("<QQ", buf, pos); pos += 16

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, buf, pos)[0]
        pos += struct.calcsize(fmt)
        return v

    def rstr():
        nonlocal pos
        n = rd("<Q")
        s = buf[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def skip(t):
        nonlocal pos
        if t in SCALARS:
            pos += struct.calcsize(SCALARS[t])
        elif t == 8:
            n = rd("<Q"); pos += n
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos); pos += 12
            if et in SCALARS:
                pos += cnt * struct.calcsize(SCALARS[et])
            else:
                for _ in range(cnt):
                    skip(et)
        else:
            raise ValueError(f"bad type {t}")

    meta = {}
    for _ in range(n_kv):
        key = rstr()
        t = rd("<I")
        if t in SCALARS:
            meta[key] = struct.unpack_from(SCALARS[t], buf, pos)[0]
            pos += struct.calcsize(SCALARS[t])
        elif t == 8:
            # strings can be huge (tokenizer); record only small/named ones
            n = rd("<Q")
            if n < 4096:
                meta[key] = buf[pos:pos + n].decode("utf-8", "replace")
            pos += n
        else:
            skip(t)
    out = []
    for _ in range(n_tensors):
        name = rstr()
        nd = rd("<I")
        dims = [rd("<Q") for _ in range(nd)]
        t = rd("<I")
        rd("<Q")
        numel = 1
        for d in dims:
            numel *= d
        bs, ts = GGML.get(t, (1, 1))
        out.append((name, (numel // bs) * ts, dims, t))
    return ver, meta, out


def summarize(url, label):
    head = get(url, 0, 7)
    size = None
    # total size from a HEAD-style range reply
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range") or ""
        if "/" in cr:
            size = int(cr.rsplit("/", 1)[1])
    buf = get(url, 0, 96 * 1024 * 1024 - 1)
    ver, meta, tensors = parse(buf)
    groups = {}
    for name, nbytes, dims, t in tensors:
        low = name.lower()
        if "per_layer_token_embd" in low or "per_layer_embed" in low:
            g = "PLE"
        elif "nextn" in low or "mtp" in low or "draft" in low:
            g = "MTP/draft"
        elif "ngram" in low or "n_gram" in low:
            g = "n-gram"
        elif "token_embd" in low or "output.weight" in low or "output_norm" in low:
            g = "embed/output"
        else:
            g = "main"
        a = groups.setdefault(g, [0, 0])
        a[0] += 1
        a[1] += nbytes
    print(f"\n=== {label}  ({size/1e9:.2f} GB on disk, GGUF v{ver}) ===")
    print(f"  tensors: {len(tensors)}")
    print(f"  arch: {meta.get('general.architecture')}  layers: {meta.get('qwen4.block_count') or meta.get('qwen35moe.block_count') or meta.get('general.block_count')}")
    for k in sorted(meta):
        if "context_length" in k or "block_count" in k or "head_count" in k or "embedding_length" in k:
            print(f"  meta {k} = {meta[k]}")
    for g, (n, b) in sorted(groups.items(), key=lambda x: -x[1][1]):
        print(f"  {g:14s} {n:5d} tensors  {b/1e9:8.3f} GB  {b/2**30:8.2f} GiB")
    print("  largest tensors:")
    for name, nbytes, dims, t in sorted(tensors, key=lambda x: -x[1])[:8]:
        print(f"    {nbytes/1e9:7.3f} GB  {name}  {dims} type={t}")
    return {"label": label, "size": size, "groups": groups,
            "meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str)) and len(str(v)) < 200},
            "tensors": [(n, b) for n, b, _d, _t in tensors]}


if __name__ == "__main__":
    base = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/"
    results = []
    for q in ("AD-IQ2_XXS", "AD-IQ2_XS"):
        results.append(summarize(base + f"Qwen4-35B-A3B-Uncensored-{q}.gguf", q))
    with open("gguf_header_summary.json", "w") as f:
        json.dump(results, f, indent=1)
    print("\nwrote gguf_header_summary.json")
