"""Offline simulation of Cell 2's context planner (no Colab, no GPU).

Copies the planner maths from the notebook so the number of 23 GB model loads can be
counted for a range of "real overhead vs estimated overhead" values.  Used only for
analysis; it does not modify the notebooks.
"""

MiB = 1048576
KV = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
LADDER = [1048576, 524288, 262144, 196608, 131072, 98304, 65536, 49152, 32768, 16384, 8192, 4096]
AUTO_ORDER = ["f16", "q8_0", "q4_0"]
PREMIUM_LEVELS = 4
MIN_FREE = 300
PLAN_FREE = 512
OVERHEAD_EST = 1400 + 1500      # CUDA/compute + vision, as in the notebook
DIMS = (10, 2, 256)             # 40 layers / 4, 2 KV heads, 256 head dim


def kv_mib(ctx, kv):
    return 2 * DIMS[0] * DIMS[1] * DIMS[2] * KV[kv] * ctx / MiB


def plan_candidates(model, total, target, kv_pref="auto"):
    order = AUTO_ORDER if kv_pref == "auto" else [kv_pref]
    fit = []
    for c in [x for x in LADDER if x <= target]:
        for kv in order:
            if model + kv_mib(c, kv) + OVERHEAD_EST + PLAN_FREE <= total:
                fit.append((c, kv))
    if fit:
        return fit
    return [(min([x for x in LADDER if x <= target]), order[-1])]


def build_ladder(model, total, target, kv_bad=(), premium=PREMIUM_LEVELS, with_next=True):
    good = [k for k in ("f16", "q8_0", "q4_0") if k not in kv_bad]
    cands = [(c, kv) for c, kv in plan_candidates(model, total, target) if kv in good]
    if not cands:
        cands = [(LADDER[-1], good[-1] if good else "f16")]
    ladder, seen = [], set()
    for c in cands:
        if len(ladder) >= premium or c[0] in seen or c[1] in kv_bad:
            continue
        seen.add(c[0])
        ladder.append(c)
    if with_next:
        nxt = next((c for c in cands if c[0] not in seen and c[0] < ladder[-1][0]), None) if ladder else None
        if nxt is not None:
            seen.add(nxt[0])
            ladder.append(nxt)
    if cands and cands[-1][0] not in seen:
        ladder.append((min(c for c, _ in cands), good[-1] if good else "f16"))
    return ladder


def simulate(total, model, real_overhead, target=LADDER[0], premium=PREMIUM_LEVELS,
             with_next=True, min_free=MIN_FREE, kv_bad=()):
    """Return (loads, ctx, kv, log)."""
    ladder = build_ladder(model, total, target, kv_bad, premium, with_next)
    used = 0
    log = []
    for ctx, kv in ladder:
        used += 1
        free = total - model - real_overhead - kv_mib(ctx, kv)
        if free >= min_free:
            log.append(f"  load {used}: ctx={ctx:>8,} kv={kv:<4} free={free:6.0f} MiB  OK")
            return used, ctx, kv, log
        log.append(f"  load {used}: ctx={ctx:>8,} kv={kv:<4} free={free:6.0f} MiB  FAIL(min_free)")
    log.append("  -> no candidate passed")
    return used, None, None, log


def main():
    T4 = 15360
    # non-PLE GPU weights for the repo's quants
    models = {
        "IQ2_XXS": 11.61e9 / MiB,
        "IQ2_XS": 12.70e9 / MiB,
        "IQ3_S": 19.56e9 / MiB,
    }
    print("T4 = 15,360 MiB | planner overhead estimate = 2,900 MiB | plan free = 512 MiB")
    print("A 'FAIL(min_free)' line is a successful 23 GB load that the notebook then throws")
    print("away because less than 300 MiB is left, and starts over with the next window.\n")
    for name, model in models.items():
        print(f"--- {name} ({model/1024:.1f} GiB GPU-resident) ---")
        print(f"  predicted ladder: {[(c, kv) for c, kv in build_ladder(model, T4, LADDER[0])]}")
        for real in (2400, 2900, 3400, 3900, 4400):
            loads, ctx, kv, log = simulate(T4, model, real)
            mark = "  <-- realistic" if real == 3400 else ""
            print(f"  real overhead {real} MiB: {loads} load(s), ctx={ctx}, kv={kv}{mark}")
            if real in (3400, 3900):
                for line in log:
                    print(line)
        print()

    print("=== what a conservative single-load plan looks like ===")
    # keep a 1024 MiB post-load margin in the estimate (upstream --fit-target default)
    global PLAN_FREE
    for name, model in models.items():
        for real in (3400, 3900):
            PLAN_FREE = 1024
            save = OVERHEAD_EST
            loads, ctx, kv, _ = simulate(T4, model, real)
            PLAN_FREE = 512
            print(f"{name:8s} real={real}: {loads} load(s) -> ctx={ctx} kv={kv}")


if __name__ == "__main__":
    main()
