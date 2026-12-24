#!/usr/bin/env python3
"""End-to-end simulation of both code cells of the ISTA-DASLab Qwen4-35B-A3B GSQ-RCO notebook
in a fake Colab environment (no GPU, no network).

Usage: python3 simulate_ista.py [AUTO|GPU|CPU|OFF] [MTP 0|1] [VISION_DOWNLOAD 0|1] [BF16|Q8_0]
Defaults: AUTO 0 1 BF16
"""
import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "ISTA-DASLab_Qwen4-35B-A3B-GSQ-RCO_Colab_Chat_v1.ipynb"
REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
QUANT = "IQ2_S"
SHARD1 = f"Qwen4-35B-A3B-GSQ-RCO-{QUANT}-00001-of-00002.gguf"
SHARD2 = f"Qwen4-35B-A3B-GSQ-RCO-{QUANT}-00002-of-00002.gguf"
VISION_MODE = (sys.argv[1] if len(sys.argv) > 1 else "AUTO").upper()
MTP = (sys.argv[2] if len(sys.argv) > 2 else "0") == "1"
DL_VISION = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
NGRAM = (sys.argv[4] if len(sys.argv) > 4 else "BF16").upper()
assert VISION_MODE in ("AUTO", "GPU", "CPU", "OFF") and NGRAM in ("BF16", "Q8_0")
SIM = pathlib.Path(f"/tmp/opencode/simista_{VISION_MODE}_{int(MTP)}_{int(DL_VISION)}_{NGRAM}")
FIX = pathlib.Path("/tmp/opencode/ista_sim_fixtures")

tree = json.loads((HERE / "ista_tree_raw.json").read_text())
files = [x["path"] for x in tree if x["type"] == "file"]
sizes = {x["path"]: x["size"] for x in tree if x["type"] == "file"}
MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"
NGRAM_REL = f"ngram/Qwen4-35B-A3B-ngram-{NGRAM}.gguf"
NGRAM_HEAD = "ista_ngram_bf16_head.bin" if NGRAM == "BF16" else "ista_ngram_q8_head.bin"

shutil.rmtree(SIM, ignore_errors=True)
SIM.mkdir(parents=True)

# Sparse fixtures (created once, hard-linked into each simulated download): real GGUF head
# bytes plus the real file size, so Cell 1's GGUF scanner sees the true tensor layout.
FIX.mkdir(parents=True, exist_ok=True)


def fixture(name, size, head):
    p = FIX / name
    if not p.exists() or p.stat().st_size != size:
        tmp = FIX / (name + ".tmp")
        tmp.write_bytes((HERE / head).read_bytes())
        os.truncate(tmp, size)
        os.replace(tmp, p)
    return p


FIXTURES = {
    SHARD1: fixture("shard1_iq2s.gguf", sizes[SHARD1], "ista_iq2s_head.bin"),
    "ngram/Qwen4-35B-A3B-ngram-BF16.gguf": fixture("ngram_bf16.gguf", sizes["ngram/Qwen4-35B-A3B-ngram-BF16.gguf"],
                                                    "ista_ngram_bf16_head.bin"),
    "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": fixture("ngram_q8.gguf", sizes["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
                                                    "ista_ngram_q8_head.bin"),
    MMPROJ_FILE: fixture("mmproj.gguf", sizes[MMPROJ_FILE], "ista_mmproj_head.bin"),
}

nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
c1 = cells[1].replace('"/content', f'"{SIM}')
c2 = cells[2].replace('"/content', f'"{SIM}')
form = {"AUTO": "Auto", "GPU": "GPU", "CPU": "CPU", "OFF": "Off"}[VISION_MODE]
c2 = c2.replace('VISION = "Auto', f'VISION = "{form}', 1)
c2 = c2.replace("MTP = False #@param", f"MTP = {MTP} #@param", 1)
if not DL_VISION:
    c1 = c1.replace("DOWNLOAD_VISION = True #@param", "DOWNLOAD_VISION = False #@param", 1)
if NGRAM != "BF16":
    c1 = c1.replace('NGRAM_TABLE = "BF16', f'NGRAM_TABLE = "{NGRAM}', 1)
assert str(SIM) in c1 and str(SIM) in c2


class HF:
    def __init__(self):
        self.downloads, self.listings = [], []

    def list_repo_files(self, repo_id, *, revision=None, repo_type=None, token=None):
        self.listings.append(repo_id)
        assert repo_id == REPO, repo_id
        return list(files)

    def hf_hub_download(self, repo_id, filename, *, local_dir=None, token=None, **kw):
        self.downloads.append((repo_id, filename))
        assert repo_id == REPO, repo_id
        dest = os.path.join(local_dir, filename)
        pathlib.Path(dest).parent.mkdir(parents=True, exist_ok=True)
        if filename.startswith("mmproj"):
            src = FIXTURES[MMPROJ_FILE]
        elif filename in FIXTURES:
            src = FIXTURES[filename]
        else:
            raise RuntimeError("unexpected file " + filename)
        if os.path.lexists(dest):
            os.remove(dest)
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)
        return dest


hf = HF()
sys.modules["huggingface_hub"] = hf

# ---------------------------------------------------------------- fake google.colab / IPython
gcolab = types.ModuleType("google.colab")
out_mod = types.ModuleType("google.colab.output")
out_mod.serve_kernel_port_as_iframe = lambda port, height=None: None
ud_mod = types.ModuleType("google.colab.userdata")
ud_mod.get = lambda k: None
gcolab.output, gcolab.userdata = out_mod, ud_mod
gcolab.drive = types.SimpleNamespace(mount=lambda p: None)
sys.modules["google"] = types.ModuleType("google")
sys.modules["google.colab"] = gcolab
sys.modules["google.colab.output"] = out_mod
sys.modules["google.colab.userdata"] = ud_mod
ipy = types.ModuleType("IPython")
ipyd = types.ModuleType("IPython.display")
ipyd.display = lambda x: None
ipyd.HTML = lambda html: html
ipy.display = ipyd
sys.modules["IPython"] = ipy
sys.modules["IPython.display"] = ipyd

# ---------------------------------------------------------------- fake requests
class Resp:
    def __init__(self, code, payload=None):
        self.status_code, self._payload = code, payload
        self.text = json.dumps(payload or {})

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Session:
    trust_env = True

    def get(self, url, timeout=None, **kw):
        if url.endswith(("/health", "/ready")):
            return Resp(200, {"status": "ok"})
        if url.endswith("/props"):
            return Resp(200, {"default_generation_settings": {"n_ctx": 262144},
                              "chat_template_caps": {"reasoning_effort_levels": ["low", "high", "xhigh"]}})
        if url.endswith("/tools"):
            return Resp(200, [{"tool": "web_search"}, {"tool": "web_fetch"}])
        return Resp(404, {})

    def post(self, url, timeout=None, json=None, **kw):
        if url.endswith("/v1/chat/completions"):
            if (json or {}).get("tool_choice") == "required":
                msg = {"content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                      "function": {"name": "web_search", "arguments": "{}"}}]}
            else:
                msg = {"content": "ready", "tool_calls": []}
            return Resp(200, {"choices": [{"message": msg}], "usage": {"completion_tokens": 3}})
        return Resp(404, {})


req_mod = types.ModuleType("requests")
req_mod.Session = Session
req_mod.RequestException = RuntimeError
sys.modules["requests"] = req_mod

# ---------------------------------------------------------------- fake subprocess
class Proc:
    def __init__(self, logfile=None):
        if logfile is not None:
            logfile.write("load_tensors: offloaded 40/41 layers to GPU\n")
            logfile.write("llama_model_load: model loaded, PLE table mmap'd lazily\n")
            logfile.flush()

    def poll(self):
        return None

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 0


class Done:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


HELP = "\n".join(["--model FNAME", "--parallel N", "--host", "--port", "--alias", "--ngl", "--ctx-size",
                  "--load-mode MODE", "--lazy-mode MODE", "--no-warmup", "--fit [on|off]", "--cache-ram N",
                  "--sse-ping-interval N", "--cors-origins ORIGINS", "--chat-template-file PATH", "--ui-config JSON",
                  "--temp N", "--top-p N", "--top-k N", "--min-p N", "--repeat-penalty N", "--presence-penalty N",
                  "--reasoning on|off", "--reasoning-effort LEVEL", "--reasoning-budget N",
                  "--reasoning-budget-message MESSAGE", "--spec-type TYPE", "--spec-draft-n-max N",
                  "--mmproj FNAME", "--mmproj-offload", "--no-mmproj-offload", "--image-max-tokens N",
                  "--mcp-servers-config PATH", "--path PATH", "--context-shift", "--keep N",
                  "--rope-scaling X", "--rope-scale N", "--yarn-orig-ctx N", "--ple FNAME"])


class FakeSubprocess(types.ModuleType):
    DEVNULL, PIPE, STDOUT = -3, -1, -2
    TimeoutExpired = type("TimeoutExpired", (Exception,), {})

    def __init__(self):
        super().__init__("subprocess")
        self.calls = []

    def run(self, cmd, **kw):
        self.calls.append(list(cmd))
        joined = " ".join(str(c) for c in cmd)
        if "nvidia-smi" in joined:
            if "memory.used" in joined:
                return Done(0, "0, 15360\n")
            if "driver_version" in joined:
                return Done(0, "550.54.15\n")
            return Done(0, "Tesla T4, 7.5, 15360 MiB\n")
        if cmd[0].endswith(("pkill", "pgrep")):
            return Done(1)
        if "--help" in cmd:
            return Done(0, HELP)
        if "--list-devices" in cmd:
            return Done(0, "CUDA0: Tesla T4\n")
        if cmd[0] == sys.executable and any(str(c).endswith("colab_web_mcp.py") for c in cmd):
            return Done(0, json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}) + "\n" + json.dumps(
                {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}) + "\n")
        return Done(0)

    def Popen(self, cmd, stdout=None, stderr=None, **kw):
        self.calls.append(list(cmd))
        return Proc(stdout)

    def check_output(self, cmd, **kw):
        return "Tesla T4, 7.5, 15360 MiB\n" if "nvidia-smi" in " ".join(cmd) else ""


fake_subprocess = FakeSubprocess()
sys.modules["subprocess"] = fake_subprocess


class FastTime(types.ModuleType):
    """Real clock, tiny sleeps: keeps Cell 1's progress loop instant."""
    def __init__(self):
        super().__init__("time")
        import time as real
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def sleep(self, s):
        self._real.sleep(min(s, 0.01))


# ---------------------------------------------------------------- Cell 1
g1 = {"__name__": "ista_cell1"}
exec(compile(c1, "cell1", "exec"), g1)
fake_bin_dir = SIM / "llama-prebuilt"
fake_bin_dir.mkdir(parents=True)
fake_bin = fake_bin_dir / "llama-server"
fake_bin.write_text("#!/bin/sh\n")
os.chmod(fake_bin, 0o755)


def build_job_stub():
    g1["BIN_PATH"] = str(fake_bin)
    return "prebuilt b13544 (CUDA 12.8, no compile)"


def get_cloudflared_stub():
    p = SIM / "cloudflared"
    p.write_text("#!/bin/sh\n")
    os.chmod(p, 0o755)
    return "already there"


def ui_job_stub():
    src = pathlib.Path(g1["WEBUI_SRC"])
    src.mkdir(parents=True, exist_ok=True)
    (src / "index.html").write_text("<!doctype html><html><head></head><body></body></html>\n")
    return "already there"


# stale files from an earlier run / another quant + another n-gram table
models_dir = pathlib.Path(g1["MODEL_DIR"])
(models_dir / "ngram").mkdir(parents=True, exist_ok=True)
stale_quant = models_dir / "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
stale_ngram = models_dir / "ngram" / ("Qwen4-35B-A3B-ngram-Q8_0.gguf" if NGRAM == "BF16" else "Qwen4-35B-A3B-ngram-BF16.gguf")
stale_mmproj = models_dir / "mmproj-old.gguf"
stale_link = models_dir / SHARD2
for p in (stale_quant, stale_ngram, stale_mmproj):
    p.write_bytes(b"old")
os.symlink("ngram/" + stale_ngram.name, stale_link)

g1.update({"gpu_check": lambda: ("75", 15360), "mount_drive": lambda: True,
           "ensure_fast_downloads": lambda: "hf_xet (simulated)",
           "build_job": build_job_stub, "get_cloudflared": get_cloudflared_stub,
           "get_web_deps": lambda: "installed", "prepare_webui": ui_job_stub,
           "hf_token": lambda: ""})
g1["time"] = FastTime()
buf1 = io.StringIO()
with contextlib.redirect_stdout(buf1):
    g1["main"]()
o1 = buf1.getvalue()
cfg = json.load(open(g1["CONFIG"]))
assert cfg["repo"] == REPO and cfg["quant"] == QUANT, cfg
assert cfg["ngram_quant"] == NGRAM
assert len(cfg["parts"]) == 2 and cfg["model"].endswith(SHARD1), cfg
assert cfg["ple"].endswith(NGRAM_REL) and cfg["parts"][1] == cfg["ple"], cfg
assert os.path.basename(cfg["mmproj"]) == (MMPROJ_FILE if DL_VISION else ""), cfg
assert 11300 < cfg["gpu_mib"] < 11360, cfg["gpu_mib"]
assert 463 < cfg["mtp_mib"] < 465, cfg["mtp_mib"]
want_ple_gb = 40.960917696 if NGRAM == "BF16" else 21.760487616
assert abs(cfg["ple_gb"] - want_ple_gb) < 0.01, cfg["ple_gb"]
want_total_gb = 54.347309536 if NGRAM == "BF16" else 35.146879456
assert abs(cfg["total_gb"] - want_total_gb) < 0.01, cfg["total_gb"]
assert abs(cfg["nonple_mib"] - (cfg["total_gb"] * 1e9 / 1048576 - want_ple_gb * 1e9 / 1048576)) < 1
assert (REPO, SHARD1) in hf.downloads and (REPO, NGRAM_REL) in hf.downloads
assert ((REPO, MMPROJ_FILE) in hf.downloads) == DL_VISION
# stale quant / stale n-gram table removed; old mmproj kept; shard-2 symlink points at the n-gram file
assert not stale_quant.exists(), "stale quant file was not cleaned"
assert not stale_ngram.exists(), "stale n-gram table was not cleaned"
assert stale_mmproj.exists(), "old mmproj should not be deleted"
link_path = models_dir / SHARD2
assert cfg["shard2"] == str(link_path), cfg["shard2"]
assert os.path.islink(link_path), "shard-2 symlink missing"
assert not os.path.isabs(os.readlink(link_path)), os.readlink(link_path)
assert os.path.realpath(link_path) == os.path.realpath(cfg["ple"]), (os.readlink(link_path), cfg["ple"])
assert "GPU weights:" in o1 and "trunk" in o1 and "MTP head" in o1 and "n-gram/PLE table" in o1, o1
print(f"[{VISION_MODE} mtp={MTP} vision_dl={DL_VISION} ngram={NGRAM}] CELL 1 OK: shard1 + {NGRAM} n-gram"
      f"{' + mmproj' if DL_VISION else ''}, gpu={cfg['gpu_mib']:.0f} MiB, mtp={cfg['mtp_mib']:.0f} MiB, "
      f"ple={cfg['ple_gb']:.1f} GB, symlink->{os.readlink(link_path)}")

# ---------------------------------------------------------------- Cell 2
class FakeTime(types.ModuleType):
    def __init__(self):
        super().__init__("time")
        import time as real
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def sleep(self, s):
        if s >= 5:                      # the monitoring loop's 20 s tick: stop the loop cleanly
            raise KeyboardInterrupt
        self._real.sleep(min(s, 0.01))


g2 = {"__name__": "ista_cell2"}
exec(compile(c2, "cell2", "exec"), g2)
g2["time"] = FakeTime()
g2["subprocess"] = fake_subprocess
g2["requests"] = req_mod
g2["start_cloudflare"] = lambda: (Proc(), "https://ista-sim.trycloudflare.com")
g2["vision_test"] = lambda: (True, "red")
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    g2["main"]()
o2 = buf2.getvalue()

server_calls = [c for c in fake_subprocess.calls if str(c[0]).endswith("llama-server") and "-m" in c]
assert server_calls, o2[-2000:]
sc = " ".join(server_calls[0])
assert cfg["model"] in sc and "-c " in sc
for flag in ["-ngl 99", "--parallel 1", "-fa on", "--jinja", "--ple " + cfg["ple"],
             "--load-mode mmap", "--lazy-mode on", "--no-warmup",
             "--fit off", "--cache-ram 2048", "--sse-ping-interval 10", "--cors-origins *",
             "--reasoning on", "--reasoning-effort xhigh", "--top-k 20", "--top-p 0.95", "--temp 1.0",
             "--min-p 0.0", "--repeat-penalty 1.0", "--mcp-servers-config", "--path"]:
    assert flag in sc, (flag, sc)
assert ("--spec-type draft-mtp" in sc) == MTP, sc
assert ("--spec-draft-n-max 3" in sc) == MTP, sc
assert ("--presence-penalty 1.5" in sc) is False            # thinking mode
assert "--context-shift" not in sc                          # hybrid model: never shifts

# expected context / KV on a free T4 (15,360 MiB) from the verified planner
VISION_AVAILABLE = VISION_MODE != "OFF" and DL_VISION
EXPECT = {
    # (vision_state, mtp): (ctx, kv)
    ("cpu", False): (262144, "q4_0"), ("cpu", True): (196608, "q4_0"),
    ("gpu", False): (131072, "q4_0"), ("gpu", True): (4096, "q4_0"),
    ("off", False): (262144, "q4_0"), ("off", True): (196608, "q4_0"),
}
if not VISION_AVAILABLE:
    want_state = "off"
elif VISION_MODE == "GPU":
    want_state = "gpu"
elif VISION_MODE == "CPU":
    want_state = "cpu"
else:                                                       # AUTO on a T4 -> CPU placement
    want_state = "cpu"
degraded_gpu = False
if VISION_AVAILABLE and VISION_MODE == "GPU" and MTP:
    # vision on GPU + MTP + 500 MiB MTP workspace + 1500 MiB encoder is below the 4K floor on a 15 GB T4,
    # so launch_best degrades the encoder to the CPU instead of failing
    want_state = "cpu"
    degraded_gpu = True
want_ctx, want_kv = EXPECT[(want_state, MTP)]

if not VISION_AVAILABLE:
    assert "--mmproj" not in sc, sc
    assert "Testing image input" not in o2
    if not DL_VISION and VISION_MODE != "OFF":
        assert "text-only" in o2              # asked for vision but Cell 1 did not download the encoder
else:
    assert f"--mmproj {cfg['mmproj']}" in sc, sc
    if want_state == "cpu":
        assert "--no-mmproj-offload" in sc, sc
    else:
        assert "--no-mmproj-offload" not in sc, sc
if VISION_MODE == "AUTO" and VISION_AVAILABLE:
    assert "Vision placement:" in o2, o2[-1600:]
if degraded_gpu:
    assert "Nothing fit with the image encoder on the GPU" in o2, o2[-1600:]
assert g2["VISION_STATE"] == want_state, (g2["VISION_STATE"], want_state)
assert f"trying {want_ctx:>7,} tokens ({g2['mem_label'](want_kv)}) ... \u2705" in o2, o2[-2000:]
assert f"-ctk {want_kv} -ctv {want_kv}" in sc, sc
if MTP:
    assert "MTP: ON (draft-mtp)" in o2, o2[-1500:]
else:
    assert "MTP: off" in o2, o2[-1500:]
assert "PLE table:" in o2 and os.path.basename(cfg["ple"]) in o2, o2[-1500:]
assert "web tools exposed to the model: web_fetch, web_search" in o2
assert "tool-call parsing works" in o2
assert "https://ista-sim.trycloudflare.com" in o2 and "OpenAI-compatible API: https://ista-sim.trycloudflare.com/v1" in o2
assert "Shut down." in o2
print(f"[{VISION_MODE} mtp={MTP} vision_dl={DL_VISION} ngram={NGRAM}] CELL 2 OK: "
      f"trying {want_ctx:,} tokens ({want_kv}), vision={g2['VISION_STATE']}, "
      f"MTP={'ON' if MTP else 'off'}, public link shown")
print("\nEND-TO-END SIMULATION PASSED")
