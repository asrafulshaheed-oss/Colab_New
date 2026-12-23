#!/usr/bin/env python3
"""End-to-end simulation of both code cells of the Ora Qwen4-35B-A3B companion notebook in a
fake Colab T4 environment (no GPU, no network).

Usage: python3 simulate_ora.py [VISION 1|0] [MTP 1|0] [VISION_DOWNLOAD 1|0] [QUANT 2.6bpw|3.5bpw] [AUTO_FIT 1|0]
Defaults: 1 1 1 2.6bpw 1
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
NB = ROOT / "Qwen4_35B_A3B_Ora_Colab_Companion_v1.ipynb"
REPO = "oracomputing/Qwen4-35B-A3B-Ora-GGUF"
VISION = (sys.argv[1] if len(sys.argv) > 1 else "1") == "1"
MTP = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
DL_VISION = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
REQ_QUANT = sys.argv[4] if len(sys.argv) > 4 else "2.6bpw"
AUTO_FIT = (sys.argv[5] if len(sys.argv) > 5 else "1") == "1"
assert REQ_QUANT in ("2.6bpw", "3.5bpw")
SIM = pathlib.Path(f"/tmp/opencode/simora_{int(VISION)}_{int(MTP)}_{int(DL_VISION)}_{REQ_QUANT}_{int(AUTO_FIT)}")
FIX = pathlib.Path("/tmp/opencode/ora_sim_fixtures")

tree = json.loads((HERE / "ora_tree.json").read_text())
files = [x["path"] for x in tree if x["type"] == "file"]
sizes = {x["path"]: x["size"] for x in tree if x["type"] == "file"}
MMPROJ_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"

# On a free T4 with the display using ~251 MiB, 15,109 MiB are available (the README's clean
# stock T4 number): planner prediction 98,304, Max probe 114,688 for the default configuration.
GPU_USED = 251
GPU_TOTAL = 15360

# Effective quant after AUTO_FIT on a T4 (3.5bpw cannot fit a 16 GB T4)
EFF_QUANT = "2.6bpw" if (REQ_QUANT == "3.5bpw" and AUTO_FIT) else REQ_QUANT
EXPECT_35_STOP = (REQ_QUANT == "3.5bpw" and not AUTO_FIT)
S1 = f"Qwen4-35B-A3B-Ora-{EFF_QUANT}-00001-of-00002.gguf"
S2 = f"Qwen4-35B-A3B-Ora-{EFF_QUANT}-00002-of-00002.gguf"

shutil.rmtree(SIM, ignore_errors=True)
SIM.mkdir(parents=True)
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
    "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf": fixture(
        "ora_26_s1.gguf", sizes["Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf"], "ora_26_head.bin"),
    "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf": fixture(
        "ora_35_s1.gguf", sizes["Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf"], "ora_35_head.bin"),
    "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf": fixture(
        "ora_s2.gguf", sizes["Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"], "ora_26_shard2_head.bin"),
    "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf": fixture(
        "ora_s2.gguf", sizes["Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"], "ora_26_shard2_head.bin"),
    MMPROJ_FILE: fixture("ora_mmproj.gguf", sizes[MMPROJ_FILE], "ista_mmproj_head.bin"),
}

nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
c1 = cells[1].replace('"/content', f'"{SIM}')
c2 = cells[2].replace('"/content', f'"{SIM}')
if not VISION:
    c2 = c2.replace('VISION = True #@param', 'VISION = False #@param', 1)
if not MTP:
    c2 = c2.replace('MTP = True #@param', 'MTP = False #@param', 1)
if not DL_VISION:
    c1 = c1.replace("DOWNLOAD_VISION = True #@param", "DOWNLOAD_VISION = False #@param", 1)
if REQ_QUANT != "2.6bpw":
    c1 = c1.replace('MODEL_QUANT = "2.6bpw', f'MODEL_QUANT = "{REQ_QUANT}', 1)
if not AUTO_FIT:
    c1 = c1.replace("AUTO_FIT = True #@param", "AUTO_FIT = False #@param", 1)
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
        if filename not in FIXTURES:
            raise RuntimeError("unexpected file " + filename)
        if os.path.lexists(dest):
            os.remove(dest)
        try:
            os.link(FIXTURES[filename], dest)
        except OSError:
            shutil.copyfile(FIXTURES[filename], dest)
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
            return Resp(200, {"default_generation_settings": {"n_ctx": 114688},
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
                  "--rope-scaling X", "--rope-scale N", "--yarn-orig-ctx N"])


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
                return Done(0, f"{GPU_USED}, {GPU_TOTAL}\n")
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
    def __init__(self):
        super().__init__("time")
        import time as real
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def sleep(self, s):
        self._real.sleep(min(s, 0.01))


# ---------------------------------------------------------------- Cell 1
g1 = {"__name__": "ora_cell1"}
exec(compile(c1, "cell1", "exec"), g1)
fake_bin_dir = SIM / "llama-prebuilt"
fake_bin_dir.mkdir(parents=True)
fake_bin = fake_bin_dir / "llama-server"
fake_bin.write_text("#!/bin/sh\n")
os.chmod(fake_bin, 0o755)


def build_job_stub():
    g1["BIN_PATH"] = str(fake_bin)
    return "prebuilt b13045 (CUDA 12.8, no compile)"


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


# stale files from an earlier run / the other quant + another folder + old mmproj
models_dir = pathlib.Path(g1["MODEL_DIR"])
(models_dir / "old_quant").mkdir(parents=True, exist_ok=True)
other = "3.5bpw" if EFF_QUANT == "2.6bpw" else "2.6bpw"
stale_files = [
    models_dir / f"Qwen4-35B-A3B-Ora-{other}-00001-of-00002.gguf",
    models_dir / f"Qwen4-35B-A3B-Ora-{other}-00002-of-00002.gguf",
    models_dir / "old_quant" / f"Qwen4-35B-A3B-Ora-{other}-00001-of-00002.gguf",
]
stale_mmproj = models_dir / "mmproj-old.gguf"
for p in stale_files + [stale_mmproj]:
    p.write_bytes(b"old")

g1.update({"gpu_check": lambda: ("75", 15360), "mount_drive": lambda: True,
           "build_job": build_job_stub, "get_cloudflared": get_cloudflared_stub,
           "get_web_deps": lambda: "installed", "prepare_webui": ui_job_stub,
           "hf_token": lambda: ""})
g1["time"] = FastTime()
buf1 = io.StringIO()
with contextlib.redirect_stdout(buf1):
    g1["main"]()
o1 = buf1.getvalue()
cfg = json.load(open(g1["CONFIG"]))
assert cfg["repo"] == REPO and cfg["quant"] == EFF_QUANT, cfg
assert len(cfg["parts"]) == 2 and cfg["model"].endswith(S1), cfg
assert cfg["parts"][1].endswith(S2), cfg
assert os.path.basename(cfg["mmproj"]) == (MMPROJ_FILE if DL_VISION else ""), cfg
if EFF_QUANT == "2.6bpw":
    assert 10570 < cfg["gpu_mib"] < 10595, cfg["gpu_mib"]
    assert abs(cfg["nonple_mib"] - 11318.8) < 2, cfg["nonple_mib"]
    assert abs(cfg["total_gb"] - 23.3889) < 0.01, cfg["total_gb"]
else:
    assert 13325 < cfg["gpu_mib"] < 13345, cfg["gpu_mib"]
    assert abs(cfg["nonple_mib"] - 14771.1) < 2, cfg["nonple_mib"]
    assert abs(cfg["total_gb"] - 27.0074) < 0.01, cfg["total_gb"]
assert 463 < cfg["mtp_mib"] < 465, cfg["mtp_mib"]
assert abs(cfg["ple_gb"] - 11.520258) < 0.01, cfg["ple_gb"]
assert (REPO, S1) in hf.downloads and (REPO, S2) in hf.downloads
assert ((REPO, MMPROJ_FILE) in hf.downloads) == DL_VISION
for p in stale_files:
    assert not p.exists(), f"stale file was not cleaned: {p}"
assert not (models_dir / "old_quant").exists(), "empty stale folder was not removed"
assert stale_mmproj.exists(), "old mmproj should not be deleted"
assert "GPU weights:" in o1 and "trunk" in o1 and "MTP head" in o1, o1
if REQ_QUANT == "3.5bpw" and AUTO_FIT:
    assert "Using 2.6bpw instead" in o1, o1
print(f"[vision={int(VISION)} mtp={int(MTP)} dl={int(DL_VISION)} req={REQ_QUANT} auto={int(AUTO_FIT)}] CELL 1 OK: "
      f"quant={cfg['quant']}, gpu={cfg['gpu_mib']:.0f} MiB trunk, mtp={cfg['mtp_mib']:.0f} MiB, "
      f"ple={cfg['ple_gb']:.2f} GB, stale cleanup OK")

# ---------------------------------------------------------------- Cell 2
class FakeTime(types.ModuleType):
    def __init__(self):
        super().__init__("time")
        import time as real
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def sleep(self, s):
        if s >= 5:
            raise KeyboardInterrupt
        self._real.sleep(min(s, 0.01))


g2 = {"__name__": "ora_cell2"}
exec(compile(c2, "cell2", "exec"), g2)
g2["time"] = FakeTime()
g2["subprocess"] = fake_subprocess
g2["requests"] = req_mod
g2["start_cloudflare"] = lambda: (Proc(), "https://ora-sim.trycloudflare.com")
g2["vision_test"] = lambda: (True, "red")
buf2 = io.StringIO()
err = None
with contextlib.redirect_stdout(buf2):
    try:
        g2["main"]()
    except RuntimeError as e:
        err = e
o2 = buf2.getvalue()

if EXPECT_35_STOP:
    assert err is not None, o2[-2000:]
    assert "3.5bpw is for 24 GB+ GPUs" in str(err), str(err)
    assert not any(str(c[0]).endswith("llama-server") and "-m" in c for c in fake_subprocess.calls), \
        "Cell 2 must stop before loading 3.5bpw on a T4"
    print(f"[vision={int(VISION)} mtp={int(MTP)} dl={int(DL_VISION)} req={REQ_QUANT} auto={int(AUTO_FIT)}] "
          f"CELL 2 OK: stopped with clear message: {str(err)[:100]}")
    print("\nEND-TO-END SIMULATION PASSED")
    sys.exit(0)

assert err is None, f"{type(err).__name__}: {err}\n{o2[-2000:]}"
server_calls = [c for c in fake_subprocess.calls if str(c[0]).endswith("llama-server") and "-m" in c]
assert server_calls, o2[-2000:]
sc = " ".join(server_calls[0])
assert cfg["model"] in sc and "-c " in sc
for flag in ["-ngl 99", "--parallel 1", "-fa on", "--jinja",
             "--load-mode mmap", "--lazy-mode on", "--no-warmup",
             "--fit off", "--cache-ram 2048", "--sse-ping-interval 10", "--cors-origins *",
             "--reasoning on", "--reasoning-effort xhigh", "--top-k 20", "--top-p 0.95", "--temp 1.0",
             "--min-p 0.0", "--repeat-penalty 1.0", "--mcp-servers-config", "--path"]:
    assert flag in sc, (flag, sc)
assert "--ple" not in sc                                 # Ora ships a real shard 2, auto-discovered
assert ("--spec-type draft-mtp" in sc) == MTP, sc
assert ("--spec-draft-n-max 3" in sc) == MTP, sc
assert ("--presence-penalty 1.5" in sc) is False          # thinking mode
assert "--context-shift" not in sc                        # hybrid model: never shifts

VISION_AVAILABLE = VISION and DL_VISION
want_state = "gpu" if VISION_AVAILABLE else "off"
# At 15,109 MiB free, q8_0: the planner predicts these, and the Max one-step probe tries the next
# ladder rung up; the fake server succeeds with headroom, so the probe is kept.
PREDICT = {("gpu", True): 98304, ("gpu", False): 163840,
           ("off", True): 163840, ("off", False): 262144}
PROBE = {("gpu", True): 114688, ("gpu", False): 196608,
         ("off", True): 196608, ("off", False): None}
pred_ctx = PREDICT[(want_state, MTP)]
probe_ctx = PROBE[(want_state, MTP)]
sim_ctx = probe_ctx if probe_ctx else pred_ctx

if not VISION_AVAILABLE:
    assert "--mmproj" not in sc, sc
    assert "Testing image input" not in o2
    if not DL_VISION and VISION:
        assert "text-only" in o2
else:
    assert f"--mmproj {cfg['mmproj']}" in sc, sc
    assert "--no-mmproj-offload" not in sc, sc
    assert "Testing image input (vision on the GPU)" in o2
    assert "the model sees images" in o2
assert g2["VISION_STATE"] == want_state, (g2["VISION_STATE"], want_state)
assert f"trying {sim_ctx:>7,} tokens (8-bit chat memory) ... \u2705" in o2, o2[-2500:]
assert f"-ctk q8_0 -ctv q8_0" in sc, sc
assert f"plan: up to {sim_ctx:,} tokens, model " in o2, o2[-2000:]
if MTP:
    assert "MTP: ON (draft-mtp)" in o2, o2[-1500:]
    assert "GPU weights: 10.8 GiB" in o2, o2[-1500:]      # trunk 10,582 + MTP head 464 MiB
else:
    assert "MTP: off" in o2, o2[-1500:]
    assert "GPU weights: 10.3 GiB" in o2, o2[-1500:]      # MTP head not counted when off
assert "PLE table:" in o2 and os.path.basename(cfg["parts"][1]) in o2, o2[-1500:]
assert "web tools exposed to the model: web_fetch, web_search" in o2
assert "tool-call parsing works" in o2
assert "https://ora-sim.trycloudflare.com" in o2 and "OpenAI-compatible API: https://ora-sim.trycloudflare.com/v1" in o2
assert "Shut down." in o2
print(f"[vision={int(VISION)} mtp={int(MTP)} dl={int(DL_VISION)} req={REQ_QUANT} auto={int(AUTO_FIT)}] CELL 2 OK: "
      f"predicted {pred_ctx:,}, probe->{sim_ctx:,} (q8_0), vision={g2['VISION_STATE']}, "
      f"MTP={'ON' if MTP else 'off'}, public link shown")
print("\nEND-TO-END SIMULATION PASSED")
