#!/usr/bin/env python3
"""End-to-end simulation of both code cells of the SC117 abliterated Qwen4 notebook in a fake Colab
environment (no GPU, no network).

Usage: python3 simulate_sc117.py [AUTO|GPU|CPU|OFF] [MTP 0|1] [VISION_DOWNLOAD 0|1]
Defaults: AUTO 0 1
"""
import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess as _real_subprocess
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "SC117_Qwen4-35B-A3B-abliterated-UD_Colab_Chat_v1.ipynb"
REPO = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
QUANT = "UD-IQ2_XS"
SHARD1 = f"{QUANT}/Qwen4-35B-A3B-abliterated-{QUANT}-00001-of-00002.gguf"
SHARD2 = f"{QUANT}/Qwen4-35B-A3B-abliterated-{QUANT}-00002-of-00002.gguf"
VISION_MODE = (sys.argv[1] if len(sys.argv) > 1 else "AUTO").upper()
MTP = (sys.argv[2] if len(sys.argv) > 2 else "0") == "1"
DL_VISION = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
SIM = pathlib.Path(f"/tmp/opencode/simsc_{VISION_MODE}_{int(MTP)}_{int(DL_VISION)}")

tree = json.loads((HERE / "sc_tree.json").read_text())
files = [x["path"] for x in tree]
sizes = {x["path"]: x["size"] for x in tree}
MMPROJ_FILE = "mmproj-BF16.gguf"

shutil.rmtree(SIM, ignore_errors=True)
SIM.mkdir(parents=True)

nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
c1 = cells[1].replace('"/content', f'"{SIM}')
c2 = cells[2].replace('"/content', f'"{SIM}')
form = {"AUTO": "Auto", "GPU": "GPU", "CPU": "CPU", "OFF": "Off"}[VISION_MODE]
c2 = c2.replace('VISION = "Auto', f'VISION = "{form}', 1)
c2 = c2.replace("MTP = False #@param", f"MTP = {MTP} #@param", 1)
if not DL_VISION:
    c1 = c1.replace("DOWNLOAD_VISION = True #@param", "DOWNLOAD_VISION = False #@param", 1)
assert str(SIM) in c1 and str(SIM) in c2


def make_sparse(path, size, head):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
    os.truncate(path, size)


class HF:
    def __init__(self):
        self.downloads, self.listings = [], []

    def list_repo_files(self, repo_id, *, revision=None, repo_type=None, token=None):
        self.listings.append(repo_id)
        assert repo_id == REPO, repo_id
        return list(files)

    def hf_hub_download(self, repo_id, filename, *, local_dir=None, token=None, **kw):
        self.downloads.append((repo_id, filename))
        dest = os.path.join(local_dir, filename)
        if filename.startswith("mmproj"):
            make_sparse(dest, sizes[filename], b"GGUF\0")
        elif filename.endswith("-00001-of-00002.gguf"):
            make_sparse(dest, sizes[filename], (HERE / "sc_iq2xs_shard1_head.bin").read_bytes())
        elif filename.endswith("-00002-of-00002.gguf"):
            make_sparse(dest, sizes[filename], (HERE / "sc_iq2xs_shard2_head.bin").read_bytes())
        else:
            raise RuntimeError("unexpected file " + filename)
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
            return Resp(200, {"default_generation_settings": {"n_ctx": 229376},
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

# ---------------------------------------------------------------- Cell 1
g1 = {"__name__": "q4_cell1"}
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


g1.update({"gpu_check": lambda: ("75", 15360), "mount_drive": lambda: True,
           "ensure_fast_downloads": lambda: "hf_xet (simulated)",
           "build_job": build_job_stub, "get_cloudflared": get_cloudflared_stub,
           "get_web_deps": lambda: "installed", "prepare_webui": ui_job_stub,   # main() calls this via a local wrapper
           "hf_token": lambda: ""})
buf1 = io.StringIO()
with contextlib.redirect_stdout(buf1):
    g1["main"]()
o1 = buf1.getvalue()
cfg = json.load(open(g1["CONFIG"]))
assert cfg["repo"] == REPO and cfg["quant"] == QUANT, cfg
assert len(cfg["parts"]) == 2 and cfg["model"].endswith(SHARD1), cfg
assert os.path.basename(cfg["mmproj"]) == (MMPROJ_FILE if DL_VISION else ""), cfg
assert 11_500 < cfg["gpu_mib"] < 12_800, cfg["gpu_mib"]      # PLE excluded
assert 11.4 < cfg["ple_gb"] < 11.6, cfg["ple_gb"]
assert (REPO, SHARD1) in hf.downloads and (REPO, SHARD2) in hf.downloads
assert ((REPO, MMPROJ_FILE) in hf.downloads) == DL_VISION
assert not any("LoRA" in n or n.startswith("mtp_patch/") for _, n in hf.downloads)
print(f"[{VISION_MODE} mtp={MTP} vision_dl={DL_VISION}] CELL 1 OK (SC117): 2 shards + "
      f"{'mmproj' if DL_VISION else 'no mmproj'}, gpu={cfg['gpu_mib']:.0f} MiB, ple={cfg['ple_gb']:.1f} GB")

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


g2 = {"__name__": "q4_cell2"}
exec(compile(c2, "cell2", "exec"), g2)
g2["time"] = FakeTime()
g2["subprocess"] = fake_subprocess
g2["requests"] = req_mod
g2["start_cloudflare"] = lambda: (Proc(), "https://q4-sim.trycloudflare.com")
g2["vision_test"] = lambda: (True, "red")
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    g2["main"]()
o2 = buf2.getvalue()

server_calls = [c for c in fake_subprocess.calls if str(c[0]).endswith("llama-server") and "-m" in c]
assert server_calls, o2[-2000:]
sc = " ".join(server_calls[0])
assert cfg["model"] in sc and "-c " in sc
for flag in ["-ngl 99", "--parallel 1", "-fa on", "--jinja", "--load-mode mmap", "--lazy-mode on", "--no-warmup",
             "--fit off", "--cache-ram 2048", "--sse-ping-interval 10", "--cors-origins *",
             "--reasoning on", "--reasoning-effort xhigh", "--top-k 20", "--top-p 0.95", "--temp 1.0",
             "--min-p 0.0", "--repeat-penalty 1.0", "--mcp-servers-config", "--path"]:
    assert flag in sc, (flag, sc)
assert ("--spec-type draft-mtp" in sc) == MTP, sc
assert ("--spec-draft-n-max 1" in sc) == MTP, sc
assert ("--presence-penalty 1.5" in sc) is False            # thinking mode
if VISION_MODE == "OFF" or not DL_VISION:
    assert "--mmproj" not in sc, sc
    assert "Testing image input" not in o2
    if not DL_VISION and VISION_MODE != "OFF":
        assert "text-only" in o2              # asked for vision but Cell 1 did not download the encoder
elif VISION_MODE == "GPU":
    assert "--mmproj" in sc and "--no-mmproj-offload" not in sc, sc
    assert "trying  32,768 tokens (4-bit chat memory) ... \u2705" in o2, o2[-1500:]
    assert g2["VISION_STATE"] == "gpu"
elif VISION_MODE == "CPU":
    assert "--mmproj" in sc and "--no-mmproj-offload" in sc, sc
    assert "trying 229,376 tokens (4-bit chat memory) ... \u2705" in o2, o2[-1500:]
    assert g2["VISION_STATE"] == "cpu"
else:                                                        # AUTO on a T4 -> CPU placement
    want = "131,072" if MTP else "229,376"
    assert "--mmproj" in sc and "--no-mmproj-offload" in sc, sc
    assert "Vision placement:" in o2 and f"trying {want} tokens" in o2, o2[-1600:]
    assert g2["VISION_STATE"] == "cpu"
if MTP:
    assert "trying 131,072 tokens" in o2 and "MTP: ON (draft-mtp)" in o2, o2[-1500:]
assert "web tools exposed to the model: web_fetch, web_search" in o2
assert "tool-call parsing works" in o2
assert "Shut down." in o2
print(f"[{VISION_MODE} mtp={MTP} vision_dl={DL_VISION}] CELL 2 OK: "
      f"{next(l.strip() for l in o2.splitlines() if l.strip().startswith('trying '))} | vision={g2['VISION_STATE']}")
print("\nEND-TO-END SIMULATION PASSED")