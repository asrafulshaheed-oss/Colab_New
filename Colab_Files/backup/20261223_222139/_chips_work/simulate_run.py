#!/usr/bin/env python3
"""End-to-end simulation of both code cells of the CHiPS notebook in a fake Colab environment.

Usage: python3 simulate_run.py [QUANT] [MMPROJ_QUANT] [VISION 0|1]
Defaults: UD-IQ2_XS Q4_K_M 1

Nothing here touches a GPU or the network: huggingface_hub, subprocess, nvidia-smi, requests,
google.colab and IPython are replaced with small fakes that behave like Colab on a 15 GB T4.
Cell 1's setup/download pipeline (parallel jobs, config write) and Cell 2's launch path
(planner -> llama-fit-params -> server start -> vision test -> smoke test -> tunnel -> monitoring loop)
are executed for real, so any unexpected exception fails the test."""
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
NB = ROOT / "Kujirachan_Muse-Glimmer-1.5-30B-CHiPS-Abliterated_Colab_Chat_v1.ipynb"
CHIPS_REPO = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF"
UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"

QUANT = sys.argv[1] if len(sys.argv) > 1 else "UD-IQ2_XS"
MMPROJ = sys.argv[2] if len(sys.argv) > 2 else "Q4_K_M"
VISION = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
SIM = pathlib.Path(f"/tmp/opencode/simrun_{QUANT}_{MMPROJ}_{int(VISION)}")

chips_tree = json.loads((HERE / "chips_tree.json").read_text())
unsloth_tree = json.loads((HERE / "unsloth_tree.json").read_text())
chips_files = [x["path"] for x in chips_tree]
unsloth_files = [x["path"] for x in unsloth_tree]
chips_sizes = {x["path"]: x["size"] for x in chips_tree if "size" in x}
unsloth_sizes = {x["path"]: x["size"] for x in unsloth_tree if "size" in x}
FILENAME = f"Muse-Glimmer-1.5-30B-CHiPS-Abliterated-{QUANT}.gguf"
MMPROJ_FILE = f"mmproj-Muse-Glimmer-1.5-30B-{MMPROJ}.gguf"
MODEL_SIZE = chips_sizes[FILENAME]
MMPROJ_SIZE = unsloth_sizes[MMPROJ_FILE]

shutil.rmtree(SIM, ignore_errors=True)
SIM.mkdir(parents=True)

nb = json.loads(NB.read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
c1 = cells[1]
c1 = c1[:c1.index("MODEL_QUANT = ")] + f'MODEL_QUANT = "{QUANT} · x GB · simulated"\n' + \
     c1[c1.index("DOWNLOAD_VISION = "):]
c1 = c1.replace("DOWNLOAD_VISION = True #@param {type:\"boolean\"}", f"DOWNLOAD_VISION = {VISION} #@param {{type:\"boolean\"}}", 1)
c1 = c1[:c1.index("MMPROJ_QUANT = ")] + f'MMPROJ_QUANT = "{MMPROJ} · x GB · simulated"\n' + c1[c1.index("USE_DRIVE_CACHE = "):]
c1 = c1.replace('"/content', f'"{SIM}')
c2 = cells[2].replace('"/content', f'"{SIM}')
c2 = c2.replace("VISION = True #@param {type:\"boolean\"}", f"VISION = {VISION} #@param {{type:\"boolean\"}}", 1)
assert str(SIM) in c1 and str(SIM) in c2


def make_sparse(path, size, head=b"GGUF\0"):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
    os.truncate(path, size)


# ---------------------------------------------------------------- fake huggingface_hub
class HF:
    def __init__(self):
        self.downloads, self.listings = [], []

    def list_repo_files(self, repo_id, *, revision=None, repo_type=None, token=None):
        self.listings.append(repo_id)
        if repo_id == CHIPS_REPO:
            return list(chips_files)
        if repo_id == UNSLOTH_REPO:
            return list(unsloth_files)
        raise RuntimeError("unexpected repo " + repo_id)

    def hf_hub_download(self, repo_id, filename, *, local_dir=None, token=None, **kw):
        self.downloads.append((repo_id, filename))
        dest = os.path.join(local_dir, filename)
        if filename.startswith("mmproj"):
            make_sparse(dest, unsloth_sizes[filename])
        else:
            make_sparse(dest, chips_sizes[filename], (HERE / "chips_iq2xs_head.bin").read_bytes())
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
            return Resp(200, {"default_generation_settings": {"n_ctx": 131072},
                              "chat_template_caps": {"reasoning_effort_levels": ["low", "medium", "high", "xhigh"]}})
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
            logfile.write("load_tensors: offloaded 52/52 layers to GPU\n")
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


def kv_f16_mib(ctx):
    return (13 * 1024 * ctx + 39 * 1024 * 2560) / 1048576.0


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
            return Done(0, "0, 15360\n")
        if cmd[0].endswith("llama-fit-params"):
            model = os.path.getsize(cmd[cmd.index("-m") + 1]) / 1048576.0
            ctx = int(cmd[cmd.index("-c") + 1])
            return Done(0, f"CUDA0 {int(model)} {int(kv_f16_mib(ctx))} 800\nHost 1 2 5\n")
        if cmd[0].endswith(("pkill", "pgrep")):
            return Done(1)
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
g1 = {"__name__": "chips_cell1"}
exec(compile(c1, "cell1", "exec"), g1)
fake_bin_dir = SIM / "llama-prebuilt"
fake_bin_dir.mkdir(parents=True)
fake_bin = fake_bin_dir / "llama-server"
fake_bin.write_text("#!/bin/sh\n")
(fake_bin_dir / "llama-fit-params").write_text("#!/bin/sh\n")
os.chmod(fake_bin, 0o755)
os.chmod(fake_bin_dir / "llama-fit-params", 0o755)


def build_job_stub():
    g1["BIN_PATH"] = str(fake_bin)
    return "official prebuilt build (no compile)"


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


g1.update({"gpu_check": lambda: "75", "mount_drive": lambda: True, "ensure_fast_download": lambda: True,
           "build_job": build_job_stub, "get_cloudflared": get_cloudflared_stub,
           "get_web_deps": lambda: "installed", "ui_job": ui_job_stub, "hf_token": lambda: ""})
buf1 = io.StringIO()
with contextlib.redirect_stdout(buf1):
    g1["main"]()
o1 = buf1.getvalue()
cfg = json.load(open(g1["CONFIG"]))
assert cfg["quant"] == QUANT, cfg
assert os.path.basename(cfg["model"]) == FILENAME, cfg
assert os.path.getsize(cfg["model"]) == MODEL_SIZE
if VISION:
    assert os.path.basename(cfg["mmproj"]) == MMPROJ_FILE, cfg
    assert os.path.getsize(cfg["mmproj"]) == MMPROJ_SIZE
    assert (UNSLOTH_REPO, MMPROJ_FILE) in hf.downloads
else:
    assert cfg["mmproj"] == "", cfg
assert (CHIPS_REPO, FILENAME) in hf.downloads
print(f"[{QUANT} / {MMPROJ} / vision={VISION}] CELL 1 OK: model + projector downloaded, config written")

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


g2 = {"__name__": "chips_cell2"}
exec(compile(c2, "cell2", "exec"), g2)
g2["time"] = FakeTime()
g2["subprocess"] = fake_subprocess
g2["requests"] = req_mod
g2["start_cloudflare"] = lambda: (Proc(), "https://chips-sim.trycloudflare.com")
g2["vision_test"] = lambda: (True, "red")
buf2 = io.StringIO()
too_large = None
with contextlib.redirect_stdout(buf2):
    try:
        g2["main"]()
    except RuntimeError as e:
        too_large = str(e)
o2 = buf2.getvalue()

server_calls = [c for c in fake_subprocess.calls if str(c[0]).endswith("llama-server") and "-m" in c]
if too_large:
    assert "too large for the" in too_large, too_large
    print(f"[{QUANT} / {MMPROJ} / vision={VISION}] CELL 2 OK: too-large quant rejected with a clear message")
    sys.exit(0)

assert server_calls, o2[-1500:]
sc = " ".join(server_calls[-1])
if VISION:
    assert g2["VISION_STATE"] in ("gpu", "cpu"), g2["VISION_STATE"]
else:
    assert g2["VISION_STATE"] == "off", g2["VISION_STATE"]
assert "--reasoning-effort xhigh" in sc, sc
assert "-fa on" in sc and "--jinja" in sc and "--parallel 1" in sc
for needle in ["trying ", "tokens (", "... \u2705"]:
    assert needle in o2, (needle, o2[-1500:])
if VISION:
    assert "--mmproj" in sc and "--image-max-tokens 1024" in sc
    assert ("--no-mmproj-offload" in sc) == (g2["VISION_STATE"] == "cpu"), sc
    assert "the model sees images" in o2, o2[-1500:]
else:
    assert "--mmproj" not in sc, sc
    assert "Testing image input" not in o2, o2[-1500:]
assert "web tools exposed to the model" in o2 and "tool-call parsing works" in o2, o2[-1500:]
plan_line = next(l.strip() for l in o2.splitlines() if l.strip().startswith("trying ") and "tokens (" in l)
print(f"[{QUANT} / {MMPROJ} / vision={VISION}] CELL 2 OK: {plan_line} | vision={g2['VISION_STATE']}")