"""Next-character distributions from a language model on another machine, through one pipe.

The program (``scoring_worker``) and the texts travel through standard input and the answers come back through standard
output; nothing is written on the other machine. The run stops when another program starts to use its GPU, or when an Apple
machine runs short of memory.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from authorship.grid import SYMBOLS

WORKER = Path(__file__).with_name("scoring_worker.py")
QUIET = ("PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false "
         "TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1")
START = ("import sys,base64,json;CONFIG=json.loads(base64.b64decode(sys.stdin.readline()));"
         "exec(compile(base64.b64decode(sys.stdin.readline()),\"-\",\"exec\"))")
DESKTOP = ("remote-desktop", "Xorg", "gnome", "thunderbird", "firefox")


MODELS = re.compile(r"llama-server|ollama runner|mlx_lm|mlx_vlm")
RUNTIMES, RESIDENT_KB = re.compile(r"python|llama|ollama|mlx", re.I), 4_000_000
LEAST_FREE = 15  # percent of an Apple machine's memory, which its programs and its GPU share


class GpuInUse(RuntimeError):
    """Another program uses the GPU."""


def others_on_apple_gpu(listing: str) -> list:
    """Lines of ``ps -Axo pid=,rss=,args=`` that show somebody else's model, loaded or being served."""
    out = []
    for line in listing.splitlines():
        _, resident, command = (line.split(None, 2) + ["", "", ""])[:3]
        ours = "base64.b64decode(sys.stdin.readline())" in command
        if not ours and (MODELS.search(command) or (RUNTIMES.search(command) and resident.isdigit() and int(resident) > RESIDENT_KB)):
            out.append(line)
    return out


class RemoteScorer:
    def __init__(self, host: str, python: str, model: str, batch: int = 256, chunk: int = 2048, dtype: str = "float16",
                 device: str = "cuda") -> None:
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ControlPath=none", "-o", "ServerAliveInterval=30", host]
        self.chunk, self.pid, self.checked, self.asked, self.seconds = chunk, None, 0.0, 0, 0.0
        self.config = dict(model=model, dtype=dtype, batch=batch, device=device, symbols=list(SYMBOLS))
        self._yield()
        settings = QUIET + (" HF_DEACTIVATE_ASYNC_LOAD=1" if device == "mps" else "")  # threads that load weights can block each other there
        self.process = subprocess.Popen([*self.ssh, f"{settings} nice -n 19 {python} -u -c '{START}'"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        for part in (json.dumps(self.config).encode(), WORKER.read_bytes()):
            self.process.stdin.write(base64.b64encode(part).decode() + "\n")
        self.process.stdin.flush()
        self.pid = self._read()["pid"]

    def _yield(self) -> None:
        """Stop when somebody else computes on the GPU (looked up once a minute)."""
        if time.time() - self.checked < 60:
            return
        self.checked = time.time()
        if self.config["device"] == "mps":
            found = subprocess.run([*self.ssh, "ps -Axo pid=,rss=,args=; memory_pressure | tail -1"], capture_output=True, text=True, timeout=60)
            free = re.search(r"memory free percentage: (\d+)%", found.stdout)
            if others := others_on_apple_gpu(found.stdout) or (free and int(free[1]) < LEAST_FREE and [f"memory: {free[1]}% free"]):
                self.close()
                raise GpuInUse(others[0][:200])
            return
        found = subprocess.run([*self.ssh, "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader"],
                               capture_output=True, text=True, timeout=60)
        for line in found.stdout.splitlines():
            pid, _, name = line.partition(",")
            if pid.strip() and int(pid) != self.pid and not any(d in name for d in DESKTOP):
                self.close()
                raise GpuInUse(line)

    def _read(self) -> dict:
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("the remote program ended: " + self.process.stderr.read()[-1500:])
            if line.startswith("{"):
                return json.loads(line)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for start in range(0, len(texts), self.chunk):
            self._yield()
            part = list(texts[start:start + self.chunk])
            self.process.stdin.write(json.dumps({"texts": part}) + "\n")
            self.process.stdin.flush()
            answer = self._read()
            self.asked, self.seconds = self.asked + len(part), self.seconds + answer["seconds"]
            out.append(np.frombuffer(base64.b64decode(answer["rows"]), "<f4").reshape(-1, len(SYMBOLS)))
        return np.concatenate(out)

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return
        try:
            process.stdin.write('{"stop": true}\n')
            process.stdin.flush()
            process.stdin.close()
            process.wait(60)
        except Exception:
            process.terminate()
