"""Answers of a chat model on another machine, through one pipe.

As in ``remote_scorer``: the program (``writing_worker``) and the texts travel through standard input, the answers come back
through standard output, nothing is written on the other machine, and the run stops when another program starts to use its GPU
or its memory runs short.
"""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path
from typing import List, Sequence

from authorship.remote_scorer import QUIET, START, RemoteScorer

WORKER = Path(__file__).with_name("writing_worker.py")


def command(python: str) -> str:
    """What the other machine runs: with the lowest priority, first in line to be ended when memory is short."""
    return f"{{ echo 1000 > /proc/$$/oom_score_adj; }} 2>/dev/null; {QUIET} nice -n 19 {python} -u -c '{START}'"


class RemoteWriter(RemoteScorer):
    """``writer(texts)`` gives one answer for each text, in their order. ``most``: tokens of the longest answer."""

    def __init__(self, host: str, python: str, model: str, batch: int = 16, chunk: int = 64, dtype: str = "bfloat16", device: str = "cuda",
                 program: Path = WORKER) -> None:
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ControlPath=none", "-o", "ServerAliveInterval=30", host]
        self.chunk, self.pid, self.checked, self.asked, self.seconds = chunk, None, 0.0, 0, 0.0
        self.config = dict(model=model, dtype=dtype, batch=batch, device=device, without=["fla", "causal_conv1d"])
        self._yield()
        self.messages = tempfile.TemporaryFile("w+")  # a file, because nobody empties a pipe while the program runs
        self.process = subprocess.Popen([*self.ssh, command(python)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.messages,
                                        text=True, bufsize=1)
        for part in (json.dumps(self.config).encode(), Path(program).read_bytes()):
            self.process.stdin.write(base64.b64encode(part).decode() + "\n")
        self.process.stdin.flush()
        self.ready = self._read()
        self.pid = self.ready["pid"]

    def _read(self) -> dict:
        for line in iter(self.process.stdout.readline, ""):
            try:
                answer = json.loads(line)
            except ValueError:
                continue
            if isinstance(answer, dict):
                return answer
        self.messages.seek(0)
        raise RuntimeError("the other program ended: " + self.messages.read()[-1500:])

    def __call__(self, texts: Sequence[str], most: int = 256) -> List[str]:
        out: List[str] = []
        for start in range(0, len(texts), self.chunk):
            self._yield()
            part = list(texts[start:start + self.chunk])
            self.process.stdin.write(json.dumps({"texts": part, "most": most}) + "\n")
            self.process.stdin.flush()
            answer = self._read()
            self.asked, self.seconds = self.asked + len(part), self.seconds + answer["seconds"]
            out += answer["texts"]
            print(f"  {len(out)} of {len(texts)} answers, {self.seconds:.0f} s", flush=True)
        return out
