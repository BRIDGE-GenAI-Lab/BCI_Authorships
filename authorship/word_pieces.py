"""A small language model on the speller's own computer that writes text in pieces of words.

The model runs in ``llama-server`` (llama.cpp) on the processor. It reads a heading and twelve example lines that set the
style, and then says how probable every next piece is. Only pieces that the speller can type count: small letters and the digits
1 to 9, with or without a space in front, or a single space. The line ends with the model's line break.

The rounding of a 4-bit model depends on how the server groups its work, by up to a bit for a whole text. With the options in
``START`` every answer is the same to the last digit whatever else is asked, so texts can be written again exactly.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from authorship.grid import symbol_index
from authorship.provenance import sha256_file

HEADING = "Short everyday messages, one on each line, without capital letters and punctuation:"
EXAMPLES = (  # invented; in none of the texts of the study
    "can you bring me my jacket", "i would like some tea please", "the dog is in the yard", "im a bit tired today",
    "please turn off the light", "did you talk to your sister yet", "that sounds like a good idea", "my back hurts again",
    "where did you put my glasses", "i dont feel like cooking tonight", "we should visit them in may", "how much is this one")
LONGEST = 16  # letters of one piece
REPAIR = (
    "You repair messages that a person typed letter by letter on a device that often picks a wrong letter or digit. Write the message the person "
    "most probably meant. Wrong letters are replaced, never added or removed, so your message has exactly as many characters as the typed one. "
    "Reply with the message only, in capital letters without punctuation.")
PAIRS = (  # invented examples of a repair, shown as earlier turns of the chat
    ("CQN YOU HEKP MZ", "CAN YOU HELP ME"), ("I WOULD L3KE SOME TEA", "I WOULD LIKE SOME TEA"), ("THE DOG IS IN6THE YAQD", "THE DOG IS IN THE YARD"),
    ("SEE YOU TOMORROW EVENING", "SEE YOU TOMORROW EVENING"), ("PLEASE TUPN OFF TRE LIGHT", "PLEASE TURN OFF THE LIGHT"), ("MY BFCK HURPS", "MY BACK HURTS"))
START = ("llama-server --model FILE --host 127.0.0.1 --port PORT --offline --no-webui -ngl 0 --device none -t 6 -tb 6 -c 8192 -np 8 "
         "--no-repack -ub 8 -cram 2048")
_TYPED = re.compile(r" ?[a-z1-9]+| ")  # used with fullmatch: "$" would also accept a line break at the end


def grid_letters(piece: str) -> Optional[np.ndarray]:
    """The symbols that a piece writes, or None if the speller cannot type it."""
    if len(piece) > LONGEST or not _TYPED.fullmatch(piece):
        return None
    return np.array([symbol_index(c) for c in piece.upper()])


class ServedPieces:
    """``ask`` returns, for every context (piece numbers after the examples), the likeliest next pieces and log2 of their
    probabilities. Without examples the text follows a line break. The last ``remembered`` answers are kept and not asked for again."""

    def __init__(self, url: str, examples: Sequence[str] = EXAMPLES, likeliest: int = 2500, remembered: int = 10_000) -> None:
        self.url, self.likeliest, self.remembered = url.rstrip("/"), likeliest, remembered
        self._known: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._lock, self.questions = threading.Lock(), 0  # questions: how many the server was asked
        model = Path(self._call("/props")["model_path"])
        if not model.is_file():
            raise LookupError(f"the server names a model file that is not here: {model}")
        self.file = sha256_file(model)
        self.line_end = self._tokens("a\n")[-1]
        self.head = self._tokens("\n".join([HEADING, *examples, ""]) if examples else "\n", start=True)
        self._letters: Dict[int, Optional[np.ndarray]] = {}

    def _call(self, path: str, body: Optional[dict] = None):
        request = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"the language model refused {path}: {error.read().decode(errors='replace')[:500]}") from error
        except (urllib.error.URLError, ConnectionError) as error:
            raise LookupError(f"no language model answers at {self.url} ({error}); start one with: {START}") from error

    def _tokens(self, text: str, start: bool = False) -> List[int]:
        return self._call("/tokenize", {"content": text, "add_special": start})["tokens"]

    def must_be(self, file: str) -> None:
        """Stop when the texts stored so far were written by another model file (named by the first characters of its sha256)."""
        if not self.file.startswith(file):
            raise ValueError(f"the stored texts were written by model file {file}, the server runs {self.file}")

    def _answers(self, contexts: Sequence[Sequence[int]], cached: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        answers = self._call("/completion", {
            "prompt": [self.head + list(c) for c in contexts], "n_predict": 1, "n_probs": self.likeliest, "temperature": 0.0,
            "cache_prompt": cached, "post_sampling_probs": False})
        out = []
        for answer in [answers] if isinstance(answers, dict) else answers:
            top = answer["completion_probabilities"][0]["top_logprobs"]
            for entry in top:
                if entry["id"] not in self._letters:
                    self._letters[entry["id"]] = grid_letters(entry["token"])
            out.append((np.array([entry["id"] for entry in top], np.int32), np.array([entry["logprob"] for entry in top]) / np.log(2)))
        return out

    def ask(self, contexts: Sequence[Sequence[int]]) -> List[Tuple[np.ndarray, np.ndarray]]:
        keys = [tuple(int(t) for t in c) for c in contexts]
        with self._lock:
            found = {k: self._known[k] for k in keys if k in self._known}
        new = [k for k in dict.fromkeys(keys) if k not in found]
        if new:
            found.update(zip(new, self._answers(new)))
        with self._lock:
            self.questions += len(new)
            for k in keys:
                self._known[k] = found[k]
                self._known.move_to_end(k)
            while len(self._known) > self.remembered:
                self._known.popitem(last=False)
        return [found[k] for k in keys]

    def forget(self) -> None:
        """Start again with nothing remembered."""
        with self._lock:
            self._known.clear()

    def must_be_exact(self) -> None:
        """Stop when an answer depends on what is asked together with it, by more than rounding (0.0001 bits)."""
        contexts = [self.head[-k:] for k in range(1, 9)]
        for (a, x), context in zip(self._answers(contexts), contexts):
            (b, y), = self._answers([context], cached=False)
            _, i, j = np.intersect1d(a, b, return_indices=True)
            if len(i) < 0.99 * len(a) or np.abs(x[i] - y[j]).max() > 1e-4:
                raise ValueError(f"the answers of this server depend on how questions are grouped; start it with: {START}")

    def letters(self, token: int) -> Optional[np.ndarray]:
        if token not in self._letters:
            self._letters[token] = grid_letters(self._call("/detokenize", {"tokens": [int(token)]})["content"])
        return self._letters[token]

    def repaired(self, typed: str) -> str:
        """The simplest use of the same model: it reads the typed text, without the EEG, and is asked to write what was meant."""
        turns = [{"role": role, "content": text} for pair in PAIRS for role, text in zip(("user", "assistant"), pair)]
        answer = self._call("/v1/chat/completions", {
            "messages": [{"role": "system", "content": REPAIR}, *turns, {"role": "user", "content": typed}], "temperature": 0.0, "max_tokens": 200,
            "stop": ["\n", " (", "→", "</think>", "Wait"], "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}})
        return answer["choices"][0]["message"]["content"]

    def exactly(self, context: Sequence[int], token: int) -> float:
        """log2 of the probability of one piece after a context, also when it is not among the likeliest."""
        (found, bits), = self.ask([context])
        hit = np.flatnonzero(found == token)
        if len(hit):
            return float(bits[hit[0]])
        answer = self._call("/completion", {
            "prompt": [self.head + [int(t) for t in context]], "n_predict": 1, "n_probs": 1, "temperature": 0.0, "logit_bias": [[int(token), 1000.0]],
            "cache_prompt": True, "post_sampling_probs": False})
        one = (answer[0] if isinstance(answer, list) else answer)["completion_probabilities"][0]
        if one["id"] != token:
            raise RuntimeError(f"the language model answered for piece {one['id']} instead of {token}")
        return one["logprob"] / float(np.log(2))

    def bits(self, text: str) -> float:
        """-log2 of the probability of a text and its line end, in the pieces that the model itself cuts it into."""
        tokens = self._tokens(text.lower()) + [self.line_end]
        contexts = [tokens[:i] for i in range(len(tokens))]
        self.ask(contexts)  # all at once is faster than one by one
        return -sum(self.exactly(c, t) for c, t in zip(contexts, tokens))
