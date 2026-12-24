"""Program that ``remote_scorer`` sends to a machine with a GPU. It reads requests from standard input, writes answers to
standard output and keeps nothing. Each answer is the distribution of the next character over the speller's symbols.

The projection from tokens to characters is that of ``authorship.priors``: a token counts for its first character; after
a text that ends in a space, tokens that carry the space themselves count for the character after it, together with the
bare space token followed by the next token (``word_boundary_prior``)."""
import base64
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIG = globals().get("CONFIG")  # set by the line that starts this program

torch.set_grad_enabled(False)
DEVICE = CONFIG.get("device", "cuda")
symbols = {s: i for i, s in enumerate(CONFIG["symbols"])}
tokenizer = AutoTokenizer.from_pretrained(CONFIG["model"], local_files_only=True)
if DEVICE == "mps":
    torch.mps.set_per_process_memory_fraction(CONFIG.get("memory", 0.7))  # buffers kept for later are given back beyond this
# One copy of the weights where the GPU shares the machine's memory: read straight onto it, or moved there tensor by tensor
# in their final format (an Apple GPU keeps the unconverted copy of what it converts).
straight = DEVICE == "cuda" and importlib.util.find_spec("accelerate") is not None
model = AutoModelForCausalLM.from_pretrained(CONFIG["model"], dtype=getattr(torch, CONFIG["dtype"]), local_files_only=True,
                                             **(dict(device_map={"": DEVICE}) if straight else dict(low_cpu_mem_usage=True)))
model = model.to(DEVICE).eval()
size = model.get_output_embeddings().weight.shape[0]
first, second = np.zeros((size, len(symbols)), np.float32), np.zeros((size, len(symbols)), np.float32)
for i in range(size):
    text = tokenizer.decode([i])
    if not text:
        continue
    start = " " if text[0] == " " else text[0].upper()
    if start in symbols:
        first[i, symbols[start]] = 1
    if len(text) > 1 and text[0] == " ":
        follow = " " if text[1] == " " else text[1].upper()
        if follow in symbols:
            second[i, symbols[follow]] = 1
first, second = torch.tensor(first, device=DEVICE), torch.tensor(second, device=DEVICE)
space = tokenizer.encode(" ", add_special_tokens=False)
space = int(space[0]) if len(space) == 1 and tokenizer.decode(space) == " " else None
seed = [int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)]
base, head = model.base_model, model.get_output_embeddings()


def score(texts):
    tokens, after_space = [], []
    for text in texts:
        ends = space is not None and text.endswith(" ")
        kept = (text[:-1] if ends else text).lower()
        after_space.append(ends)
        tokens.append(seed + (tokenizer.encode(kept) if kept else []) + ([space] if ends else []))
    out = np.zeros((len(texts), len(symbols)), np.float32)
    order, at = sorted(range(len(texts)), key=lambda i: len(tokens[i])), 0
    while at < len(order):
        batch = order[at:at + CONFIG["batch"]]
        at += len(batch)
        width = len(tokens[batch[-1]])
        ids, mask = torch.full((len(batch), width), seed[0]), torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            ids[row, :len(tokens[i])] = torch.tensor(tokens[i])
            mask[row, :len(tokens[i])] = 1
        hidden = base(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), use_cache=False).last_hidden_state
        last = torch.tensor([len(tokens[i]) - 1 for i in batch], device=DEVICE)
        rows = torch.arange(len(batch), device=DEVICE)
        next_character = torch.softmax(head(hidden[rows, last]).float(), -1) @ first
        led = torch.tensor([after_space[i] for i in batch], device=DEVICE)
        if led.any():
            before = torch.softmax(head(hidden[rows[led], last[led] - 1]).float(), -1)
            next_character[led] = before @ second + before[:, space:space + 1] * next_character[led]
        out[np.array(batch)] = (next_character / next_character.sum(1, keepdim=True)).cpu().numpy()
    return out


print(json.dumps({"ready": True, "pid": os.getpid()}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("stop"):
        break
    began = time.time()
    rows_ = score(request["texts"])
    print(json.dumps({"seconds": time.time() - began, "rows": base64.b64encode(rows_.astype("<f4").tobytes()).decode()}), flush=True)
