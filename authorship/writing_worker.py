"""Program that ``remote_writer`` sends to a machine with a GPU: a chat model that answers requests, always with its most
probable words and without a visible or hidden chain of thought. It reads from standard input, writes to standard output and
keeps nothing. It ends itself when the machine runs short of memory, which its programs and its GPU share."""
import glob
import json
import os
import sys
import threading
import time

CONFIG = globals().get("CONFIG")  # set by the line that starts this program
ANSWERS, sys.stdout = sys.stdout, sys.stderr  # what libraries print must not mix with the answers


def give_way(path=CONFIG.get("meminfo", "/proc/meminfo"), least=CONFIG.get("least_free", 12)):  # GB
    while os.path.exists(path):
        with open(path) as f:
            free = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6
        if free < least:
            print(f"stopped: {free:.0f} GB of memory left", file=sys.stderr, flush=True)
            os._exit(3)
        time.sleep(0.2)


threading.Thread(target=give_way, daemon=True).start()
sys.modules.update({name: None for name in CONFIG.get("without", ())})  # packages whose GPU code the machine cannot run
import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors import safe_open  # noqa: E402

torch.set_grad_enabled(False)
DEVICE, given = CONFIG.get("device", "cuda"), dict(local_files_only=True)
tokenizer = transformers.AutoTokenizer.from_pretrained(CONFIG["model"], padding_side="left", **given)
if DEVICE == "mps":
    torch.mps.set_per_process_memory_fraction(CONFIG.get("memory", 0.7))


def read_model(name, dtype):
    """The model on its device, its weights read one by one, so that memory holds them once."""
    config = transformers.AutoConfig.from_pretrained(name, **given)
    kind = "AutoModelForImageTextToText" if config.architectures[0].endswith("ForConditionalGeneration") else "AutoModelForCausalLM"
    with torch.device(DEVICE):
        model = getattr(transformers, kind).from_config(config, dtype=getattr(torch, dtype))
    stored = set(model.state_dict())
    empty = {**dict(model.named_parameters()), **{k: b for k, b in model.named_buffers() if k in stored}}
    size = len(empty)
    folder = name if os.path.isdir(name) else os.path.dirname(transformers.utils.cached_file(name, "config.json", **given))
    for part in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        with safe_open(part, "pt") as f:
            for key in f.keys():
                if key in empty:
                    empty.pop(key).copy_(f.get_tensor(key))
    if empty:
        raise SystemExit(f"weights without values: {sorted(empty)[:5]}")
    try:
        model.generation_config = transformers.GenerationConfig.from_pretrained(name, **given)  # where an answer ends
    except OSError:
        pass  # as the model's own configuration says
    return model.eval(), size


model, size = read_model(CONFIG["model"], CONFIG["dtype"])
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


def answer(requests, most):
    asked = [tokenizer.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in requests]
    out, order, at = [""] * len(asked), sorted(range(len(asked)), key=lambda i: len(asked[i])), 0
    while at < len(order):
        batch = order[at:at + CONFIG["batch"]]
        at += len(batch)
        ids = tokenizer([asked[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        found = model.generate(**ids, max_new_tokens=most, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        for i, text in zip(batch, tokenizer.batch_decode(found[:, ids["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = text.strip()
    return out


print(json.dumps({"ready": True, "pid": os.getpid(), "read_one_by_one": size, "revision": getattr(model.config, "_commit_hash", None), "transformers": transformers.__version__}), file=ANSWERS, flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("stop"):
        break
    began = time.time()
    texts = answer(request["texts"], request["most"])
    print(json.dumps({"seconds": time.time() - began, "texts": texts}), file=ANSWERS, flush=True)
