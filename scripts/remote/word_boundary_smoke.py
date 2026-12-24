"""Tokenizer facts and a GPU smoke of the word-boundary-aware reference prior (Apple GPU).

Run from the repository root: python scripts/remote/word_boundary_smoke.py <out json>
"""
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [".", "scripts"]
import numpy as np
import pandas as pd

from authorship.grid import SYMBOLS, symbol_index
from authorship.priors import TransformerPrior, bare_space_token_id, build_space_led_projection
from remote.score_contexts import resolve_snapshot
from free_composition import load_prior_cache, reference_prior_meta

MODEL, COMMIT = "Qwen/Qwen2.5-32B", "1818d35814b8319459f4bd55ed1ac8709630f003"
FC = Path.home() / "jobs/p3x/out/fc"
out = {}
folder, commit = resolve_snapshot(MODEL, COMMIT)
assert commit == COMMIT
meta = reference_prior_meta(MODEL, commit, "mps", "float16")
cache = {}
for name in ("cells", "cells_secondary"):
    cache.update(load_prior_cache(FC / name / "prior_cache__Qwen_Qwen2.5-32B.parquet", meta))
plain = sorted(c for c in cache if not c.endswith(" "))
rng = np.random.default_rng(1)

# ---- tokenizer facts
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(folder)
space_id = bare_space_token_id(tokenizer)
vocab = len(tokenizer)
led = build_space_led_projection(tokenizer, vocab)
out["tokenizer"] = {
    "len_tokenizer": vocab,
    "bare_space_token_id": space_id,
    "n_space_led_grid_tokens": int(led.sum()),
    "space_led_tokens_per_symbol": {s: int(led[:, symbol_index(s)].sum()) for s in SYMBOLS},
}
sample = [plain[int(k)] for k in rng.choice(len(plain), size=500, replace=False)]
checks = {}
for word in ("hello", "the", "x", "5"):
    for k in (1, 2, 3):
        good = 0
        for context in sample:
            text = context.lower()
            prefix = tokenizer.encode(text + " " * (k - 1)) if (text + " " * (k - 1)) else []
            full = tokenizer.encode(text + " " * k + word)
            ok = full[: len(prefix)] == prefix and len(full) > len(prefix)
            if ok and word.isdigit():
                ok = full[len(prefix)] == space_id and tokenizer.decode([full[len(prefix) + 1]]) == word
            elif ok:
                ok = tokenizer.decode([full[len(prefix)]]).startswith(" " + word[0])
            good += bool(ok)
        checks[f"{word}|{k}"] = good
out["canonical_next_token_checks_of_500"] = checks
print(json.dumps(out, indent=1), flush=True)

# ---- GPU smoke
started = time.time()
scorer = TransformerPrior(folder, device="mps", dtype="float16", word_boundary_aware=True)
out["load_seconds"] = round(time.time() - started, 1)
check = [plain[int(k)] for k in rng.choice(len(plain), size=20, replace=False)]
started = time.time()
fresh = scorer.priors(check)
out["plain"] = {
    "n": len(check),
    "identical": int(sum(np.array_equal(a, cache[c]) for a, c in zip(fresh, check))),
    "max_abs_difference": float(max(np.abs(a - cache[c]).max() for a, c in zip(fresh, check))),
    "seconds_per_context": round((time.time() - started) / len(check), 3),
}
rows = pd.read_parquet(FC / "cells" / "rows__conversational__Qwen_Qwen2.5-32B__swlda8__fixed__none__pass00.parquet",
                       columns=["context", "target", "context_correct"])
pairs = rows[rows["context"].str.endswith(" ") & rows["context_correct"]].drop_duplicates("context")
pairs = pairs.iloc[rng.choice(len(pairs), size=40, replace=False)]
started = time.time()
aware = scorer.priors(pairs["context"].tolist())
seconds = (time.time() - started) / len(pairs)
primary = np.stack([cache[c] for c in pairs["context"]])
targets = pairs["target"].map(symbol_index).to_numpy()
rank = lambda p: int((p > p[t]).sum()) + 1
out["after_space"] = {
    "n": len(pairs),
    "seconds_per_context": round(seconds, 3),
    "sums": [float(aware.sum(axis=1).min()), float(aware.sum(axis=1).max())],
    "space_top_primary": int((primary.argmax(axis=1) == symbol_index(" ")).sum()),
    "space_top_word_boundary": int((aware.argmax(axis=1) == symbol_index(" ")).sum()),
    "target_top_primary": int((primary.argmax(axis=1) == targets).sum()),
    "target_top_word_boundary": int((aware.argmax(axis=1) == targets).sum()),
    "median_target_probability_primary": float(np.median(primary[np.arange(len(targets)), targets])),
    "median_target_probability_word_boundary": float(np.median(aware[np.arange(len(targets)), targets])),
    "space_mass_word_boundary_median": float(np.median(aware[:, symbol_index(" ")])),
    "examples": [
        {"context": c[-30:], "target": t, "primary_top": SYMBOLS[int(p.argmax())], "word_boundary_top3": [SYMBOLS[i] for i in np.argsort(-a)[:3]]}
        for c, t, p, a in list(zip(pairs["context"], pairs["target"], primary, aware))[:8]
    ],
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "tokenizer"}, indent=1))
