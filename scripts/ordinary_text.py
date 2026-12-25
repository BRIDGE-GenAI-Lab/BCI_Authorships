"""Language-model temperatures on ordinary text.

In the main analysis a language model's temperature comes from letters that other participants were told to spell. It can also come
from text whose letters are known anyway. Here it is fitted on the study's everyday messages, every letter once, with the correct text
before it as context, for six language models of the archive comparison: three n-gram models, which are counted here, and three neural
ones, read from stored answers or asked for on another machine (``--host``). DeepSeek-V2-Lite and Gemma-4-12B are left out: with today's
software their answers for the archive's own contexts differ from the stored priors.

Beside the messages every model answers for the contexts of the archive, where it has to agree with the stored priors (which are then
kept), and for those of the calibration words (``calibration_phase.py``), which ``calibration_sources.py`` needs. The answers are kept in
output/intermediate/ordinary_text_<model>.npz.

    ordinary_text.py --model ngram5_kn
    ordinary_text.py --model Qwen/Qwen2.5-14B --host HOST --python PYTHON
    ordinary_text.py --write          writes results/inputs/ordinary_text_temperatures.csv from the kept answers
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.calibration import fit_temperature, mean_negative_log_likelihood  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.message_cells import stored_cells, texts_of  # noqa: E402
from authorship.ngram_fast import KneserNeyTable  # noqa: E402
from authorship.ngram_language import brown_model  # noqa: E402
from authorship.priors import CharNgramPrior  # noqa: E402
from authorship.speller_systems import INTERMEDIATE, selections, stored_priors  # noqa: E402

NGRAMS = ("ngram5", "ngram5_kn", "ngram5_wiki_kn")
NEURAL = ("gpt2", "Qwen/Qwen2.5-14B", "Qwen/Qwen2.5-32B")
MODELS = (*NGRAMS, *NEURAL)
TABLE = PROJECT / "results" / "inputs" / "ordinary_text_temperatures.csv"
WIKITEXT_CHARACTERS = 20_000_000  # as in ``authorship.priors.load_wikitext_corpus``
TOLERANCE = 0.03  # 99% of the contexts may differ from the stored priors by this much in any probability; half precision moves some by 0.02
ANSWERED = {"gpt2": "output/neural_texts/gpt2.npz", "Qwen/Qwen2.5-14B": "output/neural_texts/Qwen_Qwen2.5-14B.npz",
            "Qwen/Qwen2.5-32B": "output/g2/prior_cache__Qwen_Qwen2.5-32B.parquet"}  # answers for typed text, contexts that end in a space read alike


def everyday_messages() -> list:
    return texts_of(stored_cells("everyday", (0, 1), selections("swlda8")))


def letters_of(messages) -> tuple:
    """(contexts, targets): every letter of every message with the correct text before it."""
    pairs = [(m[:i], symbol_index(m[i])) for m in messages for i in range(len(m))]
    return [c for c, _ in pairs], np.array([t for _, t in pairs])


def calibration_contexts() -> list:
    words = pd.read_parquet(INTERMEDIATE / "calibration_swlda8.parquet", columns=["word"])["word"].unique()
    return sorted({w[:i] for w in words for i in range(len(w))})


def fitted(model: str, rows: dict, contexts, targets) -> dict:
    """The temperature that makes the known letters most likely, and mean -log2 p of a letter without and with it."""
    p = np.stack([rows[c] for c in contexts]).astype(float)
    t = fit_temperature(p, targets)
    return {"model": model, "temperature": t, "letters": len(targets), "bits_as_given": mean_negative_log_likelihood(p, targets) / np.log(2),
            "bits_at_the_temperature": mean_negative_log_likelihood(p, targets, t) / np.log(2)}


def differences(rows: dict, stored: dict) -> np.ndarray:
    """Largest difference of a probability from the stored prior, for every context of the archive."""
    return np.array([np.abs(np.asarray(rows[c], float) - stored[c]).max() for c in stored])


def same_as_archive(model: str, rows: dict, stored: dict) -> np.ndarray:
    found = differences(rows, stored)
    if np.quantile(found, 0.99) > TOLERANCE:
        raise ValueError(f"{model}: 1% of the contexts have a probability {np.quantile(found, 0.99):.3f} or more away from the stored prior")
    return found


def path_of(model: str) -> Path:
    return INTERMEDIATE / f"ordinary_text_{model.replace('/', '_')}.npz"


def keep(path: Path, rows: dict) -> None:
    part = path.with_suffix(".part.npz")
    np.savez(part, contexts=np.frombuffer("\n".join(rows).encode("ascii"), np.uint8), rows=np.stack(list(rows.values())).astype(np.float32))
    part.replace(path)


def kept(path: Path) -> dict:
    if not path.exists():
        return {}
    with np.load(path) as z:
        return dict(zip(z["contexts"].tobytes().decode("ascii").split("\n"), z["rows"]))


def answered(model: str, wanted) -> dict:
    """Stored answers for the wanted contexts, if there are any."""
    path = PROJECT / ANSWERED.get(model, "missing")
    if not path.exists():
        return {}
    wanted = set(wanted)
    if path.suffix == ".npz":
        with np.load(path) as z:
            rows = z["rows"]
            return {c: rows[i] for i, c in enumerate(z["texts"].tobytes().decode("ascii").split("\n")) if c in wanted}
    table = pd.read_parquet(path)
    table = table[table["context"].isin(wanted)]
    return dict(zip(table["context"], (np.asarray(p, np.float32) for p in table["p_lm"])))


def wikitext(path: Path) -> str:
    """The first 20 million characters of WikiText-103 (raw, training part), from the published file."""
    import pyarrow.parquet as pq
    out, size = [], 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        for chunk in batch.column(0).to_pylist():
            out.append(chunk)
            size += len(chunk)
            if size >= WIKITEXT_CHARACTERS:
                return "".join(out)[:WIKITEXT_CHARACTERS]
    raise ValueError(f"{path}: fewer than {WIKITEXT_CHARACTERS} characters")


def asked(model: str, contexts, args) -> dict:
    """Answers of one language model for these contexts."""
    if model in NGRAMS:
        source = {"ngram5": lambda: CharNgramPrior(order=5), "ngram5_kn": lambda: brown_model(5), "ngram5_wiki_kn": lambda: KneserNeyTable(wikitext(args.wikitext), 5)}[model]()
        return {c: np.asarray(source.prior(c), np.float32) for c in contexts}
    from authorship.remote_scorer import RemoteScorer
    scorer = RemoteScorer(args.host, args.python, model, batch=args.batch, chunk=4 * args.batch, device=args.device)
    try:
        return dict(zip(contexts, scorer(contexts)))
    finally:
        scorer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--host")
    parser.add_argument("--python", default="python3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--wikitext", type=Path, help="train-00000-of-00002.parquet of wikitext-103-raw-v1")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    contexts, targets = letters_of(everyday_messages())
    if args.model:
        started, priors, index = time.time(), *stored_priors((args.model,))
        stored = {c: priors[args.model][i] for c, i in index.items()}
        wanted = list(dict.fromkeys((*contexts, *stored, *calibration_contexts())))
        rows = {**answered(args.model, wanted), **kept(path_of(args.model))}
        missing = [c for c in wanted if c not in rows]
        if missing:
            rows.update(asked(args.model, missing, args))
        rows = {c: rows[c] for c in wanted}
        far = same_as_archive(args.model, rows, stored)
        rows.update({c: np.asarray(p, np.float32) for c, p in stored.items()})
        keep(path_of(args.model), rows)
        found = fitted(args.model, rows, contexts, targets)
        print(f"{args.model}: {len(missing)} of {len(wanted)} contexts asked, {np.quantile(far, 0.99):.4f} (99%) and {far.max():.4f} (largest) from the stored priors, temperature {found['temperature']:.3f}, {time.time() - started:.0f} s")
    if args.write:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame([fitted(m, kept(path_of(m)), contexts, targets) for m in MODELS if path_of(m).exists()])
        table.to_csv(TABLE, index=False, float_format="%.6g")
        print(table.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
