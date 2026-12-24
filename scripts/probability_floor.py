"""What the smallest probability that a source may state does to the ledger.

Before a temperature is fitted, probabilities below 1e-12 are raised to that value. A few recorded letters need it: their target
got a probability far smaller than that from the uncalibrated classifier. With almost no floor (1e-300, below every recorded
target) these letters alone set the temperature. Here the floor is varied in every place that reads it, and temperatures, the
ledger of two spellers of all participants and the error of the unique-model fraction over the 720 spellers of each participant
split are computed again. The floor of the main analysis must give the stored values.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship import attribution, calibration, information_share, speller_systems  # noqa: E402
from authorship.information_share import bits_moved, bits_supplied, fuse, summed_share  # noqa: E402
from authorship.ledger import ledger  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, held_out_temperature, neural_posteriors, person_means, product,  # noqa: E402
                                        scaled, selections, stored_priors, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER  # noqa: E402

NAME = "probability_floor_digest.json"
HOLDERS = ((attribution, "PROBABILITY_FLOOR"), (calibration, "PROBABILITY_FLOOR"), (information_share, "FLOOR"), (speller_systems, "FLOOR"))
MAIN_FLOOR = 1e-12
FLOORS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-300)
EXAMPLES = {"all_flashes": (99, "Qwen/Qwen2.5-32B"), "one_sequence_5gram": (1, "ngram5_kn")}


@contextmanager
def floor_of(value: float):
    """Set the floor in every module between posterior and ledger, and put it back."""
    before = [getattr(module, name) for module, name in HOLDERS]
    try:
        for module, name in HOLDERS:
            setattr(module, name, value)
        yield
    finally:
        for (module, name), old in zip(HOLDERS, before):
            setattr(module, name, old)


def below_the_floor(rows, targets, groups, floor=MAIN_FLOOR) -> dict:
    """Selections whose target has a smaller probability than the floor, and their participants."""
    low = rows[np.arange(len(targets)), targets] < floor
    return {"selections": int(low.sum()), "participants": len(set(np.asarray(groups)[low]))}


def spellers(neural, language, targets, groups) -> tuple:
    """Unique-model fraction of every calibrated neural source with every calibrated language model: (without targets, by ablation)."""
    _, mean = person_means(groups)
    read, true = [], []
    for q in neural.values():
        for p in language.values():
            f = fuse(q, p)
            of = product(np.array([*bits_moved(f, q, p), *bits_supplied(f, q, p, targets)]), mean.T).mean(1)
            read.append(summed_share(of[1], of[0])), true.append(summed_share(of[3], of[2]))
    return np.array(read), np.array(true)


def with_floor(floor, posteriors, priors, context, targets, groups, member) -> dict:
    """Ledger of the two example spellers and errors over all spellers of both splits, at one floor."""
    with floor_of(floor):
        out = {"floor": floor, "examples": {}, "spellers": {}}
        for name, (amount, model) in EXAMPLES.items():
            t = held_out_temperature(posteriors["swlda8", amount], targets, groups)
            q, p = scaled(posteriors["swlda8", amount], t), scaled(priors[model][context], held_out_temperature(priors[model][context], targets, groups))
            lines = {k: float(product(v[None], person_means(groups)[1].T).mean()) for k, v in ledger(q, p).items()}
            out["examples"][name] = {**lines, "unique_model_fraction": float(summed_share(lines["unique_model"], lines["unique_neural"])),
                                     "neural_temperature": [float(t.min()), float(t.max())]}
        for h in "AB":
            own = member == h
            y, g = targets[own], groups[own]
            calibrated = lambda rows: scaled(rows, held_out_temperature(rows, y, g))  # noqa: E731
            read, true = spellers({k: calibrated(v[own]) for k, v in posteriors.items()}, {m: calibrated(v[context[own]]) for m, v in priors.items()}, y, g)
            error = np.abs(read - true)
            out["spellers"][h] = {"number": len(error), "mean_error": float(error.mean()), "largest_error": float(error.max())}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    digests, table = PROJECT / "results" / "digests", selections("swlda8")
    member, groups, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    priors, index = stored_priors()
    context = table["context_prefix"].map(index).to_numpy(int)
    posteriors = {(d, a): rows for d in DECODERS for a, rows in zip(AMOUNTS, neural_posteriors(d))}
    found = {}
    for floor in FLOORS:
        found[f"{floor:.0e}"] = with_floor(floor, posteriors, priors, context, targets, groups, member)
        print(f"  {floor:.0e}, {time.time() - started:.0f} s", flush=True)
    main_one, stored = found[f"{MAIN_FLOOR:.0e}"], json.loads((digests / "source_ledger_digest.json").read_text())
    pairs = [(main_one["examples"][e]["unique_model_fraction"], stored["examples"][e]["recorded_context"]["unique_model_fraction"]["estimate"]) for e in EXAMPLES]
    pairs += [(main_one["spellers"][h][mine], stored["agreement"][h]["unique_model_fraction"][k]) for h in "AB" for mine, k in (("mean_error", "mean_absolute"), ("largest_error", "largest"))]
    if not np.allclose(*zip(*pairs), atol=1e-9, rtol=0):
        raise ValueError(f"the main floor does not give the stored values: {pairs}")
    raised = [v for k, v in found.items() if 1e-16 <= v["floor"]]
    digest = {"description": __doc__, "main_floor": MAIN_FLOOR, "by_floor": found,
              "target_below_the_main_floor": {f"{d}|{a}": below_the_floor(rows, targets, groups) for (d, a), rows in posteriors.items()},
              "smallest_target_probability": float(min(rows[np.arange(len(targets)), targets].min() for rows in posteriors.values())),
              "from_1e-04_to_1e-16": {**{e: [float(pick(v["examples"][e]["unique_model_fraction"] for v in raised)) for pick in (min, max)] for e in EXAMPLES},
                                      **{f"{k}_{h}": [float(pick(v["spellers"][h][k] for v in raised)) for pick in (min, max)] for h in "AB" for k in ("mean_error", "largest_error")}},
              "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, digests / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
