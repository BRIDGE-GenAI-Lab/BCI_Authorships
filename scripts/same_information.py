"""Every measure read against ablation with the same information: mean, 95th percentile and largest error, and known letters.

The unique-model fraction of 720 spellers (six decoders, five amounts of EEG, 24 language models) is computed with known
targets in one half of the participants and read there in six ways: from the two calibrated sources as they stand (NCF);
from what the same speller showed with known targets in the other half; and from disagreement, neural confidence and
posterior entropy, one by one or together, through a curve or a regression learned with known targets in the other half.
Every reading has the same calibrated sources: their temperatures come from the known letters of other participants of the
same half. ``known_letters`` counts them, and those of the other half: a curve or a regression needs these besides, the
ablation there only these.

Spellers, posteriors, temperatures and curves are those of ``information_account.py``. Curves and regressions are fitted again
for every interval; temperatures are kept. Intervals of a mean error come from a jackknife over the participants of both
halves (``audit_archive.py``), those of the 95th percentile and of the largest error from participants drawn again. Drawing
participants again adds noise to the fraction by ablation, so the latter reach further above an error than below it.
``mean_minus_ncf`` is the mean error of a reading minus that of NCF, from the same jackknife.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.information_share import summed_share  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import AMOUNTS, DECODERS, halves, interval, neural_posteriors, selections, stored_priors  # noqa: E402
from audit_archive import jackknife  # noqa: E402
from information_account import MEASURES, NAMED, averaged, monotone_error, read_half, resampled, squares, together  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

NAME = "same_information_digest.json"
FOLDS = 5  # of the temperatures, as in ``held_out_temperature``


def errors(a, b):
    """{reading: absolute error for every speller of ``b``}; curves, the regression and the counts come from ``a``."""
    known, true = (summed_share(m["prior_true"], m["neural_true"]) for m in (a, b))
    return {"read_directly": np.abs(MEASURES["ncf_share"](b) - true), "measured_in_the_other_half": np.abs(known - true),
            **{k: monotone_error(MEASURES[k](a), known, MEASURES[k](b), true) for k in NAMED},
            "three_named_measures": np.abs(squares(together(a, NAMED), known, together(b, NAMED)) - true)}


def spread(error):
    return {"mean": float(np.mean(error)), "p95": float(np.percentile(error, 95)), "largest": float(np.max(error))}


def known_letters(groups):
    """Letters of one half with known targets: behind one temperature (fewest and most over the folds), and all of them."""
    behind = [len(train) for train, _ in GroupKFold(FOLDS).split(np.zeros(len(groups)), groups=groups)]
    return {"calibration": [min(behind), max(behind)], "all": len(groups)}


def with_intervals(source, target, replicates):
    """{reading: {mean, p95, largest: interval}} for the spellers of ``target``."""
    read = [averaged(half["values"]) for half in (source, target)]
    point = {k: spread(e) for k, e in errors(*read).items()}
    left_out = {}
    for which, half in enumerate((source, target)):
        people = half["values"].shape[1]
        left_out[which] = []
        for i in range(people):
            others = averaged(half["values"], (np.arange(people) != i).astype(float))
            left_out[which].append({k: e.mean() for k, e in errors(*(others if j == which else read[j] for j in (0, 1))).items()})
    learned, drawn, draws = np.random.default_rng(SEED + 1), np.random.default_rng(SEED), []  # ``drawn``: the replicates of ``source_ledger.py``
    for _ in range(replicates):
        found = errors(resampled(source, learned), resampled(target, drawn))
        draws.append([[spread(found[k])[s] for s in ("p95", "largest")] for k in point])
    draws = np.array(draws)
    out = {k: {"mean": jackknife(point[k]["mean"], {g: [one[k] for one in v] for g, v in left_out.items()}, least=0.0),
               **{s: interval(point[k][s], draws[:, i, j]) for j, s in enumerate(("p95", "largest"))}} for i, k in enumerate(point)}
    for k in point.keys() - {"read_directly"}:
        out[k]["mean_minus_ncf"] = jackknife(point[k]["mean"] - point["read_directly"]["mean"], {g: [one[k] - one["read_directly"] for one in v] for g, v in left_out.items()})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table = selections("swlda8")
    member = halves(table)
    priors, index = stored_priors()
    posteriors = {(d, a): rows for d in DECODERS for a, rows in zip(AMOUNTS, neural_posteriors(d))}
    read = {h: read_half(posteriors, priors, index, table, h, member) for h in "AB"}
    print(f"read both halves, {time.time() - started:.0f} s", flush=True)
    digest = {"description": __doc__, "spellers_per_half": len(posteriors) * len(priors),
              "spellers": {f"{a}_to_{b}": with_intervals(read[a], read[b], args.replicates) for a, b in ("AB", "BA")},
              "known_letters": {h: known_letters(table[CLUSTER].to_numpy()[member == h]) for h in "AB"},
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output.name == NAME and args.output.parent == PROJECT / "output":
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
