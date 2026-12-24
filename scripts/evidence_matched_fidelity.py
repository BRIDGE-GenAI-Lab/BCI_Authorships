"""Prior influence in high- and low-agreement sessions at equal neural evidence (Table S63, Figure S13, Note S1.37).

Static-collection selections only. A session's agreement is the share of its archived online choices that the
full-length SWLDA posterior reproduces (all conditions, as in Table S55); it is never recomputed on shortened
evidence. The recorded flashes of every selection are cut to the first n, the posterior and its temperature are
recomputed at each length (participant-grouped five folds, all 3,373 selections, as in the main analysis), and the
high-agreement group's curve is read where its participant-weighted neural accuracy equals the low-agreement
group's full-length accuracy. The matching is repeated in every participant-cluster bootstrap replicate; a replicate
whose curve does not reach the target is counted as unsupported.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import dynamic_stopping as ds  # noqa: E402
from authorship.calibration import apply_temperature, fit_temperature  # noqa: E402
from authorship.evidence_matching import group_curves, match_groups, shorten, value_at_accuracy  # noqa: E402
from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.measures import fuse_rows, prior_share_variants  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment, sha256_file  # noqa: E402
from authorship.strict_calibration import fold_of  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402

INTERMEDIATE = PROJECT / "output" / "intermediate"
NAME = "evidence_matched_fidelity_digest.json"
STORED = PROJECT / "results" / "digests" / "agreement_subsets_digest.json"
LENGTHS = (6, 9, 12, 18, 27, 36, 54, 72, 90, 126)
FULL = 10_000
OTHER_DECODERS = ("logistic", "swlda16", "pool", "xdawn_riemann", "eegnet")
MEASURES = ("accuracy", "prior_share", "rescue", "capture", "entropy", "neural_bits", "model_bits")
OUTCOMES = ("prior_share", "rescue", "capture", "model_fraction")   # the last is a ratio of mean bits, 1 minus pooled NCF
THRESHOLDS = {"ge90": (9, 10), "ge80": (4, 5)}


def calibrate(rows, targets, folds, fit_rows=None):
    """Temperature-scale each fold's rows with the temperature fitted on the other folds."""
    keep = np.ones(len(rows), dtype=bool) if fit_rows is None else fit_rows
    out = np.empty_like(rows)
    for k in np.unique(folds):
        train = (folds != k) & keep
        t = fit_temperature(rows[train], targets[train])
        out[folds == k] = np.stack([apply_temperature(row, t) for row in rows[folds == k]])
    return out


def divergence(f, other):
    """D(f || other) of each row, in bits."""
    f, other = np.maximum(f, 1e-300), np.maximum(other, 1e-300)
    return (f * np.log2(f / other)).sum(1)


def with_fraction(means):
    """Group means with the unique-model fraction, the model's mean bits over those of both sources."""
    return {**means, "model_fraction": means["model_bits"] / (means["model_bits"] + means["neural_bits"])}


def measures(neural, prior, targets):
    fused = fuse_rows(neural, prior)
    n_ok, f_ok = neural.argmax(1) == targets, fused.argmax(1) == targets
    floored = np.maximum(neural, 1e-12)
    return {"accuracy": n_ok.astype(float), "prior_share": prior_share_variants(fused, neural, prior, "kl"),
            "rescue": (f_ok & ~n_ok).astype(float), "capture": (n_ok & ~f_ok).astype(float),
            "entropy": -(floored * np.log2(floored)).sum(1), "neural_bits": divergence(fused, prior), "model_bits": divergence(fused, neural)}


def participant_matrix(values, mask, groups, participants):
    means = pd.Series(values[mask]).groupby(groups[mask]).mean()
    return means.reindex(participants).to_numpy(dtype=float)


def random_sequence_paths(flash, seed=0):
    """Paths with each selection's stimulation sequences in random order (flash order kept within a sequence)."""
    rng, paths = np.random.default_rng(seed), []
    for scores, masks, seq in zip(flash["flash_scores"], flash["flash_masks"], flash["sequence_index"]):
        seq = np.asarray(seq); rank = rng.permutation(seq.max() + 1)[seq]
        order = np.argsort(rank, kind="stable")
        paths.append(posterior_path(np.asarray(scores, float)[order],
                                    unpack_membership(np.asarray(masks, np.int64))[order], np.ones(len(order), bool)))
    return paths


def interval(draws):
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return {"ci_low": None, "ci_high": None, "supported": 0}
    return {"ci_low": float(np.percentile(finite, 2.5)), "ci_high": float(np.percentile(finite, 97.5)),
            "supported": int(len(finite))}


def compare(curve_rows, low_rows, high, low, groups, weights, participants, on="accuracy"):
    """Matched comparison: ``curve_rows`` is one measures dict per length (last = full), read in ``high`` rows."""
    names = (*MEASURES, "model_fraction")
    hi = {m: np.column_stack([participant_matrix(r[m], high, groups, participants) for r in curve_rows]) for m in MEASURES}
    lo = {m: participant_matrix(low_rows[m], low, groups, participants)[:, None] for m in MEASURES}
    every = np.vstack([np.ones(len(participants)), weights])
    hi_c, lo_c = (with_fraction({m: group_curves(v, every) for m, v in d.items()}) for d in (hi, lo))
    reps = [match_groups({m: hi_c[m][r] for m in names}, {m: float(lo_c[m][r, 0]) for m in names}, OUTCOMES, on)
            for r in range(len(every))]
    out = {"matched_on": on, "n_high": int(high.sum()), "n_low": int(low.sum()),
           "participants_high": int(len(set(groups[high]))), "participants_low": int(len(set(groups[low]))),
           "target": float(lo_c[on][0, 0]),
           "curve": {m: hi_c[m][0].tolist() for m in names},
           "curve_ci": {m: [interval(hi_c[m][1:, j]) for j in range(hi_c[m].shape[1])] for m in OUTCOMES},
           "low_ci": {m: interval(lo_c[m][1:, 0]) for m in names}, "outcomes": {}}
    for name in OUTCOMES:
        out["outcomes"][name] = {
            q: {"estimate": reps[0][name][q], **interval(np.array([r[name][q] for r in reps[1:]], float))}
            for q in ("low", "high", "matched", "remaining", "explained")}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)

    base = pd.read_parquet(selections_path("swlda8"))
    positions = np.arange(len(base))
    targets = base["target_symbol"].map(symbol_index).to_numpy(int)
    archived = base["archive_selected_symbol"].map(symbol_index).to_numpy(int)
    groups = base[CLUSTER].to_numpy()
    folds = pd.Series(groups).map(fold_of(list(groups))).to_numpy(int)
    static = base.set_index(ds.KEY_COLUMNS).index.isin(ds.static_keys(base))
    if static.sum() != 2196:
        raise RuntimeError(f"expected 2,196 static selections, found {static.sum()}")
    table = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    table = table[table["prior_model"] == PRIMARY_PRIOR].set_index("context_prefix")["p_lm"]
    prior = calibrate(np.stack([np.asarray(table[c], float) for c in base["context_prefix"]]), targets, folds)

    paths, gap = ds.raw_paths("swlda8", positions)
    full = shorten(paths, FULL)
    session = (base[CLUSTER] + "|" + base["session_id"]).to_numpy()
    hits = pd.DataFrame({"s": session, "hit": full.argmax(1) == archived}).groupby("s")["hit"].agg(["sum", "size"])
    member = {name: pd.Series(session).map(hits["sum"] * den >= num * hits["size"]).to_numpy(bool)
              for name, (num, den) in THRESHOLDS.items()}

    def curve_of(some_paths, fit_rows=None):
        return [measures(calibrate(shorten(some_paths, n), targets, folds, fit_rows), prior, targets)
                for n in (*LENGTHS, FULL)]
    main_curve = curve_of(paths)

    stored = json.loads(STORED.read_text())["by_decoder"]["swlda8"]["cells"]
    checks = {}
    for cell, mask in (("all_sessions", static), ("ge90", static & member["ge90"])):
        for mine, theirs in (("accuracy", "neural_correct"), ("prior_share", "prior_share"), ("rescue", "rescue"),
                             ("capture", "capture")):
            got = 100 * pd.Series(main_curve[-1][mine][mask]).groupby(groups[mask]).mean().mean()
            want = stored[cell]["static"]["percent_participant_weighted"][theirs]["estimate"]
            checks[f"{cell}.{mine}"] = abs(got - want)
    if max(checks.values()) > 1e-9:
        raise RuntimeError(f"full-length values differ from the stored agreement digest: {checks}")

    participants = np.array(sorted(set(groups[static])), dtype=object)
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(0, len(participants), len(participants)),
                                    minlength=len(participants)) for _ in range(args.replicates)]).astype(float)
    high, low = static & member["ge90"], static & ~member["ge90"]

    def run(curve, hi=high, lo=low, on="accuracy", other=None):
        return compare(curve, curve[-1] if other is None else other, hi, lo, groups, weights, participants, on)
    result = {"main": run(main_curve), "matched_on_entropy": run(main_curve, on="entropy")}
    flash = pd.read_parquet(INTERMEDIATE / "flash_swlda8.parquet",
                            columns=["flash_scores", "flash_masks", "sequence_index"])
    result["random_sequences"] = run(curve_of(random_sequence_paths(flash)))
    result["agreement_80"] = run(main_curve, static & member["ge80"], static & ~member["ge80"])
    both = np.isin(groups, list(set(groups[high]) & set(groups[low])))
    result["participants_in_both_groups"] = run(main_curve, high & both, low & both)
    result["temperatures_within_group"] = run(curve_of(paths, member["ge90"]), other=curve_of(paths, ~member["ge90"])[-1])
    # The archive's own accuracy in the same sessions: a target the reconstruction cannot have influenced.
    archived_rows = {**main_curve[-1], "accuracy": (archived == targets).astype(float)}
    result["matched_on_archived_online_accuracy"] = run(main_curve, other=archived_rows)
    pieces = {}
    for name, mask in (("low", low), ("high", high)):
        cols = np.column_stack([participant_matrix(rows["accuracy"], mask, groups, participants)
                                for rows in (main_curve[-1], archived_rows)])
        means = group_curves(cols, np.vstack([np.ones(len(participants)), weights]))
        for label, values in (("reconstructed", means[:, 0]), ("archived_online", means[:, 1]),
                              ("reconstructed_minus_archived", means[:, 0] - means[:, 1])):
            pieces[f"{name}.{label}"] = {"estimate": float(values[0]), **interval(values[1:])}
    result["accuracy_by_group"] = pieces
    result["low_group_curve"] = {m: [float(pd.Series(r[m][low]).groupby(groups[low]).mean().mean())
                                     for r in main_curve] for m in MEASURES}
    decoders = {}
    for name in OTHER_DECODERS:
        other_paths, _ = ds.raw_paths(name, positions)
        rows = measures(calibrate(shorten(other_paths, FULL), targets, folds), prior, targets)
        decoders[name] = run(main_curve, high, high, other=rows)
    result["other_decoders_same_sessions"] = decoders

    digest = {"description": __doc__.strip(), **code_provenance(),
              "environment": {**environment(), "pinned": pinned},
              "inputs_sha256": {p: sha256_file(INTERMEDIATE / p) for p in
                                ("flash_swlda8.parquet", "selections_swlda8.parquet", "priors.parquet")},
              "stored_digest_sha256": sha256_file(STORED), "lengths": [*LENGTHS, "full"],
              "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                            "note": "matching repeated in every replicate; supported counts replicates that reach the target"},
              "checks": {"stored_posterior_gap": gap, "max_difference_from_table_s55": max(checks.values())},
              "result": result, "seconds": round(time.time() - started, 1)}
    args.output.write_text(json.dumps(_json_safe(digest), indent=2, allow_nan=False) + "\n")
    if args.output.resolve() == (PROJECT / "output" / NAME).resolve() and args.replicates == N_BOOTSTRAP:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
