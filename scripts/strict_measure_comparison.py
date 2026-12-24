"""Cross-validated AUROC of the simple set with and without prior share (Table S40) under strictly nested calibration.

``scripts/measure_comparison.py`` builds each selection's signals once, on temperatures fitted on the other four folds
of a participant-grouped split of the whole cohort, and then cross-validates a logistic model over those fixed signals.
A selection of a training participant is thereby calibrated on temperatures that include the participants the model is
tested on. This script gives every outer fold its own version of the signals (authorship/strict_frames.py): the
training participants' temperatures come from an inner cross-fit over the training participants, and the held-out
participants take the temperature fitted on all training participants. The model of fold k is fitted on the training
participants' rows of fold k's version, outcome included (fused error, prior capture and phantom agreement depend on the
calibrated posterior, as does the split-flash contradiction through the fused emission), and is applied to the held-out
participants' rows of the same version. Pooled out-of-fold predictions are scored against each held-out row's own version
of the outcome.

What differs from the stored procedure. The stored bootstrap draws participants and, in every replicate, draws a new
outcome-stratified participant-grouped fold split (StratifiedGroupKFold, seed = 20260726 + replicate). A fold split
that changes with the replicate would need the calibration refitted for every fold of every replicate, so here the fold
split is the one the stored point estimate uses (StratifiedGroupKFold, shuffled, seed 0, stratified on the stored
outcome) and stays fixed; the participant draws are the same (run_stats.cluster_bootstrap's, 2,000 replicates, seed
20260726), the models are refitted in every replicate on the drawn participants' rows of each fold's version, and a
participant drawn more than once weighs its multiplicity within its fold. To separate that change of procedure from
the change of calibration, the same fixed-fold bootstrap is run on the stored frame (every fold takes the stored
signals); its point estimate must equal the stored digest's to the last digit, and it is reported beside the strict one.

The single-signal AUROCs of Table S40 involve no fitted step and are not repeated.

Usage: python scripts/strict_measure_comparison.py [--workers 2] [--replicates 2000] [--output PATH]
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import measure_comparison as mc  # noqa: E402
from authorship.measures import (  # noqa: E402
    MAX_ITER,
    MATMUL_WARNING,
    SIMPLE_SET,
    fuse_rows,
    grouped_folds,
    replicate_draws,
    split_sequence_posteriors,
)
from authorship.provenance import code_provenance, environment, require_pinned_environment, sha256_file  # noqa: E402
from authorship.strict_frames import version_frame  # noqa: E402
from decoder_validity import _clean  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, OUTPUT, PRIMARY_PRIOR, SEED, full_prior_frame  # noqa: E402

STORED_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
DIGEST = OUTPUT / "measure_comparison_strict_digest.json"
STRICT_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_strict_digest.json"
N_FOLDS = mc.N_FOLDS
ADDED = mc.ADDED
OUTCOMES = mc.OUTCOMES + (mc.SPLIT_OUTCOME,)
BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
POINT_TOLERANCE = 1e-12


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S %Z')}] {message}", flush=True)


def digest_output(path: Path | None) -> Path:
    """The strict digest's path: never the stored measure_comparison digest's name, in any folder."""
    path = DIGEST if path is None else Path(path)
    if path.name == STORED_DIGEST.name:
        raise SystemExit(f"this rerun never writes the stored digest name {STORED_DIGEST.name}; use "
                         f"{DIGEST.name} or another name")
    return path


# ---------------------------------------------------------------- the model, one fit


def new_counters() -> dict:
    return {"n_fits": 0, "max_n_iter": 0, "n_convergence_warnings": 0}


def fit_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, counters: dict | None = None) -> np.ndarray:
    """Positive-class probabilities of the test rows from a standardised logistic model of the training rows.

    The model of measures.grouped_cv_predictions (StandardScaler, LogisticRegression(C=1, max_iter=1000)); a training
    set holding one class only predicts its own outcome rate."""
    if np.unique(train_y).size < 2:
        return np.full(len(test_x), float(train_y.mean()))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=MAX_ITER))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message=MATMUL_WARNING, category=RuntimeWarning)
        model.fit(train_x, train_y)
        probabilities = model.predict_proba(test_x)[:, 1]
    if counters is not None:
        counters["n_fits"] += 1
        counters["max_n_iter"] = max(counters["max_n_iter"], int(np.max(model[-1].n_iter_)))
        counters["n_convergence_warnings"] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return probabilities


def fold_predictions(features_by_fold, outcome_by_fold, fold_of_row: np.ndarray, rows: np.ndarray,
                     counters: dict | None = None) -> np.ndarray:
    """Pooled out-of-fold probabilities of ``rows`` (repeats allowed): each fold's model is fitted on the rows outside the
    fold in that fold's version and applied to the rows inside it in the same version."""
    prediction = np.full(len(rows), np.nan)
    fold = fold_of_row[rows]
    for k in range(len(features_by_fold)):
        test = np.flatnonzero(fold == k)
        if not len(test):
            continue
        train = np.flatnonzero(fold != k)
        prediction[test] = fit_predict(features_by_fold[k][rows[train]], outcome_by_fold[k][rows[train]],
                                       features_by_fold[k][rows[test]], counters)
    if not np.isfinite(prediction).all():
        raise RuntimeError("a row received no out-of-fold prediction")
    return prediction


def auroc_or_nan(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if np.unique(y).size == 2 else float("nan")


# ---------------------------------------------------------------- bootstrap

_STATE: dict = {}


def _init(state: dict) -> None:
    _STATE.clear()
    _STATE.update(state)


def _replicates(ids) -> list:
    s = _STATE
    out = []
    for r in ids:
        rows = np.concatenate([s["blocks"][c] for c in s["draws"][r]])
        y = s["own_outcome"][rows]
        entry = (r, float("nan"), float("nan"))
        if np.unique(y).size == 2:
            base = fold_predictions(s["base"], s["outcome"], s["fold_of_row"], rows)
            extended = fold_predictions(s["extended"], s["outcome"], s["fold_of_row"], rows)
            entry = (r, auroc_or_nan(y, base), auroc_or_nan(y, extended))
        out.append(entry)
    return out


def analysis(versions: list, fold_of_row: np.ndarray, outcome: str, groups: np.ndarray, n_replicates: int,
             workers: int) -> dict:
    """Point estimate and participant-cluster bootstrap of the pooled out-of-fold AUROC of the simple set with and without
    prior share, with every fold in its own version (``versions[k]`` is a signal frame over all rows)."""
    base = [v[list(SIMPLE_SET)].to_numpy(dtype=float) for v in versions]
    extended = [np.column_stack([b, v[ADDED].to_numpy(dtype=float)]) for b, v in zip(base, versions)]
    outcomes = [v[outcome].to_numpy(dtype=np.int64) for v in versions]
    for k in range(len(versions)):
        if not (np.isfinite(extended[k]).all()):
            raise RuntimeError(f"fold {k}'s version holds a missing signal ({outcome}); rows would have to be dropped")
    n = len(fold_of_row)
    own_outcome = own_rows(versions, fold_of_row, outcome).astype(np.int64)
    everyone = np.arange(n)
    counters = new_counters()
    point_base = auroc_or_nan(own_outcome, fold_predictions(base, outcomes, fold_of_row, everyone, counters))
    point_extended = auroc_or_nan(own_outcome, fold_predictions(extended, outcomes, fold_of_row, everyone, counters))
    names, draws = replicate_draws(groups, n_replicates, SEED)
    position = {name: index for index, name in enumerate(names)}
    codes = np.array([position[g] for g in groups], dtype=np.int64)
    state = {"base": base, "extended": extended, "outcome": outcomes, "own_outcome": own_outcome,
             "fold_of_row": fold_of_row, "draws": draws,
             "blocks": [np.flatnonzero(codes == index) for index in range(len(names))]}
    ids = list(range(n_replicates))
    started = time.time()
    if workers <= 1:
        _init(state)
        rows = _replicates(ids)
    else:
        size = max(1, -(-n_replicates // (workers * 8)))
        chunks = [ids[i:i + size] for i in range(0, n_replicates, size)]
        rows = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(state,)) as pool:
            for part in pool.map(_replicates, chunks):
                rows.extend(part)
    rows.sort(key=lambda item: item[0])
    boot_base = np.array([r[1] for r in rows])
    boot_extended = np.array([r[2] for r in rows])
    return {
        "n": int(n), "n_positive": int(own_outcome.sum()),
        "cv_auroc_simple_set": mc._interval(boot_base, point_base),
        "cv_auroc_simple_set_plus_prior_share": mc._interval(boot_extended, point_extended),
        "delta_auroc": mc._interval(boot_extended - boot_base, point_extended - point_base),
        "point_fit_counters": counters,
        "bootstrap_seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------- frames


def split_flash_inputs(decoder: str, selections: pd.DataFrame, priors: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The uncalibrated frame of the split-flash analysis and the even-half argmax of each kept selection
    (measure_comparison.split_flash_frame up to its calibration)."""
    flashes = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet")
    odd_rows, even_argmax, keep = [], [], []
    for position, row in enumerate(flashes.itertuples(index=False)):
        odd, even, _, _ = split_sequence_posteriors(row.flash_scores, row.flash_masks, row.sequence_index,
                                                    row.artifact_free)
        if odd is None or even is None:
            continue
        top_two = np.sort(even)[-2:]
        if top_two[0] == top_two[1]:
            continue
        keep.append(position)
        odd_rows.append(odd)
        even_argmax.append(int(even.argmax()))
    kept = selections.iloc[keep].reset_index(drop=True).copy()
    kept["p_neural"] = odd_rows
    return full_prior_frame(kept, priors, PRIMARY_PRIOR), np.asarray(even_argmax)


def signal_frame(raw: pd.DataFrame, held_out, even_argmax: np.ndarray | None = None) -> pd.DataFrame:
    """Signals and outcomes of every row under the outer fold that holds ``held_out`` out."""
    version = version_frame(raw, held_out)
    out = mc._calibrated_signal_frame(version)
    if even_argmax is not None:
        neural = mc._stack(version["p_neural_calibrated"])
        prior = mc._stack(version["p_lm_calibrated"])
        out[mc.SPLIT_OUTCOME] = (even_argmax != fuse_rows(neural, prior, 1.0).argmax(axis=1)).astype(int)
    return out


def check_equal(strict: pd.DataFrame, stored: pd.DataFrame) -> float:
    """Largest absolute difference over the numeric columns of two signal frames (they must share their columns)."""
    columns = [c for c in stored.columns if c != CLUSTER]
    if list(strict.columns) != list(stored.columns):
        raise RuntimeError("the strict frame's columns differ from the stored frame's")
    return float(np.nanmax(np.abs(strict[columns].to_numpy(dtype=float) - stored[columns].to_numpy(dtype=float))))


def own_rows(versions: list, fold_of_row: np.ndarray, column: str) -> np.ndarray:
    """``column`` of every row in the version of the fold the row sits in."""
    out = np.empty(len(fold_of_row))
    for k, v in enumerate(versions):
        mine = fold_of_row == k
        out[mine] = v[column].to_numpy(dtype=float)[mine]
    return out


def block_for(decoder: str, kind: str, raw: pd.DataFrame, even_argmax, stored_frame: pd.DataFrame, outcomes,
              n_replicates: int, workers: int, stored_block: dict) -> dict:
    """Strict and fixed-fold control analyses of the named outcomes of one decoder."""
    groups = raw[CLUSTER].to_numpy()
    cache: dict = {}

    def version(held_out) -> pd.DataFrame:
        key = frozenset(str(p) for p in held_out)
        if key not in cache:
            cache[key] = signal_frame(raw, sorted(key), even_argmax)
        return cache[key]

    everyone = version([])
    gap = check_equal(everyone, stored_frame)
    if gap > POINT_TOLERANCE:
        raise RuntimeError(f"{decoder} {kind}: with nobody held out the frame differs from the stored one by {gap}")
    out = {}
    for outcome in outcomes:
        stored_outcome = everyone[outcome].to_numpy(dtype=int)
        folds = grouped_folds(stored_outcome, groups, N_FOLDS, 0)
        fold_of_row = np.empty(len(groups), dtype=int)
        for k, (_, test) in enumerate(folds):
            fold_of_row[test] = k
        held = [sorted(set(groups[test])) for _, test in folds]
        versions = [version(h) for h in held]
        log(f"{decoder} {outcome}: strict analysis ({n_replicates} replicates)")
        strict = analysis(versions, fold_of_row, outcome, groups, n_replicates, workers)
        log(f"{decoder} {outcome}: control on the stored frame")
        control = analysis([everyone] * N_FOLDS, fold_of_row, outcome, groups, n_replicates, workers)
        stored = stored_block["discrimination"][outcome]
        for name in ("cv_auroc_simple_set", "cv_auroc_simple_set_plus_prior_share", "delta_auroc"):
            if abs(control[name]["estimate"] - stored[name]["estimate"]) > POINT_TOLERANCE:
                raise RuntimeError(f"{decoder} {outcome}: the fixed-fold control's point estimate of {name} "
                                   f"differs from the stored digest's")
        shift = {column: float(np.abs(own_rows(versions, fold_of_row, column)
                                      - everyone[column].to_numpy(dtype=float)).max())
                 for column in list(SIMPLE_SET) + [ADDED]}
        mean_shift = {column: float(np.abs(own_rows(versions, fold_of_row, column)
                                           - everyone[column].to_numpy(dtype=float)).mean())
                      for column in list(SIMPLE_SET) + [ADDED]}
        own_outcome = own_rows(versions, fold_of_row, outcome).astype(int)
        out[outcome] = {
            "n": strict["n"],
            "n_positive_strict": strict["n_positive"],
            "n_positive_stored": int(stored_outcome.sum()),
            "n_rows_whose_outcome_differs_from_stored": int((own_outcome != stored_outcome).sum()),
            "max_abs_signal_difference_from_stored": shift,
            "mean_abs_signal_difference_from_stored": mean_shift,
            "strict": strict,
            "control_stored_calibration_fixed_folds": control,
            "stored_digest": {k: stored[k] for k in ("cv_auroc_simple_set", "cv_auroc_simple_set_plus_prior_share",
                                                     "delta_auroc")},
            "strict_minus_stored_delta_auroc": strict["delta_auroc"]["estimate"] - stored["delta_auroc"]["estimate"],
            "strict_minus_control_delta_auroc": strict["delta_auroc"]["estimate"]
            - control["delta_auroc"]["estimate"],
            "held_out_participants_by_fold": held,
        }
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--decoders", default="logistic,headline")
    parser.add_argument("--outcomes", default=",".join(OUTCOMES))
    parser.add_argument("--allow-unpinned-environment", dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    output = digest_output(args.output)
    require_pinned_environment(allow=args.allow_unpinned)
    threads = {name: os.environ.get(name) for name in BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    started = time.time()
    stored = json.loads(STORED_DIGEST.read_text())
    headline = json.loads(mc.VALIDITY_DIGEST.read_text())["headline_decoder"]
    names = {"logistic": "logistic", "headline": headline}
    wanted = [d.strip() for d in args.decoders.split(",") if d.strip()]
    outcomes = tuple(o.strip() for o in args.outcomes.split(",") if o.strip())
    complete = (args.replicates == N_BOOTSTRAP and wanted == ["logistic", "headline"] and outcomes == OUTCOMES)
    if not complete and output.resolve() == DIGEST.resolve():
        raise SystemExit("a smoke run writes to another --output than the digest's name")
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    provenance = {**code_provenance(), "environment": {**environment(), "machine": platform.machine()},
                  "blas_threads": threads}
    by_decoder = {}
    for label in wanted:
        decoder = names[label]
        selections = mc._load_selections(decoder)
        stored_block = stored if decoder == "logistic" else stored["headline_block"]
        reference, _ = mc.reference_frame(selections, priors)
        raw = full_prior_frame(selections, priors, PRIMARY_PRIOR, extra_columns=tuple(mc.KEY_COLUMNS))
        blocks = {}
        main_outcomes = [o for o in outcomes if o in mc.OUTCOMES]
        if main_outcomes:
            blocks.update(block_for(decoder, "main", raw, None, reference, main_outcomes, args.replicates,
                                    args.workers, stored_block))
        if mc.SPLIT_OUTCOME in outcomes:
            split_stored, _ = mc.split_flash_frame(decoder, selections, priors)
            split_raw, even = split_flash_inputs(decoder, selections, priors)
            blocks.update(block_for(decoder, "split", split_raw, even, split_stored, [mc.SPLIT_OUTCOME],
                                    args.replicates, args.workers, stored_block))
        by_decoder[decoder] = {"label": label, "outcomes": blocks}
    inputs = sorted({mc.selections_path(names[label]).name for label in wanted} | {"priors.parquet"}
                    | {f"flash_{names[label]}.parquet" for label in wanted})
    digest = {
        "description": "Table S40's cross-validated AUROC of the simple set with and without prior share under "
                       "strictly nested calibration: each outer fold's signals and outcomes are built on temperatures "
                       "fitted on its training participants only",
        "procedure": {
            "folds": "the stored point estimate's StratifiedGroupKFold(5, shuffle, seed 0) over participants, "
                     "stratified on the stored outcome, fixed in every replicate",
            "versions": "for fold k, authorship.strict_frames.version_frame with the fold's participants held out: "
                        "training participants' temperatures from an inner cross-fit over the training participants, "
                        "held-out participants at the temperature fitted on all training participants",
            "model": "StandardScaler and LogisticRegression(C=1, max_iter=1000) on the training rows of fold k's "
                     "version, outcome of the version; applied to the held-out rows of the same version",
            "scoring": "pooled out-of-fold AUROC against each row's own held-out version of the outcome",
            "bootstrap": f"participant-cluster draws of run_stats.cluster_bootstrap ({args.replicates} replicates, "
                         f"seed {SEED}); every fold's model refitted on the drawn participants in every replicate; "
                         "folds fixed (the stored procedure draws a new fold split in every replicate)",
            "control": "the same fixed-fold bootstrap on the stored frame (every fold takes the stored signals); its "
                       "point estimates equal the stored digest's",
            "not_repeated": "single-signal AUROCs and their differences from prior share: no fitted step",
        },
        "stored_digest": {"file": STORED_DIGEST.name, "sha256": sha256_file(STORED_DIGEST)},
        "basis": PRIMARY_PRIOR,
        "simple_set": list(SIMPLE_SET),
        "added_feature": ADDED,
        "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER, "workers": args.workers},
        "by_decoder": by_decoder,
        "complete_run": complete,
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        **provenance,
        "seconds": round(time.time() - started, 1),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    log(f"wrote {output} in {digest['seconds']} s")
    if complete and output.resolve() == DIGEST.resolve():
        STRICT_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, STRICT_DIGEST)
        log(f"copied to {STRICT_DIGEST.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
