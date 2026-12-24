"""Table S47's dual-source intervention and cross-fitted residual models under strictly nested calibration.

``scripts/ncf_intervention.py`` builds the predictors and the intervention targets (R_P, R_N and Delta) once, on
temperatures fitted on the other four folds of a participant-grouped split of the whole cohort, and then cross-fits
gradient-boosting residual models over those fixed values. A selection of a training participant is thereby calibrated on
temperatures that include the participants the models are tested on. This script gives every outer fold of the
cross-fit its own version of the frame (authorship/strict_frames.py): the training participants' temperatures come from an
inner cross-fit over the training participants, and the held-out participants take the temperature fitted on all
training participants. In fold k's version every selection is calibrated, every predictor is computed, and R_P (the
stored permuted contexts at the selection's own prior temperature) and R_N (the pool draws, the same draws in every
version) are recomputed. The residual model of fold k is fitted on the training participants' rows of that version and
predicts the held-out participants' rows of the same version; the pooled rows, the rank statistics and the bootstrap are
those of ncf_intervention, read on each row's own held-out version.

What differs from the stored procedure. The stored refit check refits the residual models in each of 200 bootstrap
replicates on a new participant-grouped fold split of the drawn participants. A fold split that changes with the
replicate would need the calibration, the predictors and the interventions rebuilt for every fold of every replicate, so
here the refit check keeps the outer folds fixed: in each replicate the models are refitted on the drawn participants'
rows of each fold's version. The same fixed-fold refit on the stored frame (every fold takes the stored values) is reported
beside it (``q1.refit_check_stored_calibration_fixed_folds``), so that the change of procedure and the change of
calibration can be told apart. The fixed-residual bootstrap (2,000 replicates) is the stored one.

Not repeated: the flash-sequence bootstrap sensitivity, which draws the selection's own flash sequences and has no
fitted outer step.

Usage: python scripts/strict_ncf_intervention.py [--workers 2] [--output PATH]
"""

from __future__ import annotations

import os

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import measure_comparison as mc  # noqa: E402
import ncf_counterfactual as nc  # noqa: E402
import ncf_intervention as ni  # noqa: E402
from authorship.measures import replicate_draws  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment, sha256_file  # noqa: E402
from authorship.source_shares import conventional_summaries, source_shares  # noqa: E402
from authorship.strict_frames import rows_at_temperatures, version_temperatures  # noqa: E402
from decoder_validity import _clean  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, OUTPUT, PRIMARY_PRIOR, SEED, full_prior_frame  # noqa: E402

STORED_DIGEST = PROJECT / "results" / "digests" / "ncf_intervention_digest.json"
DIGEST = OUTPUT / "ncf_intervention_strict_digest.json"
STRICT_DIGEST = PROJECT / "results" / "digests" / "ncf_intervention_strict_digest.json"
N_FOLDS = ni.N_FOLDS
NCF = ni.NCF
CONVENTIONAL = ni.CONVENTIONAL
POINT_TOLERANCE = 1e-12
SKIPPED_KEYS = ("seconds", "histogram", "histogram2d", "bootstrap_seconds")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S %Z')}] {message}", flush=True)


def digest_output(path: Path | None) -> Path:
    """The strict digest's path: never the stored ncf_intervention digest's name, in any folder."""
    path = DIGEST if path is None else Path(path)
    if path.name == STORED_DIGEST.name:
        raise SystemExit(f"this rerun never writes the stored digest name {STORED_DIGEST.name}; use "
                         f"{DIGEST.name} or another name")
    return path


# ---------------------------------------------------------------- one version of the frame per outer fold


class DecoderFrames:
    """The eligible selections' predictors and intervention targets under the outer fold that holds a set of participants out."""

    def __init__(self, decoder: str, priors: pd.DataFrame, draws: pd.DataFrame, prior_matrix: np.ndarray,
                 lookup: dict, positions: np.ndarray, candidates: list):
        self.decoder = decoder
        self.selections = mc._load_selections(decoder)
        self.raw = full_prior_frame(self.selections, priors, PRIMARY_PRIOR, extra_columns=tuple(mc.KEY_COLUMNS))
        self.flash = ni._flash_table(decoder, self.selections)
        self.positions, self.candidates, self.prior_matrix = positions, candidates, prior_matrix
        contexts = nc.draw_context_matrix(draws, positions, self.selections["context_prefix"].to_numpy()[positions])
        self.index = np.vectorize(lookup.__getitem__)(contexts)
        self._cache: dict = {}

    def data(self, held_out) -> pd.DataFrame:
        """Predictors, R_P, R_N and Delta of the eligible selections, every selection calibrated without the held-out
        participants' labels."""
        key = frozenset(str(p) for p in held_out)
        if key in self._cache:
            return self._cache[key]
        temperatures = version_temperatures(self.raw, key)
        participants = self.raw[CLUSTER].to_numpy()
        neural = rows_at_temperatures(self.raw["p_neural"], participants, temperatures["neural"])
        prior = rows_at_temperatures(self.raw["p_lm"], participants, temperatures["prior"])
        shares = source_shares(neural, prior, 1.0)
        inputs = {"selections": self.selections, "neural": neural, "prior": prior, "shares": shares,
                  "summaries": conventional_summaries(neural, prior, shares["fused"]),
                  "emitted": shares["fused"].argmax(axis=1)}
        frame = ni.predictor_frame(inputs, self.flash)
        t_lm = np.array([temperatures["prior"][str(p)] for p in participants[self.positions]])
        permuted = ni.tempered_permuted_priors(self.prior_matrix, self.index, t_lm)
        rates = ni.intervention_rates(neural[self.positions], prior[self.positions], list(permuted),
                                      [neural[c] for c in self.candidates], rng=np.random.default_rng(SEED))
        if len(rates) != len(self.positions):
            raise RuntimeError(f"{self.decoder}: an eligible selection lost its intervention")
        data = frame.iloc[self.positions].reset_index(drop=True)
        for column in ("r_prior", "r_neural", "delta"):
            data[column] = rates[column].to_numpy()
        self._cache[key] = data
        return data


def stored_data(decoder: str, priors, draws, prior_matrix, lookup, positions, candidates) -> pd.DataFrame:
    """The frame ncf_intervention.decoder_block analyses, built by its own code (the stored calibration)."""
    inputs = ni.calibrated_inputs(decoder, priors, draws, prior_matrix, lookup)
    selections, signals = inputs["selections"], inputs["signals"]
    neural, prior = inputs["neural"], inputs["prior"]
    frame = ni.predictor_frame(inputs, ni._flash_table(decoder, selections))
    contexts = nc.draw_context_matrix(draws, positions, selections["context_prefix"].to_numpy()[positions])
    index = np.vectorize(lookup.__getitem__)(contexts)
    t_lm = signals["t_lm_used"].to_numpy(dtype=float)[positions]
    permuted = ni.tempered_permuted_priors(prior_matrix, index, t_lm)
    rates = ni.intervention_rates(neural[positions], prior[positions], list(permuted),
                                  [neural[c] for c in candidates], rng=np.random.default_rng(SEED))
    data = frame.iloc[positions].reset_index(drop=True)
    for column in ("r_prior", "r_neural", "delta"):
        data[column] = rates[column].to_numpy()
    return data


def frame_gap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Largest absolute difference over the numeric columns of two frames of the same columns and rows."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        raise RuntimeError("the two frames differ in columns or rows")
    numeric = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
    return float(np.nanmax(np.abs(a[numeric].to_numpy(dtype=float) - b[numeric].to_numpy(dtype=float))))


def outer_folds(groups: np.ndarray) -> list:
    """The folds of ncf_intervention.cross_fitted_residuals: GroupKFold(5) over the eligible rows, no shuffling."""
    return list(GroupKFold(n_splits=N_FOLDS).split(np.zeros((len(groups), 1)), groups=groups))


def own_fold_data(frames: DecoderFrames, groups: np.ndarray, folds: list, stored: pd.DataFrame) -> pd.DataFrame:
    """Every eligible row from the version of the outer fold it sits in."""
    out = stored.copy()
    numeric = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]
    for _, test in folds:
        version = frames.data(set(groups[test]))
        out.loc[test, numeric] = version[numeric].to_numpy(dtype=float)[test]
    return out


# ---------------------------------------------------------------- cross-fitting with one version per fold


def fold_model(version: pd.DataFrame, target: str, covariates, train_rows: np.ndarray) -> HistGradientBoostingRegressor:
    """The residual model of one fold: fitted on the training participants' rows of the fold's version."""
    model = HistGradientBoostingRegressor(random_state=0)
    model.fit(version[list(covariates)].to_numpy(dtype=float)[train_rows],
              version[target].to_numpy(dtype=float)[train_rows])
    return model


def strict_cross_fit(version_of, groups: np.ndarray, target: str, covariates, rows: np.ndarray) -> np.ndarray:
    """Out-of-fold residuals of ``target`` on ``covariates`` over ``rows`` (positions in the eligible frame; NaN elsewhere).

    ncf_intervention.cross_fitted_residuals with fold k's rows read in fold k's version: the model is fitted on the training
    participants' rows of the version and predicts the held-out participants' rows of the same version."""
    rows = np.asarray(rows)
    held = groups[rows]
    out = np.full(len(groups), np.nan)
    with threadpool_limits(limits=1, user_api="openmp"):
        for train, test in GroupKFold(n_splits=N_FOLDS).split(np.zeros((len(rows), 1)), groups=held):
            version = version_of(set(held[test]))
            matrix = version[list(covariates)].to_numpy(dtype=float)
            values = version[target].to_numpy(dtype=float)
            tr, te = rows[train], rows[test]
            if not (np.isfinite(matrix[rows]).all() and np.isfinite(values[rows]).all()):
                raise RuntimeError("a version holds a missing value in the rows being cross-fitted")
            model = fold_model(version, target, covariates, tr)
            out[te] = values[te] - model.predict(matrix[te])
    if not np.isfinite(out[rows]).all():
        raise RuntimeError("a row received no out-of-fold prediction")
    return out


def _refit_chunk(arguments) -> list:
    x, y, covariates, fold_of_row, blocks, chunk = arguments
    out = []
    with threadpool_limits(limits=1, user_api="openmp"):
        for drawn in chunk:
            rows = np.concatenate([blocks[c] for c in drawn])
            fold = fold_of_row[rows]
            residual_x = np.full(len(rows), np.nan)
            residual_y = np.full(len(rows), np.nan)
            for k in range(len(covariates)):
                test = np.flatnonzero(fold == k)
                if not len(test):
                    continue
                train = np.flatnonzero(fold != k)
                for values, store in ((x[k], residual_x), (y[k], residual_y)):
                    model = HistGradientBoostingRegressor(random_state=0)
                    model.fit(covariates[k][rows[train]], values[rows[train]])
                    store[test] = values[rows[test]] - model.predict(covariates[k][rows[test]])
            out.append(ni.spearman(residual_x, residual_y))
    return out


def fixed_fold_refit(versions: list, fold_of_row: np.ndarray, groups: np.ndarray, point: float, fixed_draws: np.ndarray,
                     workers: int, n_replicates: int) -> dict:
    """The headline partial with the residual models refitted on each of the first ``n_replicates`` participant draws,
    the outer folds fixed and each fold's models read in that fold's version (``versions[k]``)."""
    started = time.time()
    names, draws = replicate_draws(groups, N_BOOTSTRAP, SEED)
    position = {name: index for index, name in enumerate(names)}
    codes = np.array([position[g] for g in groups])
    blocks = [np.flatnonzero(codes == index) for index in range(len(names))]
    x = [v[NCF].to_numpy(dtype=float) for v in versions]
    y = [v["delta"].to_numpy(dtype=float) for v in versions]
    covariates = [v[list(CONVENTIONAL)].to_numpy(dtype=float) for v in versions]
    if not all(np.isfinite(a).all() for a in x + y + covariates):
        raise RuntimeError("a version holds a missing value; rows would have to be dropped")
    selected = draws[:n_replicates]
    chunks = [selected[i::workers] for i in range(workers)]
    order = [np.arange(n_replicates)[i::workers] for i in range(workers)]
    arguments = [(x, y, covariates, fold_of_row, blocks, chunk) for chunk in chunks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_refit_chunk, arguments))
    refit = np.full(n_replicates, np.nan)
    for index, values in zip(order, results):
        refit[index] = values
    fixed = np.asarray(fixed_draws[:n_replicates], dtype=float)
    finite = refit[np.isfinite(refit)]
    return {
        "n_replicates": int(n_replicates),
        "replicates": f"the first {n_replicates} of the {N_BOOTSTRAP} run_stats.cluster_bootstrap draws, outer folds fixed",
        "refit_mean": float(finite.mean()),
        "refit_sd": float(finite.std(ddof=1)),
        "fixed_residual_sd_same_replicates": float(np.nanstd(fixed, ddof=1)),
        "sd_ratio_refit_over_fixed_same_replicates": float(finite.std(ddof=1) / np.nanstd(fixed, ddof=1)),
        "refit_percentile_interval": mc._interval(refit, point),
        "refit_two_sided_p": ni.bootstrap_p(refit),
        "seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------- the analysis of ncf_intervention on strict residuals


def strict_primary_analysis(frames: DecoderFrames, data: pd.DataFrame, folds: list, stored: pd.DataFrame, workers: int,
                            n_refit: int, stored_q1_point: float) -> tuple:
    """ncf_intervention.primary_analysis with the residuals cross-fitted over fold versions."""
    groups = data[CLUSTER].to_numpy()
    cache: dict = {}

    def residuals(target: str, covariates: tuple, rows: np.ndarray) -> np.ndarray:
        key = (target, covariates, rows.tobytes())
        if key not in cache:
            cache[key] = strict_cross_fit(frames.data, groups, target, covariates, rows)
        return cache[key]

    core = ni._finite_rows(data, (NCF,) + CONVENTIONAL)
    conventional = tuple(CONVENTIONAL)
    partials, covariates_of, rows_of = {}, {}, {}
    log("strict cross-fitted residuals: Q1 and share variants")
    for name in ni.SHARE_VARIANTS:
        rows = ni._finite_rows(data, (name,) + conventional)
        partials[name] = (residuals(name, conventional, rows), residuals("delta", conventional, rows))
        covariates_of[name], rows_of[name] = conventional, rows
    log("strict cross-fitted residuals: conventional partials")
    for name in CONVENTIONAL:
        others = tuple(c for c in CONVENTIONAL if c != name) + (NCF,)
        partials[name] = (residuals(name, others, core), residuals("delta", others, core))
        covariates_of[name], rows_of[name] = others, core
    statistics = ni.RankStatistics(data, "delta", ni.PREDICTORS, partials, conventional_partials=CONVENTIONAL)
    point = statistics(np.arange(len(data)))
    log(f"bootstrap ({N_BOOTSTRAP} replicates)")
    started = time.time()
    replicates, draws, blocks = ni.bootstrap_statistics(statistics, groups)
    seconds = time.time() - started
    ni._check_bootstrap_draws(replicates, data, *partials[NCF], f"partial:{NCF}")

    q1 = ni.partial_entry(point, replicates, NCF, ni.PREDICTOR_SIGN[NCF], rows_of[NCF], data, conventional)
    q1["n_ncf_missing_excluded"] = int(len(data) - len(rows_of[NCF]))
    q1["statistic"] = ("cross-fitted partial Spearman of the prior share (1 - NCF) with Delta given the conventional "
                       "set, each fold's models fitted and applied in that fold's strictly nested version")
    fold_of_row = np.empty(len(data), dtype=int)
    for k, (_, test) in enumerate(folds):
        fold_of_row[test] = k
    versions = [frames.data(set(groups[test])) for _, test in folds]
    log(f"strict refit check ({n_refit} replicates, {workers} workers)")
    q1["refit_check"] = fixed_fold_refit(versions, fold_of_row, groups, point[f"partial:{NCF}"],
                                         replicates[f"partial:{NCF}"], workers, n_refit)
    q1["holm_input"] = ni.holm_input({"refit_two_sided_p": q1["refit_check"]["refit_two_sided_p"],
                                      "n_replicates": q1["refit_check"]["n_replicates"]})
    log("refit check on the stored calibration, outer folds fixed")
    stored_point = ni.spearman(*(strict_cross_fit(lambda held: stored, groups, t, conventional, core)[core]
                                 for t in (NCF, "delta")))
    q1["refit_check_stored_calibration_fixed_folds"] = fixed_fold_refit(
        [stored] * N_FOLDS, fold_of_row, groups, stored_point, replicates[f"partial:{NCF}"], workers, n_refit)
    q1["refit_check_stored_calibration_fixed_folds"]["point_estimate_on_stored_frame"] = stored_point
    if abs(stored_point - stored_q1_point) > POINT_TOLERANCE:
        raise RuntimeError(f"the cross-fit on the stored frame gives {stored_point}, the stored digest {stored_q1_point}")

    partial_conventional = {}
    for name in CONVENTIONAL:
        entry = ni.partial_entry(point, replicates, name, ni.PREDICTOR_SIGN[name], rows_of[name], data,
                                 covariates_of[name])
        entry["abs_partial_ncf_minus_abs_partial"] = ni._with_intervals(point, replicates,
                                                                        f"abs_partial_ncf_minus:{name}")
        partial_conventional[name] = entry
    variants = {}
    for name in ni.SHARE_VARIANTS:
        entry = ni.partial_entry(point, replicates, name, ni.PREDICTOR_SIGN[name], rows_of[name], data,
                                 covariates_of[name])
        entry["n_missing_excluded"] = int(len(data) - len(rows_of[name]))
        variants[name] = entry
    blocks_out = {
        "spearman_with_delta": ni.marginal_block(point, replicates, ni.PREDICTORS),
        "auroc_prior_dominant": ni.auroc_block(point, replicates, ni.PREDICTORS, data["delta"].to_numpy() > 0),
        "q1": q1,
        "partial_conventional": partial_conventional,
        "divergence_variants": variants,
    }
    return blocks_out, {"bootstrap_seconds": round(seconds, 1)}


# ---------------------------------------------------------------- comparison with the stored digest


def leaf_differences(stored, strict, path: str = "") -> dict:
    """Every numeric leaf of ``stored`` beside the strict value at the same path."""
    if isinstance(stored, dict):
        out = {}
        if not isinstance(strict, dict):
            return out
        for key, value in stored.items():
            if key in SKIPPED_KEYS or key not in strict:
                continue
            out.update(leaf_differences(value, strict[key], f"{path}.{key}" if path else str(key)))
        return out
    if isinstance(stored, (int, float)) and not isinstance(stored, bool) and isinstance(strict, (int, float)):
        return {path: {"stored": stored, "strict": strict, "strict_minus_stored": strict - stored}}
    return {}


def decoder_block(decoder: str, priors, draws, prior_matrix, lookup, positions, candidates, stored_block: dict,
                  workers: int, n_refit: int) -> dict:
    started = time.time()
    frames = DecoderFrames(decoder, priors, draws, prior_matrix, lookup, positions, candidates)
    log(f"{decoder}: the frame by the stored code")
    stored = stored_data(decoder, priors, draws, prior_matrix, lookup, positions, candidates)
    gap = frame_gap(frames.data([]), stored)
    if gap > POINT_TOLERANCE:
        raise RuntimeError(f"{decoder}: with nobody held out the frame differs from the stored one by {gap}")
    groups = stored[CLUSTER].to_numpy()
    folds = outer_folds(groups)
    log(f"{decoder}: {len(folds)} outer folds, versions")
    data = own_fold_data(frames, groups, folds, stored)
    shift = {c: float(np.abs(data[c].to_numpy(dtype=float) - stored[c].to_numpy(dtype=float)).max())
             for c in list(ni.PREDICTORS) + ["r_prior", "r_neural", "delta"]}
    mean_shift = {c: float(np.abs(data[c].to_numpy(dtype=float) - stored[c].to_numpy(dtype=float)).mean())
                  for c in list(ni.PREDICTORS) + ["r_prior", "r_neural", "delta"]}
    blocks, meta = strict_primary_analysis(frames, data, folds, stored, workers, n_refit,
                                           stored_block["q1"]["raw_rho"]["estimate"])
    out = {
        "decoder": decoder,
        "n_selections": int(len(data)),
        "n_participants": int(data[CLUSTER].nunique()),
        "held_out_participants_by_fold": [sorted(set(groups[test])) for _, test in folds],
        "delta": ni.distribution(data),
        "rates": ni.rates_summary(data),
        **blocks,
        "checks": {"nobody_held_out_equals_stored_frame_max_abs_difference": gap, **meta},
        "max_abs_difference_from_stored_frame": shift,
        "mean_abs_difference_from_stored_frame": mean_shift,
    }
    out["strict_minus_stored"] = leaf_differences(stored_block, out)
    out["seconds"] = round(time.time() - started, 1)
    log(f"{decoder}: done in {out['seconds']:.0f} s")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--refit-replicates", type=int, default=ni.REFIT_REPLICATES)
    parser.add_argument("--decoders", default=",".join(ni.DECODERS))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--allow-unpinned-environment", dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    output = digest_output(args.output)
    require_pinned_environment(allow=args.allow_unpinned)
    threads = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    decoders = [d.strip() for d in args.decoders.split(",") if d.strip()]
    complete = decoders == list(ni.DECODERS) and args.refit_replicates == ni.REFIT_REPLICATES
    if not complete and output.resolve() == DIGEST.resolve():
        raise SystemExit("a smoke run writes to another --output than the digest's name")
    started = time.time()
    stored = json.loads(STORED_DIGEST.read_text())
    provenance = {**code_provenance(), "environment": {**environment(), "machine": platform.machine()},
                  "blas_threads": threads}
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    draws = pd.read_parquet(ni.DRAWS)
    prior_matrix, lookup = nc._prior_matrix(priors)
    baseline = mc._load_selections("logistic")
    positions, candidates, eligibility = ni.eligible_selections(baseline, draws["selection_row_id"].unique())
    log(f"eligible static selections: {eligibility}")
    blocks = {d: decoder_block(d, priors, draws, prior_matrix, lookup, positions, candidates,
                               stored["by_decoder"][d], args.workers, args.refit_replicates) for d in decoders}
    inputs = ["selections.parquet", f"selections_{ni.HEADLINE}.parquet", "priors.parquet", ni.DRAWS.name] + \
             [f"flash_{d}.parquet" for d in decoders]
    digest = {
        "description": "Table S47's dual-source intervention and cross-fitted residual models under strictly nested "
                       "calibration: every outer fold of the cross-fit has its own version of the predictors and of "
                       "R_P, R_N and Delta, built on temperatures fitted on that fold's training participants only",
        "procedure": {
            "folds": "the folds of ncf_intervention.cross_fitted_residuals: GroupKFold(5) over the eligible selections, "
                     "no shuffling",
            "versions": "for fold k, authorship.strict_frames: training participants' temperatures from an inner "
                        "cross-fit over the training participants, held-out participants at the temperature fitted on "
                        "all training participants; predictors, R_P (stored permuted contexts at the selection's own "
                        "prior temperature) and R_N (the same pool draws, seed 20260726) recomputed in the version",
            "residual_models": "HistGradientBoostingRegressor(random_state=0) fitted on the training participants' rows of "
                               "fold k's version and applied to the held-out rows of the same version",
            "statistics": "ncf_intervention's rank statistics and participant-cluster bootstrap (2,000 replicates, seed "
                          "20260726) on the pooled out-of-fold residuals, each row read in its own held-out version",
            "refit_check": "200 replicates (the first 200 participant draws) with the models refitted on the drawn "
                           "participants' rows of each fold's version, outer folds fixed (the stored refit check draws a "
                           "new fold split in every replicate); the same on the stored frame is reported beside it",
            "not_repeated": "the flash-sequence bootstrap sensitivity",
        },
        "stored_digest": {"file": STORED_DIGEST.name, "sha256": sha256_file(STORED_DIGEST)},
        "basis": f"reference prior {PRIMARY_PRIOR}, beta 1; static selections",
        "decoders": decoders,
        "eligibility": eligibility,
        "by_decoder": blocks,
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
