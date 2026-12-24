"""Save the decoder evidence of every flash behind every selection posterior.

For each recording session one decoder is fitted from that session's calibration (Train) files,
exactly as in scripts/build_analysis_frame.py (logistic) and
scripts/build_strong_decoder_selections.py (xdawn_riemann, eegnet): the same session loop, the
same calibration fallback and the same skip rules. Every Test-phase selection is then written
with the score, the symbols lit, the onset time, the stimulus code, the sequence index and the
artefact flag of each of its flashes, so a posterior can be rebuilt after any number of flashes.

The table is written to output/intermediate/flash_<decoder>.parquet only if it reproduces the
stored selection table: the same (relative_path, trial_number) keys, and a posterior rebuilt from
the artefact-free flashes that matches the stored p_neural to 1e-12 for every row. A table that
does not is written next to it as flash_<decoder>.unverified.parquet and the script exits 1.

swlda8, swlda8_oof, swlda8_pooled and swlda16 are the reconstruction of the source studies'
online classifier (authorship/swlda.py). swlda8 (eight online channels) and swlda16 (16 shared
channels) fit one classifier per session and Test condition on that condition's calibration files
when the session has them; the session's other conditions share one classifier fitted on all of
the session's calibration files, or on the participant's pool (the fallback above) when the
session has none. swlda8_oof is swlda8 with score densities fitted on out-of-fold calibration
scores; swlda8_pooled fits one classifier per session on all of its calibration files. A fit of
the eight online channels whose stepwise regression enters no feature is refitted on the 16
shared channels (same calibration files, same score densities); the summary row of that fit
records channel_fallback and the channels used, and n_channel_fallback_fits counts such fits.
Any other fit error is not retried. The flashes of the SWLDA variants are cut as online (raw EEG,
0 to 0.8 s, no baseline or artefact rule);
flash_scores holds each flash's log likelihood ratio and flash_raw_scores its classifier output
w . x. They have no stored posterior to reproduce, so the check is that the written keys equal
those of selections.parquet: a session or condition that cannot be fitted is a failure unless that
table lacks it too. They also write selections_<decoder>.parquet, row-aligned to
selections.parquet, with p_neural from the log likelihood ratios of all flashes and
static_online_symbol from the static online rule on the raw scores, and
swlda_summary_<decoder>.json, which records the calibration scope and files of every fit.

Usage: python scripts/build_flash_evidence.py
           --decoder {logistic,xdawn_riemann,eegnet,swlda8,swlda8_oof,swlda8_pooled,swlda16}
           --workers N [--sessions Study:participant:session ...]
"""

from __future__ import annotations

import os

# The stored selection tables were fitted with single-threaded linear algebra; with several BLAS
# threads the logistic refit of a larger session converges to a slightly different solution
# (posterior differences near 1e-3). Fix the thread counts before numpy is imported, here and
# in every worker process (workers inherit the environment).
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import json
import multiprocessing
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from authorship.paths import companion_root  # noqa: E402

COMPANION = companion_root()
sys.path.insert(0, str(COMPANION / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from bigp3_als.edf import SHARED_EEG_CHANNELS  # noqa: E402

from authorship.context import add_context  # noqa: E402
from authorship.decoder import fit_session_decoder  # noqa: E402
from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.provenance import code_sha  # noqa: E402
from authorship.neural_posterior import (  # noqa: E402
    ONLINE,
    accumulate_evidence,
    build_selection_flash_records,
)
from authorship.swlda import (  # noqa: E402
    IN_SAMPLE,
    MAX_STEPS,
    NoFeatureSelected,
    ONLINE_CHANNELS,
    OUT_OF_FOLD,
    P_ENTER,
    P_REMOVE,
    fit_swlda_session_decoder,
    static_online_selection,
)
from build_analysis_frame import CACHE_ROOT, OUTPUT, index_sources  # noqa: E402
from build_strong_decoder_selections import (  # noqa: E402
    align_to_baseline,
    fit_strong_session_decoder,
)



class SwldaVariant(NamedTuple):
    channels: tuple[str, ...]
    per_condition: bool
    kde_scores: str


SWLDA_VARIANTS = {
    "swlda8": SwldaVariant(ONLINE_CHANNELS, True, IN_SAMPLE),
    "swlda8_oof": SwldaVariant(ONLINE_CHANNELS, True, OUT_OF_FOLD),
    "swlda8_pooled": SwldaVariant(ONLINE_CHANNELS, False, IN_SAMPLE),
    "swlda16": SwldaVariant(tuple(SHARED_EEG_CHANNELS), True, IN_SAMPLE),
}
DECODERS = ("logistic", "xdawn_riemann", "eegnet", *SWLDA_VARIANTS)
CHANNEL_FALLBACK = tuple(SHARED_EEG_CHANNELS)  # refit of an 8-channel fit that enters no feature
KEY_COLUMNS = ["relative_path", "trial_number"]
CONDITION_SCOPE, SESSION_SCOPE, PARTICIPANT_SCOPE = "condition", "session", "participant"
FIT_COLUMNS = [
    "session", "study", "participant_id", "session_id", "condition", "fit", "calibration_scope",
    "calibration_fallback", "n_calibration_files", "calibration_files", "channel_fallback", "channels",
    "train_auc", "n_selected_features", "n_steps", "stepwise_converged", "n_target", "n_nontarget",
]
FLASH_COLUMNS = [
    "flash_scores",
    "flash_raw_scores",
    "flash_masks",
    "flash_onset_s",
    "stimulus_code",
    "sequence_index",
    "artifact_free",
]
SESSION_COLUMNS = ["study", "participant_id", "session_id"]
TOLERANCE = 1e-12
MAX_WORKERS = 4
SessionKey = tuple[str, str, str]


def stored_selections_path(decoder: str) -> Path:
    """The selection table the flash records must reproduce (the logistic one is the baseline)."""
    return OUTPUT / ("selections.parquet" if decoder == "logistic" else f"selections_{decoder}.parquet")


def fit_decoder(decoder: str, train_paths: list[Path]):
    if decoder == "logistic":
        return fit_session_decoder(train_paths)
    if decoder in SWLDA_VARIANTS:
        variant = SWLDA_VARIANTS[decoder]
        return fit_swlda_session_decoder(train_paths, channels=variant.channels, kde_scores=variant.kde_scores)
    return fit_strong_session_decoder(train_paths, classifier=decoder)


def fit_decoder_with_channel_fallback(decoder: str, train_paths: list[Path]):
    """fit_decoder, with the 16-shared-channel refit for an 8-channel SWLDA fit that enters no feature.

    Returns (decoder, channel_fallback). Only NoFeatureSelected on a variant that does not already
    use the shared channels triggers the refit (same calibration files and score densities); any
    other error, and a failing refit, propagates.
    """
    try:
        return fit_decoder(decoder, train_paths), False
    except NoFeatureSelected:
        variant = SWLDA_VARIANTS.get(decoder)
        if variant is None or variant.channels == CHANNEL_FALLBACK:
            raise
        fitted = fit_swlda_session_decoder(
            train_paths, channels=CHANNEL_FALLBACK, kde_scores=variant.kde_scores
        )
        return fitted, True


class _RawScoreView:
    """Hands the flash-record builder the SWLDA classifier output w . x of every flash."""

    def __init__(self, decoder) -> None:
        self.decoder = decoder

    def score_epochs(self, epochs: np.ndarray) -> np.ndarray:
        return self.decoder.raw_scores(epochs)


def with_log_likelihood_ratios(records: pd.DataFrame, decoder) -> pd.DataFrame:
    """Move the raw scores to flash_raw_scores and put their log likelihood ratios in flash_scores.

    The ratio of a flash depends only on its own raw score, so this equals decoder.score_epochs
    on the same epochs.
    """
    out = records.copy()
    raw = [np.asarray(scores, dtype=float) for scores in records["flash_scores"]]
    out["flash_scores"] = [decoder.kde.log_likelihood_ratio(scores).tolist() for scores in raw]
    out.insert(list(out.columns).index("flash_scores") + 1, "flash_raw_scores", [s.tolist() for s in raw])
    return out


def swlda_flash_records(edf_path: Path, relative_path: str, decoder) -> pd.DataFrame:
    """Flash records of one Test file under the online epoching and the SWLDA decoder."""
    records = build_selection_flash_records(
        edf_path, relative_path, _RawScoreView(decoder), preprocessing=ONLINE, channels=decoder.channels
    )
    if records.empty:
        return records
    return with_log_likelihood_ratios(records, decoder)


def describe_decoder(decoder) -> dict[str, object]:
    """Fit facts of an SWLDA decoder beyond its AUC."""
    return {
        "n_selected_features": len(decoder.model.selected),
        "n_steps": int(decoder.model.n_steps),
        "stepwise_converged": bool(decoder.model.converged),
        "n_target": int(decoder.n_target),
        "n_nontarget": int(decoder.n_nontarget),
    }


def plan_sessions(
    only_sessions: set[SessionKey] | None = None,
) -> tuple[list[tuple[SessionKey, list[Path], bool, list[Path]]], list[dict[str, object]]]:
    """The build_analysis_frame session loop: sessions with Test files, calibration fallback.

    Returns the sessions to fit as (key, calibration files, fallback used, Test files) and the
    sessions skipped because no calibration is available.
    """
    index = index_sources()
    participant_train: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for (study, participant, _session), entry in index.items():
        participant_train[(study, participant)].extend(entry["Train"])

    keys = sorted(key for key, entry in index.items() if entry["Test"])
    if only_sessions is not None:
        unknown = sorted(":".join(key) for key in only_sessions - set(keys))
        if unknown:
            raise SystemExit(f"sessions not found (or without Test files): {unknown}")
        keys = [key for key in keys if key in only_sessions]
    plan: list[tuple[SessionKey, list[Path], bool, list[Path]]] = []
    skipped: list[dict[str, object]] = []
    for key in keys:
        study, participant, _session = key
        entry = index[key]
        train_paths = entry["Train"]
        fallback = False
        if not train_paths:
            train_paths = [
                path for path in participant_train[(study, participant)] if path not in entry["Test"]
            ]
            fallback = True
        if not train_paths:
            skipped.append({"session": ":".join(key), "reason": "no_calibration_available"})
            continue
        plan.append((key, train_paths, fallback, entry["Test"]))
    return plan, skipped


def run_session(task: tuple[SessionKey, list[Path], bool, list[Path], str]) -> dict[str, object]:
    """Fit one session's decoder and build the flash records of its Test files."""
    key, train_paths, fallback, test_paths, decoder_name = task
    result: dict[str, object] = {"key": key, "frames": [], "skipped": [], "train_auc": None}
    try:
        decoder = fit_decoder(decoder_name, train_paths)
    except ValueError as error:
        result["skipped"].append({"session": ":".join(key), "reason": str(error)})
        return result
    result["train_auc"] = float(decoder.train_auc)
    result["calibration_fallback"] = fallback
    for path in test_paths:
        relative = path.relative_to(CACHE_ROOT).as_posix()
        try:
            result["frames"].append(build_selection_flash_records(path, relative, decoder))
        except ValueError as error:
            result["skipped"].append({"session": relative, "reason": str(error)})
    return result


class CalibrationAssignment(NamedTuple):
    """Test conditions of one session that share one SWLDA fit, and the files it is fitted on."""

    conditions: tuple[str, ...]
    train_paths: list[Path]
    scope: str
    test_paths: list[Path]


def _condition_of(path: Path) -> str:
    # bigP3BCI-data/<study>/<participant>/<session>/<Train|Test>/<condition>/<file>.edf
    return path.parent.name


def calibration_assignments(
    train_paths: list[Path], participant_fallback: bool, test_paths: list[Path], per_condition: bool
) -> list[CalibrationAssignment]:
    """Which calibration files each Test condition of a session is fitted on.

    train_paths and participant_fallback come from plan_sessions: the session's own calibration
    files, or the participant's pool when the session has none. Per condition: the session's
    files of that condition ("condition") when there are any; the conditions without their own
    files share one fit on all of the session's files ("session"), or on the participant's pool
    ("participant"). Pooled: one fit on the session's files or the participant's pool for every
    condition. Conditions that would be fitted on the same files are never fitted twice.
    """
    base_scope = PARTICIPANT_SCOPE if participant_fallback else SESSION_SCOPE
    conditions = sorted({_condition_of(path) for path in test_paths})
    own_files = {
        condition: ([] if participant_fallback or not per_condition
                    else [path for path in train_paths if _condition_of(path) == condition])
        for condition in conditions
    }
    assignments = [
        CalibrationAssignment(
            (condition,), own_files[condition], CONDITION_SCOPE,
            [path for path in test_paths if _condition_of(path) == condition],
        )
        for condition in conditions
        if own_files[condition]
    ]
    shared = tuple(condition for condition in conditions if not own_files[condition])
    if shared:
        assignments.append(
            CalibrationAssignment(
                shared, list(train_paths), base_scope,
                [path for path in test_paths if _condition_of(path) in shared],
            )
        )
    return sorted(assignments, key=lambda assignment: assignment.conditions)


SwldaTask = tuple[SessionKey, CalibrationAssignment, str]


def plan_swlda_tasks(
    decoder: str, only_sessions: set[SessionKey] | None = None
) -> tuple[list[SwldaTask], list[dict[str, object]]]:
    """The session loop of plan_sessions, split into one task per SWLDA fit."""
    plan, skipped = plan_sessions(only_sessions)
    per_condition = SWLDA_VARIANTS[decoder].per_condition
    tasks: list[SwldaTask] = []
    for key, train_paths, fallback, test_paths in plan:
        for assignment in calibration_assignments(train_paths, fallback, test_paths, per_condition):
            tasks.append((key, assignment, decoder))
    return tasks, skipped


def run_swlda_task(task: SwldaTask) -> dict[str, object]:
    """Fit one SWLDA classifier and build the flash records of the Test files it serves."""
    key, assignment, decoder_name = task
    session = ":".join(key)
    label = f"{session}/{'+'.join(assignment.conditions)}"
    result: dict[str, object] = {"key": key, "label": label, "frames": [], "skipped": [], "fits": [],
                                 "train_auc": None}
    calibration = {
        "calibration_scope": assignment.scope,
        "calibration_fallback": assignment.scope == PARTICIPANT_SCOPE,
        "n_calibration_files": len(assignment.train_paths),
        "calibration_files": [path.name for path in assignment.train_paths],
    }
    try:
        decoder, channel_fallback = fit_decoder_with_channel_fallback(decoder_name, assignment.train_paths)
    except ValueError as error:
        result["skipped"].append(
            {"session": session, "conditions": list(assignment.conditions), **calibration, "reason": str(error)}
        )
        return result
    result["train_auc"] = float(decoder.train_auc)
    fit = {
        "fit": label, **calibration, "channel_fallback": channel_fallback,
        "channels": list(decoder.channels), "train_auc": float(decoder.train_auc),
        **describe_decoder(decoder),
    }
    result["fits"] = [
        {"session": session, **dict(zip(SESSION_COLUMNS, key)), "condition": condition, **fit}
        for condition in assignment.conditions
    ]
    for path in assignment.test_paths:
        relative = path.relative_to(CACHE_ROOT).as_posix()
        try:
            result["frames"].append(swlda_flash_records(path, relative, decoder))
        except ValueError as error:
            result["skipped"].append({"session": relative, "reason": str(error)})
    return result


def verify_against_stored(
    records: pd.DataFrame, stored: pd.DataFrame, tolerance: float = TOLERANCE
) -> dict[str, object]:
    """Compare the records with the stored selection table: keys, then rebuilt posteriors."""
    built_keys = set(map(tuple, records[KEY_COLUMNS].itertuples(index=False)))
    stored_keys = set(map(tuple, stored[KEY_COLUMNS].itertuples(index=False)))
    missing = sorted(stored_keys - built_keys)
    extra = sorted(built_keys - stored_keys)
    duplicated = int(records.duplicated(KEY_COLUMNS).sum())
    stored_posterior = {
        (relative, trial): np.asarray(posterior, dtype=float)
        for relative, trial, posterior in zip(
            stored["relative_path"], stored["trial_number"], stored["p_neural"]
        )
    }
    differences: list[tuple[float, str, int]] = []
    over_by_session: Counter = Counter()
    n_shape_mismatch = 0
    for row in records.itertuples(index=False):
        key = (row.relative_path, row.trial_number)
        if key not in stored_posterior:
            continue
        rebuilt = posterior_path(
            np.asarray(row.flash_scores),
            unpack_membership(np.asarray(row.flash_masks)),
            np.asarray(row.artifact_free, dtype=bool),
        )[-1]
        stored_row = stored_posterior[key]
        if rebuilt.shape != stored_row.shape:
            # a stored posterior of another length is a mismatch, never a broadcast comparison
            n_shape_mismatch += 1
            difference = float("nan")
        else:
            difference = float(np.max(np.abs(rebuilt - stored_row)))
        differences.append((difference, row.relative_path, row.trial_number))
        if not difference <= tolerance:  # NaN is not within tolerance
            over_by_session[f"{row.study}:{row.participant_id}:{row.session_id}"] += 1
    # NaN-aware ordering: a row whose difference is not a number is the worst row
    worst = (
        max(differences, key=lambda item: (np.isnan(item[0]), 0.0 if np.isnan(item[0]) else item[0]))
        if differences
        else (float("nan"), "", -1)
    )
    n_over = int(sum(not difference <= tolerance for difference, _, _ in differences))
    return {
        "n_records": int(len(records)),
        "n_stored": int(len(stored)),
        "n_missing_keys": len(missing),
        "n_extra_keys": len(extra),
        "n_duplicate_keys": duplicated,
        "missing_keys": [list(key) for key in missing[:10]],
        "extra_keys": [list(key) for key in extra[:10]],
        "n_compared": len(differences),
        "max_abs_difference": worst[0],
        "worst_row": [worst[1], worst[2]],
        "n_over_tolerance": n_over,
        "n_over_tolerance_by_session": dict(sorted(over_by_session.items())),
        "n_non_finite_difference": int(sum(np.isnan(difference) for difference, _, _ in differences)),
        "n_shape_mismatch": n_shape_mismatch,
        "tolerance": tolerance,
        "passed": bool(
            not missing and not extra and not duplicated and differences and n_over == 0
        ),
    }


def write_records(records: pd.DataFrame, output_dir: Path, name: str, passed: bool) -> Path:
    """Write the records under their verified or unverified name and remove the other one.

    A run leaves exactly one table of this name behind: a failing run does not keep an earlier
    verified table, and a passing run does not keep a stale unverified one.
    """
    verified = output_dir / f"{name}.parquet"
    unverified = output_dir / f"{name}.unverified.parquet"
    target, stale = (verified, unverified) if passed else (unverified, verified)
    stale.unlink(missing_ok=True)
    records.to_parquet(target, index=False)
    return target


def _session_condition_of(relative_path: str) -> str:
    # bigP3BCI-data/<study>/<participant>/<session>/Test/<condition>/<file>.edf
    parts = relative_path.split("/")
    return ":".join(parts[1:4]) + "/" + (parts[5] if len(parts) > 5 else "")


def check_keys(records: pd.DataFrame, baseline: pd.DataFrame) -> dict[str, object]:
    """The SWLDA check: the records carry exactly the baseline's (relative_path, trial_number)."""
    built = set(map(tuple, records[KEY_COLUMNS].itertuples(index=False)))
    wanted = set(map(tuple, baseline[KEY_COLUMNS].itertuples(index=False)))
    missing = sorted(wanted - built)
    extra = sorted(built - wanted)
    duplicated = int(records.duplicated(KEY_COLUMNS).sum())
    return {
        "n_records": int(len(records)),
        "n_baseline": int(len(baseline)),
        "n_missing_keys": len(missing),
        "n_extra_keys": len(extra),
        "n_duplicate_keys": duplicated,
        "missing_keys": [list(key) for key in missing[:10]],
        "extra_keys": [list(key) for key in extra[:10]],
        "n_missing_keys_by_session_condition": dict(
            sorted(Counter(_session_condition_of(key[0]) for key in missing).items())
        ),
        "passed": bool(len(records) and not missing and not extra and not duplicated),
    }


def swlda_selection_rows(records: pd.DataFrame) -> pd.DataFrame:
    """One row per selection: the record metadata, p_neural and static_online_symbol.

    p_neural accumulates the log likelihood ratios of all flashes from a uniform start (the
    online Bayesian posterior); static_online_symbol is the static online rule on the raw scores.
    """
    posteriors: list[list[float]] = []
    static: list[str] = []
    for llr, raw, masks in zip(records["flash_scores"], records["flash_raw_scores"], records["flash_masks"]):
        membership = unpack_membership(np.asarray(masks, dtype=np.int64))
        posteriors.append(accumulate_evidence(membership, np.asarray(llr, dtype=float)).tolist())
        static.append(SYMBOLS[static_online_selection(np.asarray(raw, dtype=float), membership)])
    rows = records.drop(columns=[column for column in FLASH_COLUMNS if column in records.columns]).copy()
    rows["p_neural"] = posteriors
    rows["static_online_symbol"] = static
    return rows


def build_swlda_selections(
    records: pd.DataFrame, fits: pd.DataFrame, baseline: pd.DataFrame
) -> pd.DataFrame:
    """The selection table of an SWLDA decoder, row-aligned and column-aligned to the baseline."""
    rows = add_context(swlda_selection_rows(records))
    rows = rows.merge(
        fits[SESSION_COLUMNS + ["condition", "train_auc", "calibration_fallback"]],
        on=SESSION_COLUMNS + ["condition"],
        how="left",
        validate="many_to_one",
    )
    rows = align_to_baseline(rows, baseline[KEY_COLUMNS])
    columns = list(baseline.columns) + ["static_online_symbol"]
    absent = [column for column in columns if column not in rows.columns]
    if absent:
        raise SystemExit(f"SWLDA selections lack baseline columns: {absent}")
    rows = rows[columns].reset_index(drop=True)
    posterior_matrix = np.stack(rows["p_neural"].to_numpy())
    if not np.allclose(posterior_matrix.sum(axis=1), 1.0):
        raise SystemExit("SWLDA posteriors do not sum to one")
    return rows


def finish_swlda(
    decoder: str,
    records: pd.DataFrame,
    fit_rows: list[dict[str, object]],
    skipped: list[dict[str, object]],
    only_sessions: set[SessionKey] | None,
) -> None:
    """Key check, flash and selection tables and the summary of an SWLDA run; exit 1 on failure.

    fit_rows holds one row per fitted (session, condition), from run_swlda_task.
    """
    baseline = pd.read_parquet(OUTPUT / "selections.parquet")
    if only_sessions is not None:
        wanted = pd.MultiIndex.from_frame(baseline[SESSION_COLUMNS]).isin(list(only_sessions))
        baseline = baseline[wanted].reset_index(drop=True)
    check = check_keys(records, baseline)
    suffix = "_subset" if only_sessions is not None else ""
    selections_path = OUTPUT / f"selections_{decoder}{suffix}.parquet"
    selections_path.unlink(missing_ok=True)  # a failed build must not leave an earlier table behind
    target = write_records(records, OUTPUT, f"flash_{decoder}{suffix}", bool(check["passed"]))
    fits = pd.DataFrame(fit_rows, columns=FIT_COLUMNS)
    fits = fits.sort_values(SESSION_COLUMNS + ["condition"], kind="stable").reset_index(drop=True)
    # a row that records no channel fallback (missing or None) is not a fallback
    fits["channel_fallback"] = [
        isinstance(flag, (bool, np.bool_)) and bool(flag) for flag in fits["channel_fallback"]
    ]
    if check["passed"]:
        build_swlda_selections(records, fits, baseline).to_parquet(selections_path, index=False)
    unique_fits = fits.drop_duplicates("fit")  # a pooled fit serves every condition of its session
    variant = SWLDA_VARIANTS[decoder]
    summary = {
        "decoder": decoder,
        "channels": list(variant.channels),
        "calibration_mode": "per session and condition" if variant.per_condition else "per session",
        "kde_scores": variant.kde_scores,
        "stepwise": {"p_enter": P_ENTER, "p_remove": P_REMOVE, "max_steps": MAX_STEPS},
        "code_sha": code_sha(),
        "sessions_requested": None if only_sessions is None else sorted(":".join(key) for key in only_sessions),
        "n_fits": int(len(unique_fits)),
        "n_sessions_fit": int(unique_fits["session"].nunique()),
        "n_session_conditions_fit": int(len(fits)),
        "calibration_scope_counts": {
            str(scope): int(count) for scope, count in sorted(Counter(fits["calibration_scope"]).items())
        },
        "n_skipped_entries": len(skipped),
        "train_auc_median": float(unique_fits["train_auc"].median()) if len(unique_fits) else None,
        "n_selected_features_median": (
            float(unique_fits["n_selected_features"].median()) if len(unique_fits) else None
        ),
        "n_fits_stopped_at_step_cap": int((~unique_fits["stepwise_converged"].astype(bool)).sum()),
        "n_channel_fallback_fits": int(unique_fits["channel_fallback"].sum()),
        "channel_fallback_fits": unique_fits.loc[unique_fits["channel_fallback"], "fit"].tolist(),
        "channel_fallback_channels": list(CHANNEL_FALLBACK) if variant.channels != CHANNEL_FALLBACK else None,
        "n_selections": int(len(records)),
        "n_flashes": int(records["flash_scores"].map(len).sum()),
        "key_check": check,
        "calibration": fits.to_dict(orient="records"),  # one row per fitted (session, condition)
        "skipped": skipped,
    }
    (OUTPUT / f"swlda_summary_{decoder}{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(
        {key: value for key, value in summary.items() if key not in ("skipped", "calibration")}, indent=2
    ))
    print(f"skipped entries: {len(skipped)}")
    if not check["passed"]:
        print(
            "key check FAILED (selections without a fitted classifier: "
            f"{check['n_missing_keys_by_session_condition']}); records written to {target.name}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"key check passed; records written to {target.name} and {selections_path.name}")


def complete_sequence_sizes(records: pd.DataFrame) -> dict[str, int]:
    """Histogram of sequence lengths, leaving out each selection's last (possibly cut) sequence."""
    sizes: Counter = Counter()
    for sequence in records["sequence_index"]:
        counts = np.bincount(np.asarray(sequence))
        sizes.update(counts[:-1].tolist())
    return {str(size): int(count) for size, count in sorted(sizes.items())}


def parse_sessions(values: list[str] | None) -> set[SessionKey] | None:
    if not values:
        return None
    sessions: set[SessionKey] = set()
    for value in values:
        parts = tuple(value.split(":"))
        if len(parts) != 3:
            raise SystemExit(f"--sessions expects Study:participant:session, got {value!r}")
        sessions.add(parts)  # type: ignore[arg-type]
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--decoder", choices=DECODERS, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--sessions",
        nargs="+",
        metavar="STUDY:PARTICIPANT:SESSION",
        help="restrict the run to these sessions (output is written with a _subset suffix)",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be between 1 and {MAX_WORKERS}")
    only_sessions = parse_sessions(args.sessions)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    swlda = args.decoder in SWLDA_VARIANTS
    if swlda:
        tasks, skipped = plan_swlda_tasks(args.decoder, only_sessions)
        worker = run_swlda_task
    else:
        plan, skipped = plan_sessions(only_sessions)
        tasks = [(key, train, fallback, test, args.decoder) for key, train, fallback, test in plan]
        worker = run_session

    frames: list[pd.DataFrame] = []
    decoder_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = {pool.submit(worker, task): task[0] for task in tasks}
        for position, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            key = result["key"]
            frames.extend(frame for frame in result["frames"] if not frame.empty)
            skipped.extend(result["skipped"])
            if swlda:
                fit_rows.extend(result["fits"])
            elif result["train_auc"] is not None:
                decoder_rows.append(
                    {"session": ":".join(key), "train_auc": result["train_auc"],
                     "calibration_fallback": result["calibration_fallback"]}
                )
            auc = result["train_auc"]
            label = result.get("label", ":".join(key))
            print(
                f"[{position}/{len(tasks)}] {label} auc={'n/a' if auc is None else f'{auc:.3f}'}",
                flush=True,
            )

    if not frames:
        if swlda:  # record why, then fail
            finish_swlda(args.decoder, pd.DataFrame(columns=KEY_COLUMNS + ["flash_scores"]),
                         fit_rows, skipped, only_sessions)
        raise SystemExit("no flash records were built")
    records = pd.concat(frames, ignore_index=True)
    records = records.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
    if swlda:
        finish_swlda(args.decoder, records, fit_rows, skipped, only_sessions)
        return

    stored = pd.read_parquet(stored_selections_path(args.decoder), columns=SESSION_COLUMNS + KEY_COLUMNS + ["p_neural"])
    if only_sessions is not None:
        wanted = pd.MultiIndex.from_frame(stored[SESSION_COLUMNS]).isin(list(only_sessions))
        stored = stored[wanted]
    check = verify_against_stored(records, stored)

    suffix = "_subset" if only_sessions is not None else ""
    name = f"flash_{args.decoder}{suffix}"
    target = write_records(records, OUTPUT, name, bool(check["passed"]))
    summary = {
        "decoder": args.decoder,
        "sessions_requested": None if only_sessions is None else sorted(":".join(key) for key in only_sessions),
        "n_sessions_fit": len(decoder_rows),
        "n_selections": int(len(records)),
        "n_flashes": int(records["flash_scores"].map(len).sum()),
        "n_flashes_flagged": int(records["n_flashes_dropped"].sum()),
        "complete_sequence_sizes": complete_sequence_sizes(records),
        "reproduction_check": check,
        "skipped": skipped,
    }
    (OUTPUT / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != "skipped"}, indent=2))
    print(f"skipped entries: {len(skipped)}")
    if not check["passed"]:
        print(f"reproduction check FAILED; records written to {target.name}", file=sys.stderr)
        raise SystemExit(1)
    print(f"reproduction check passed; records written to {target.name}")


if __name__ == "__main__":
    main()
