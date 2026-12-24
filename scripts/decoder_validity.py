"""Decoder validity against the archive's own online decisions.

Every decoder is scored against what the online P300 speller of the source studies did: the symbol
it selected (every selection) and, under online Bayesian dynamic stopping, the flash at which it
stopped. The reconstruction of the source studies' own classifier (stepwise LDA, SWLDA) is scored
with the online rules: the static rule (highest mean score) in static collection and the
kernel-density Bayesian posterior with a 0.9 threshold under dynamic stopping. The online-offline
accuracy gap is then broken down mechanically: informative stopping (decoder B scored at the flash
where SWLDA would have stopped), the online bigram prior (Dyn vs DynBigram, archive only) and the
selection of near-ceiling sessions by archive agreement.

Writes output/decoder_validity_digest.json with the sections accuracy_agreement, pairwise,
swlda_fidelity, informative_stopping, near_ceiling_subset, online_dyn_vs_bigram, cohort_diagnosis
and headline_decoder (the decoder name; the agreement values behind it are in
headline_decoder_rule). Intervals: participant-cluster bootstrap (run_stats.cluster_bootstrap,
2,000 replicates, seed 20260726), all statistics of one section drawn from the same replicates.
Measure helpers live in authorship/validity.py.

Reported numbers come from the pinned environment with single-threaded BLAS.

Usage: python scripts/decoder_validity.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship import validity  # noqa: E402
from authorship.provenance import code_provenance, code_sha, sha256_file  # noqa: E402,F401  (code_sha is imported from here by the other digest scripts)
from authorship.flashes import N_SYMBOLS, posterior_path, unpack_membership  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.sequential import calibrate_paths, fit_partial_temperatures  # noqa: E402
from authorship.validity import (  # noqa: E402,F401  (re-exported for tests and later analyses)
    DECISION_LAG_FLASHES,
    count_values,
    DYNAMIC_CELLS,
    HEADLINE_CANDIDATES,
    STATIC_CELLS,
    STOP_THRESHOLD,
    collection_stratum,
    headline_decoder,
    informative_stopping_gap,
    pairwise_agreement,
    phi_coefficient,
    stopping_concordance,
    top_two_tied,
)
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, OUTPUT, SEED, cluster_bootstrap, participant_mean  # noqa: E402

DIGEST = OUTPUT / "decoder_validity_digest.json"
COHORT_CONCLUSION = (
    "One of the eight Study N participants had primary lateral sclerosis (PLS). Clements et al. 2016 "
    "recruited eleven participants with communication disabilities (ten with ALS, one with PLS) and dropped "
    "three participants with ALS, so the eight analysed participants, who are the eight bigP3BCI Study N "
    "participants, comprised seven people with ALS and one person with PLS. The bigP3BCI descriptor lists "
    "Study N as an ALS study and the archive codes all eight participants as \"ALS\" with an ALSFRS-R score, "
    "so the dataset itself does not mark the PLS participant. Neither source identifies which of the eight "
    "had PLS, so that participant cannot be singled out. The other 39 analysed participants (Studies B, F "
    "and L) are coded ALS in the descriptor and in their EDF headers (B as \"ALS\" without a score, F and L as "
    "\"ALS_#\"), but the source publications of Studies B, F and L were not consulted, so this shows only that "
    "at least one analysed participant, in Study N, had a diagnosis other than ALS. No participant is "
    "removed.")
KEY_COLUMNS = ["relative_path", "trial_number"]

SWLDA_PRIMARY = "swlda8"
SWLDA_SENSITIVITY = ("swlda8_pooled", "swlda16", "swlda8_oof")
SWLDA_VARIANTS = (SWLDA_PRIMARY,) + SWLDA_SENSITIVITY
DECODERS = HEADLINE_CANDIDATES + SWLDA_SENSITIVITY
STATIC_RULE = "swlda8_static_rule"
ENTRIES = ("online",) + DECODERS + (STATIC_RULE,)
PAIRWISE_MEMBERS = ("online",) + HEADLINE_CANDIDATES + (STATIC_RULE,)
INFORMATIVE_B = ("logistic", "eegnet", "pool")
STOP_CAP = {"StudyF": 126, "StudyN": 180}
CONCORDANCE_CELLS = (("StudyF", "Dyn"), ("StudyN", "Dry"), ("StudyN", "Wet"))
BIGRAM_CELL = ("StudyF", "DynBigram")
FLASHES_PER_BIN = 18
N_FOLDS = 5
# informative_stopping_gap fields kept per decoder B (renamed) and for decoder A.
B_COLUMNS = {"b_correct_at_t_a": "correct_at_t_a", "b_correct_at_t_b": "correct_at_own_stop",
             "b_correct_full": "correct_full", "t_b": "own_stop_flash", "b_capped": "own_stop_capped",
             "b_no_evidence_at_t_a": "no_evidence_at_t_a"}
A_COLUMNS = ("t_a", "a_capped", "a_correct_at_t_a", "a_correct_full")


def session_near_ceiling(frame: pd.DataFrame, correct_column: str, agree_column: str) -> dict:
    return validity.session_near_ceiling(frame, correct_column, agree_column, cluster=CLUSTER)


def bootstrap_statistics(frame: pd.DataFrame, statistic, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    return validity.bootstrap_statistics(
        frame, statistic, cluster_bootstrap=cluster_bootstrap, n_replicates=n_replicates, seed=seed
    )


def cell_name(study: str, condition: str) -> str:
    return f"{study}_{condition}"


def _weighted(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    """Selection-weighted and participant-weighted mean of a column."""
    return float(frame[column].mean()), participant_mean(frame, column)


# ---------------------------------------------------------------- inputs


def selections_path(name: str) -> Path:
    return INTERMEDIATE / ("selections.parquet" if name == "logistic" else f"selections_{name}.parquet")


def _aligned(table: pd.DataFrame, baseline: pd.DataFrame, label: str) -> None:
    if len(table) != len(baseline) or not (table[KEY_COLUMNS].to_numpy() == baseline[KEY_COLUMNS].to_numpy()).all():
        raise SystemExit(f"{label} is not row-aligned to selections.parquet")


def load_frame() -> pd.DataFrame:
    """One row per selection: metadata, archive record and every decoder's symbol, correctness and agreement."""
    baseline = pd.read_parquet(selections_path("logistic"))
    frame = baseline[[CLUSTER, "study", "condition", "session_id"] + KEY_COLUMNS].copy()
    frame["cell"] = [cell_name(s, c) for s, c in zip(frame["study"], frame["condition"])]
    frame["stratum"] = [collection_stratum(s, c) for s, c in zip(frame["study"], frame["condition"])]
    frame["target"] = baseline["target_symbol"].map(symbol_index).to_numpy()
    frame["archive"] = baseline["archive_selected_symbol"].map(symbol_index).to_numpy()
    if not ((frame["archive"] == frame["target"]) == baseline["archive_correct"]).all():
        raise SystemExit("archive_correct disagrees with archive_selected_symbol")
    columns = {"online_symbol": frame["archive"].to_numpy()}
    for name in DECODERS:
        table = baseline if name == "logistic" else pd.read_parquet(selections_path(name))
        _aligned(table, baseline, selections_path(name).name)
        posteriors = np.stack(table["p_neural"].to_numpy())
        columns[f"{name}_symbol"] = posteriors.argmax(axis=1)
        columns[f"{name}_top_two_tied"] = top_two_tied(posteriors).astype(int)
        if name in SWLDA_VARIANTS:
            columns[f"{name}_static_rule_symbol"] = table["static_online_symbol"].map(symbol_index).to_numpy()
    for name in ENTRIES + tuple(f"{v}_static_rule" for v in SWLDA_SENSITIVITY):
        symbol = columns[f"{name}_symbol"]
        columns[f"{name}_correct"] = (symbol == frame["target"].to_numpy()).astype(int)
        columns[f"{name}_agrees"] = (symbol == frame["archive"].to_numpy()).astype(int)
    return pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)


def load_flash(name: str, baseline: pd.DataFrame, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    columns = KEY_COLUMNS + ["flash_scores", "flash_masks", "artifact_free"] + list(extra)
    table = pd.read_parquet(INTERMEDIATE / f"flash_{name}.parquet", columns=columns)
    _aligned(table, baseline, f"flash_{name}.parquet")
    return table


def selection_path(flash: pd.DataFrame, row: int, *, all_flashes: bool) -> np.ndarray:
    """Posterior after each flash: every flash (online SWLDA) or the artefact-free ones (analysis decoders)."""
    scores = np.asarray(flash["flash_scores"].iat[row], dtype=float)
    membership = unpack_membership(np.asarray(flash["flash_masks"].iat[row], dtype=np.int64))
    use = np.ones(len(scores), dtype=bool) if all_flashes else np.asarray(flash["artifact_free"].iat[row], dtype=bool)
    return posterior_path(scores, membership, use)


def _stored_posterior_difference(paths: list[np.ndarray], name: str, rows: np.ndarray) -> float:
    stored = np.stack(pd.read_parquet(selections_path(name), columns=["p_neural"])["p_neural"].to_numpy())[rows]
    return float(np.abs(np.stack([path[-1] for path in paths]) - stored).max())


# ---------------------------------------------------------------- accuracy and agreement


def accuracy_agreement(frame: pd.DataFrame) -> dict:
    """Accuracy of every decoder and of the online system, and each decoder's agreement with the archive."""
    columns = [f"{e}_correct" for e in ENTRIES] + [f"{e}_agrees" for e in ENTRIES if e != "online"]
    scopes = {"all": frame, **{s: frame[frame["stratum"] == s] for s in ("static", "dynamic")}}

    def rates(sub: pd.DataFrame) -> dict:
        out = {}
        for name in ENTRIES:
            fields = [("accuracy", f"{name}_correct")] + ([] if name == "online" else [("archive_agreement", f"{name}_agrees")])
            for label, column in fields:
                sel, part = _weighted(sub, column)
                out[f"{name}.{label}_selection_weighted"] = sel
                out[f"{name}.{label}_participant_weighted"] = part
        return out

    def statistic(resampled: pd.DataFrame) -> dict:
        out = {}
        for scope, mask in (("all", None), ("static", "static"), ("dynamic", "dynamic")):
            sub = resampled if mask is None else resampled[resampled["stratum"] == mask]
            out.update({f"{scope}.{key}": value for key, value in rates(sub).items()})
        return out

    boot = bootstrap_statistics(frame[[CLUSTER, "stratum"] + columns], statistic)
    by_stratum = {}
    for scope, sub in scopes.items():
        block = {"n_selections": int(len(sub)), "n_participants": int(sub[CLUSTER].nunique()), "entries": {}}
        online = float(sub["online_correct"].mean())
        for name in ENTRIES:
            entry = {key.split(".", 1)[1]: boot[f"{scope}.{key}"] for key in rates(sub) if key.startswith(f"{name}.")}
            if name != "online":
                a = float(sub[f"{name}_correct"].mean())
                entry["expected_agreement_independent"] = a * online + (1 - a) * (1 - online) / (N_SYMBOLS - 1)
            block["entries"][name] = entry
        by_stratum[scope] = block
    by_cell = {}
    for cell, sub in frame.groupby("cell", sort=True):
        block = {"n_selections": int(len(sub)), "n_participants": int(sub[CLUSTER].nunique()), "entries": {}}
        for name, value in rates(sub).items():
            entry, key = name.split(".", 1)
            block["entries"].setdefault(entry, {})[key] = value
        by_cell[cell] = block
    return {
        "definitions": {
            "accuracy": "decision equals the target symbol",
            "archive_agreement": "decision equals the symbol the online system selected (archive_selected_symbol)",
            "decoder_decision": "argmax of the full-length posterior (p_neural); swlda8_static_rule is the "
                                "static online rule (highest mean SWLDA score over a symbol's flashes)",
            "expected_agreement_independent": "a*b + (1-a)(1-b)/35 with a, b the selection-weighted accuracies",
        },
        "by_stratum": by_stratum,
        "by_study_condition": by_cell,
        "top_two_ties": {
            "definition": "selections whose two largest posterior probabilities (p_neural) are exactly equal; "
                          "argmax takes the lower symbol index",
            "dynamic": {
                "n_selections": int(len(scopes["dynamic"])),
                "by_decoder": {name: int(scopes["dynamic"][f"{name}_top_two_tied"].sum()) for name in DECODERS},
            },
        },
    }


def pairwise(frame: pd.DataFrame) -> dict:
    """Every pair of decision makers (online included): agreement, phi, error co-occurrence."""
    pairs = list(combinations(PAIRWISE_MEMBERS, 2))
    decoders = [m for m in PAIRWISE_MEMBERS if m != "online"]

    def pair_block(sub: pd.DataFrame) -> dict:
        return {
            f"{a}_vs_{b}": pairwise_agreement(
                sub[f"{a}_correct"].to_numpy(), sub[f"{b}_correct"].to_numpy(),
                sub[f"{a}_symbol"].to_numpy(), sub[f"{b}_symbol"].to_numpy(),
            )
            for a, b in pairs
        }

    correct = [f"{m}_correct" for m in PAIRWISE_MEMBERS]

    def statistic(resampled: pd.DataFrame) -> dict:
        out = {}
        for stratum in ("all", "static", "dynamic"):
            sub = resampled if stratum == "all" else resampled[resampled["stratum"] == stratum]
            values = sub[correct].to_numpy(dtype=float)
            phi = {(a, b): phi_coefficient(values[:, i], values[:, j])
                   for (i, a), (j, b) in combinations(enumerate(PAIRWISE_MEMBERS), 2)}
            phi.update({(b, a): v for (a, b), v in list(phi.items())})
            for a, b in pairs:
                out[f"{stratum}.phi.{a}_vs_{b}"] = phi[(a, b)]
            for d in decoders:
                for other in decoders:
                    if other != d:
                        out[f"{stratum}.diff.{d}.{other}"] = phi[(d, "online")] - phi[(d, other)]
        return out

    boot = bootstrap_statistics(frame[[CLUSTER, "stratum"] + correct], statistic)
    by_stratum = {}
    for stratum in ("all", "static", "dynamic"):
        sub = frame if stratum == "all" else frame[frame["stratum"] == stratum]
        by_stratum[stratum] = {
            "n_selections": int(len(sub)),
            "pairs": pair_block(sub),
            "phi_interval": {f"{a}_vs_{b}": boot[f"{stratum}.phi.{a}_vs_{b}"] for a, b in pairs},
            "phi_difference_online_minus_other": {
                d: {other: boot[f"{stratum}.diff.{d}.{other}"] for other in decoders if other != d} for d in decoders
            },
        }
    return {
        "members": list(PAIRWISE_MEMBERS),
        "definitions": {
            "members": "online (the archived online selection), logistic, xdawn_riemann, eegnet, pool, swlda8 "
                       "(argmax of the full-recording Bayesian posterior) and swlda8_static_rule (static online "
                       "rule); the SWLDA sensitivity variants swlda8_pooled, swlda16 and swlda8_oof are not "
                       "pairwise members",
        },
        "phi_difference_definition": "phi(decoder, online) - phi(decoder, other decoder), selection-weighted, "
                                     "participant-bootstrap 95% CI with both terms from the same replicates",
        "by_stratum": by_stratum,
        "by_study_condition": {cell: {"n_selections": int(len(sub)), "pairs": pair_block(sub)}
                               for cell, sub in frame.groupby("cell", sort=True)},
    }


# ---------------------------------------------------------------- SWLDA fidelity


def _archive_rank(flash: pd.DataFrame, row: int, archive: int) -> int:
    """Rank (1 = top) of the archived symbol under the static rule's mean scores."""
    raw = np.asarray(flash["flash_raw_scores"].iat[row], dtype=float)
    lit = unpack_membership(np.asarray(flash["flash_masks"].iat[row], dtype=np.int64))
    counts = lit.sum(axis=0)
    means = np.full(N_SYMBOLS, -np.inf)
    means[counts > 0] = (lit.T @ raw)[counts > 0] / counts[counts > 0]
    return int((means > means[archive]).sum()) + 1


def swlda_static(frame: pd.DataFrame, flash: pd.DataFrame, variant: str) -> dict:
    """Static-collection agreement of the SWLDA static online rule with the archive, by cell."""
    rule = f"{variant}_static_rule"
    static = frame[frame["stratum"] == "static"]
    cells = sorted(static["cell"].unique())

    def statistic(resampled: pd.DataFrame) -> dict:
        out = {}
        for cell in cells + ["all_static"]:
            sub = resampled if cell == "all_static" else resampled[resampled["cell"] == cell]
            out[f"{cell}.agreement_selection_weighted"], out[f"{cell}.agreement_participant_weighted"] = _weighted(sub, f"{rule}_agrees")
        return out

    boot = bootstrap_statistics(static[[CLUSTER, "cell", f"{rule}_agrees"]], statistic)
    disagreements = static.index[static[f"{rule}_agrees"] == 0]
    ranks = np.array([_archive_rank(flash, int(i), int(frame.at[i, "archive"])) for i in disagreements])
    blocks = {}
    for cell in cells + ["all_static"]:
        sub = static if cell == "all_static" else static[static["cell"] == cell]
        pair = pairwise_agreement(sub[f"{rule}_correct"].to_numpy(), sub["online_correct"].to_numpy(),
                                  sub[f"{rule}_symbol"].to_numpy(), sub["online_symbol"].to_numpy())
        blocks[cell] = {
            "n_selections": int(len(sub)), "n_participants": int(sub[CLUSTER].nunique()),
            "static_rule_agreement_selection_weighted": boot[f"{cell}.agreement_selection_weighted"],
            "static_rule_agreement_participant_weighted": boot[f"{cell}.agreement_participant_weighted"],
            "expected_agreement_independent": pair["expected_agreement_independent"],
            "phi_with_online": pair["phi"],
            "static_rule_accuracy": pair["accuracy_a"], "online_accuracy": pair["accuracy_b"],
            "bayesian_posterior_agreement": float(sub[f"{variant}_agrees"].mean()),
        }
    return {
        "by_cell": blocks,
        "disagreements": {
            "n": int(len(ranks)),
            "archive_symbol_rank_2": int((ranks == 2).sum()),
            "archive_symbol_rank_3": int((ranks == 3).sum()),
            "archive_symbol_rank_ge_4": int((ranks >= 4).sum()),
            "archive_symbol_rank_1_tie": int((ranks == 1).sum()),
        },
    }


def stopping_rows(frame: pd.DataFrame, flash: pd.DataFrame, cells) -> tuple[pd.DataFrame, tuple[list, np.ndarray]]:
    """Stopping concordance of every dynamic selection in ``cells`` with its online stop, plus the paths."""
    wanted = {cell_name(*c) for c in cells}
    rows, paths, indices = [], [], np.flatnonzero(frame["cell"].isin(wanted).to_numpy())
    for i in indices:
        path = selection_path(flash, int(i), all_flashes=True)
        paths.append(path)
        result = stopping_concordance(path, len(path), STOP_CAP[frame["study"].iat[i]])
        archive = frame["archive"].iat[i]
        rows.append({
            CLUSTER: frame[CLUSTER].iat[i], "cell": frame["cell"].iat[i], "recorded_n": len(path),
            **{key: result[key] for key in ("predicted_n", "capped", "exact", "within_one", "offset",
                                            "recorded_minus_predicted", "cap_concordant", "online_decision_n")},
            "agrees_at_replay_stop": int(result["replay_symbol"] == archive),
            "agrees_at_online_decision": int(result["symbol_at_online_decision"] == archive),
            "agrees_full_recording": int(path[-1].argmax() == archive),
        })
    return pd.DataFrame(rows), (paths, indices)


def _agreement_block(rows: pd.DataFrame) -> dict:
    columns = ("agrees_at_replay_stop", "agrees_at_online_decision", "agrees_full_recording")

    def statistic(resampled: pd.DataFrame) -> dict:
        return {f"{c}_selection_weighted": float(resampled[c].mean()) for c in columns}

    out = bootstrap_statistics(rows[[CLUSTER, *columns]], statistic)
    for c in columns:
        out[f"{c}_participant_weighted"] = _weighted(rows, c)[1]
    return out


def concordance_summary(rows: pd.DataFrame, cap_n: int) -> dict:
    noncap = rows[~rows["capped"]]
    capped = rows[rows["capped"]]
    exact = noncap["exact"].astype(bool).astype(int)
    within = noncap["within_one"].astype(bool).astype(int)
    frame = pd.DataFrame({CLUSTER: noncap[CLUSTER], "exact": exact, "within_one": within})

    def statistic(resampled: pd.DataFrame) -> dict:
        return {"exact": float(resampled["exact"].mean()), "within_one": float(resampled["within_one"].mean())}

    boot = bootstrap_statistics(frame, statistic)
    predicted = noncap["predicted_n"].astype(float).to_numpy()
    online = noncap["online_decision_n"].to_numpy(dtype=float)
    p_online = pd.Series(online).value_counts(normalize=True)
    p_pred = pd.Series(predicted[np.isfinite(predicted)]).value_counts() / len(predicted)
    expected_exact = float(sum(p * p_online.get(t, 0.0) for t, p in p_pred.items()))
    expected_within = float(sum(p * sum(p_online.get(t + d, 0.0) for d in (-1, 0, 1)) for t, p in p_pred.items()))
    difference = noncap["recorded_minus_predicted"].dropna().astype(int)
    return {
        "n_selections": int(len(rows)), "n_participants": int(rows[CLUSTER].nunique()), "cap_n": cap_n,
        "n_cap_hits": int(len(capped)),
        "n_cap_hits_concordant": int(capped["cap_concordant"].astype(bool).sum()),
        "share_cap_hits_concordant": float(capped["cap_concordant"].astype(bool).mean()) if len(capped) else None,
        "n_non_cap": int(len(noncap)),
        "n_non_cap_exact": int(exact.sum()), "n_non_cap_within_one": int(within.sum()),
        "non_cap_exact": boot["exact"], "non_cap_within_one": boot["within_one"],
        "n_non_cap_no_crossing": int(noncap["predicted_n"].isna().sum()),
        "expected_exact_independent": expected_exact,
        "expected_within_one_independent": expected_within,
        "recorded_minus_predicted_counts": count_values(difference.to_numpy()),
        "recorded_minus_predicted_median": float(difference.median()) if len(difference) else None,
        "selection_agreement": _agreement_block(rows),
    }


def swlda_fidelity(frame: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    out = {
        "primary": SWLDA_PRIMARY, "sensitivity": list(SWLDA_SENSITIVITY),
        "stopping_rule": {
            "posterior": "kernel-density log likelihood ratio of every recorded flash added to the symbols it lit, "
                         "uniform start, no temperature (as online); in-sample KDE except swlda8_oof",
            "threshold": STOP_THRESHOLD, "cap_flashes": STOP_CAP,
            "decision_lag_flashes": DECISION_LAG_FLASHES,
            "decision_lag_basis": "800 ms scoring window / 250 ms flash onset interval: three further flashes have "
                                  "started when the posterior including flash t exists",
            "cap_hit": "recorded flash count >= cap; reported separately",
            "offset": "online decision flash (recorded - lag) minus replayed crossing; positive = replay earlier",
        },
        "variants": {},
    }
    for variant in SWLDA_VARIANTS:
        flash = load_flash(variant, baseline, extra=("flash_raw_scores",))
        summary = json.loads((INTERMEDIATE / f"swlda_summary_{variant}.json").read_text())
        rows, (paths, indices) = stopping_rows(frame, flash, CONCORDANCE_CELLS + (BIGRAM_CELL,))
        concordance = {}
        for study, condition in CONCORDANCE_CELLS:
            name = cell_name(study, condition)
            concordance[name] = concordance_summary(rows[rows["cell"] == name], STOP_CAP[study])
        bigram = rows[rows["cell"] == cell_name(*BIGRAM_CELL)]
        out["variants"][variant] = {
            "fits": {key: summary.get(key) for key in (
                "channels", "calibration_mode", "kde_scores", "stepwise", "code_sha", "n_fits", "n_sessions_fit",
                "calibration_scope_counts", "train_auc_median", "n_selected_features_median",
                "n_fits_stopped_at_step_cap", "n_channel_fallback_fits", "channel_fallback_fits",
                "channel_fallback_channels", "n_skipped_entries")},
            "full_path_vs_stored_posterior_max_abs_difference": _stored_posterior_difference(paths, variant, indices),
            "static": swlda_static(frame, flash, variant),
            "stopping_concordance": concordance,
            "dynbigram_selection_agreement": {
                "n_selections": int(len(bigram)), "n_cap_hits": int(bigram["capped"].sum()),
                **_agreement_block(bigram),
            },
        }
        del flash, paths
    return out


# ---------------------------------------------------------------- informative stopping


def informative_stopping(frame: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    """Score decoders B at the flash where SWLDA's online rule would stop, on static collection."""
    rows_index = np.flatnonzero((frame["stratum"] == "static").to_numpy())
    targets = frame["target"].to_numpy()[rows_index]
    groups = frame[CLUSTER].to_numpy()[rows_index]
    flash_a = load_flash(SWLDA_PRIMARY, baseline)
    paths_a = [selection_path(flash_a, int(i), all_flashes=True) for i in rows_index]
    del flash_a
    table = pd.DataFrame({CLUSTER: groups, "cell": frame["cell"].to_numpy()[rows_index]})
    temperatures, checks = {}, {}
    for b in INFORMATIVE_B:
        flash_b = load_flash(b, baseline)
        raw = [selection_path(flash_b, int(i), all_flashes=False) for i in rows_index]
        del flash_b
        checks[b] = _stored_posterior_difference(raw, b, rows_index)
        fitted = fit_partial_temperatures(raw, targets, groups, flashes_per_bin=FLASHES_PER_BIN, n_folds=N_FOLDS)
        calibrated = calibrate_paths(raw, groups, fitted)
        del raw
        gaps = pd.DataFrame([informative_stopping_gap(pa, pb, int(t)) for pa, pb, t in zip(paths_a, calibrated, targets)])
        del calibrated
        for column, name in B_COLUMNS.items():
            table[f"{b}.{name}"] = gaps[column].astype(int).to_numpy()
        for column in A_COLUMNS:
            if column in table:
                if not (table[column].to_numpy() == gaps[column].astype(int).to_numpy()).all():
                    raise SystemExit("decoder A's stop changed between decoders B")
            else:
                table[column] = gaps[column].astype(int).to_numpy()
        temperatures[b] = {"fold_temperatures_by_bin": [[fold[k] for k in sorted(fold)] for fold in fitted],
                           "n_folds": N_FOLDS, "flashes_per_bin": FLASHES_PER_BIN}
    for b in INFORMATIVE_B:
        table[f"{b}.at_t_a_minus_full"] = table[f"{b}.correct_at_t_a"] - table[f"{b}.correct_full"]
        table[f"{b}.own_stop_minus_full"] = table[f"{b}.correct_at_own_stop"] - table[f"{b}.correct_full"]
        table[f"{b}.at_t_a_minus_own_stop"] = table[f"{b}.correct_at_t_a"] - table[f"{b}.correct_at_own_stop"]
        table[f"{b}.at_t_a_minus_a_at_t_a"] = table[f"{b}.correct_at_t_a"] - table["a_correct_at_t_a"]
        table[f"{b}.own_stop_minus_t_a_flashes"] = table[f"{b}.own_stop_flash"] - table["t_a"]
    measures = [c for c in table.columns if c not in (CLUSTER, "cell")]

    def statistic(resampled: pd.DataFrame) -> dict:
        means = resampled[measures].mean()
        out = {f"{m}.selection_weighted": float(means[m]) for m in measures}
        out.update({f"{m}.participant_weighted": participant_mean(resampled, m) for m in measures})
        return out

    boot = bootstrap_statistics(table[[CLUSTER] + measures], statistic)

    def block(prefix: str, names) -> dict:
        return {n: {w: boot[f"{prefix}{n}.{w}"] for w in ("selection_weighted", "participant_weighted")} for n in names}

    by_cell = {}
    for cell, sub in table.groupby("cell", sort=True):
        by_cell[cell] = {"n_selections": int(len(sub)), **{m: float(sub[m].mean()) for m in measures}}
    return {
        "decoder_a": SWLDA_PRIMARY, "threshold": STOP_THRESHOLD,
        "a_rule": "first flash whose raw in-sample KDE posterior (all flashes, uniform start) reaches 0.9, "
                  "else the last recorded flash",
        "b_posterior": "B's artefact-free flashes among the first t flashes; own stop on partial-flash posteriors "
                       "calibrated with participant-held-out temperatures per 18-flash bin (GroupKFold, 5 folds)",
        "n_selections": int(len(table)), "n_participants": int(table[CLUSTER].nunique()),
        "decoder_a_results": block("", A_COLUMNS),
        "by_decoder_b": {
            b: {
                **block(f"{b}.", tuple(B_COLUMNS.values())),
                "differences": block(f"{b}.", ("at_t_a_minus_full", "own_stop_minus_full", "at_t_a_minus_own_stop",
                                               "at_t_a_minus_a_at_t_a", "own_stop_minus_t_a_flashes")),
                "full_path_vs_stored_posterior_max_abs_difference": checks[b],
                "temperatures": temperatures[b],
            }
            for b in INFORMATIVE_B
        },
        "by_study_condition": by_cell,
    }


# ---------------------------------------------------------------- near ceiling, bigram, cohort


def near_ceiling_subset(frame: pd.DataFrame) -> dict:
    return {
        "session_definition": "study_participant_id + session_id (all conditions of the session)",
        **{name: session_near_ceiling(frame, f"{name}_correct", f"{name}_agrees")
           for name in ("logistic", SWLDA_PRIMARY, STATIC_RULE)},
    }


def online_dyn_vs_bigram(frame: pd.DataFrame, n_recorded: np.ndarray) -> dict:
    """Archive only: DynBigram minus Dyn within Study F sessions that ran both."""
    data = frame.assign(n_recorded=n_recorded)
    data = data[(data["study"] == "StudyF") & data["condition"].isin(["Dyn", "DynBigram"])]
    data = data.assign(cap_hit=(data["n_recorded"] >= STOP_CAP["StudyF"]).astype(int))
    per = data.groupby([CLUSTER, "session_id", "condition"]).agg(
        accuracy=("online_correct", "mean"), flashes=("n_recorded", "mean"), cap_hit=("cap_hit", "mean"), n=("cap_hit", "size")
    ).unstack("condition").dropna()
    sessions = pd.DataFrame({CLUSTER: per.index.get_level_values(0)})
    for measure in ("accuracy", "flashes", "cap_hit"):
        for condition in ("Dyn", "DynBigram"):
            sessions[f"{measure}_{condition}"] = per[(measure, condition)].to_numpy()
        sessions[f"{measure}_difference"] = sessions[f"{measure}_DynBigram"] - sessions[f"{measure}_Dyn"]
    measures = [c for c in sessions.columns if c != CLUSTER]

    def statistic(resampled: pd.DataFrame) -> dict:
        return {m: participant_mean(resampled, m) for m in measures}

    boot = bootstrap_statistics(sessions, statistic)
    return {
        "definition": "per session DynBigram minus Dyn (archived accuracy, mean recorded flashes, cap-hit share), "
                      "averaged within participant then across participants; participant-bootstrap 95% CI",
        "n_participants": int(sessions[CLUSTER].nunique()), "n_sessions": int(len(sessions)),
        "n_selections": {c: int(per[("n", c)].sum()) for c in ("Dyn", "DynBigram")},
        **{m: boot[m] for m in measures},
    }


def cohort_diagnosis() -> dict:
    """What the publication behind Study N says about the diagnoses of its participants."""
    return {"source": "Clements et al. 2016 and the bigP3BCI descriptor", "conclusion": COHORT_CONCLUSION}


# ---------------------------------------------------------------- digest


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return value


def main() -> None:
    started = time.time()
    frame = load_frame()
    baseline = pd.read_parquet(selections_path("logistic"), columns=KEY_COLUMNS)
    n_recorded = pd.read_parquet(INTERMEDIATE / "flash_logistic.parquet", columns=["flash_masks"])["flash_masks"].map(len).to_numpy()
    static = frame[frame["stratum"] == "static"]
    static_agreement = {name: float(static[f"{name}_agrees"].mean()) for name in HEADLINE_CANDIDATES if name != SWLDA_PRIMARY}
    static_agreement[SWLDA_PRIMARY] = float(static[f"{STATIC_RULE}_agrees"].mean())
    headline = headline_decoder(static_agreement)
    inputs = sorted({selections_path(n).name for n in DECODERS}
                    | {f"flash_{n}.parquet" for n in SWLDA_VARIANTS + INFORMATIVE_B}
                    | {f"swlda_summary_{n}.json" for n in SWLDA_VARIANTS})
    import scipy
    import sklearn

    digest = {
        "description": "Decoder validity against the archive's own online decisions",
        **code_provenance(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "machine": platform.machine()},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "n_selections": int(len(frame)), "n_participants": int(frame[CLUSTER].nunique()),
        "bootstrap": {"replicates": N_BOOTSTRAP, "seed": SEED, "cluster": CLUSTER},
        "headline_decoder": headline,
        "headline_decoder_rule": {
            "rule": "highest static-collection selection agreement with the archive among "
                    + ", ".join(HEADLINE_CANDIDATES) + "; ties to the earlier name",
            "decision_used": {**{n: "argmax p_neural" for n in HEADLINE_CANDIDATES if n != SWLDA_PRIMARY},
                              SWLDA_PRIMARY: "static online rule (static_online_symbol)"},
            "static_selection_agreement": static_agreement,
            "n_static_selections": int(len(static)),
        },
        "accuracy_agreement": accuracy_agreement(frame),
        "pairwise": pairwise(frame),
        "swlda_fidelity": swlda_fidelity(frame, baseline),
        "informative_stopping": informative_stopping(frame, baseline),
        "near_ceiling_subset": near_ceiling_subset(frame),
        "online_dyn_vs_bigram": online_dyn_vs_bigram(frame, n_recorded),
        "cohort_diagnosis": cohort_diagnosis(),
    }
    digest["seconds"] = round(time.time() - started, 1)
    DIGEST.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    print(f"headline decoder: {headline} {static_agreement}")
    print(f"wrote {DIGEST} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
