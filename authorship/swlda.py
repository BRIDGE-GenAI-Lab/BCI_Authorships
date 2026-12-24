"""Reconstruction of the online P300 classifier of the bigP3BCI source studies.

The source studies ran the BCI2000 P300 speller with a stepwise linear discriminant (SWLDA)
fitted by the BCI2000 P300Classifier (Mainsah et al. 2015; design decision 1):

- raw EEG as recorded, with no added filtering, baseline or artefact rejection;
- 0 to 800 ms after each flash onset (205 samples at 256 Hz) on the eight online channels;
- decimation to 20 Hz by averaging consecutive 13-sample blocks: 15 features per channel;
- stepwise regression of the labels (target 1, non-target -1) on the features with p-enter
  0.10, p-remove 0.15 and at most 60 steps (MATLAB stepwisefit with an intercept; BCI2000's
  "max model features" setting of 60 is passed to stepwisefit as its iteration cap, so the
  model never holds more than 60 features);
- classifier score of a flash = weights x features.

For Bayesian dynamic stopping the online system turned each score into likelihoods with
kernel-density-smoothed histograms of the target and non-target training scores. Here the
densities are Gaussian-kernel estimates with Scott bandwidth, and a flash's evidence is its log
likelihood ratio, which accumulate_evidence adds to every symbol the flash lit, starting from a
uniform prior. The static online rule picks the symbol with the highest mean score.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mne
import numpy as np
from scipy import linalg
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from authorship.paths import companion_root

_COMPANION_SRC = companion_root() / "src"
if str(_COMPANION_SRC) not in sys.path:
    sys.path.insert(0, str(_COMPANION_SRC))

from bigp3_als.features import (  # noqa: E402
    MIN_NONTARGET_EPOCHS,
    MIN_TARGET_EPOCHS,
    select_calibration_events,
)

from authorship.decoder import CALIBRATION_CV_RANDOM_STATE  # noqa: E402
from authorship.neural_posterior import ONLINE, EpochingSpec, resolve_epoching  # noqa: E402

ONLINE_CHANNELS = ("EEG_Fz", "EEG_Cz", "EEG_P3", "EEG_Pz", "EEG_P4", "EEG_PO7", "EEG_PO8", "EEG_Oz")
BLOCK_SAMPLES = 13
N_BLOCKS = 15
P_ENTER = 0.10
P_REMOVE = 0.15
MAX_STEPS = 60
NOMINAL_SAMPLING_FREQUENCY = 256.0
SAMPLING_FREQUENCY_TOLERANCE = 0.5
MICROVOLTS_PER_VOLT = 1e6
LOG_DENSITY_FLOOR = float(np.log(1e-300))
MIN_KDE_SCORES = 2
IN_SAMPLE = "in_sample"
OUT_OF_FOLD = "out_of_fold"
KDE_SCORE_SOURCES = (IN_SAMPLE, OUT_OF_FOLD)
CALIBRATION_STREAMS = ("StimulusBegin", "StimulusType", "PhaseInSequence")


# ---------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------


def bci2000_features(epochs: np.ndarray) -> np.ndarray:
    """(n, channels, samples) -> (n, channels * 15): means of the first 15 13-sample blocks.

    Features are channel-major (feature c * 15 + k is block k of channel c). Samples after the
    15th block (195 onward of 205) are not used, as in the BCI2000 decimation.
    """
    values = np.asarray(epochs, dtype=float)
    if values.ndim != 3:
        raise ValueError("epochs must be (n_epochs, n_channels, n_samples)")
    needed = BLOCK_SAMPLES * N_BLOCKS
    if values.shape[2] < needed:
        raise ValueError(f"epochs need at least {needed} samples, got {values.shape[2]}")
    n_epochs, n_channels = values.shape[:2]
    blocks = values[:, :, :needed].reshape(n_epochs, n_channels, N_BLOCKS, BLOCK_SAMPLES)
    return blocks.mean(axis=3).reshape(n_epochs, n_channels * N_BLOCKS)


# ---------------------------------------------------------------------------------------
# Stepwise regression
# ---------------------------------------------------------------------------------------


class StepStatistics(NamedTuple):
    """Coefficients and p-values of every term for one model (MATLAB stepcalc).

    For a term in the model: its coefficient and t-test p-value in the current fit. For a term
    outside it: the coefficient and p-value it would have if added alone, which is the partial
    F-test of adding it (F = t squared, one numerator degree of freedom).
    """

    coef: np.ndarray
    pvalues: np.ndarray
    intercept: float


def step_statistics(X: np.ndarray, y: np.ndarray, inmodel: np.ndarray) -> StepStatistics:
    """Port of the stepcalc routine of MATLAB stepwisefit (OLS with an intercept)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    inmodel = np.asarray(inmodel, dtype=bool)
    n, n_terms = X.shape
    design = np.column_stack([np.ones(n), X[:, inmodel]])
    n_in = design.shape[1]
    tolerance = max(n, n_terms + 1) * np.finfo(float).eps

    q, r, permutation = linalg.qr(design, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > tolerance * diagonal[0]))
    if rank < n_in:
        q, r, permutation = q[:, :rank], r[:rank, :rank], permutation[:rank]
    b = np.zeros(n_in)
    b[permutation] = linalg.solve_triangular(r, q.T @ y)
    residual = y - design @ b
    dfe = n - rank
    ss_total = float(np.sum((y - y.mean()) ** 2))
    ss_residual = float(residual @ residual)
    if dfe == 0 or ss_residual < tolerance * ss_total:
        ss_residual = 0.0
        residual = np.zeros_like(residual)
    rmse = np.sqrt(ss_residual / dfe) if dfe > 0 else np.nan
    r_inverse = linalg.solve_triangular(r, np.eye(rank))
    se = np.zeros(n_in)
    se[permutation] = rmse * np.sqrt(np.sum(r_inverse**2, axis=1))

    # added-variable statistics: remove the model's terms from each excluded term and the response
    x_out = X[:, ~inmodel]
    sum_x_squared = np.sum(x_out**2, axis=0)
    x_residual = x_out - q @ (q.T @ x_out)
    xx = np.sum(x_residual**2, axis=0)
    explained = xx <= tolerance * sum_x_squared  # already a combination of the model's terms
    x_residual[:, explained] = 0.0
    xx[explained] = 1.0
    b_out = (residual @ x_residual) / xx
    df_out = max(0, dfe - 1)
    ss_out = np.sum(residual**2) - 2 * b_out * (residual @ x_residual) + b_out**2 * xx
    with np.errstate(divide="ignore", invalid="ignore"):
        se_out = np.sqrt(np.maximum(ss_out, 0.0) / df_out) / np.sqrt(xx)

    coef = np.zeros(n_terms)
    coef[inmodel] = b[1:]
    coef[~inmodel] = b_out
    standard_error = np.zeros(n_terms)
    standard_error[inmodel] = se[1:]
    standard_error[~inmodel] = se_out
    pvalues = np.ones(n_terms)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_in = coef[inmodel] / standard_error[inmodel]
        t_out = coef[~inmodel] / standard_error[~inmodel]
    pvalues[inmodel] = 2 * stats.t.sf(np.abs(t_in), dfe)
    pvalues[~inmodel] = 2 * stats.t.sf(np.abs(t_out), df_out)
    pvalues[~inmodel & ~np.isfinite(pvalues)] = 1.0  # an excluded term that adds nothing
    if not np.isfinite(pvalues).all():
        raise ValueError("stepwise regression produced non-finite p-values (degenerate fit)")
    return StepStatistics(coef=coef, pvalues=pvalues, intercept=float(b[0]))


@dataclass(frozen=True)
class StepwiseModel:
    """A fitted stepwise regression: selected feature indices (ascending) and their weights."""

    selected: tuple[int, ...]
    coef: np.ndarray
    intercept: float
    n_features: int
    n_steps: int
    converged: bool

    def weights(self) -> np.ndarray:
        """Full-length weight vector (zero for features outside the model)."""
        full = np.zeros(self.n_features)
        full[list(self.selected)] = self.coef
        return full

    def linear_score(self, X: np.ndarray) -> np.ndarray:
        """w . x, the BCI2000 classifier output (no intercept)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"features must be (n, {self.n_features})")
        return X[:, list(self.selected)] @ self.coef

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """w . x + intercept, the fitted regression value."""
        return self.linear_score(X) + self.intercept


def stepwise_fit(
    X: np.ndarray,
    y: np.ndarray,
    p_enter: float = P_ENTER,
    p_remove: float = P_REMOVE,
    max_steps: int | None = MAX_STEPS,
) -> StepwiseModel:
    """Stepwise regression with MATLAB stepwisefit semantics, from an empty model.

    Each step makes one change, chosen as MATLAB's stepnext does: add the excluded feature with
    the smallest partial-F p-value if it is below p_enter; otherwise remove the included feature
    with the largest p-value if it is above p_remove; otherwise stop (converged). As MATLAB's
    'maxiter' option does, the selection also stops, without error, once max_steps changes have
    been made (converged is then False); this step cap of 60 is the only limit of the online
    classifier. With max_steps=None the selection runs until it converges and raises ValueError
    if it returns to an earlier feature set, which would repeat forever.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("stepwise regression needs X (n, p) and y (n,)")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("stepwise regression needs finite features and labels")
    if not 0 < p_enter < p_remove < 1:
        raise ValueError("stepwise regression needs 0 < p_enter < p_remove < 1")
    if max_steps is not None and max_steps < 0:
        raise ValueError("max_steps must be None or a non-negative number of steps")
    n_features = X.shape[1]
    inmodel = np.zeros(n_features, dtype=bool)
    visited = {inmodel.tobytes()}
    n_steps = 0
    converged = False
    while True:
        statistics = step_statistics(X, y, inmodel)
        swap = None
        excluded = np.flatnonzero(~inmodel)
        if excluded.size:
            candidate = excluded[np.argmin(statistics.pvalues[excluded])]
            if statistics.pvalues[candidate] < p_enter:
                swap = int(candidate)
        if swap is None:
            included = np.flatnonzero(inmodel)
            if included.size:
                candidate = included[np.argmax(statistics.pvalues[included])]
                if statistics.pvalues[candidate] > p_remove:
                    swap = int(candidate)
        if swap is None:
            converged = True
            break
        if max_steps is not None and n_steps >= max_steps:
            break
        inmodel[swap] = not inmodel[swap]
        n_steps += 1
        if max_steps is None:
            state = inmodel.tobytes()
            if state in visited:
                raise ValueError(
                    f"stepwise selection cycles: feature {swap} returned the model to an earlier set"
                )
            visited.add(state)
    selected = tuple(int(index) for index in np.flatnonzero(inmodel))
    return StepwiseModel(
        selected=selected,
        coef=statistics.coef[inmodel].copy(),
        intercept=statistics.intercept,
        n_features=n_features,
        n_steps=n_steps,
        converged=converged,
    )


# ---------------------------------------------------------------------------------------
# Kernel-density likelihoods
# ---------------------------------------------------------------------------------------


def _score_density(scores: np.ndarray, label: str) -> stats.gaussian_kde:
    values = np.asarray(scores, dtype=float).ravel()
    if len(values) < MIN_KDE_SCORES:
        raise ValueError(f"too few {label} scores for a kernel density ({len(values)})")
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {label} scores for a kernel density")
    if not np.std(values) > 0:
        raise ValueError(f"{label} scores have zero variance; no kernel density")
    try:
        return stats.gaussian_kde(values, bw_method="scott")
    except np.linalg.LinAlgError as error:
        raise ValueError(f"kernel density of the {label} scores is degenerate: {error}") from error


class ScoreKDE:
    """Gaussian-kernel densities (Scott bandwidth) of target and non-target classifier scores."""

    def __init__(self, target_scores: np.ndarray, nontarget_scores: np.ndarray) -> None:
        self.target = _score_density(target_scores, "target")
        self.nontarget = _score_density(nontarget_scores, "non-target")

    def log_likelihood_ratio(self, scores: np.ndarray) -> np.ndarray:
        """log p(score | target) - log p(score | non-target), each floored at log(1e-300)."""
        values = np.asarray(scores, dtype=float).ravel()
        if values.size == 0:
            return np.zeros(0)
        log_target = np.maximum(self.target.logpdf(values), LOG_DENSITY_FLOOR)
        log_nontarget = np.maximum(self.nontarget.logpdf(values), LOG_DENSITY_FLOOR)
        return log_target - log_nontarget


# ---------------------------------------------------------------------------------------
# Session decoder
# ---------------------------------------------------------------------------------------


@dataclass
class SwldaDecoder:
    """A session's SWLDA classifier, its score densities and the provenance to report it.

    Epochs are passed in volts, as MNE reads them; BCI2000 worked in microvolts, so features
    are formed in microvolts.
    """

    model: StepwiseModel
    kde: ScoreKDE
    train_auc: float
    n_target: int
    n_nontarget: int
    channels: tuple[str, ...]
    sampling_frequency: float
    kde_scores: str

    def raw_scores(self, epochs: np.ndarray) -> np.ndarray:
        """The online classifier output w . x of each epoch."""
        values = np.asarray(epochs, dtype=float)
        if values.ndim != 3 or values.shape[1] != len(self.channels):
            raise ValueError(f"epochs must be (n_epochs, {len(self.channels)}, n_samples)")
        return self.model.linear_score(bci2000_features(values * MICROVOLTS_PER_VOLT))

    def score_epochs(self, epochs: np.ndarray) -> np.ndarray:
        """Per-flash log likelihood ratio, the evidence of Bayesian dynamic stopping."""
        return self.kde.log_likelihood_ratio(self.raw_scores(epochs))


def _labels_to_targets(labels: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(labels) == 1, 1.0, -1.0)


def grouped_out_of_fold_decisions(
    features: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    """Held-out regression values (w . x + intercept) of every calibration flash.

    The folds are those of the logistic decoder's calibration_auc: StratifiedGroupKFold over
    calibration files, up to five folds, the same fixed seed.
    """
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("at least two calibration files are required for grouped validation")
    splitter = StratifiedGroupKFold(
        n_splits=min(5, len(unique_groups)), shuffle=True, random_state=CALIBRATION_CV_RANDOM_STATE
    )
    targets = _labels_to_targets(labels)
    decisions = np.full(len(labels), np.nan)
    for train_indices, test_indices in splitter.split(features, labels, groups):
        fold_model = stepwise_fit(features[train_indices], targets[train_indices])
        decisions[test_indices] = fold_model.decision_function(features[test_indices])
    if np.isnan(decisions).any():
        raise ValueError("grouped cross-validation did not score every calibration flash")
    return decisions


class NoFeatureSelected(ValueError):
    """The stepwise regression of a calibration set entered no feature."""


def fit_swlda_from_epochs(
    epochs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    channels: tuple[str, ...],
    sampling_frequency: float,
    kde_scores: str = IN_SAMPLE,
) -> SwldaDecoder:
    """Fit SWLDA and its score densities from labelled raw calibration epochs (volts).

    The session must have target and non-target flashes in the numbers the logistic decoder
    requires and at least two calibration files. train_auc is the grouped cross-validated AUC
    of the held-out regression values (reported, not used to fit). The densities are fitted on
    the final model's w . x of the training flashes ("in_sample", as online) or on the held-out
    regression values less the final model's intercept, which puts them on the final model's
    w . x scale ("out_of_fold").
    """
    if kde_scores not in KDE_SCORE_SOURCES:
        raise ValueError(f"kde_scores must be one of {KDE_SCORE_SOURCES}, got {kde_scores!r}")
    epochs = np.asarray(epochs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    groups = np.asarray(groups)
    channels = tuple(channels)
    if epochs.ndim != 3 or epochs.shape[1] != len(channels):
        raise ValueError(f"epochs must be (n_epochs, {len(channels)} channels, n_samples)")
    if len(epochs) != len(labels) or len(labels) != len(groups):
        raise ValueError("epochs, labels, and groups must align")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("calibration labels must contain target and non-target epochs")
    n_target = int((labels == 1).sum())
    n_nontarget = int((labels == 0).sum())
    if n_target < MIN_TARGET_EPOCHS or n_nontarget < MIN_NONTARGET_EPOCHS:
        raise ValueError(f"insufficient calibration epochs: {n_target} target, {n_nontarget} non-target")
    if len(np.unique(groups)) < 2:
        raise ValueError("at least two calibration files are required for grouped validation")

    features = bci2000_features(epochs * MICROVOLTS_PER_VOLT)
    out_of_fold = grouped_out_of_fold_decisions(features, labels, groups)
    train_auc = float(roc_auc_score(labels, out_of_fold))
    model = stepwise_fit(features, _labels_to_targets(labels))
    if not model.selected:
        raise NoFeatureSelected("stepwise regression selected no feature")
    if kde_scores == IN_SAMPLE:
        density_scores = model.linear_score(features)
    else:
        density_scores = out_of_fold - model.intercept
    kde = ScoreKDE(density_scores[labels == 1], density_scores[labels == 0])
    return SwldaDecoder(
        model=model,
        kde=kde,
        train_auc=train_auc,
        n_target=n_target,
        n_nontarget=n_nontarget,
        channels=channels,
        sampling_frequency=float(sampling_frequency),
        kde_scores=kde_scores,
    )


def calibration_flash_epochs(
    edf_path: Path, spec: EpochingSpec
) -> tuple[np.ndarray, np.ndarray, float]:
    """Raw epochs and target labels of every calibration flash of one Train file.

    Flashes and labels are those of the companion's calibration extraction (rising edges of
    StimulusBegin during PhaseInSequence 2, labelled by StimulusType), cut as the spec says
    without its band-pass, baseline or artefact steps when the spec is the online one.
    """
    if spec.band_pass or spec.baseline or spec.artifact_rule:
        raise ValueError("calibration_flash_epochs cuts raw epochs; use the online epoching")
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    missing = sorted((set(spec.channels) | set(CALIBRATION_STREAMS)) - set(raw.ch_names))
    if missing:
        raise ValueError(f"missing calibration channels in {edf_path}: {', '.join(missing)}")
    sampling_frequency = float(raw.info["sfreq"])
    stimulus_begin, stimulus_type, phase = raw.get_data(picks=list(CALIBRATION_STREAMS))
    samples, labels = select_calibration_events(stimulus_begin, phase, stimulus_type)
    pre_samples = round(-spec.start_seconds * sampling_frequency)
    post_samples = round(spec.end_seconds * sampling_frequency)
    valid = (samples >= pre_samples) & (samples + post_samples <= raw.n_times)
    samples, labels = samples[valid], labels[valid]
    if not len(samples):
        return np.zeros((0, len(spec.channels), pre_samples + post_samples)), labels, sampling_frequency
    eeg = raw.get_data(picks=list(spec.channels))
    epochs = np.stack([eeg[:, sample - pre_samples : sample + post_samples] for sample in samples])
    return epochs, labels, sampling_frequency


def fit_swlda_session_decoder(
    train_paths: list[Path],
    channels: tuple[str, ...] = ONLINE_CHANNELS,
    kde_scores: str = IN_SAMPLE,
) -> SwldaDecoder:
    """Fit SWLDA from every calibration (Train) EDF of one session, raw 0 to 0.8 s epochs."""
    if kde_scores not in KDE_SCORE_SOURCES:
        raise ValueError(f"kde_scores must be one of {KDE_SCORE_SOURCES}, got {kde_scores!r}")
    if not train_paths:
        raise ValueError("no calibration files supplied")
    spec = resolve_epoching(ONLINE, tuple(channels))
    epoch_blocks, label_blocks, group_blocks, sampling_frequencies = [], [], [], []
    for path in train_paths:
        epochs, labels, sampling_frequency = calibration_flash_epochs(path, spec)
        if not len(labels):
            continue
        if abs(sampling_frequency - NOMINAL_SAMPLING_FREQUENCY) > SAMPLING_FREQUENCY_TOLERANCE:
            raise ValueError(
                f"{path.name} is sampled at {sampling_frequency:g} Hz; the 13-sample blocks of "
                f"the online classifier assume {NOMINAL_SAMPLING_FREQUENCY:g} Hz"
            )
        epoch_blocks.append(epochs)
        label_blocks.append(labels)
        group_blocks.append(np.full(len(labels), path.name))
        sampling_frequencies.append(sampling_frequency)
    if not epoch_blocks:
        raise ValueError("calibration files contained no usable epochs")
    return fit_swlda_from_epochs(
        np.concatenate(epoch_blocks),
        np.concatenate(label_blocks),
        np.concatenate(group_blocks),
        channels=spec.channels,
        sampling_frequency=float(np.mean(sampling_frequencies)),
        kde_scores=kde_scores,
    )


# ---------------------------------------------------------------------------------------
# Static online rule
# ---------------------------------------------------------------------------------------


def static_online_selection(raw_scores: np.ndarray, membership: np.ndarray) -> int:
    """The symbol with the highest mean raw score over the flashes that lit it.

    Symbols that no flash lit are not candidates; exact ties go to the lowest symbol index.
    """
    scores = np.asarray(raw_scores, dtype=float)
    lit = np.asarray(membership, dtype=float)
    if lit.ndim != 2 or scores.ndim != 1 or len(scores) != len(lit):
        raise ValueError("raw scores must align with an (n_flashes, n_symbols) membership")
    if not np.isfinite(scores).all():
        raise ValueError("raw scores must be finite")
    counts = lit.sum(axis=0)
    if not (counts > 0).any():
        raise ValueError("no symbol was lit")
    totals = lit.T @ scores
    means = np.full(lit.shape[1], -np.inf)
    means[counts > 0] = totals[counts > 0] / counts[counts > 0]
    return int(np.argmax(means))
