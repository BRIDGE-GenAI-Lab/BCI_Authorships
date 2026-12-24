"""Other ways to fuse the neural and the language model's posterior, each set on other participants (Table S66).

The two divergences in NCF equal, on average, the information that each source adds about the target when the averages of
log(f_t / q_t) and log(f_t / p_t) over the targets are those expected under the fused posterior f. Weights of both sources
at the maximum of the likelihood give exactly that on the data that set them (``fit_weights``). A temperature on the fused
posterior alone does not.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import GroupKFold

from authorship.information_share import FLOOR
from authorship.speller_systems import held_out_temperature, normalised, scaled

RULES = ("fitted_weights", "eeg_half", "eeg_double", "average", "fitted_average")


def _logs(rows):
    return np.log(np.maximum(rows, FLOOR))


def fit_weights(neural, prior, targets) -> np.ndarray:
    """Weights (neural, prior) of the log-linear pool f ~ q^a p^b that make the targets most likely."""
    q, p, at = _logs(neural), _logs(prior), np.arange(len(targets))

    def loss(x):
        z = x[0] * q + x[1] * p
        z = z - z.max(1, keepdims=True)
        f = np.exp(z)
        total = f.sum(1)
        f /= total[:, None]
        slope = [-(s[at, targets] - (f * s).sum(1)).mean() for s in (q, p)]
        return -(z[at, targets] - np.log(total)).mean(), np.array(slope)
    return minimize(loss, [1.0, 1.0], jac=True, method="L-BFGS-B", bounds=[(0.01, 10.0)] * 2).x


def fit_average(neural, prior, targets) -> float:
    """Weight of the neural posterior in the average f = w q + (1 - w) p that makes the targets most likely."""
    at = np.arange(len(targets))
    q, p = neural[at, targets], prior[at, targets]
    return float(minimize_scalar(lambda w: -_logs(w * q + (1 - w) * p).mean(), bounds=(0.01, 0.99), method="bounded").x)


def fused_by(rule: str, neural, prior, targets, groups, folds: int = 5) -> np.ndarray:
    """Fused posteriors under one rule. Whatever the rule learns comes from the participants of the other folds; every
    rule but ``fitted_weights`` ends with a held-out temperature on the fused posterior."""
    if rule == "eeg_half":
        out = normalised(0.5 * _logs(neural) + _logs(prior))
    elif rule == "eeg_double":
        out = normalised(2.0 * _logs(neural) + _logs(prior))
    elif rule == "average":
        out = 0.5 * (neural + prior)
    elif rule in ("fitted_weights", "fitted_average"):
        out = np.empty_like(neural)
        for train, test in GroupKFold(folds).split(neural, groups=groups):
            if rule == "fitted_weights":
                a, b = fit_weights(neural[train], prior[train], targets[train])
                out[test] = normalised(a * _logs(neural[test]) + b * _logs(prior[test]))
            else:
                w = fit_average(neural[train], prior[train], targets[train])
                out[test] = w * neural[test] + (1 - w) * prior[test]
    else:
        raise ValueError(f"unknown rule {rule}")
    return out if rule == "fitted_weights" else scaled(out, held_out_temperature(out, targets, groups))
