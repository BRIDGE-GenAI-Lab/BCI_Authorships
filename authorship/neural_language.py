"""Neural language models that read a speller's own output, with every answer kept so that no text is asked twice."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from authorship.calibration import fit_temperature
from authorship.free_text import TextContexts
from authorship.remote_scorer import RemoteScorer
from authorship.speller_systems import stored_priors, target_indices

FOLDER = Path(__file__).resolve().parents[1] / "output" / "neural_texts"


class NeuralLanguage:
    """One or more models by name. ``contexts(model)`` is a language for ``free_text``; the texts it needs are looked up
    in ``folder`` and asked on ``host`` when they are missing (``host`` None: every text must be there)."""

    def __init__(self, models: Sequence[str], host: str | None = None, python: str = "python3", folder: Path = FOLDER, **scorer) -> None:
        self.models, self.host, self.python, self.folder, self.scorer = tuple(models), host, python, Path(folder), scorer
        self._scorers: Dict[str, RemoteScorer] = {}
        self._contexts: Dict[str, TextContexts] = {}
        self._stored: Dict[str, int] = {}
        self._priors, self._index = stored_priors(self.models)
        self._started = time.time()

    def _file(self, model: str) -> Path:
        return self.folder / f"{model.replace('/', '_')}.npz"

    def contexts(self, model: str) -> TextContexts:
        if model not in self._contexts:
            language = TextContexts(lambda texts: self._ask(model, texts))
            if self._file(model).exists():
                with np.load(self._file(model)) as kept:
                    language.add(kept["texts"].tobytes().decode("ascii").split("\n"), kept["rows"])
            self._contexts[model], self._stored[model] = language, int(language._scored.sum())
        return self._contexts[model]

    def _ask(self, model: str, texts: Sequence[str]) -> np.ndarray:
        if self.host is None:
            raise LookupError(f"{len(texts)} texts of {model} are not stored and no host is given")
        if model not in self._scorers:
            self._scorers[model] = RemoteScorer(self.host, self.python, model, **self.scorer)
        scorer = self._scorers[model]
        before = scorer.asked // 50000
        try:
            rows = scorer(texts)
        except Exception:
            self.save()
            raise
        if scorer.asked // 50000 > before:
            print(f"    {model}: {scorer.asked} texts asked, {time.time() - self._started:.0f} s", flush=True)
            self.save()
        return rows

    def temperature(self, model: str, table, rows) -> float:
        """Fitted on the archived contexts of some selections, as for the study's other priors."""
        context = table["context_prefix"].iloc[rows].map(self._index).to_numpy(int)
        return fit_temperature(self._priors[model][context], target_indices(table)[rows])

    def save(self) -> None:
        for model, language in self._contexts.items():
            texts, rows = language.scored()
            if len(texts) > self._stored[model]:
                self.folder.mkdir(parents=True, exist_ok=True)
                part = self._file(model).with_suffix(".part.npz")
                np.savez(part, texts=np.frombuffer("\n".join(texts).encode("ascii"), np.uint8), rows=rows)
                part.replace(self._file(model))
                self._stored[model] = len(texts)

    def close(self) -> None:
        self.save()
        for scorer in self._scorers.values():
            scorer.close()
        self._scorers.clear()
