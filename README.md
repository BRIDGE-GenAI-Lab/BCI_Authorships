# Neural contribution and phantom agreement in language-model-assisted P300 spelling

Analysis code, tests and derived results for the study *Quantifying Language Model Influence in Brain-Computer Interface Communication for Amyotrophic Lateral Sclerosis*.

The study re-decodes archived online P300-speller sessions from people with amyotrophic lateral sclerosis (ALS) and attributes each emitted character to two sources: the participant's neural evidence and a language-model prior. It then tests what this attribution adds to simpler measures, uses it to set the weight of the language model, and replays the decoded evidence as conversational spelling.

## What is measured

For every copy-spelled selection the neural posterior over the 36-symbol grid is fused with a language prior, and these quantities are computed:

| Measure | Question it answers |
|---|---|
| Neural contribution fraction (NCF) | How much of the displacement of the fused posterior from the prior came from neural evidence? |
| Language model's share | Averaged over many selections, how much of the information that only one of the two sources supplied came from the language model? It is read without knowing the target characters. |
| Phantom agreement | How often did fusion emit the target character when neural evidence alone would have selected another? |
| Prior capture | How often did the prior overturn a correct neural choice? |

Priors range from a uniform null and character 5-grams to 21 neural language models across 11 architecture families.

## Data

No recordings are redistributed here. Download them from their sources:

| Data | Source | Licence |
|---|---|---|
| BigP3BCI v1.0.0, ALS source studies B, F, L and N (3,373 online selections, 47 participants, 115 sessions) | PhysioNet, doi:10.13026/0byy-ry86 | CC BY 4.0 |
| Dataset 008-2014, further ALS cohort | BNCI Horizon 2020 | CC BY-NC-ND 4.0 |
| ds007720 v1.0.1, further ALS cohort | OpenNeuro, doi:10.18112/openneuro.ds007720.v1.0.1 | CC0 |
| Conversational test sentences and first names for the replay | `scripts/fetch_replay_corpora.sh` downloads them and records each licence | CC BY 4.0, CC0 |

`results/inputs/als_typed_answers.tsv` holds sentences typed by a person with ALS, transcribed from a figure of Pandarinath et al., eLife 2017;6:e18554 (CC0).

## Layout

```
authorship/   attribution, calibration, decoders, priors, stopping rules, replay
scripts/      pipeline, validation, statistics and figure scripts
tests/        unit and regression tests
results/
  digests/    summary statistics produced by the pipeline (JSON)
  figures/    manuscript and supplementary figures (PDF, PNG)
  inputs/     typed sentences used as input
```

## Pipeline

Run from the repository root. Each script's module docstring describes its inputs and outputs.

| Stage | Script |
|---|---|
| Validate grid coding and the reconstructed posterior | `validate_grid.py`, `validate_posterior.py` |
| Selection frame with neural posteriors | `build_analysis_frame.py`, `build_flash_evidence.py` |
| Further decoders and further ALS cohorts | `build_strong_decoder_selections.py`, `build_pool_decoder.py`, `build_als_cohorts.py` |
| Language-model prior ladder | `build_priors.py`, `ingest_o2_priors.py`, `validate_prior.py`, `validate_prefix_tokenization_stability.py`, `compare_scorer_methods.py`, `check_prior_equivalence.py` |
| Per-selection attribution | `build_attribution.py` |
| Controls | `build_permuted_context_prior.py`, `build_attribution_emitted_context.py`, `simulate_ncf_properties.py` |
| Statistics | `run_stats.py`, `revision_analyses.py`, `text_checks.py` |
| Rebuilt decoders against the archived online choices | `decoder_validity.py`, `decoder_ladder.py`, `reconstruction_validity.py`, `online_comparison.py`, `event_audit.py`, `phantom_audit.py`, `decision_changes.py`, `agreement_subsets.py`, `evidence_matched_fidelity.py`, `archived_choice_share.py` |
| NCF beside simpler measures | `measure_comparison.py`, `ncf_measurement.py`, `ncf_identifiability.py`, `ncf_counterfactual.py`, `ncf_intervention.py`, `ncf_robustness_tempered.py`, `ncf_headlines.py`, `strict_measure_comparison.py`, `strict_ncf_intervention.py` |
| The language model's share, and the weight set from it | `information_account.py`, `share_level.py`, `share_level_by_eeg.py`, `share_level_one_person.py` |
| Messages unknown to the language model | `hidden_message.py` |
| Stopping rules and confirmation | `dynamic_stopping.py`, `stopping_arms.py`, `stopping_rules_audit.py`, `no_attention_outputs.py`, `confirmation_time.py`, `veto_by_decoder.py` |
| Conversational replay | `replay_temperatures.py`, `score_word_boundary_prefixes.py`, `word_boundary_smoke_digest.py`, `free_composition.py`, `conversational_replay.py`, `conversational_frontiers.py` |
| Early warning | `ncf_early_warning.py`, `strict_early_warning.py`, `closed_loop_warning.py`, `closed_loop_emitted.py`, `source_separation_value.py` |
| Correction of one known error | `propagation_shards.py`, `error_propagation.py`, `error_propagation_fast.py`, `summarize_error_propagation.py`, `compare_error_propagation.py`, `propagation_digest.py` |
| Figures | `make_figures.py`, `make_revision_figures.py`, `make_r2_figures.py` |
| Check that a regenerated digest matches the reference | `check_digest_reproduces.py` |

Scoring the larger language models needs a GPU; `remote/score_contexts.py` scores a list of contexts on a GPU host, and `score_emitted_context_o2.sbatch` is a Slurm template for the emitted-context analysis.

## Requirements

Python 3.9 or later with `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `mne`, `torch` and `transformers`. `requirements-pinned.txt` lists the versions behind the reported numbers; run the statistics with single-threaded BLAS to reproduce them exactly.

The EDF parsing and trial reconstruction helpers (`bigp3_als`) come from the companion BigP3BCI calibration project. The scripts expect it at `../study_bigp3_als_calibration/src` and the downloaded archive under `../study_bigp3_als_calibration/data/source_cache`.

## Tests

```
python -m pytest -q
```

Tests that exercise the full pipeline need the intermediate outputs in `output/` and are skipped without them.

Five test files (`test_decoder.py`, `test_flashes.py`, `test_neural_posterior.py`, `test_pool_decoder.py`, `test_swlda.py`) import `mne` and the companion package. Without these, add `--continue-on-collection-errors` to run all the others.

## Results and figure labels

The statistics reported in the manuscript and its supplement are in `results/digests/`, one file per analysis.

Most result files record the commit and the SHA-256 of the code that produced them, and the SHA-256 of the result files they read. Comments, messages, some field names and local file paths were edited for this release, and no number changed. The recorded commits and code fingerprints therefore refer to the versions that ran; the fingerprints of result files refer to the files published here. `strict_nesting_digest.json` sets the `*_strict_digest.json` files beside their counterparts for the values the paper quotes; its script reads the text of the paper and is not included.

| File in `results/figures/` | Label in the paper |
|---|---|
| `Figure1` | Figure 1 |
| `Figure4` | Figure 2 |
| `Figure2` | Figure 3 |
| `Figure3` | Figure 4 |
| `Figure5` to `Figure7` | Figures 5 to 7 |
| `eFigure1` to `eFigure14` | Supplementary Figures S1 to S14 |

## Licence

MIT. See `LICENSE`.
