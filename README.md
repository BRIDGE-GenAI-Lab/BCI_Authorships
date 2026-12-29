# What the EEG and the language model each contribute to P300 spelling

Analysis code, tests and derived results for the study *Quantifying Language Model Influence in Brain-Computer Interface Communication for Amyotrophic Lateral Sclerosis*.

The study re-decodes archived online P300-speller sessions from people with amyotrophic lateral sclerosis (ALS) and attributes each emitted character to two sources: the participant's neural evidence and a language-model prior. A source ledger in bits separates what only the neural evidence supplied, what only the language model supplied, and the overlap of the two, which is negative when they conflict. The study tests what this ledger adds to simpler measures, uses it to choose between about equally accurate configurations, counts the same two parts in letters to forecast how many the language model corrected and how many it overturned, sets the weight of the language model for an accepted loss of letters, and replays the decoded evidence as conversational spelling.

## What is measured

For every copy-spelled selection the neural posterior over the 36-symbol grid is fused with a language prior, and these quantities are computed:

| Measure | Question it answers |
|---|---|
| Neural contribution fraction (NCF) | How much of the displacement of the fused posterior from the prior came from neural evidence? |
| Source ledger | How many bits did only the neural evidence supply (unique neural) and only the language model (unique model), and how large is their overlap (shared; negative when the two conflict)? The three lines add up exactly to what the fused output says about a character. |
| Unique-model fraction | Averaged over many selections, how much of the information that only one of the two sources supplied came from the language model? It equals 1 minus pooled NCF and is read without knowing the target characters. |
| Corrected selections | How often did fusion emit the target character when neural evidence alone would have selected another? |
| Overturned selections | How often did the prior overturn a correct neural choice? |
| NCF in letters: forecast of corrected and overturned letters | How many letters did the language model correct, and how many did it overturn, read without knowing the target characters? How far to trust the model is first estimated from many unlabelled letters, by the agreement of the two sources (shared bits); the two parts that pooled NCF counts in bits are then counted in letters. |

In code and result files, corrected selections are called `phantom` (phantom agreement) or `rescue`, overturned selections `capture` (prior capture), and the forecast `audit`.

Priors range from a uniform null and character 5-grams to 21 neural language models across 11 architecture families.

## Data

No recordings are redistributed here. Download them from their sources:

| Data | Source | Licence |
|---|---|---|
| BigP3BCI v1.0.0, ALS source studies B, F, L and N (3,373 online selections, 47 participants, 115 sessions) | PhysioNet, doi:10.13026/0byy-ry86 | CC BY 4.0 |
| Dataset 008-2014, further ALS cohort | BNCI Horizon 2020 | CC BY-NC-ND 4.0 |
| ds007720 v1.0.0 (v1.0.1 holds the same recordings), further ALS cohort | OpenNeuro, doi:10.18112/openneuro.ds007720.v1.0.0 | CC0 |
| Conversational test sentences and first names for the replay | `scripts/fetch_replay_corpora.sh` downloads them and records each licence | CC BY 4.0, CC0 |

`results/inputs/als_typed_answers.tsv` holds sentences typed by a person with ALS, transcribed from a figure of Pandarinath et al., eLife 2017;6:e18554 (CC0). `ordinary_text_temperatures.csv` in the same folder holds the language models' temperatures fitted on everyday messages. The other files of that folder are inputs of the further analyses below.

## Layout

```
authorship/   attribution, calibration, decoders, priors, stopping rules, replay
bigp3_als/    reading the EDF recordings and rebuilding trials and calibration epochs
scripts/      pipeline, validation, statistics and figure scripts
tests/        unit and regression tests
results/
  digests/    summary statistics produced by the pipeline (JSON)
  figures/    manuscript and supplementary figures (PDF, PNG)
  inputs/     typed sentences and counts used as input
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
| NCF beside simpler measures | `measure_comparison.py`, `ncf_measurement.py`, `ncf_identifiability.py`, `ncf_counterfactual.py`, `ncf_intervention.py`, `ncf_robustness_tempered.py`, `ncf_headlines.py`, `same_information.py`, `strict_measure_comparison.py`, `strict_ncf_intervention.py` |
| Source ledger | `source_ledger.py`, `natural_experiments.py`, `information_account.py`, `probability_floor.py` |
| Which spellers lose the most letters when the context is wrong | `later_losses.py` |
| Which of several about equally accurate configurations to choose | `configuration_choice.py` |
| NCF in letters: forecast of corrected and overturned letters | `audit_archive.py`, `audit_typed.py`, `ncf_in_letters.py`, `audit_weight.py`, `same_eeg.py`, `regression_forms.py`, `limit_on_harm.py` (in this order) |
| Checks of the weight that the forecast sets: the first weight that reaches the accepted loss or the last within it, the exact weight, and recordings divided between setting and counting | `weight_choice.py`, `split_recordings.py` |
| Calibration from the setup of a session | `calibration_phase.py`, `ordinary_text.py`, `calibration_sources.py` |
| Weight of the language model set from the ledger | `share_level.py`, `share_level_by_eeg.py`, `share_level_one_person.py`, `label_free_weight.py`, `unseen_models.py`, `message_divisions.py` |
| Messages unknown to the language model | `hidden_message.py` |
| Stopping rules and confirmation | `dynamic_stopping.py`, `stopping_arms.py`, `stopping_rules_audit.py`, `no_attention_outputs.py`, `confirmation_time.py`, `veto_by_decoder.py` |
| Conversational replay | `replay_temperatures.py`, `score_word_boundary_prefixes.py`, `word_boundary_smoke_digest.py`, `free_composition.py`, `conversational_replay.py`, `conversational_frontiers.py` |
| Early warning | `ncf_early_warning.py`, `strict_early_warning.py`, `closed_loop_warning.py`, `closed_loop_emitted.py`, `source_separation_value.py` |
| Correction of one known error | `propagation_shards.py`, `error_propagation.py`, `error_propagation_fast.py`, `summarize_error_propagation.py`, `compare_error_propagation.py`, `propagation_digest.py` |
| Figures | `make_figures.py`, `make_revision_figures.py`, `make_r2_figures.py` |
| Check that a regenerated digest matches the reference | `check_digest_reproduces.py` |

Scoring the larger language models needs a GPU; `remote/score_contexts.py` scores a list of contexts on a GPU host, and `score_emitted_context_o2.sbatch` is a Slurm template for the emitted-context analysis.

Many of the scripts read stored evidence of the further cohorts from `output/als_cohorts/` (made by `build_als_cohorts.py`) and next-character distributions of GPT-2 and the Qwen2.5 models from `output/neural_texts/`. A text that is not yet stored there is scored on the machine given with `--host`, which `hidden_message.py`, `share_level.py` and `ordinary_text.py` accept. `share_level_by_eeg.py`, `share_level_one_person.py`, `label_free_weight.py` and `message_divisions.py` only read what is stored, so run `share_level.py` with `--neural` first.

## Requirements

Python 3.9 or later with `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `pyarrow`, `matplotlib`, `mne`, `pyriemann`, `nltk`, `torch` and `transformers`, and `datasets` only to fit the 5-gram on WikiText again. `requirements-pinned.txt` lists the versions behind the reported numbers; run the statistics with single-threaded BLAS to reproduce them exactly.

Everything needed to decode the recordings is in this repository. The helpers in `bigp3_als/` that read the EDF files and rebuild trials come from our companion project, [P300 speller performance in ALS](https://github.com/Alon-Gorenshtein/P300-speller-performance-in-amyotrophic-lateral-sclerosis-In-BigP3BCI-) (version 1.0.17); the code of every function is unchanged.

Set `P3X_COMPANION` to a folder for the recordings and keep the folder names of PhysioNet below `data/source_cache`:

```
export P3X_COMPANION=/path/to/recordings
# $P3X_COMPANION/data/source_cache/bigP3BCI-data/StudyB/B_01/SE001/Train/.../*.edf
```

Without the variable the scripts look in `../study_bigp3_als_calibration`.

## Tests

```
python -m pytest -q
```

Tests that exercise the full pipeline need the intermediate outputs in `output/` and are skipped without them.

Five test files (`test_decoder.py`, `test_flashes.py`, `test_neural_posterior.py`, `test_pool_decoder.py`, `test_swlda.py`) import `mne`. Without it, add `--continue-on-collection-errors` to run all the others. Tests that read recordings are skipped when the EDF files are absent.

## Results and figure labels

The statistics reported in the manuscript and its supplement are in `results/digests/`, one file per analysis.

Most result files record the commit and the SHA-256 of the code that produced them, and the SHA-256 of the result files they read. Comments, messages, some field names and local file paths were edited for this release, and no number changed. The recorded commits and code fingerprints therefore refer to the versions that ran; the fingerprints of result files refer to the files published here. `dynamic_stopping_digest.json` holds nine stopping rules; the script also replays four more (P5, P6, P5v and P6v), so a new run has more rows and the same numbers in the stored ones. `strict_nesting_digest.json` sets the `*_strict_digest.json` files beside their counterparts for the values the paper quotes; its script reads the text of the paper and is not included.

| File in `results/figures/` | Label in the paper |
|---|---|
| `Figure1` | Figure 1 |
| `Figure4` | Figure 2 |
| `Figure2` | Figure 3 |
| `Figure3` | Figure 4 |
| `Figure5`, `Figure6` | Figures 5 and 6 |
| `eFigure1` to `eFigure10` | Supplementary Figures S1 to S10 |

The folder `results/digests/` also holds numbers that the paper does not show.

## Further analyses, not reported in the paper

Five programs, with their results and inputs, study questions that the paper leaves out:

| Question | Script | Result file | Inputs in `results/inputs/` |
|---|---|---|---|
| Can text typed with attention be told from text typed without it? | `patient_in_loop.py` | `patient_in_loop_digest.json` | |
| And after a language model has rewritten it? | `corrected_text.py` | `corrected_text_digest.json` | `corrected_texts.csv` |
| How good are sentences that a small language model writes from the EEG evidence? | `sentence_repair.py` | `sentence_repair_digest.json` | `repaired_texts.csv`, `new_sentences.csv` |
| Which errors stand in online copy-phrase runs? | `copy_phrase_runs.py` | `copy_phrase_digest.json` | `copy_phrase_series.csv` |
| Which errors stand in the output of a speech interface? | `speech_interface.py` | `speech_interface_digest.json` | `speech_cued_sentences.csv`, `speech_home_ratings.csv` |

`copy_phrase_series.csv` holds counts read from ds007720 (above); `speech_cued_sentences.csv` and `speech_home_ratings.csv` hold counts read from the recordings of one man with ALS on Dryad (doi:10.5061/dryad.dncjsxm85; CC0). They contain no sentences. `new_sentences.csv` holds English sentences from [Tatoeba](https://tatoeba.org) with number, contributor and date of each (CC BY 2.0 FR). `corrected_texts.csv` holds the texts of the simulated speller with a language model's version of each. `repaired_texts.csv` holds the sentences that the small language models wrote for the replayed messages, with the bits of each source (rank 0 is the target text, ranks 1 to 3 are the most probable sentences found; the bits and the probability were summed over all sentences found, at most nine, so that `--write` is needed to compute them anew). `corrected_texts.csv` and `repaired_texts.csv` hold target messages from COMM2 (K. Vertanen, 2013; [aactext.org/comm2](https://aactext.org/comm2); CC BY 4.0 on its page, CC BY-ND 3.0 in its readme) and the Imagine test set (K. Vertanen and P. O. Kristensson, 2011; [aactext.org/imagine](https://aactext.org/imagine); CC BY 4.0), in capitals and without punctuation, beside the decoded texts.

`patient_in_loop.py` and `corrected_text.py` also accept `--host`. `sentence_repair.py` counts the stored sentences. With `--write URL` it has them written by a language model that a local [llama.cpp](https://github.com/ggml-org/llama.cpp) server runs; `authorship/word_pieces.py` names the server options that give exact probabilities. The models are LFM3-1.7B (LFM Open License 1.0) and Nemotron-3.5-Bolt-E2B (OpenMDW 1.1), both in 4-bit files.

## Licence

MIT. See `LICENSE`.
