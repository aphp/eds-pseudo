# Changelog

## Unreleased

- Add RPPS pattern to the `eds_pseudo.simple_rules` component
- eds-pseudo can now be installed with pip and provides the `eds-pseudo` command (`prepare-data`, `train`, `evaluate`, `stats`, `experiments`, `package` and `infer`), where `train` runs the training loop of EDS-NLP
- `data/templates.txt` is replaced by the annotated templates of `data/templates.jsonl`, from which `eds-pseudo prepare-data` generates the synthetic dataset
- Models are now packaged with a dependency on `eds-pseudo>=2.0.0b1,<3` instead of a copy of the `eds_pseudo` code
- eds-pseudo and its models now share their major version, so a model 2.x runs with `eds-pseudo` 2.x. The patch number counts the changes of the code (e.g. `eds-pseudo` 2.0.1), and the minor number those of the training data of a model (e.g. `eds-pseudo-public-v2` 2.1.0)
- `eds-pseudo package` now writes the scores of a run folder (`--package.results_dir`) in the model card, as tables and as the `model-index` that Hugging Face shows as evaluation results
- `eds_pseudo.dates` now builds on the `eds.dates` matcher of EDS-NLP, and still labels birth dates as `DATE_NAISSANCE`
- New `eds_pseudo.redact` metric, which counts the redacted characters and tokens of the gold entities whatever their predicted label, and `eds_pseudo.final`, which runs it with the exact, token and overlap NER metrics of EDS-NLP on the whole pipeline
- Poetry and DVC are removed, and the experiments of the results page are now in `experiments/`, with the scripts that build their data and figures in `scripts/`
- The deprecated factory names (`pseudonymisation-rules`, `pseudonymisation-dates`, `pseudonymisation-addresses`, `structured-data-matcher` and `clean-entities`) and the `eds_pseudo.privacy` metric are removed
- New `eds_pseudo.coarse` metric, which merges our labels into coarser ones before scoring (e.g. `NOM` and `PRENOM` into `PERSON`), for the comparison with Presidio
- `eds_pseudo.dates_normalizer` now reads the day of a date whose other numbers are zeros, e.g. "15/00/0000", as it already did when they were letters, e.g. "15/XX/XXXX"
- `eds_pseudo.context` no longer renames the `EMAIL` key of `doc._.context` into `MAIL`, it only labels the matches of its values as `MAIL`
- The results page compares the public model with model 0.4 of Hugging Face, whose predictions `scripts/predict_package.py` writes in a separate process, since `eds-pseudo evaluate` can now score the `predictions` of an evaluation instead of running a pipeline

## v0.4.0 (2024-05-24)

- Added `eds_pseudo.dates_normalizer` to parse ML detected dates and extract their value and format.
- Support empty `doc._.context` field
- Update EDS-NLP to v0.10.7:
  - fix somes issues with jsonl loading
  - more transformer overriding options
  - fix out-of-memory issues (auto split transformer input depending on the available memory)
  - fixes some multiprocessing deadlock issues
  - add chunk sorting option to the lazy collection `set_processing` method
- Replace `gen_dataset/train.jsonl` with the original fictitious templates and the dataset generation script.
- Update the README with the instructions to download the public pre-trained model.
- Improve packaging to add evaluation results to the model's meta field and packaged model README (for HF)

## v0.3.0 (2023-12-01)

- Refactoring and fixes to use [edsnlp](https://github.com/aphp/edsnlp) instead of spaCy.
- Renamed `eds_pseudonymisation` to `eds_pseudo` and default model name to `eds_pseudo_aphp`.
- Renamed `pipelines` to `pipes`
- New `scripts/train.py` script to train the model

Some fixes to enable training the model:
- committed the missing script `infer.py`
- changed config default bert model to `camembert-base`
- put `config.cfg` as a dependency, not params
- default to cpu training
- allow for missing metadata (i.e. omop's `note_class_source_value`)

## v0.2.0 (2023-05-04)

Many fixes along the publication of our [article](https://arxiv.org/pdf/2303.13451.pdf):

- Tests for the rule-based components
- Code documentation and cleaning
- Experiment and analysis scripts
- Charts and tables in the Results page of our documentation

## v0.1.0 (2022-05-13)

Inception ! :tada:

### Features

- spaCy project for pseudonymisation
- Pseudonymisation-specific pipelines:
    - `pseudonymisation-rules` for rule-based pseudonymisation
    - `pseudonymisation-dates` for date detection and normalisation
    - `structured-data-matcher` for structured data detection (eg first and last name, available in the information system)
- Evaluation methodology
