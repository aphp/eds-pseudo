# Reproducibility

To guarantee the reproducibility of our models, we rely on virtual environments and VCS
tools.

## Environments

We use [uv](https://docs.astral.sh/uv/) to install the dependencies of our model, with the version constraints of
the `pyproject.toml` file:

```{: .shell data-md-color-scheme="slate" }
uv sync --extra docs
```

## Versioning

We use git to version the configs and templates used to train our models. To check a generated dataset,
`eds-pseudo stats` counts the records, entities and labels of its files.

To (re-)train a model and package it, just run:

```{: .shell data-md-color-scheme="slate" }
eds-pseudo prepare-data --config configs/config.yml
eds-pseudo train --config configs/config.yml
eds-pseudo evaluate --config configs/config.yml
eds-pseudo package --config configs/config.yml
```

## Results page experiments

The experiments of the [results page](results.md) (`experiments/<name>.yml`) read AP-HP data, which is not public,
from the `runs` folder of our AP-HP training project, which checks out eds-pseudo under `eds-pseudo/`:

| Path | Content |
| --- | --- |
| `runs/gold-v1/notes` | AP-HP train, dev and test notes |
| `runs/gold-v1/real-short.jsonl`, `runs/gold-v1/qualification.jsonl` | AP-HP form answers (short fields), for train and dev, and for test |
| `runs/gold-v1/real-short-population.parquet` | Frequency of the form questions, to weight the form answer test scores |
| `runs/camembert-aphp/model` | CamemBERT model trained on AP-HP notes |
| `runs/data-v10/prepared` | Form answer examples split by source group, and augmented training notes |
| `runs/ablations-v1` | Subsets of the AP-HP notes, written by `scripts/make_ablation_data.py` |

The results page compares these experiments, on seed 42 unless noted:

| Section | Experiments |
| --- | --- |
| General results | `aphp-camembert-aphp` and `public-doctobert` (seeds 42, 13, 123), `rules` (rules only, no training), `public-0.4` (model 0.4 of Hugging Face, no training) |
| Language model | `aphp-camembert-aphp` against `aphp-camembert` and `aphp-doctobert` |
| Training size | `aphp-docs-<N>` (AP-HP documents only) and `aphp-docs-<N>-synthetic` (with the synthetic notes) for N = 10 and 30 (seeds 42, 13, 123), 100, 300, 1000 and 3373 |
| Missing document types | `aphp-without-lt-ordo`, `aphp-without-cr-cons`, `aphp-without-cr-image`, `aphp-without-cr-urge` |
| PDF extraction | `aphp-camembert-aphp-subsets` (`aphp-camembert-aphp` scored on each PDF tool and note type) |
| Presidio | `presidio` (Presidio with the `fr_core_news_lg` model of spaCy, no training) against the general results experiments, on the labels of Presidio |

Seed 13 of `aphp-camembert-aphp`, from the root of the training project:

```{: .shell data-md-color-scheme="slate" }
eds-pseudo/scripts/experiment.sh eds-pseudo/experiments/aphp-camembert-aphp.yml runs/aphp-camembert-aphp-13 \
  --vars.seed=13
```

`scripts/experiment.sh <config> <output_dir>` runs the steps of the sections of the config:

- `prepare-data`: generates the synthetic notes (`public-doctobert`)
- `train`: `eds-pseudo train`
- `predict`: `scripts/predict_package.py` (`public-0.4`, whose own `eds_pseudo` 0.4 can't share a process with
  eds-pseudo 1.0)
- `presidio`: `uv run --script scripts/predict_presidio.py`, which declares its own dependencies
- always `eds-pseudo evaluate`, whose `coarse` scores merge our labels into those of Presidio (`coarse_labels`, e.g.
  `NOM` and `PRENOM` into `PERSON`)

The experiments and figures of the article were made with the `experiments.py` and `analysis.py` scripts of the
[v0.4.0 release](https://github.com/aphp/eds-pseudo/tree/v0.4.0/scripts), which run with DVC and Poetry.
