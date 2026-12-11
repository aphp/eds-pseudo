"""
The `eds-pseudo` command, with one module per subcommand (except `train`, the training loop of EDS-NLP):

```text
eds-pseudo prepare-data   build the train, dev and test files read by the experiment configs
eds-pseudo train          train a pipeline with the training loop of EDS-NLP
eds-pseudo evaluate       score a pipeline (or saved predictions) on evaluation sets
eds-pseudo stats          count records, entities and labels of JSONL files
eds-pseudo experiments    gather the metrics of several run folders into one CSV
eds-pseudo package        build a wheel of a trained pipeline with its model card
eds-pseudo infer          write the predictions of a pipeline on JSONL records
```
"""

from confit import Cli

import edsnlp
from edsnlp.training.trainer import train

app = Cli(pretty_exceptions_show_locals=False)

# We register the training loop of EDS-NLP as is, so `eds-pseudo train` reads the same config sections as
# `python -m edsnlp.train`, with the eds_pseudo converters, scorers and components that `eds_pseudo/__init__.py`
# imports for the config to name them
app.command(name="train", registry=edsnlp.registry)(train)

# Each module registers its subcommand on `app` when we import it, so the imports come after `app`
from eds_pseudo.cli import evaluate, experiments, infer, package, prepare_data, stats


# The console script calls `sys.exit` with what the entry point returns, and a command such as `evaluate` returns its
# metrics, which would exit with code 1, so the entry point drops it
def main() -> None:
    app()
