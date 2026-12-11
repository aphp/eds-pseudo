"""
The `eds-pseudo` command, with one module per subcommand:

```text
eds-pseudo prepare-data   build the train, dev and test files read by the experiment configs
eds-pseudo evaluate       score a pipeline (or saved predictions) on evaluation sets
eds-pseudo stats          count records, entities and labels of JSONL files
eds-pseudo experiments    gather the metrics of several run folders into one CSV
eds-pseudo package        build a wheel of a trained pipeline with its model card
eds-pseudo infer          write the predictions of a pipeline on JSONL records
```
"""

from confit import Cli

app = Cli(pretty_exceptions_show_locals=False)

# Each module registers its subcommand on `app` when we import it, so the imports come after `app`
from eds_pseudo.cli import evaluate, experiments, infer, package, prepare_data, stats  # noqa: E402, F401


def main() -> None:
    app()
