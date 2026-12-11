import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from confit import Config

import edsnlp
from eds_pseudo.cli import app
from edsnlp.core.pipeline import Pipeline

# Name, Hugging Face metric type and metric file key of the scores that we write in the model card
SCORES = (("Precision", "precision", "p"), ("Recall", "recall", "r"), ("F1", "f1", "f"))


@app.command(name="package", registry=edsnlp.registry)
def package(
    pipeline: Union[Path, Pipeline],
    name: str,
    version: str = "1.0.0",
    root_dir: Path = Path("."),
    dist_dir: Path = Path("dist"),
    distributions: List[str] = ["wheel"],
    code_dependency: str = "eds-pseudo>=1.0.0b1,<2",
    code_check: str = "error",
    publish_index: Optional[str] = None,
    isolation: bool = True,
    skip_build_dependency_check: bool = False,
    metadata: Dict[str, Any] = {},
    readme_replacements: Dict[str, str] = {},
    card_metadata: Dict[str, Any] = {},
    results_dir: Optional[Path] = None,
    results: Dict[str, str] = {},
    label_results: List[str] = [],
):
    """
    Package a pipeline so that the package depends on `code_dependency` instead of holding a copy of the eds_pseudo
    code.

    The README is the model card of the package: we write `card_metadata` as its front matter in place of
    `<!-- modelcard -->`. When `results_dir` is a run folder, we add the scores of its metric files to that front
    matter as the `model-index` that Hugging Face shows as evaluation results, and as tables in place of
    `<!-- metrics -->`.

    Parameters
    ----------
    pipeline
        Pipeline, or the path of a saved one, e.g. `<run>/model-last`
    name
        Distribution name, e.g. `eds-pseudo-public-v2`
    version
        Version of the distribution
    root_dir
        Folder whose `pyproject.toml` and README the package starts from
    dist_dir
        Folder of the built distributions
    distributions
        Kinds of distribution to build, `wheel` and or `sdist`
    code_dependency
        Requirement on eds-pseudo written in the package metadata
    code_check
        What EDS-NLP does (`error`, `warn` or `off`) when it can't tell that the packaged model will run with the
        published eds-pseudo: `code_dependency` isn't on the index, the local code differs from the published wheel,
        or eds-pseudo is installed in editable mode
    publish_index
        uv index of `pyproject.toml` on which EDS-NLP looks for `code_dependency` for that check, the only publishable
        index by default
    isolation
        Whether the build runs in an isolated environment
    skip_build_dependency_check
        Whether the build skips checking its build dependencies
    metadata
        Extra package metadata, e.g. its description or authors
    readme_replacements
        Strings of the README to replace, on top of the model card and metrics placeholders
    card_metadata
        Front matter of the model card, e.g. its license, tags and gating fields
    results_dir
        Run folder with the `<evaluation>-metrics.json` files of `eds-pseudo evaluate`, e.g. the archived run of the
        packaged model
    results
        Evaluations of `results_dir` to report and the name we show for each, e.g. `{"original-test": "AP-HP test
        notes"}`. Each gets the micro NER strict match P/R/F1 and the redaction rates of the whole pipeline
    label_results
        Evaluations of `results` that also get the NER token match P/R/F1 of each label
    """
    if not hasattr(pipeline, "package"):
        pipeline = edsnlp.load(pipeline)
    front_matter = dict(card_metadata)
    readme_replacements = dict(readme_replacements)
    if results_dir is not None:
        # The `final` key of a metric file holds the scores of the whole pipeline (rules and NER model)
        model_results = []
        rows = [
            "| Evaluation set | Documents | Precision | Recall | F1 | Redacted tokens | Fully redacted documents |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        label_tables = []
        for evaluation, dataset in results.items():
            scores = json.loads((results_dir / f"{evaluation}-metrics.json").read_text())["final"]
            exact, redact = scores["exact"]["micro"], scores["redact"]["micro"]
            metrics = [
                *(
                    {"type": kind, "name": f"Exact Scores / micro / {name}", "value": round(exact[key], 4)}
                    for name, kind, key in SCORES
                ),
                {"type": "recall", "name": "Redaction / Tokens", "value": round(redact["token_r"], 4)},
                {"type": "accuracy", "name": "Redaction / Full documents", "value": round(redact["full"], 4)},
            ]
            rows.append(
                f"| {dataset} | {redact['documents']:,} | {exact['p']:.3f} | {exact['r']:.3f} | {exact['f']:.3f} "
                f"| {redact['token_r']:.3f} | {redact['full']:.3f} |"
            )
            if evaluation in label_results:
                labels = {label: value for label, value in scores["token"].items() if label != "micro"}
                metrics += [
                    {"type": kind, "name": f"Token Scores / {label} / {name}", "value": round(value[key], 4)}
                    for label, value in labels.items()
                    for name, kind, key in SCORES
                ]
                label_tables.append(
                    f"NER token match on {dataset}:\n\n| Label | Precision | Recall | F1 |\n"
                    "| --- | ---: | ---: | ---: |\n"
                    + "\n".join(f"| `{k}` | {v['p']:.3f} | {v['r']:.3f} | {v['f']:.3f} |" for k, v in labels.items())
                )
            model_results.append(
                {
                    "task": {"type": "token-classification"},
                    "dataset": {"name": dataset, "type": evaluation},
                    "metrics": metrics,
                }
            )
        front_matter["model-index"] = [{"name": name, "results": model_results}]
        readme_replacements["<!-- metrics -->"] = "\n\n".join(
            [
                "## Metrics",
                "Scores of the whole pipeline on internal AP-HP data, which is not distributed. NER strict match "
                "counts the entities with the same boundaries and label, NER token match counts their tokens, and "
                "redaction counts the gold tokens (or the documents with all their gold tokens) that the pipeline "
                "redacts whatever their predicted label. The [results page]"
                "(https://aphp.github.io/eds-pseudo/latest/results/) compares this model with the other models on "
                "more AP-HP evaluation sets.",
                "\n".join(rows),
                *label_tables,
            ]
        )
    if front_matter:
        # Config.to_yaml_str also writes the nested sections that confit gives as Config objects
        readme_replacements["<!-- modelcard -->"] = "---\n" + Config(front_matter).to_yaml_str() + "---"
    return pipeline.package(
        name=name,
        version=version,
        root_dir=root_dir,
        dist_dir=dist_dir,
        distributions=distributions,
        code="dependency",
        code_dependency=code_dependency,
        code_check=code_check,
        publish_index=publish_index,
        isolation=isolation,
        skip_build_dependency_check=skip_build_dependency_check,
        metadata=metadata,
        readme_replacements=readme_replacements,
    )
