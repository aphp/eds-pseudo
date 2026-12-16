import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import edsnlp
from eds_pseudo.cli import app
from edsnlp.core.pipeline import Pipeline
from edsnlp.core.stream import Stream
from edsnlp.training.trainer import GenericScorer


@dataclass
class Evaluation:
    """
    One evaluation set of `eds-pseudo evaluate`: the gold docs, the scorer that runs on them, and optionally the docs
    that another process predicted on the same texts in the same order (e.g. `scripts/predict_package.py` for model
    0.4), in which case no pipeline runs and the metrics of the scorer compare the two streams
    """

    data: Stream
    scorer: GenericScorer
    predictions: Optional[Stream] = None


@app.command(name="evaluate", registry=edsnlp.registry)
def evaluate(
    evaluations: Dict[str, Evaluation],
    nlp: Optional[Pipeline] = None,
    output_dir: Path = Path("artifacts"),
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Score a pipeline, or the `predictions` of an evaluation, on each evaluation set, and write the metrics of each
    set to `<output_dir>/<name>-metrics.json`, which `eds-pseudo experiments` and `eds-pseudo package` read.

    Parameters
    ----------
    evaluations
        Evaluation sets keyed by name, e.g. `original-test`
    nlp
        Pipeline to score, unused when every evaluation has `predictions`
    output_dir
        Run folder where the metric files go
    device
        Device of the pipeline, `cuda` when available by default

    Returns
    -------
    Dict[str, Any]
        Metrics of each evaluation set, as written in its file
    """
    if nlp is not None:
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        nlp.to(device)
    results = {}
    for name, evaluation in evaluations.items():
        if evaluation.predictions is None:
            # The scorer runs the pipeline on copies of the gold docs, so we only convert the records here
            with nlp.select_pipes(enable=[]):
                docs = list(evaluation.data.map_pipeline(nlp))
            metrics = evaluation.scorer(nlp, docs)
        else:
            golds, preds = list(evaluation.data), list(evaluation.predictions)
            # The metrics pair the gold and predicted docs by position, so both files must hold the same texts
            if [doc.text for doc in golds] != [doc.text for doc in preds]:
                raise ValueError(f"The predictions of {name} don't follow the texts of its data")
            metrics = {key: metric(golds, preds) for key, metric in evaluation.scorer.metrics.items()}
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{name}-metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        results[name] = metrics
    return results
