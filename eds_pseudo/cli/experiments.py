import json
from pathlib import Path
from typing import Any, Dict, List

import edsnlp
from eds_pseudo.cli import app


@app.command(name="experiments", registry=edsnlp.registry)
def experiments(
    runs_dir: Path = Path("artifacts"),
    output_path: Path = Path("artifacts/experiments.csv"),
) -> List[Dict[str, Any]]:
    """
    Gather the `<evaluation>-metrics.json` files that `eds-pseudo evaluate` wrote in each run folder of `runs_dir`
    into one CSV, so that we can compare runs side by side.

    Parameters
    ----------
    runs_dir
        Folder of run folders, a run without metric files is left out
    output_path
        CSV with one row per run and one `<evaluation>/<metric path>` column per score, e.g.
        `original-test/final/exact/micro/f`

    Returns
    -------
    List[Dict[str, Any]]
        Rows of the CSV
    """
    import pandas as pd

    rows = []
    for run in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        row = {"run": run.name}
        for metrics_path in sorted(run.glob("*-metrics.json")):
            evaluation = metrics_path.name.removesuffix("-metrics.json")
            scores = pd.json_normalize(json.loads(metrics_path.read_text()), sep="/").iloc[0].to_dict()
            row.update({f"{evaluation}/{key}": value for key, value in scores.items()})
        if len(row) > 1:
            rows.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return rows
