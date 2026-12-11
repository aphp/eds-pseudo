from pathlib import Path
from typing import Any, Union

import edsnlp
from eds_pseudo.cli import app
from edsnlp.core.pipeline import Pipeline


@app.command(name="infer", registry=edsnlp.registry)
def infer(
    nlp: Union[Path, Pipeline],
    input_path: Path,
    output_path: Path,
    span_getter: Any = "ents",
    batch_size: Any = "32 docs",
) -> None:
    """
    Predict the entities of each record of a JSONL file and write the records with the predictions as `entities`,
    keeping the `note_text` and the `DOC_FIELDS` of `eds_pseudo.converters`.

    Parameters
    ----------
    nlp
        Pipeline, or the path or Hugging Face name of a packaged one
    input_path
        JSONL file of records (`note_text` and optionally `DOC_FIELDS`), whose `entities`, if any, we ignore
    output_path
        JSONL file of the predicted records
    span_getter
        Spans of the doc that we write as entities
    batch_size
        Batch size of the pipeline, e.g. `32 docs` or `20000 words`
    """
    if not hasattr(nlp, "pipe"):
        nlp = edsnlp.load(nlp)
    # The empty span setter leaves the input entities out of the docs, so that the pipeline starts from blank docs
    (
        edsnlp.data.read_json(input_path, converter="eds_pseudo.dict2doc", tokenizer=nlp.tokenizer, span_setter={})
        .map_pipeline(nlp)
        .set_processing(batch_size=batch_size)
        .write_json(output_path, converter="eds_pseudo.doc2dict", span_getter=span_getter, lines=True, overwrite=True)
    )
