import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import edsnlp
from eds_pseudo.cli import app
from eds_pseudo.utils import text_hash


@app.command(name="stats", registry=edsnlp.registry)
def stats(sources: List[Path], output_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Count the records, entities, characters and labels of JSONL files, and the texts found twice in one file or in
    several files, e.g. to describe the datasets of a paper without running an experiment.

    Parameters
    ----------
    sources
        JSONL files of records (`note_text`, `entities`), or folders of such files
    output_path
        JSON file where we also write the counts

    Returns
    -------
    Dict[str, Any]
        `sources` (counts of each file, with one `label:<label>` key per label, keyed by the path of the file as given,
        or from the parent of its folder, e.g. `prepared/public-train.jsonl`), `duplicate_texts` (texts found more
        than once) and `cross_source_overlaps` (texts found in several files), comparing texts after `text_hash`
        normalization
    """
    files = {
        str(path.relative_to(source.parent) if source.is_dir() else path): path
        for source in sources
        for path in (sorted(source.rglob("*.jsonl")) if source.is_dir() else [source])
    }
    distributions = {}
    hashes = defaultdict(set)
    hash_counts = Counter()
    for name, path in files.items():
        counts = Counter()
        for record in edsnlp.data.read_json(path):
            counts["records"] += 1
            counts["entities"] += len(record["entities"])
            counts["characters"] += len(record["note_text"])
            normalized_hash = text_hash(record["note_text"])
            hashes[normalized_hash].add(name)
            hash_counts[normalized_hash] += 1
            counts.update(f"label:{entity['label']}" for entity in record["entities"])
        distributions[name] = dict(sorted(counts.items()))
    result = {
        "sources": distributions,
        "duplicate_texts": sum(count > 1 for count in hash_counts.values()),
        "cross_source_overlaps": sum(len(paths) > 1 for paths in hashes.values()),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return result
