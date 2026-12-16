import hashlib
from pathlib import Path
from typing import List

from confit import Cli

import edsnlp

app = Cli(pretty_exceptions_show_locals=False)


@app.command(name="make-ablation-data")
def make_ablation_data(
    original_train: Path,
    original_test: Path,
    output_dir: Path,
    sizes: List[int] = [10, 30, 100, 300, 1000],
    note_types: List[str] = ["LT-ORDO", "CR-CONS", "CR-IMAGE", "CR-URGE"],
) -> None:
    """
    Write the subsets of the AP-HP notes read by the ablation experiments of the results page, and print the number of
    records of each:

    - `original-train-notes-<size>.jsonl`: nested subsets of `size` training documents (the 10 documents are in the
      30 documents, which are in the 100 documents, and so on)
    - `original-train-without-<type>.jsonl` and `original-test-<type>.jsonl`: training without one note type, test
      notes of that type only
    - `original-test-pdfbox.jsonl` and `original-test-edspdf.jsonl`: the test notes extracted by both PDF types

    Parameters
    ----------
    original_train
        AP-HP training notes, with a `note_class_source_value` note type
    original_test
        AP-HP test notes, with `note_id` values like `test/<pdftype>/<id>`, as some notes were extracted by both
        pdfbox and edspdf
    output_dir
        Folder of the subsets
    sizes
        Numbers of training documents of the nested subsets
    note_types
        Note types left out of training one at a time
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train = list(edsnlp.data.read_json(original_train))
    test = list(edsnlp.data.read_json(original_test))
    # We order the training documents by a hash of their id, so that a subset takes the first `size` documents and
    # holds the smaller subsets
    ordered = sorted(train, key=lambda r: hashlib.sha256(r["note_id"].encode()).digest())
    files = {f"original-train-notes-{size}": ordered[:size] for size in sizes}
    for note_type in note_types:
        files[f"original-train-without-{note_type.lower()}"] = [
            r for r in train if r["note_class_source_value"] != note_type
        ]
        files[f"original-test-{note_type.lower()}"] = [r for r in test if r["note_class_source_value"] == note_type]
    # Test notes of each PDF type by id, of which we keep the ids that both PDF types extracted
    by_pdftype = {
        pdftype: {r["note_id"].split("/")[2]: r for r in test if r["note_id"].split("/")[1] == pdftype}
        for pdftype in ("pdfbox", "edspdf")
    }
    for pdftype, notes in by_pdftype.items():
        files[f"original-test-{pdftype}"] = [
            r for note_id, r in notes.items() if note_id in by_pdftype["pdfbox"] and note_id in by_pdftype["edspdf"]
        ]
    for name, records in files.items():
        edsnlp.data.write_json(records, output_dir / f"{name}.jsonl", lines=True, overwrite=True)
        print(f"{name}: {len(records)} records")


if __name__ == "__main__":
    app()
