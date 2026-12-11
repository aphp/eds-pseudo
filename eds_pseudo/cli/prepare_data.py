import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import edsnlp
from eds_pseudo.augment import generate_records
from eds_pseudo.cli import app
from eds_pseudo.utils import text_hash


def read_records(path: Path) -> List[Dict[str, Any]]:
    """
    Records of a JSONL file with their `group_id` and only the `start`, `end` and `label` of each entity, since some
    exports also copy the entity text or ids, which we don't want in the prepared files. The group of a record is its
    `source_id` (one note or one person), otherwise the hash of its text, and the records of a group always land in the
    same split
    """
    return [
        {
            **record,
            "entities": [{key: ent[key] for key in ("start", "end", "label")} for ent in record["entities"]],
            "group_id": str(record.get("source_id") or text_hash(record["note_text"])),
        }
        for record in edsnlp.data.read_json(path)
    ]


@app.command(name="prepare-data", registry=edsnlp.registry)
def prepare_data(
    sources: List[Dict[str, Any]],
    output_dir: Path,
    test_sources: List[Dict[str, Any]] = [],
    leakage_check_sources: List[Path] = [],
    seed: int = 42,
    real_dev_fraction: float = 0.15,
) -> None:
    """
    Build the JSONL files that the experiment configs read, one `<source>-<split>.jsonl` file per source and split,
    e.g. `data/prepared/public-train.jsonl` for `configs/config.yml`.

    1. Read the `test_sources`, whose texts and groups must not appear in train or dev.
    2. Check that the `leakage_check_sources` hold no test text or group.
    3. Give each record of each source its split. A source with a `generation` section is a source of templates, so
       we replace its records by synthetic records generated from the templates of each split (without the test texts
       and groups), minus the generated records whose text is a test text or a text of another split.
    4. Check that no test text or group ends up in train or dev and that no group or text ends up in two splits.
    5. Write one file per source and split, and `<source>-test-unseen.jsonl` for a test set of answers read after
       their question, with the records whose answer alone is in no train or dev record.

    Parameters
    ----------
    sources
        Train and dev sources, each a dict with

        - `path`: JSONL file of records (`note_text`, `entities` and optionally `split` and `source_id`)
        - `source`: name of the source in the output file names
        - `split`: split of every record of the source, otherwise the `split` of each record, otherwise dev for a
          share `real_dev_fraction` of the groups
        - `generation`: settings of `eds_pseudo.augment.generate_records` (`generators`, `values_path` and
          `target_words` per split), to write synthetic records generated from the source instead of its records
    output_dir
        Folder of the prepared files
    test_sources
        Test sets (`path` and `source`), written as `<source>-test.jsonl`. When the `note_text` of a record is a
        question followed by its answer, e.g. "Allergies: Poisson", its `original_text` is the answer alone
    leakage_check_sources
        Files that the experiments read directly, e.g. the original AP-HP train, dev and test sets, so we only check
        them against the test sets
    seed
        Seed of the dev split and of the generation
    real_dev_fraction
        Share of the groups that go to dev when neither the source nor the record gives a split
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = defaultdict(list)

    # 1. Read the test sets, whose records keep their own `source` when they have one, e.g. `maternite` or `urgence`
    # for the form answers, which the results page scores apart
    for spec in test_sources:
        for record in read_records(spec["path"]):
            record.update(source=record.get("source", spec["source"]), split="test")
            prepared[(spec["source"], "test")].append(record)
    test_hashes = {text_hash(record["note_text"]) for records in prepared.values() for record in records}
    test_groups = {record["group_id"] for records in prepared.values() for record in records}

    # 2. Check the files that we read but don't rewrite against the test texts and groups
    for path in leakage_check_sources:
        for record in read_records(path):
            if text_hash(record["note_text"]) in test_hashes or record["group_id"] in test_groups:
                raise ValueError(f"Test text or group {record['group_id']} occurs in leakage check source {path}")

    split_of_group, split_of_text = {}, {}
    for spec in sources:
        # 3. Give each record its split, and generate the records of a source of templates
        source = spec["source"]
        records = read_records(spec["path"])
        for record in records:
            # Without a split from the source or the record, a hash of the seed and the group puts the group in dev
            # with probability `real_dev_fraction`, whatever the order of the records and the other groups
            draw = int.from_bytes(hashlib.sha256(f"{seed}:{record['group_id']}".encode()).digest()[:8], "big") / 2**64
            record["split"] = (
                spec.get("split") or record.get("split") or ("dev" if draw < real_dev_fraction else "train")
            )
        if "generation" in spec:
            generation = spec["generation"]
            # A misspelled template kind would leave its generator without templates, so we check them on the source
            missing_kinds = {kind for gen in generation["generators"] for kind in gen["template_kinds"]}
            missing_kinds -= {record.get("template_kind", "note") for record in records}
            if missing_kinds:
                raise ValueError(f"No template of source {source} has the template kinds {sorted(missing_kinds)}")
            # We drop the templates whose text or group is in a test set. Otherwise a test group would go to train
            # under the new group of its generated records, a test text would go there with only its entities
            # replaced, and the addresses and cities of the test texts would become replacement values
            templates = [
                record
                for record in records
                if text_hash(record["note_text"]) not in test_hashes and record["group_id"] not in test_groups
            ]
            records, used_hashes = [], set(test_hashes)
            for split, target_words in generation["target_words"].items():
                # Each split of each source gets its own seed, so that adding a source or a split doesn't change the
                # records generated for the others
                split_seed = int.from_bytes(hashlib.sha256(f"{seed}:{source}:{split}".encode()).digest()[:8], "big")
                generated = generate_records(
                    templates=[record for record in templates if record["split"] == split],
                    target_words=target_words,
                    generators=generation["generators"],
                    seed=split_seed,
                    document_prefix=f"{source}-{split}",
                    values_path=generation.get("values_path"),
                )
                # A generated text can still be a test text, a template of another split or a text generated for an
                # earlier split, e.g. when a short hospital name of the values file replaces another one, so we drop
                # these records and the split ends a few words under its target
                excluded = used_hashes | {text_hash(rec["note_text"]) for rec in templates if rec["split"] != split}
                generated = [record for record in generated if text_hash(record["note_text"]) not in excluded]
                used_hashes.update(text_hash(record["note_text"]) for record in generated)
                records.extend({**record, "split": split} for record in generated)

        # 4. Check the splits of the records of the source
        for record in records:
            text, group, split = text_hash(record["note_text"]), record["group_id"], record["split"]
            if split not in {"train", "dev", "test"}:
                raise ValueError(f"Source {source} has the split {split}, which isn't train, dev or test")
            if split != "test" and (text in test_hashes or group in test_groups):
                raise ValueError(f"Test text or group occurs in {split}, source {source}, group {group}")
            if split_of_group.setdefault(group, split) != split:
                raise ValueError(f"Group {group} is in both {split_of_group[group]} and {split}")
            if split_of_text.setdefault(text, split) != split:
                raise ValueError("The same text is in two splits")
            record["source"] = source
            prepared[(source, split)].append(record)

    # 5. A test text like "Allergies: Poisson" is never a train text since train answers come without their question,
    # but the model may still have seen the answer "Poisson", so we also write the test records with an unseen answer
    for source in [spec["source"] for spec in test_sources]:
        seen = {text_hash(rec["note_text"]) for split in ("train", "dev") for rec in prepared.get((source, split), [])}
        answers = [record for record in prepared[(source, "test")] if "original_text" in record]
        if answers:
            prepared[(source, "test-unseen")] = [
                record for record in answers if text_hash(record["original_text"]) not in seen
            ]

    for (source, split), records in sorted(prepared.items()):
        edsnlp.data.write_json(records, output_dir / f"{source}-{split}.jsonl", lines=True, overwrite=True)
