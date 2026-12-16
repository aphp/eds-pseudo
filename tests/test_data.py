from datetime import date

import pytest

import edsnlp
from eds_pseudo.augment import format_date, format_name, generate_records
from eds_pseudo.cli.prepare_data import prepare_data
from eds_pseudo.converters import Dict2DocConverter


def write_records(path, records):
    edsnlp.data.write_json(records, path, lines=True, overwrite=True)


def test_conversion_stretches_entities_to_tokens():
    nlp = edsnlp.blank("eds")
    record = {
        "note_text": "Contact AliceDupont demain",
        "note_id": "note-1",
        "person_id": "person-1",
        "entities": [{"start": 8, "end": 13, "label": "PERSON", "note_text": "stale"}],
    }
    doc = Dict2DocConverter(tokenizer=nlp.tokenizer)(record)
    assert doc.text == record["note_text"]
    assert doc._.note_id == "note-1"
    assert doc._.person_id == "person-1"
    assert [(span.start_char, span.end_char, span.text) for span in doc.ents] == [(8, 19, "AliceDupont")]

    whitespace_doc = Dict2DocConverter(tokenizer=nlp.tokenizer)(
        {"note_text": "Alice Dupont", "entities": [{"start": 0, "end": 6, "label": "PERSON"}]}
    )
    assert [(span.start_char, span.end_char, span.text) for span in whitespace_doc.ents] == [(0, 5, "Alice")]

    # A gold and a predicted record of the same note get the same tokens, whatever their entity bounds, so that the
    # later spans keep the same token indices for the NER metrics
    text = "Hospitalisationmai 2021 : vu le 9 juillet 2020"
    gold, pred = (
        Dict2DocConverter(tokenizer=nlp.tokenizer)({"note_text": text, "entities": entities})
        for entities in (
            [{"start": 15, "end": 23, "label": "DATE"}, {"start": 32, "end": 46, "label": "DATE"}],
            [{"start": 19, "end": 23, "label": "DATE"}, {"start": 32, "end": 46, "label": "DATE"}],
        )
    )
    assert [token.text for token in gold] == [token.text for token in pred]
    assert [(span.start, span.end, span.text) for span in gold.ents] == [
        (0, 2, "Hospitalisationmai 2021"),
        (5, 8, "9 juillet 2020"),
    ]
    assert [(span.start, span.end) for span in pred.ents] == [(1, 2), (5, 8)]


def test_generation_preserves_offsets_repeated_values_and_lineage():
    generators = [
        {
            "name": "staff-list",
            "generator": "list",
            "template_kinds": ["note"],
            "weight": 1,
            "min_items": 2,
            "max_items": 2,
        }
    ]
    template = {
        "note_text": "Dr Alice Alice, née le 02/03/1980",
        "note_id": "template-1",
        "entities": [
            {"start": 3, "end": 8, "label": "PRENOM"},
            {"start": 9, "end": 14, "label": "PRENOM"},
            {"start": 23, "end": 33, "label": "DATE_NAISSANCE"},
        ],
    }
    generated = generate_records([template], 1, generators, 42, "public")[0]
    values = [generated["note_text"][entity["start"] : entity["end"]] for entity in generated["entities"]]

    assert values[0] == values[1]
    assert values[3] == values[4]
    assert generated["parent_ids"] == ["template-1", "template-1"]
    assert all(values)
    # Template dates and the 2024-10-07 date written in their format, where "mars" and "AOUT" count as full month names
    dates = {
        "1995": "2024",
        "05nov": "07oct",
        "16/09": "07/10",
        "23022018": "07102024",
        "2018-2019": "2023-2024",
        "1 au 4 mars": "4 au 7 octobre",
        "3 mars 2021": "7 octobre 2024",
        "AOUT 1961": "OCTOBRE 2024",
        "juil 2019": "oct 2024",
    }
    assert {value: format_date(value, date(2024, 10, 7)) for value in dates} == dates
    assert format_name("JEAN-PAUL", lambda: "Dupont") == "DUPONT-DUPONT"


def test_generation_balances_generator_words():
    generators = [
        {"name": "note", "generator": "note", "template_kinds": ["note"], "weight": 0.5},
        {
            "name": "staff-list",
            "generator": "list",
            "template_kinds": ["note"],
            "weight": 0.5,
            "min_items": 5,
            "max_items": 5,
        },
    ]
    template = {
        "note_text": "Dr Alice",
        "group_id": "template-1",
        "entities": [{"start": 3, "end": 8, "label": "PRENOM"}],
    }
    records = generate_records([template], 1000, generators, 42, "public")
    tokenizer = edsnlp.blank("eds").tokenizer
    words = {
        name: sum(len(tokenizer(record["note_text"])) for record in records if record["generated_by"] == name)
        for name in ("note", "staff-list")
    }
    assert abs(words["note"] - words["staff-list"]) < 20


def test_replacement_values_preserve_shape(tmp_path):
    values_path = tmp_path / "values.jsonl"
    write_records(
        values_path,
        [
            {"label": "HOPITAL", "value": "JVR"},
            {"label": "HOPITAL", "value": "Henri Mondor"},
        ],
    )
    # A hospital gets the hospital of the values file with the same shape, and a generated name keeps the casing and
    # the hyphen of the name it replaces
    generators = [{"name": "identity-field", "generator": "note", "template_kinds": ["identity-field"], "weight": 1}]
    record = {
        "note_text": "Nom DURAND Prénom Alice-Paul, CCH ou Henri Dunant",
        "group_id": "template-1",
        "template_kind": "identity-field",
        "entities": [
            {"start": 4, "end": 10, "label": "NOM"},
            {"start": 18, "end": 28, "label": "PRENOM"},
            {"start": 30, "end": 33, "label": "HOPITAL"},
            {"start": 37, "end": 49, "label": "HOPITAL"},
        ],
    }
    generated = generate_records([record], 1, generators, 42, "public", values_path=values_path)[0]
    last_name, first_name, *hospitals = (generated["note_text"][e["start"] : e["end"]] for e in generated["entities"])
    assert last_name.isupper() and last_name != "DURAND"
    assert "-" in first_name and first_name.istitle()
    assert hospitals == ["JVR", "Henri Mondor"]


def test_prepare_data_writes_one_file_per_source_and_split(tmp_path):
    original = tmp_path / "original.jsonl"
    real = tmp_path / "real.jsonl"
    synthetic = tmp_path / "synthetic.jsonl"
    reserved = tmp_path / "reserved.jsonl"
    write_records(original, [{"note_text": "Original Alice", "entities": [], "source_id": "o1"}])
    write_records(
        real,
        [
            {"note_text": "Real one", "entities": [], "source_id": "r1"},
            {"note_text": "Real two", "entities": [], "source_id": "r2"},
        ],
    )
    write_records(
        synthetic,
        [
            {
                "note_text": "Generated Alice",
                "entities": [{"start": 10, "end": 15, "label": "PRENOM"}],
                "source_id": "s1",
                "split": "train",
            },
            {
                "note_text": "Generated Bob",
                "entities": [{"start": 10, "end": 13, "label": "PRENOM"}],
                "source_id": "s2",
                "split": "dev",
            },
        ],
    )
    write_records(reserved, [{"note_text": "Reserved text", "entities": [], "source_id": "q1"}])

    prepare_data(
        sources=[
            {"path": original, "source": "original", "split": "train"},
            {"path": real, "source": "real-short"},
            {
                "path": synthetic,
                "source": "synthetic-short",
                "generation": {
                    "generators": [{"name": "note", "generator": "note", "template_kinds": ["note"], "weight": 1}],
                    "target_words": {"train": 1, "dev": 1},
                },
            },
        ],
        test_sources=[{"path": reserved, "source": "real-short-test"}],
        output_dir=tmp_path / "prepared",
        seed=13,
    )

    output_names = {path.name for path in (tmp_path / "prepared").iterdir()}
    assert "original-train.jsonl" in output_names
    assert "synthetic-short-train.jsonl" in output_names
    assert "synthetic-short-dev.jsonl" in output_names
    assert "real-short-test-test.jsonl" in output_names
    synthetic_train = edsnlp.data.read_json(tmp_path / "prepared/synthetic-short-train.jsonl")
    assert all(record["split"] == "train" for record in synthetic_train)


def test_prepare_data_writes_the_test_records_with_an_unseen_answer(tmp_path):
    answers = tmp_path / "answers.jsonl"
    questions = tmp_path / "questions.jsonl"
    write_records(answers, [{"note_text": "Poisson", "entities": [], "source_id": "a1", "split": "train"}])
    write_records(
        questions,
        [
            {"note_text": "Allergies: Poisson", "original_text": "Poisson", "entities": [], "source_id": "q1"},
            {"note_text": "Allergies: Pollen", "original_text": "Pollen", "entities": [], "source_id": "q2"},
        ],
    )
    prepare_data(
        sources=[{"path": answers, "source": "form"}],
        test_sources=[{"path": questions, "source": "form"}],
        output_dir=tmp_path / "prepared",
    )
    texts = {
        path.stem: [record["note_text"] for record in edsnlp.data.read_json(path)]
        for path in (tmp_path / "prepared").iterdir()
    }
    assert texts == {
        "form-train": ["Poisson"],
        "form-test": ["Allergies: Poisson", "Allergies: Pollen"],
        "form-test-unseen": ["Allergies: Pollen"],
    }


def test_generation_drops_test_templates_and_texts(tmp_path):
    templates = tmp_path / "templates.jsonl"
    test = tmp_path / "test.jsonl"
    values = tmp_path / "values.jsonl"
    # Every NOM becomes BOB, and a PRENOM becomes a random Faker first name
    write_records(values, [{"label": "NOM", "value": "Bob"}])
    write_records(
        test,
        [
            {"note_text": "Test answer", "entities": [], "source_id": "test-group"},
            {"note_text": "mme eve", "entities": [], "source_id": "q2"},
            {"note_text": "dr bob", "entities": [], "source_id": "q3"},
        ],
    )
    write_records(
        templates,
        [
            {"note_text": "Kept template", "entities": [], "source_id": "t1", "split": "train"},
            # Dropped before generation, the first since its group is a test group (its generated records get a new
            # group), the second since its text is a test text (its generated records get another first name)
            {"note_text": "Template in a test group", "entities": [], "source_id": "test-group", "split": "train"},
            {"note_text": "Mme Eve", "entities": [{"start": 4, "end": 7, "label": "PRENOM"}], "split": "train"},
            # Generated as "Dr BOB" (a test text) and "Pr BOB" (a dev template), so dropped after generation
            {"note_text": "Dr ALICE", "entities": [{"start": 3, "end": 8, "label": "NOM"}], "split": "train"},
            {"note_text": "Pr ALICE", "entities": [{"start": 3, "end": 8, "label": "NOM"}], "split": "train"},
            # Generated as "Mr BOB" in train, so its dev copy from "Mr CAROL" is dropped
            {"note_text": "Mr ALICE", "entities": [{"start": 3, "end": 8, "label": "NOM"}], "split": "train"},
            {"note_text": "pr bob", "entities": [], "split": "dev"},
            {"note_text": "Mr CAROL", "entities": [{"start": 3, "end": 8, "label": "NOM"}], "split": "dev"},
        ],
    )
    generators = [{"name": "note", "generator": "note", "template_kinds": ["note"], "weight": 1}]
    generation = {"generators": generators, "values_path": values, "target_words": {"train": 40, "dev": 10}}
    prepare_data(
        sources=[{"path": templates, "source": "synthetic", "generation": generation}],
        test_sources=[{"path": test, "source": "test"}],
        output_dir=tmp_path / "prepared",
    )
    texts = {
        split: {record["note_text"] for record in edsnlp.data.read_json(tmp_path / f"prepared/synthetic-{split}.jsonl")}
        for split in ("train", "dev")
    }
    assert texts == {"train": {"Kept template", "Mr BOB"}, "dev": {"pr bob"}}


@pytest.mark.parametrize(
    "train_record,reserved_record,message",
    [
        (
            {"note_text": "same text", "entities": [], "source_id": "train"},
            {"note_text": " SAME   TEXT ", "entities": [], "source_id": "reserved"},
            "Test text",
        ),
        (
            {"note_text": "training text", "entities": [], "source_id": "same-group"},
            {"note_text": "reserved text", "entities": [], "source_id": "same-group"},
            "Test text or group",
        ),
    ],
)
def test_prepare_data_rejects_reserved_leakage(tmp_path, train_record, reserved_record, message):
    train_path = tmp_path / "train.jsonl"
    reserved_path = tmp_path / "reserved.jsonl"
    write_records(train_path, [train_record])
    write_records(reserved_path, [reserved_record])
    with pytest.raises(ValueError, match=message):
        prepare_data(
            sources=[{"path": train_path, "source": "train", "split": "train"}],
            test_sources=[{"path": reserved_path, "source": "reserved"}],
            output_dir=tmp_path / "prepared",
        )


def test_prepare_data_checks_leakage_sources(tmp_path):
    reserved = tmp_path / "reserved.jsonl"
    original = tmp_path / "original.jsonl"
    write_records(reserved, [{"note_text": "Alice", "entities": []}])
    write_records(original, [{"note_text": " Alice  ", "entities": []}])

    with pytest.raises(ValueError, match="leakage check source"):
        prepare_data(
            sources=[],
            test_sources=[{"path": reserved, "source": "reserved"}],
            leakage_check_sources=[original],
            output_dir=tmp_path / "prepared",
        )


def test_prepare_data_rejects_cross_split_duplicates_and_groups(tmp_path):
    train_path = tmp_path / "train.jsonl"
    dev_path = tmp_path / "dev.jsonl"
    write_records(train_path, [{"note_text": "Duplicate text", "entities": [], "source_id": "train-group"}])
    write_records(dev_path, [{"note_text": " duplicate  text ", "entities": [], "source_id": "dev-group"}])
    with pytest.raises(ValueError, match="The same text is in two splits"):
        prepare_data(
            sources=[
                {"path": train_path, "source": "train", "split": "train"},
                {"path": dev_path, "source": "dev", "split": "dev"},
            ],
            output_dir=tmp_path / "prepared",
        )

    write_records(dev_path, [{"note_text": "Different text", "entities": [], "source_id": "train-group"}])
    with pytest.raises(ValueError, match="is in both train and dev"):
        prepare_data(
            sources=[
                {"path": train_path, "source": "train", "split": "train"},
                {"path": dev_path, "source": "dev", "split": "dev"},
            ],
            output_dir=tmp_path / "prepared-groups",
        )
