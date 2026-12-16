"""
Generation of synthetic records from annotated templates, which `eds-pseudo prepare-data` runs for each source that has
a `generation` section, e.g. the 402 public templates of `data/templates.jsonl` in `configs/config.yml`.

A template is a JSONL record with a `note_text`, its `entities` (`start`, `end` and `label`), its `note_id` (otherwise
the `group_id` that `prepare-data` gives every record), which the generated records keep as `parent_ids`, and an
optional `template_kind`, which says what the text looks like:

- `note` (when there is no `template_kind`), a piece of note, e.g. "Équipe plurdisciplinaire réunie en staff : Rémi
  Foliet"
- `staff-row`, one row of a staff list, e.g. "Internes : JALONNET Christine (Interne) 18/02/2019 16:34"
- `identity-field`, a field of a letter head or an identity block, e.g. "Dr Claire MARTIN\\nTéléphone : 01 42 34
  56 78"
- `negative`, a text without entities that looks like one with entities, e.g. "Dépistage T21 : risque 1/250"

The `generators` of the `generation` section say how to turn templates into records. Each one has a `name`, a
`generator` function of `GENERATORS`, the `template_kinds` it draws from and its `weight`, i.e. its share of the
generated words:

```yaml
generators:
  - name: staff-list
    generator: list
    template_kinds: [staff-row]
    weight: 0.055
    min_items: 2
    max_items: 20
```

`generate_note` makes one record from one template and reads `replace` (false to keep the entities as they are),
`duplicate_line_probability` and `extra_newline_weights`. `generate_list` joins between `min_items` and `max_items`
templates with `separator` (a newline by default). When a generator sets `has_entities`, `generate_records` only gives
it the templates with (or without) entities.
"""

import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from datetime import date
from itertools import accumulate
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import edsnlp

MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)
SHORT_MONTHS = ("jan", "fév", "mars", "avr", "mai", "juin", "juil", "août", "sept", "oct", "nov", "déc")
# format_date compares the month word of a template with these names without accents, so that "mars" or "aout" keep
# a full month name while "nov" or "juil" get an abbreviation
FULL_MONTHS = {unicodedata.normalize("NFKD", month).encode("ascii", "ignore").decode() for month in MONTHS}
MONTH_PATTERN = r"jan\w*|f[ée]v\w*|mars|avr\w*|mai|juin|juil\w*|ao[uû]t|sept\w*|oct\w*|nov\w*|d[ée]c\w*"
REFERENCE_DATE = date(2025, 1, 1)


def value_shape(value: str) -> tuple:
    """
    Rough shape of a value (short or long, number of words, hyphen or not), e.g. `('long', 1, True)` for
    "A.CHENEVIER-H.MONDOR", so that `pick_value` replaces a value with one that looks like it
    """
    return (
        "short" if sum(character.isalpha() for character in value) <= 4 else "long",
        min(len(value.split()), 3),
        "-" in value,
    )


def pick_value(label: str, original: str, fallback, context: Dict[str, Any]) -> str:
    """
    Draw a value of the same label and shape as `original` from the values file and the template values, or call
    `fallback` (a Faker provider) when there is none
    """
    values = context["values"].get((label, value_shape(original))) or context["values"].get((label, None))
    return context["random"].choices(values[0], cum_weights=values[1])[0] if values else fallback()


def format_case(original: str, value: str) -> str:
    """
    Give a generated value the casing of the template value, e.g. "MARTIN" for "DUPONT", and keep initials as
    initials, e.g. "M." for "J."
    """
    if sum(character.isalpha() for character in original) <= 2:
        generated = iter(character.upper() for character in value if character.isalpha())
        return "".join(next(generated, character) if character.isalpha() else character for character in original)
    if original.isupper():
        return value.upper()
    if original.islower():
        return value.lower()
    return value.title() if original.istitle() else value


def format_name(original: str, provider, extra_parts: int = 0) -> str:
    """
    Replace each word of a name with a generated one and keep the separators, e.g. "Marc-Louis" for
    "Jean-Pierre", and sometimes add `extra_parts` words to a one-word name
    """
    value = re.sub(
        r"[^\W\d_]+",
        lambda match: format_case(match.group(), re.search(r"[^\W\d_]+", provider()).group()),
        original,
    )
    for _ in range(extra_parts if len(re.findall(r"[^\W\d_]+", original)) == 1 else 0):
        value += " " + format_case(original, re.search(r"[^\W\d_]+", provider()).group())
    return value


def format_digits(original: str, digits: str) -> str:
    """
    Replace the digits of an identifier or a phone number and keep its separators, e.g. "07 98 76 54 32" for
    "06 12 34 56 78"
    """
    generated = iter(digits)
    return "".join(next(generated, character) if character.isdigit() else character for character in original)


def format_date(original: str, value: date) -> str:
    """
    Write a date in the format of the template date, e.g. "14/07/2019" for "12/03/1961" and "07/2019" for
    "03/2021", with a French month word when the template has one
    """
    month = re.search(MONTH_PATTERN, original, flags=re.I)
    groups = list(re.finditer(r"\d+", original))
    result = original
    if month:
        is_full = unicodedata.normalize("NFKD", month.group().lower()).encode("ascii", "ignore").decode() in FULL_MONTHS
        result = (
            original[: month.start()]
            + format_case(month.group(), (MONTHS if is_full else SHORT_MONTHS)[value.month - 1])
            + original[month.end() :]
        )
        numbers = (
            [max(1, value.day - 3), value.day]
            if len(groups) == 2 and all(group.end() <= month.start() for group in groups)
            else [
                value.year if len(group.group()) >= 3 or len(groups) == 1 and group.start() > month.end() else value.day
                for group in groups
            ]
        )
    elif len(groups) >= 3:
        numbers = (
            [value.year, value.month, value.day]
            if len(groups[0].group()) == 4
            else [value.day, value.month, value.year]
        )
    elif len(groups) == 2 and all(len(group.group()) >= 3 for group in groups):
        numbers = [value.year - 1, value.year]
    elif len(groups) == 2:
        numbers = [value.month, value.year] if len(groups[1].group()) >= 3 else [value.day, value.month]
    elif groups and len(groups[0].group()) in {6, 8}:
        digits = f"{value.day:02d}{value.month:02d}{value.year:04d}"
        return digits if len(groups[0].group()) == 8 else digits[:4] + digits[-2:]
    elif groups:
        numbers = [value.year if len(groups[0].group()) >= 3 else value.day]
    else:
        return value.strftime("%d/%m/%Y")
    replacements = iter(numbers)

    def replace(group):
        number = next(replacements, None)
        if number is None:
            return group.group()
        if len(group.group()) == 2 and number > 99:
            number %= 100
        return str(number).zfill(len(group.group()))

    return re.sub(r"\d+", replace, result)


def replacement(label: str, original: str, context: Dict[str, Any]) -> str:
    """
    Generate the replacement of one entity value, from Faker, the values file or random digits depending on its
    label, e.g. an email built from the replaced first and last names and the template domain
    """
    faker = context["faker"]
    rng = context["random"]
    birth = context["birth_date"]
    if label == "PRENOM":
        return pick_value(
            label,
            original,
            lambda: format_name(original, faker.first_name, rng.choices([0, 1, 2], [96, 3.5, 0.5])[0]),
            context,
        )
    if label == "NOM":
        return pick_value(
            label,
            original,
            lambda: format_name(original, faker.last_name, rng.choices([0, 1, 2], [99, 1, 0])[0]),
            context,
        )
    if label == "DATE_NAISSANCE":
        return format_date(original, birth)
    if label == "DATE":
        return format_date(original, faker.date_between_dates(date(1970, 1, 1), REFERENCE_DATE))
    if label == "MAIL":
        first, last = context["person"]
        local = unicodedata.normalize("NFKD", f"{first}.{last}").encode("ascii", "ignore").decode().lower()
        domain = original.rsplit("@", 1)[-1].replace(" ", "") if "@" in original else faker.free_email_domain()
        return f"{local}@{domain}"
    if label == "SECU":
        digits = f"{rng.choice('12')}{birth.year % 100:02d}{birth.month:02d}" + "".join(rng.choices("0123456789", k=10))
        return format_digits(original, digits)
    if label in {"IPP", "NDA", "TEL", "ZIP"}:
        return format_digits(
            original, "".join(rng.choices("0123456789", k=sum(character.isdigit() for character in original)))
        )
    providers = {
        "ADRESSE": faker.street_address,
        "HOPITAL": lambda: "Hôpital " + faker.last_name(),
        "VILLE": faker.city,
    }
    return pick_value(label, original, providers[label], context)


def replace_record(record: Mapping[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Replace every entity of a template and recompute the offsets. Since a name often appears twice in a note, we
    replace the same value with the same replacement, and the birth date used for `DATE_NAISSANCE` also gives the
    year and month of the `SECU` number.
    """
    state = {
        **context,
        "birth_date": context["faker"].date_between_dates(REFERENCE_DATE.replace(year=1925), REFERENCE_DATE),
        "cache": {},
    }
    person = []
    for idx, label in enumerate(("PRENOM", "NOM")):
        entity = next((entity for entity in record["entities"] if entity["label"] == label), None)
        original = record["note_text"][entity["start"] : entity["end"]] if entity else ""
        if original:
            value = replacement(label, original, state)
        else:
            value = context["faker"].first_name() if label == "PRENOM" else context["faker"].last_name()
        state["cache"][(label, original.casefold())] = value
        person.append(value)
    state["person"] = person
    text, entities, cursor = "", [], 0
    for entity in sorted(record["entities"], key=lambda item: (item["start"], item["end"])):
        text += record["note_text"][cursor : entity["start"]]
        original = record["note_text"][entity["start"] : entity["end"]]
        key = (entity["label"], original.casefold())
        value = state["cache"].setdefault(key, replacement(entity["label"], original, state))
        value = format_case(original, value) if entity["label"] in {"NOM", "PRENOM", "VILLE", "HOPITAL"} else value
        start = len(text)
        text += value
        entities.append({"start": start, "end": len(text), "label": entity["label"]})
        cursor = entity["end"]
    return {**record, "note_text": text + record["note_text"][cursor:], "entities": entities}


def insert_text(
    record: Dict[str, Any], offset: int, value: str, copied: Sequence[Mapping[str, Any]] = ()
) -> Dict[str, Any]:
    """
    Insert `value` at `offset` and shift the entities after it, and add `copied` entities inside the inserted
    text, so that `generate_note` can repeat a line or add blank lines without breaking offsets
    """
    entities = [
        {
            **entity,
            "start": entity["start"] + (len(value) if entity["start"] >= offset else 0),
            "end": entity["end"] + (len(value) if entity["end"] > offset else 0),
        }
        for entity in record["entities"]
    ]
    entities.extend({**entity, "start": entity["start"] + offset, "end": entity["end"] + offset} for entity in copied)
    text = record["note_text"]
    return {**record, "note_text": text[:offset] + value + text[offset:], "entities": entities}


def generate_note(
    templates: Sequence[Mapping[str, Any]], context: Dict[str, Any], params: Mapping[str, Any]
) -> Dict[str, Any]:
    """
    Generate one record from one template: replace its entities (or keep them with `replace: false`), then sometimes
    repeat one of its lines and add blank lines
    """
    rng = context["random"]
    # We copy the template, since `generate_records` adds ids to the record we return, and keep its id as parent
    template = rng.choice(templates)
    record = {**template, "parent_ids": [str(template.get("note_id") or template["group_id"])]}
    if params.get("replace", True):
        record = replace_record(record, context)
    if rng.random() < params.get("duplicate_line_probability", 0):
        lines = list(re.finditer(r"[^\n]+(?:\n|$)", record["note_text"]))
        line = rng.choice(lines)
        prefix = "" if line.group().endswith("\n") else "\n"
        copied = [
            {
                **entity,
                "start": entity["start"] - line.start() + len(prefix),
                "end": entity["end"] - line.start() + len(prefix),
            }
            for entity in record["entities"]
            if line.start() <= entity["start"] and entity["end"] <= line.end()
        ]
        record = insert_text(record, line.end(), prefix + line.group(), copied)
    weights = params.get("extra_newline_weights", [1])
    for offset in reversed([match.end() for match in re.finditer(r"\n", record["note_text"])]):
        record = insert_text(record, offset, "\n" * rng.choices(range(len(weights)), weights=weights)[0])
    return record


def generate_list(
    templates: Sequence[Mapping[str, Any]], context: Dict[str, Any], params: Mapping[str, Any]
) -> Dict[str, Any]:
    """
    Generate one record by joining between `min_items` and `max_items` replaced templates, e.g. a list of staff
    names and roles
    """
    rng = context["random"]
    rows = [
        replace_record(rng.choice(templates), context)
        for _ in range(rng.randint(params["min_items"], params["max_items"]))
    ]
    separator = params.get("separator", "\n")
    text, entities, parents = "", [], []
    for row in rows:
        offset = len(text)
        text += (separator if text else "") + row["note_text"]
        shift = len(separator) if offset else 0
        entities.extend(
            {**entity, "start": entity["start"] + offset + shift, "end": entity["end"] + offset + shift}
            for entity in row["entities"]
        )
        parents.append(str(row.get("note_id") or row["group_id"]))
    return {"note_text": text, "entities": entities, "parent_ids": parents}


GENERATORS = {"note": generate_note, "list": generate_list}


def generate_records(
    templates: Sequence[Mapping[str, Any]],
    target_words: int,
    generators: Sequence[Mapping[str, Any]],
    seed: int,
    document_prefix: str,
    values_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate synthetic records from the templates of one split until they hold `target_words` words, following the
    `generators` of the `generation` section of a source (see the module docstring). `prepare-data` calls it once per
    split, and drops afterwards the generated records whose text is a test text or a text of another split.

    1. Read the replacement values and select the templates of each generator.
    2. Give each template group (one template for a `note` generator, all its templates for a `list` generator) its
       own random generator, seeded from `seed` and the ids of its templates, so that the copies of a template don't
       depend on the order of the templates.
    3. Generate from the generator that is the furthest below its share of words, and within it from the template
       group used the least.

    Parameters
    ----------
    templates
        Templates of the split, with their `note_text`, `entities`, `group_id` (from `prepare-data`) and optionally
        `template_kind` and `note_id`
    target_words
        Number of words (tokens of the `eds` tokenizer) to generate
    generators
        Generators of the `generation` section, e.g. `{"name": "note", "generator": "note", "template_kinds": ["note"],
        "weight": 1}`
    seed
        Seed of the split, from which each template group gets its own seed
    document_prefix
        Prefix of the `note_id` of the generated records, e.g. `public-train`
    values_path
        JSONL file of replacement values (`label`, `value` and optionally `weight`), e.g. the hospital names of
        `data/replacement-values.jsonl`

    Returns
    -------
    List[Dict[str, Any]]
        Generated records, with the `name` of their generator as `generated_by` and the ids of their templates as
        `parent_ids`
    """
    from faker import Faker

    # 1. Read the replacement values of the values file, then the addresses and cities of the templates, which become
    # replacement values for the other templates. `pick_value` draws them by label and shape, or by label alone
    lines = Path(values_path).read_text(encoding="utf-8").splitlines() if values_path else []
    items = [json.loads(line) for line in lines] + [
        {"label": entity["label"], "value": record["note_text"][entity["start"] : entity["end"]]}
        for record in templates
        for entity in record["entities"]
        if entity["label"] in {"ADRESSE", "VILLE"}
    ]
    values = defaultdict(lambda: ([], []))
    for item in items:
        for key in ((item["label"], value_shape(item["value"])), (item["label"], None)):
            values[key][0].append(item["value"])
            values[key][1].append(item.get("weight", 1))
    values = {key: (names, list(accumulate(weights))) for key, (names, weights) in values.items()}
    pools = {
        generator["name"]: [
            record
            for record in templates
            if record.get("template_kind", "note") in generator["template_kinds"]
            and (generator.get("has_entities") is None or bool(record["entities"]) == generator["has_entities"])
        ]
        for generator in generators
    }
    # A generator can have no template in a split, e.g. `negative` in dev since every negative template is in train
    generators = [generator for generator in generators if pools[generator["name"]]]
    if not generators:
        raise ValueError(f"No template of {document_prefix} matches the template kinds of the generators")

    # 2. Give each template group its own random generator, and the prefix of the `note_id` of its records
    groups = []
    for generator in generators:
        pool = pools[generator["name"]]
        groups.append([])
        for group in [[record] for record in pool] if generator["generator"] == "note" else [pool]:
            group_key = f"{generator['name']}:" + "|".join(str(r.get("note_id") or r["group_id"]) for r in group)
            group_seed = int.from_bytes(hashlib.sha256(f"{seed}:{group_key}".encode()).digest()[:8], "big")
            faker = Faker("fr_FR")
            faker.seed_instance(group_seed)
            groups[-1].append(
                {
                    "templates": group,
                    "context": {"random": random.Random(group_seed), "faker": faker, "values": values},
                    "note_prefix": f"{document_prefix}-{hashlib.sha256(group_key.encode()).hexdigest()[:12]}",
                    "count": 0,
                }
            )

    # 3. Generate from the generator furthest below its share of words, then from its least used template group
    tokenizer = edsnlp.blank("eds").tokenizer
    records, words = [], 0
    generator_words = [0] * len(generators)
    while words < target_words:
        gen_idx = min(range(len(generators)), key=lambda idx: generator_words[idx] / generators[idx]["weight"])
        group = min(groups[gen_idx], key=lambda g: g["count"])
        generator = generators[gen_idx]
        record = GENERATORS[generator["generator"]](group["templates"], group["context"], generator)
        # The generated records of the same templates form one group, which `prepare-data` keeps in one split
        record_group = hashlib.sha256("|".join(record["parent_ids"]).encode()).hexdigest()
        record.update(
            note_id=f"{group['note_prefix']}-{group['count']}",
            source_id=record_group,
            group_id=record_group,
            generated_by=generator["name"],
        )
        group["count"] += 1
        records.append(record)
        record_words = len(tokenizer(record["note_text"]))
        words += record_words
        generator_words[gen_idx] += record_words
    return records
