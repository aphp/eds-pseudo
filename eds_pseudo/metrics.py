from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from spacy.tokens import Span
from spacy.training import Example

from edsnlp import registry
from edsnlp.metrics import make_examples
from edsnlp.metrics.ner import NerExactMetric, NerOverlapMetric, NerTokenMetric
from edsnlp.pipes.base import SpanGetterArg, get_spans


def exact(gold: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]]) -> bool:
    """
    Whether every gold entity of a document is predicted with the same boundaries and label
    """
    return {(e["start"], e["end"], e["label"]) for e in gold} <= {(e["start"], e["end"], e["label"]) for e in pred}


def span(gold: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]]) -> bool:
    """
    Whether every gold entity of a document is predicted with the same boundaries, whatever the label
    """
    return {(e["start"], e["end"]) for e in gold} <= {(e["start"], e["end"]) for e in pred}


def covered(gold: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]]) -> bool:
    """
    Whether the predictions cover every token of every gold entity whatever their label, which is what matters for
    redaction
    """
    predicted = {idx for entity in pred for idx in range(entity["start"], entity["end"])}
    return all(set(range(entity["start"], entity["end"])) <= predicted for entity in gold)


def partial(gold: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]]) -> bool:
    """
    Whether every gold entity overlaps at least one prediction
    """
    return all(
        any(entity["start"] < prediction["end"] and prediction["start"] < entity["end"] for prediction in pred)
        for entity in gold
    )


# Document metrics of `PopulationMetric`, where a document scores 1 if it passes the metric and 0 otherwise
DOCUMENT_METRICS = {
    "exact": exact,
    "span": span,
    "covered": covered,
    "partial": partial,
}


@registry.metrics.register("eds_pseudo.redact")
class RedactMetric:
    """
    The `eds_pseudo.redact` metric gives the share of the gold entity tokens that predictions cover whatever their
    label (`token_r`), and the share of documents whose gold tokens are all covered (`full`), for all the labels
    together (`micro`) and per gold label. So a gold name predicted as a city still counts as redacted, the `NOM` scores
    count the gold `NOM` tokens covered by a prediction of any label, and a document without gold `NOM` counts as fully
    redacted for `NOM`.
    """

    def __init__(self, span_getter: SpanGetterArg):
        self.span_getter = span_getter

    def __call__(self, *examples) -> Dict[str, Any]:
        # Token indices covered by the predictions and by the gold entities of each label, which we can compare since
        # the gold and predicted docs have the same tokens
        docs = []
        for example in make_examples(*examples):
            gold = defaultdict(set)
            for entity in get_spans(example.reference, self.span_getter):
                gold[entity.label_].update(range(entity.start, entity.end))
            gold["micro"] = set().union(*gold.values())
            pred = {idx for e in get_spans(example.predicted, self.span_getter) for idx in range(e.start, e.end)}
            docs.append((pred, gold))
        labels = sorted({label for _, gold in docs for label in gold} - {"micro"})
        result = {}
        for label in ["micro", *labels]:
            token_tp = sum(len(pred & gold[label]) for pred, gold in docs)
            token_support = sum(len(gold[label]) for _, gold in docs)
            result[label] = {
                "token_r": token_tp / token_support if token_support else 1.0,
                "full": sum(gold[label] <= pred for pred, gold in docs) / len(docs) if docs else 1.0,
                "token_tp": token_tp,
                "token_support": token_support,
                "documents": len(docs),
            }
        return result


@registry.metrics.register("eds_pseudo.coarse")
class CoarseMetric:
    """
    The `eds_pseudo.coarse` metric gives the exact and token NER metrics of EDS-NLP on coarser labels, so that we can
    compare our models with a model of other labels (Presidio on the results page). We rename the gold and predicted
    entities of `span_getter` with `labels`, e.g. `NOM` and `PRENOM` into `PERSON`, keep the entities whose label is
    already a coarse one (the predictions of Presidio) and drop the others, e.g. `NDA` that Presidio has no label for.
    """

    def __init__(self, span_getter: SpanGetterArg, labels: Dict[str, str]):
        self.span_getter = span_getter
        self.labels = labels
        self.exact = NerExactMetric({"coarse": True})
        self.token = NerTokenMetric({"coarse": True})

    def __call__(self, *examples) -> Dict[str, Any]:
        # We write the renamed entities in a `coarse` group of copies of the docs, which the other metrics of the
        # evaluation keep reading
        coarse = set(self.labels.values())
        renamed = []
        for example in make_examples(*examples):
            reference, predicted = example.reference.copy(), example.predicted.copy()
            for doc in (reference, predicted):
                doc.spans["coarse"] = [
                    Span(doc, entity.start, entity.end, label=label)
                    for entity in get_spans(doc, self.span_getter)
                    if (label := self.labels.get(entity.label_, entity.label_)) in coarse
                ]
            renamed.append(Example(reference=reference, predicted=predicted))
        return {"exact": self.exact(renamed), "token": self.token(renamed)}


def doc_entities(doc, span_getter: SpanGetterArg) -> List[Dict[str, Any]]:
    """
    Entities of a doc as `{start, end, label}` dicts of token indices, for the document metrics of `PopulationMetric`
    """
    return [
        {"start": entity.start, "end": entity.end, "label": entity.label_} for entity in get_spans(doc, span_getter)
    ]


@registry.metrics.register("eds_pseudo.population")
class PopulationMetric:
    """
    The `eds_pseudo.population` metric scores short field evaluation sets, where a question comes before each
    answer. It gives the document metrics of the answers overall and by `source`, exact entity P/R/F1 by source and
    label, and, with a `population_path` table of the questions of each encounter and person (`source`, `question`,
    `encounter_id` and `person_id` columns), the share of encounters and persons whose answers all pass each document
    metric, with its 95% bootstrap interval under `ci95`.

    These shares multiply, over the answers of an encounter, the share of passing test answers of each question, and a
    question often has a few test answers for thousands of answers in the population, so one test answer can move the
    share by several points. The interval shows how much, by resampling `bootstrap` times the test answers of each
    question.
    """

    def __init__(self, span_getter: SpanGetterArg, population_path: Optional[Path] = None, bootstrap: int = 1000):
        self.span_getter = span_getter
        self.population_path = population_path
        self.bootstrap = bootstrap

    def __call__(self, *examples) -> Dict[str, Any]:
        rows = []
        entity_counts = defaultdict(Counter)
        for example in make_examples(*examples):
            doc = example.reference
            # Since the question comes before the answer in the text (`original_text`), we drop the predictions that
            # end before the first token of the answer. A record without `original_text` is the answer alone
            answer_char = doc.text.find(doc._.original_text) if doc._.original_text is not None else 0
            if answer_char < 0:
                raise ValueError(f"The answer {doc._.original_text!r} isn't in the text of its record")
            answer_start = next((token.i for token in doc if token.idx >= answer_char), len(doc))
            gold = doc_entities(doc, self.span_getter)
            pred = [e for e in doc_entities(example.predicted, self.span_getter) if e["end"] > answer_start]
            rows.append(
                {
                    "source": doc._.source,
                    "question": doc._.question,
                    **{name: int(metric(gold, pred)) for name, metric in DOCUMENT_METRICS.items()},
                }
            )
            gold_counts = Counter((entity["start"], entity["end"], entity["label"]) for entity in gold)
            pred_counts = Counter((entity["start"], entity["end"], entity["label"]) for entity in pred)
            for entity, count in gold_counts.items():
                entity_counts[(doc._.source, entity[2])]["tp"] += min(count, pred_counts[entity])
                entity_counts[(doc._.source, entity[2])]["fn"] += max(0, count - pred_counts[entity])
            for entity, count in pred_counts.items():
                entity_counts[(doc._.source, entity[2])]["fp"] += max(0, count - gold_counts[entity])

        # Document scores overall and by source, and exact entity P/R/F1 by source and label
        report = {
            "documents": len(rows),
            "document": {
                name: sum(row[name] for row in rows) / len(rows) if rows else 1.0 for name in DOCUMENT_METRICS
            },
            "source": {
                source: {
                    name: sum(row[name] for row in rows if row["source"] == source)
                    / sum(row["source"] == source for row in rows)
                    for name in DOCUMENT_METRICS
                }
                for source in sorted({row["source"] for row in rows})
            },
            "entity_f1": {},
        }
        for (source, label), counts in sorted(entity_counts.items()):
            precision = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
            recall = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
            report["entity_f1"].setdefault(source, {})[label] = {
                **counts,
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            }

        # An encounter or a person passes a metric only when all its answers pass it, so we average these passes
        # over the encounters and over the persons
        if self.population_path is not None:
            import pandas as pd

            population = pd.read_parquet(self.population_path)
            answers = pd.DataFrame(rows)
            scores = answers.groupby(["source", "question"], as_index=False)[list(DOCUMENT_METRICS)].mean()
            scores["answers"] = answers.groupby(["source", "question"]).size().to_numpy()
            joined = population.merge(scores, on=["source", "question"], how="inner")
            matched_items = len(joined[["source", "question"]].drop_duplicates())
            report["population"] = {
                "items_in_evaluation": len(scores),
                "items_in_population": len(population[["source", "question"]].drop_duplicates()),
                "matched_items": matched_items,
                # `scores` has one row per question, so the questions missing from the population are the others
                "excluded_evaluation_items": len(scores) - matched_items,
                "source": {},
                "ci95": {},
            }
            rng = np.random.default_rng(0)
            for source, group in joined.groupby("source"):
                items = scores[scores.source == source].set_index("question").loc[sorted(group["question"].unique())]
                sizes = items["answers"].to_numpy()
                # (groups, items) number of answers of each encounter or person to each question, so that the share
                # of a group is exp(matrix @ log(rates)), and a rate of 0 gives exp(-inf) = 0 when the group answered
                matrices = {
                    field: group.groupby([field, "question"]).size().unstack(fill_value=0)[items.index].to_numpy()
                    for field in ("encounter_id", "person_id")
                }
                report["population"]["source"][source], report["population"]["ci95"][source] = {}, {}
                for name in DOCUMENT_METRICS:
                    rates = items[name].to_numpy()
                    # (bootstrap, items) shares of passing test answers when we resample the answers of each question
                    resampled = rng.binomial(sizes, rates, size=(self.bootstrap, len(rates))) / sizes
                    report["population"]["source"][source][name], report["population"]["ci95"][source][name] = {}, {}
                    for field, matrix in matrices.items():
                        shares = [np.exp(np.log(np.maximum(r, 1e-300)) @ matrix.T).mean(-1) for r in (rates, resampled)]
                        report["population"]["source"][source][name][field.removesuffix("_id")] = float(shares[0])
                        report["population"]["ci95"][source][name][field.removesuffix("_id")] = [
                            float(bound) for bound in np.percentile(shares[1], [2.5, 97.5])
                        ]
        return report


@registry.metrics.register("eds_pseudo.final")
class FinalMetric:
    """
    The `eds_pseudo.final` metric, which `eds-pseudo evaluate` runs on the whole pipeline: the exact, token and
    overlap NER metrics of EDS-NLP and `eds_pseudo.redact`, plus `eds_pseudo.population` when `population_path` is set
    """

    def __init__(self, span_getter: SpanGetterArg, population_path: Optional[Path] = None):
        self.exact = NerExactMetric(span_getter)
        self.token = NerTokenMetric(span_getter)
        self.overlap = NerOverlapMetric(span_getter)
        self.redact = RedactMetric(span_getter)
        self.population = PopulationMetric(span_getter, population_path) if population_path else None

    def __call__(self, *examples) -> Dict[str, Any]:
        result = {
            "exact": self.exact(*examples),
            "token": self.token(*examples),
            "overlap": self.overlap(*examples),
            "redact": self.redact(*examples),
        }
        if self.population is not None:
            result["population"] = self.population(*examples)
        return result
