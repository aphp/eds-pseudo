from typing import Any, Dict, Mapping, Optional

from spacy.tokens import Doc

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.data.converters import AttributesMappingArg, get_current_tokenizer
from edsnlp.pipes.base import SpanGetterArg, get_spans
from edsnlp.utils.span_getters import SpanSetterArg, set_spans

# Record fields that `Dict2DocConverter` copies to `doc._`, so that the metrics of `metrics.py` can group their scores
# by source, question, encounter or person
DOC_FIELDS = (
    "note_id",
    "source_id",
    "group_id",
    "question_id",
    "encounter_id",
    "person_id",
    "source",
    "question",
    "question_frequency",
    "split",
    "note_class_source_value",
    "note_datetime",
    "original_text",
    "context",
)


@registry.factory.register("eds_pseudo.dict2doc", spacy_compatible=False)
class Dict2DocConverter:
    """
    The `eds_pseudo.dict2doc` converter turns a JSON record (`note_text`, `entities` with `start`, `end` and `label`
    character offsets, and the `DOC_FIELDS`) into a Doc, for the `train_data` and `val_data` readers of the configs and
    for `eds-pseudo evaluate`.

    We tokenize the text first, independently of its entities, so that the gold doc and the prediction doc of a note
    get the same tokens, since the NER metrics of EDS-NLP compare spans by token index. An entity whose bounds fall
    inside a token is stretched to the whole token, e.g. `Alice` annotated in "AliceDupont" becomes "AliceDupont".
    """

    def __init__(
        self,
        nlp: Optional[PipelineProtocol] = None,
        name: str = "pseudo_dict2doc",
        *,
        tokenizer: Any = None,
        span_setter: SpanSetterArg = {"ents": True, "*": True},
        doc_attributes: AttributesMappingArg = {field: field for field in DOC_FIELDS},
    ):
        self.tokenizer = tokenizer or (nlp.tokenizer if nlp is not None else None)
        self.span_setter = span_setter
        self.doc_attributes = doc_attributes

    def __call__(self, record: Mapping[str, Any]) -> Doc:
        tokenizer = get_current_tokenizer() if self.tokenizer is None else self.tokenizer
        doc = tokenizer(record["note_text"])
        for obj_name, extension_name in self.doc_attributes.items():
            if not Doc.has_extension(extension_name):
                Doc.set_extension(extension_name, default=None)
            if obj_name in record:
                doc._.set(extension_name, record[obj_name])
        # Records sent to `eds-pseudo infer` may have no entities
        spans = [
            doc.char_span(entity["start"], entity["end"], label=entity["label"], alignment_mode="expand")
            for entity in record.get("entities", [])
        ]
        set_spans(doc, spans, span_setter=self.span_setter)
        return doc


@registry.factory.register("eds_pseudo.doc2dict", spacy_compatible=False)
class Doc2DictConverter:
    """
    The `eds_pseudo.doc2dict` converter turns a Doc back into the JSON record that `eds_pseudo.dict2doc` reads, with
    the `DOC_FIELDS` of `doc._` and the spans of `span_getter` as entities. `eds-pseudo infer` writes its predictions
    with it.
    """

    def __init__(
        self,
        *,
        span_getter: SpanGetterArg = {"ents": True},
        doc_attributes: AttributesMappingArg = {field: field for field in DOC_FIELDS},
    ):
        self.span_getter = span_getter
        self.doc_attributes = doc_attributes

    def __call__(self, doc: Doc) -> Dict[str, Any]:
        record = {"note_text": doc.text}
        for extension_name, obj_name in self.doc_attributes.items():
            if Doc.has_extension(extension_name) and doc._.get(extension_name) is not None:
                record[obj_name] = doc._.get(extension_name)
        record["entities"] = [
            {"start": span.start_char, "end": span.end_char, "label": span.label_}
            for span in get_spans(doc, self.span_getter)
        ]
        return record
