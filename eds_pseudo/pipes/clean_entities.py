import re
import string

from spacy.tokens import Doc

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.pipes.base import BaseComponent, SpanGetterArg
from edsnlp.utils.span_getters import validate_span_getter

RE_PUNCT_ALL = re.escape("".join(string.punctuation))
RE_PUNCT_NO_DOT = re.escape("".join(set(string.punctuation) - {"."}))
RE_PUNCT_TEL = re.escape("".join(set(string.punctuation) - {"+", "("}))


@registry.factory.register("eds_pseudo.clean")
class CleanEntities(BaseComponent):
    """
    The `eds_pseudo.clean` component, which drops the entities made only of punctuation and spaces, and strips the
    punctuation around the others (but keeps the final dot of a first name, e.g. "J.", and the leading `+` or `(` of a
    phone number)

    Parameters
    ----------
    nlp
        Pipeline of the component
    name
        Name of the component in the pipeline
    span_getter
        Span groups whose entities we clean in place, `ents` for `doc.ents`
    """

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str,
        *,
        span_getter: SpanGetterArg = {
            "ents": True,
            "pseudo-rb": True,
            "pseudo-ml": True,
        },
    ):
        super().__init__(nlp, name)
        self.span_getter = validate_span_getter(span_getter)

    @classmethod
    def clean_spans(cls, spans):
        new_spans = []
        for span in spans:
            if len(span.text.strip(string.punctuation + " \n")) == 0:
                continue
            # Punctuation that we strip before and after the entity, according to its label
            lead, trail = {
                "TEL": (RE_PUNCT_TEL, RE_PUNCT_ALL),
                "PRENOM": (RE_PUNCT_ALL, RE_PUNCT_NO_DOT),
            }.get(span.label_, (RE_PUNCT_ALL, RE_PUNCT_ALL))
            m = re.match(rf"^[\s{lead}]*(.*?)[\s{trail}]*$", span.text, flags=re.DOTALL)
            new_ent = span.doc.char_span(
                span.start_char + m.start(1), span.start_char + m.end(1), label=span.label_, alignment_mode="expand"
            )
            if new_ent is not None:
                new_spans.append(new_ent)
        return new_spans

    def __call__(self, doc: Doc) -> Doc:
        for group in self.span_getter:
            if group == "ents":
                doc.ents = self.clean_spans(doc.ents)
            elif group in doc.spans:
                doc.spans[group] = self.clean_spans(doc.spans[group])
        return doc
