from string import punctuation

from spacy.tokens import Doc

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.matchers.phrase import EDSPhraseMatcher
from edsnlp.pipes.base import BaseNERComponent, SpanSetterArg


@registry.factory.register("eds_pseudo.context")
class ContextMatcher(BaseNERComponent):
    """
    The `eds_pseudo.context` component, which matches in a note the values of `doc._.context`, a dict from label to
    the values known for the patient (e.g. `{"NOM": ["DUPONT"], "VILLE": ["Créteil"]}`). `NOM_NAISS` values become
    `NOM` spans and `EMAIL` values `MAIL` spans.

    Parameters
    ----------
    nlp
        Pipeline whose tokenizer builds the patterns
    name
        Name of the component in the pipeline
    span_setter
        Span groups that receive the matches
    attr
        Token attribute that the matcher compares, e.g. `NORM` to ignore case and accents
    ignore_excluded
        Whether to skip the tokens that an upstream component marked as excluded
    """

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str = None,
        *,
        span_setter: SpanSetterArg = {
            "ents": True,
            "pseudo-rb": True,
            "*": True,
        },
        attr: str = "NORM",
        ignore_excluded: bool = False,
    ):
        super().__init__(nlp, name, span_setter=span_setter)

        self.nlp = nlp
        self.attr = attr
        self.ignore_excluded = ignore_excluded
        self.punct_remover = str.maketrans(punctuation, " " * len(punctuation))

    def __call__(self, doc: Doc) -> Doc:
        # We match each value as written, in title case and in capitals, but skip the values of 2 characters or less
        # once punctuation is removed, since they would match too often
        terms = {
            label: {
                form
                for v in values
                if len(v.translate(self.punct_remover).strip()) > 2
                for form in (v, v.title(), v.upper())
            }
            for label, values in (doc._.context or {}).items()
        }
        # The matched doc may come from another tokenizer than the pipeline's, so we use its vocab
        matcher = EDSPhraseMatcher(doc.vocab, attr=self.attr, ignore_excluded=self.ignore_excluded)
        matcher.build_patterns(nlp=self.nlp, terms=terms)
        spans = list(matcher(doc, as_spans=True))
        for span in spans:
            span.label_ = {"NOM_NAISS": "NOM", "EMAIL": "MAIL"}.get(span.label_, span.label_)
        return self.set_spans(doc, spans)
