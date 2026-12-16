from spacy.tokens import Doc

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.pipes.base import BaseNERComponent, SpanGetterArg, SpanSetterArg, get_spans
from edsnlp.utils.filter import filter_spans
from edsnlp.utils.span_getters import validate_span_getter


@registry.factory.register("eds_pseudo.merge")
class MergeEntities(BaseNERComponent):
    """
    The `eds_pseudo.merge` component, which merges the entities of the rules (`pseudo-rb`) and of the NER model
    (`pseudo-ml`) into `pseudo-hybrid` and `ents`, so that overlapping entities don't end up redacted twice
    """

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str = None,
        *,
        span_getter: SpanGetterArg = {"pseudo-rb": True, "pseudo-ml": True},
        span_setter: SpanSetterArg = {"pseudo-hybrid": True, "ents": True},
    ):
        super().__init__(nlp, name, span_setter=span_setter)
        self.span_getter = validate_span_getter(span_getter)

    def __call__(self, doc: Doc) -> Doc:
        # We empty the output span groups, but not `ents` and `*`, which are no span groups and only tell set_spans to
        # write in doc.ents or in one group per label
        for group in self.span_setter:
            if group not in ("ents", "*"):
                doc.spans[group] = []
        # We first remove the overlaps inside each group, keeping the longest span (then the leftmost one)
        for group in self.span_getter:
            if group in doc.spans:
                doc.spans[group] = filter_spans(doc.spans[group])
        # then the overlaps between groups, where a span of the group listed last in `span_getter` (the NER model by
        # default) always wins, whatever its length
        ents = filter_spans(
            ((span, i) for i, span in enumerate(get_spans(doc, self.span_getter))),
            sort_key=lambda pair: pair[1],
        )
        return self.set_spans(doc, [e[0] for e in ents])
