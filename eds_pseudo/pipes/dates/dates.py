import re
from typing import Iterable, List, Optional, Union

from spacy.tokens import Doc
from typing_extensions import Literal

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.pipes.base import SpanGetterArg, SpanSetterArg
from edsnlp.pipes.misc.dates.dates import DatesMatcher

from . import patterns


@registry.factory.register("eds_pseudo.dates")
class PseudonymisationDates(DatesMatcher):
    """
    The `eds_pseudo.dates` component of the rules, which matches absolute dates with the patterns of `patterns.py`
    and labels a date `DATE_NAISSANCE` when "né", "née" or "naissance" occurs within 5 tokens of it or of another
    mention of the same date, `DATE` otherwise
    """

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str = "dates",
        *,
        absolute: Optional[List[str]] = None,
        relative: Optional[List[str]] = [],
        duration: Optional[List[str]] = [],
        false_positive: Optional[List[str]] = None,
        on_ents_only: Optional[Union[bool, str, Iterable[str]]] = None,
        span_getter: Optional[SpanGetterArg] = None,
        merge_mode: Literal["intersect", "align"] = "intersect",
        detect_periods: bool = False,
        detect_time: bool = False,
        attr: str = "LOWER",
        span_setter: SpanSetterArg = {"ents": True, "pseudo-rb": True, "*": True},
    ):
        super().__init__(
            nlp=nlp,
            name=name,
            absolute=patterns.pseudo_date_pattern if absolute is None else absolute,
            relative=relative,
            duration=duration,
            false_positive=patterns.false_positive_pattern if false_positive is None else false_positive,
            on_ents_only=on_ents_only,
            span_getter=span_getter,
            merge_mode=merge_mode,
            detect_periods=detect_periods,
            detect_time=detect_time,
            attr=attr,
            span_setter=span_setter,
        )

    def __call__(self, doc: Doc) -> Doc:
        dates = self.process(doc)
        birth_dates = set()
        for date in dates:
            snippet = doc[max(0, date.start - 5) : date.end + 5].text
            if re.search(r"\b(né|n[ée]e|naissance)\b", snippet, flags=re.IGNORECASE):
                birth_dates.add(str(date._.date))
        for date in dates:
            date.label_ = "DATE_NAISSANCE" if str(date._.date) in birth_dates else "DATE"
        self.set_spans(doc, dates)
        return doc
